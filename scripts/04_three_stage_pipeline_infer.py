#!/usr/bin/env python3
"""
Integrated Three-Phase Spatial Decoupling Inference Pipeline
Combines all three trained models into an end-to-end clinical & batch evaluation workflow:

  Phase 1 (Stage-1 YOLOv8s-detect):
      Sagittal CT localization on RAS-standardized NIfTI volumes to locate candidate
      thoracic ossification levels and retrieve target axial Z-coordinates.
  Phase 2 (Standardized 256x256 Micro-ROI):
      Extracts or ingests clinician-confirmed 256x256 axial spinal canal micro-ROIs
      (uniformly resampling 255x255 exports to 256x256).
  Phase 3 (Two-Stage Spatial Decoupling Cascade):
      - Stage-2 YOLO11x-seg (conf=0.25): explicit binary lesion mask segmentation.
        If no supra-threshold mask is detected, triggers the Normal safety fallback.
      - Spatial decoupling crop: expands each detected lesion bounding box by +10%
        (padding ratio 0.10) to strip distant vertebral background while preserving
        the anterior osseous-dural interface.
      - Stage-3 YOLO11x-cls (224x224): multi-lesion classification across all detected
        plaques per slice (slice-level Prob_DO = max across plaques), followed by
        patient-level Top-3 mean probability aggregation.
      - Mask-constrained Grad-CAM: hooks penultimate convolutional layer (`model.model[-2]`)
        and applies attribution-level Hadamard masking (`Grad-CAM ⊙ Stage-2 Mask`).
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ultralytics import YOLO

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_standardized_nifti(nii_path: Path) -> np.ndarray:
    """Load 3D CT NIfTI volume and reorient to canonical RAS coordinate system (0:Sag, 1:Cor, 2:Axial)."""
    img = nib.load(str(nii_path))
    canonical = nib.as_closest_canonical(img)
    return canonical.get_fdata()


def normalize_bone_slice(img_slice: np.ndarray, wl: Optional[float] = None, ww: Optional[float] = None) -> np.ndarray:
    """Normalize CT slice to uint8 using either fixed HU bone window or robust 1-99 percentile clipping."""
    if wl is not None and ww is not None:
        lo, hi = wl - ww / 2.0, wl + ww / 2.0
        clipped = np.clip(img_slice, lo, hi)
        norm = (clipped - lo) / (hi - lo + 1e-8) * 255.0
    else:
        p1, p99 = np.percentile(img_slice, (1, 99))
        clipped = np.clip(img_slice, p1, p99)
        norm = (clipped - p1) / (p99 - p1 + 1e-8) * 255.0
    return norm.astype(np.uint8)


def strip_color_artifacts(img_bgr: np.ndarray) -> np.ndarray:
    """Ensure neutral 3-channel grayscale representation for CT bone-window inputs."""
    if img_bgr.ndim == 2:
        return cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    gray = img_bgr[:, :, 1]
    return cv2.merge([gray, gray, gray])


def safe_crop_centered(image: np.ndarray, cx: int, cy: int, size: int = 256) -> np.ndarray:
    """Extract a zero-padded square micro-ROI centered at (cx, cy)."""
    h, w = image.shape[:2]
    half = size // 2
    y1, y2 = cy - half, cy + half
    x1, x2 = cx - half, cx + half
    pt, pb = max(0, -y1), max(0, y2 - h)
    pl, pr = max(0, -x1), max(0, x2 - w)
    crop = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if pt or pb or pl or pr:
        pad_cfg = ((pt, pb), (pl, pr), (0, 0)) if image.ndim == 3 else ((pt, pb), (pl, pr))
        crop = np.pad(crop, pad_cfg, mode="constant", constant_values=0)
    return crop


def expand_and_crop_box(
    image: np.ndarray,
    box_xyxy: np.ndarray,
    pad_ratio: float = 0.10,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Expand a Stage-2 lesion bounding box by `pad_ratio` (default 10%) and crop safely."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    nx1 = max(0, int(np.floor(x1 - px)))
    ny1 = max(0, int(np.floor(y1 - py)))
    nx2 = min(w, int(np.ceil(x2 + px)))
    ny2 = min(h, int(np.ceil(y2 + py)))
    crop = image[ny1:ny2, nx1:nx2]
    return crop, (nx1, ny1, nx2, ny2)


class YOLO11ClsGradCAM:
    """
    Raw and Mask-Constrained Grad-CAM engine for Stage-3 YOLO11x-cls.
    Hooks the penultimate convolutional block (`model.model[-2]`).
    """

    def __init__(self, cls_weights: str, imgsz: int = 224, do_index: int = 0, device: Optional[str] = None):
        self.yolo = YOLO(cls_weights)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = self.yolo.model.to(self.device)
        self.model.eval()
        self.imgsz = imgsz
        self.do_index = do_index
        self.activations = None
        self.gradients = None
        self.target_layer = self.model.model[-2]
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, out):
        self.activations = out

    def _save_gradient(self, _module, _inp, grad_out):
        self.gradients = grad_out[0]

    def predict_and_cam(self, crop_bgr: np.ndarray, target_class: Optional[int] = None) -> Tuple[np.ndarray, float, int]:
        """
        Returns:
            raw_cam: float32 array in [0, 1] resized to crop_bgr (H, W)
            prob_do: predicted probability of DO (class index `self.do_index`)
            pred_cls: argmax class index
        """
        h, w = crop_bgr.shape[:2]
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        tensor = (
            torch.from_numpy(resized.transpose(2, 0, 1))
            .float()
            .div(255.0)
            .unsqueeze(0)
            .to(self.device)
        )
        tensor.requires_grad_(True)

        with torch.enable_grad():
            out = self.model(tensor)
            logits = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(logits, dim=1)
            prob_do = float(probs[0, self.do_index].item())
            pred_cls = int(logits.argmax(dim=1).item())
            cls_for_grad = pred_cls if target_class is None else int(target_class)

            self.model.zero_grad()
            logits[0, cls_for_grad].backward()

            weights = torch.mean(self.gradients, dim=(0, 2, 3))
            act = self.activations.detach().clone()
            for c_i in range(act.shape[1]):
                act[:, c_i, :, :] *= weights[c_i]
            cam = F.relu(torch.mean(act, dim=1).squeeze())
            if cam.max() > 0:
                cam = cam / cam.max()
            cam_np = cam.detach().cpu().numpy().astype(np.float32)

        raw_cam = cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_LINEAR)
        return raw_cam, prob_do, pred_cls


def run_stage1_sagittal_scout(det_model: YOLO, volume_ras: np.ndarray, conf_thresh: float = 0.25) -> Optional[Dict]:
    """Phase 1: Scan sagittal slices (20%-80% lateral span) with Stage-1 YOLOv8s-detect to retrieve target axial Z range."""
    sag_slices = volume_ras.shape[0]
    best = None
    for x in range(int(sag_slices * 0.2), int(sag_slices * 0.8)):
        s2d = np.rot90(volume_ras[x, :, :].T, k=2)
        bgr = cv2.cvtColor(normalize_bone_slice(s2d), cv2.COLOR_GRAY2BGR)
        res = det_model.predict(bgr, conf=conf_thresh, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        for box in res.boxes:
            conf = float(box.conf[0].item())
            if best is None or conf > best["conf"]:
                xyxy = box.xyxy[0].cpu().numpy()
                y_top, y_bot = int(xyxy[1]), int(xyxy[3])
                z_center = (min(y_top, y_bot) + max(y_top, y_bot)) // 2
                actual_z = int(np.clip(volume_ras.shape[2] - z_center, 0, volume_ras.shape[2] - 1))
                best = {
                    "sag_idx": x,
                    "conf": conf,
                    "box_xyxy": xyxy.tolist(),
                    "axial_z_center": actual_z,
                    "z_span": (min(y_top, y_bot), max(y_top, y_bot)),
                }
    return best


def run_phase3_on_micro_roi(
    roi_bgr: np.ndarray,
    seg_model: YOLO,
    cls_cam_engine: YOLO11ClsGradCAM,
    seg_conf: float = 0.25,
    pad_ratio: float = 0.10,
    do_thresh: float = 0.50,
    micro_roi_size: int = 256,
) -> Dict:
    """
    Phase 3: Two-stage segmentation-guided spatial decoupling on a single axial micro-ROI.
    Performs multi-lesion aggregation across all detected plaques and Normal safety fallback.
    """
    roi_pure = strip_color_artifacts(roi_bgr)
    if roi_pure.shape[0] != micro_roi_size or roi_pure.shape[1] != micro_roi_size:
        roi_pure = cv2.resize(roi_pure, (micro_roi_size, micro_roi_size), interpolation=cv2.INTER_LINEAR)

    seg_res = seg_model.predict(source=roi_pure, imgsz=micro_roi_size, conf=seg_conf, verbose=False)[0]
    if seg_res.masks is None or seg_res.boxes is None or len(seg_res.boxes) == 0:
        # Normal safety fallback: avoid forced classification when no ossified plaque is detected
        return {
            "num_lesions": 0,
            "fallback_normal": True,
            "pred_binary": 2,  # 0=TOLF, 1=DO, 2=Normal safety fallback
            "pred_label": "Normal_Fallback",
            "prob_do": 0.0,
            "union_mask": np.zeros((micro_roi_size, micro_roi_size), dtype=np.uint8),
            "raw_cam_full": np.zeros((micro_roi_size, micro_roi_size), dtype=np.float32),
            "masked_cam_overlay": roi_pure.copy(),
        }

    union_mask = np.zeros((micro_roi_size, micro_roi_size), dtype=np.uint8)
    raw_cam_full = np.zeros((micro_roi_size, micro_roi_size), dtype=np.float32)
    lesion_probs: List[float] = []

    masks_np = seg_res.masks.data.cpu().numpy()
    boxes_np = seg_res.boxes.xyxy.cpu().numpy()

    for m_raw, box_xyxy in zip(masks_np, boxes_np):
        m_bin = (cv2.resize(m_raw, (micro_roi_size, micro_roi_size), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        union_mask = np.maximum(union_mask, m_bin)

        crop_bgr, (nx1, ny1, nx2, ny2) = expand_and_crop_box(roi_pure, box_xyxy, pad_ratio=pad_ratio)
        if crop_bgr.size == 0:
            continue

        raw_cam_crop, prob_do, _ = cls_cam_engine.predict_and_cam(crop_bgr)
        lesion_probs.append(prob_do)

        # Project crop-space Grad-CAM back to full 256x256 micro-ROI canvas (taking max across overlapping lesions)
        raw_cam_full[ny1:ny2, nx1:nx2] = np.maximum(raw_cam_full[ny1:ny2, nx1:nx2], raw_cam_crop)

    if not lesion_probs:
        return {
            "num_lesions": 0,
            "fallback_normal": True,
            "pred_binary": 2,
            "pred_label": "Normal_Fallback",
            "prob_do": 0.0,
            "union_mask": union_mask,
            "raw_cam_full": raw_cam_full,
            "masked_cam_overlay": roi_pure.copy(),
        }

    # Slice-level multi-lesion aggregation: max DO probability across all plaques on the slice
    slice_prob_do = float(max(lesion_probs))
    pred_binary = 1 if slice_prob_do >= do_thresh else 0
    pred_label = "DO" if pred_binary == 1 else "TOLF"

    # Attribution-level Hadamard product: Grad-CAM ⊙ Stage-2 Binary Mask
    hadamard_cam = raw_cam_full * union_mask.astype(np.float32)
    if hadamard_cam.max() > 0:
        hadamard_norm = hadamard_cam / hadamard_cam.max()
    else:
        hadamard_norm = hadamard_cam

    heatmap_color = cv2.applyColorMap(np.uint8(255 * hadamard_norm), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(roi_pure, 0.45, heatmap_color, 0.55, 0)
    overlay = np.where(union_mask[:, :, np.newaxis] == 1, blended, roi_pure)

    return {
        "num_lesions": len(lesion_probs),
        "fallback_normal": False,
        "pred_binary": pred_binary,
        "pred_label": pred_label,
        "prob_do": slice_prob_do,
        "union_mask": union_mask,
        "raw_cam_full": raw_cam_full,
        "masked_cam_overlay": overlay,
    }


def aggregate_patient_top_k(df_slices: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Compute patient-level Top-K mean DO probability aggregation."""
    rows = []
    for pid, grp in df_slices.groupby("Patient_ID"):
        probs_sorted = np.sort(grp["Prob_DO"].values)[::-1]
        top_k = probs_sorted[: min(k, len(probs_sorted))]
        row = {
            "Patient_ID": pid,
            "Num_Slices": len(grp),
            "TopK_Mean_Prob_DO": float(np.mean(top_k)),
            "Max_Prob_DO": float(probs_sorted[0]),
            "Fallback_Slices": int((grp["Pred_Binary"] == 2).sum()),
        }
        if "True_Binary" in grp.columns and grp["True_Binary"].notna().any():
            row["True_Patient_DO"] = int(grp["True_Binary"].max())
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Run integrated 3-stage TOLF/DO inference on micro-ROIs or NIfTI.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory of 255/256 axial micro-ROI images (optionally under DO/ and TOLF/ subfolders).")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for CSV predictions, binary masks, and Grad-CAM overlays.")
    parser.add_argument("--seg_weights", type=str, default="weights/stage2_yolo11x_seg.pt")
    parser.add_argument("--cls_weights", type=str, default="weights/stage3_yolo11x_cls.pt")
    parser.add_argument("--det_weights", type=str, default="", help="Optional Stage-1 YOLOv8s-detect weights if running --nifti_file.")
    parser.add_argument("--nifti_file", type=str, default="", help="Optional 3D NIfTI file to run Phase-1 sagittal scout first.")
    parser.add_argument("--seg_conf", type=float, default=0.25)
    parser.add_argument("--pad_ratio", type=float, default=0.10)
    parser.add_argument("--do_thresh", type=float, default=0.50)
    parser.add_argument("--patient_topk", type=int, default=3)
    parser.add_argument("--save_visuals", action="store_true", help="Save binary masks and Hadamard Grad-CAM overlays.")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.nifti_file and args.det_weights:
        det_model = YOLO(args.det_weights)
        vol = load_standardized_nifti(Path(args.nifti_file))
        scout = run_stage1_sagittal_scout(det_model, vol)
        print(f"Stage-1 Sagittal Scout Result: {scout}")

    seg_model = YOLO(args.seg_weights)
    cls_engine = YOLO11ClsGradCAM(args.cls_weights, imgsz=224, do_index=0)

    input_root = Path(args.input_dir)
    img_paths = sorted([p for p in input_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not img_paths:
        raise FileNotFoundError(f"No images found under: {input_root}")

    if args.save_visuals:
        (out_dir / "binary_masks").mkdir(exist_ok=True)
        (out_dir / "gradcam_overlays").mkdir(exist_ok=True)
        (out_dir / "raw_cam_npy").mkdir(exist_ok=True)

    records = []
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = run_phase3_on_micro_roi(
            img,
            seg_model=seg_model,
            cls_cam_engine=cls_engine,
            seg_conf=args.seg_conf,
            pad_ratio=args.pad_ratio,
            do_thresh=args.do_thresh,
        )

        # Infer ground truth if organized in DO/ and TOLF/ subfolders
        parent_upper = p.parent.name.upper()
        true_bin = 1 if parent_upper == "DO" else (0 if parent_upper == "TOLF" else np.nan)
        patient_id = p.stem.split("_")[0] if "_" in p.stem else p.stem

        records.append({
            "Slice_Name": p.name,
            "Patient_ID": patient_id,
            "True_Binary": true_bin,
            "Pred_Binary": res["pred_binary"],
            "Pred_Label": res["pred_label"],
            "Prob_DO": round(res["prob_do"], 6),
            "Num_Lesions": res["num_lesions"],
            "Lesion_Area_Frac": round(float(res["union_mask"].mean()), 6),
        })

        if args.save_visuals:
            cv2.imwrite(str(out_dir / "binary_masks" / f"{p.stem}_mask.png"), res["union_mask"] * 255)
            cv2.imwrite(str(out_dir / "gradcam_overlays" / f"{p.stem}_cam.png"), res["masked_cam_overlay"])
            np.save(str(out_dir / "raw_cam_npy" / f"{p.stem}_rawcam.npy"), res["raw_cam_full"])

    df_slice = pd.DataFrame(records)
    slice_csv = out_dir / "external_val_slice_level.csv"
    df_slice.to_csv(slice_csv, index=False, encoding="utf-8-sig")

    df_patient = aggregate_patient_top_k(df_slice, k=args.patient_topk)
    patient_csv = out_dir / "external_val_patient_top3.csv"
    df_patient.to_csv(patient_csv, index=False, encoding="utf-8-sig")

    print(f"Processed {len(df_slice)} slices across {len(df_patient)} patients.")
    print(f"Saved slice-level results:   {slice_csv}")
    print(f"Saved patient-level results: {patient_csv}")


if __name__ == "__main__":
    main()
