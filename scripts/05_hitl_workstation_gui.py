#!/usr/bin/env python3
"""
DeepSpine AI - Human-in-the-Loop (HITL) Clinical Workstation GUI
Refactored and desensitized from the original clinical workstation (`TOLF_final.py`).

Workflow:
  1. Load 3D thoracic CT NIfTI volume (canonicalized to RAS orientation).
  2. Phase 1 (Sagittal Scout): Run Stage-1 YOLOv8s-detect to locate candidate ossified
     segments and automatically jump the axial viewport to the target Z-layer.
  3. Phase 2 (5 s HITL Micro-ROI): Clinician clicks the spinal canal center to confirm
     a standardized 256 x 256 micro-ROI.
  4. Phase 3 (Spatial Decoupling & XAI): Cascade Stage-2 YOLO11x-seg (conf=0.25) ->
     10%-padded lesion cropping (with Normal safety fallback) -> Stage-3 YOLO11x-cls
     multi-lesion classification + mask-constrained Hadamard Grad-CAM report.
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from ultralytics import YOLO


def load_standardized_nifti(nii_path: str) -> np.ndarray:
    """Reorient input NIfTI volume to canonical RAS space (0:Sagittal, 1:Coronal, 2:Axial)."""
    img = nib.load(nii_path)
    return nib.as_closest_canonical(img).get_fdata()


def normalize_slice(img_slice: np.ndarray) -> np.ndarray:
    p1, p99 = np.percentile(img_slice, (1, 99))
    img_slice = np.clip(img_slice, p1, p99)
    return ((img_slice - p1) / (p99 - p1 + 1e-8) * 255).astype(np.uint8)


def get_safe_crop(image: np.ndarray, cx: int, cy: int, size: int = 256) -> np.ndarray:
    h, w = image.shape[:2]
    half = size // 2
    y1, y2, x1, x2 = cy - half, cy + half, cx - half, cx + half
    pt, pb = max(0, -y1), max(0, y2 - h)
    pl, pr = max(0, -x1), max(0, x2 - w)
    cropped = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if pt or pb or pl or pr:
        pad_cfg = ((pt, pb), (pl, pr), (0, 0)) if image.ndim == 3 else ((pt, pb), (pl, pr))
        cropped = np.pad(cropped, pad_cfg, mode="constant", constant_values=0)
    return cropped


def strip_color_artifacts(img_bgr: np.ndarray) -> np.ndarray:
    gray = img_bgr[:, :, 1]
    return cv2.merge([gray, gray, gray])


class GradCAMEngine:
    """Grad-CAM extractor hooked to the penultimate convolutional block of YOLO11x-cls."""

    def __init__(self, model_path: str, imgsz: int = 224, do_index: int = 0):
        self.yolo = YOLO(model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.yolo.model.to(self.device)
        self.model.eval()
        self.imgsz = imgsz
        self.do_index = do_index
        self.activations = None
        self.gradients = None
        self.target_layer = self.model.model[-2]
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, _m, _i, o):
        self.activations = o

    def save_gradient(self, _m, _i, o):
        self.gradients = o[0]

    def get_heatmap(self, input_img: np.ndarray):
        h, w = input_img.shape[:2]
        rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
        img_tensor = (
            torch.from_numpy(cv2.resize(rgb, (self.imgsz, self.imgsz)).transpose(2, 0, 1))
            .float()
            .div(255.0)
            .unsqueeze(0)
            .to(self.device)
        )
        img_tensor.requires_grad_(True)
        with torch.enable_grad():
            out = self.model(img_tensor)
            preds = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(preds, dim=1)
            prob_do = float(probs[0, self.do_index].item())
            target_cls = int(preds.argmax(dim=1).item())
            conf = float(probs[0, target_cls].item())
            self.model.zero_grad()
            preds[0, target_cls].backward()
            weights = torch.mean(self.gradients, dim=(0, 2, 3))
            curr_act = self.activations.detach().clone()
            for i in range(curr_act.shape[1]):
                curr_act[:, i, :, :] *= weights[i]
            heatmap = F.relu(torch.mean(curr_act, dim=1).squeeze())
            if torch.max(heatmap) > 0:
                heatmap /= torch.max(heatmap)
            heatmap_np = heatmap.detach().cpu().numpy().astype(np.float32)
        heatmap_resized = cv2.resize(heatmap_np, (w, h), interpolation=cv2.INTER_LINEAR)
        return heatmap_resized, target_cls, conf, prob_do


class ClickableLabel(QLabel):
    clicked = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setScaledContents(True)
        self.setCursor(Qt.CrossCursor)

    def mousePressEvent(self, event):
        if self.pixmap():
            orig_x = int((event.pos().x() / max(1, self.width())) * self.pixmap().width())
            orig_y = int((event.pos().y() / max(1, self.height())) * self.pixmap().height())
            self.clicked.emit(orig_x, orig_y)


class DeepSpineWorkstation(QMainWindow):
    def __init__(
        self,
        det_weights: str,
        seg_weights: str,
        cls_weights: str,
        output_dir: str,
        crop_size: int = 256,
        seg_conf: float = 0.25,
        pad_ratio: float = 0.10,
    ):
        super().__init__()
        self.det_weights = det_weights
        self.seg_weights = seg_weights
        self.cls_weights = cls_weights
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.crop_size = crop_size
        self.seg_conf = seg_conf
        self.pad_ratio = pad_ratio

        self.setWindowTitle("DeepSpine AI - TOLF/DO Spatial Decoupling HITL Workstation")
        self.resize(1200, 800)
        self.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")

        self.vol = None
        self.nii_filename = ""
        self.click_point = None
        self.current_axial_bgr = None

        self.det_model = None
        self.seg_model = None
        self.cls_engine = None
        self._init_ui()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        top_bar = QHBoxLayout()
        self.btn_load = QPushButton("Load NIfTI CT Volume")
        self.btn_load.setMinimumHeight(40)
        self.btn_load.setStyleSheet("background-color: #0078D7; font-weight: bold; border-radius: 5px;")
        self.btn_load.clicked.connect(self.load_file)

        self.lbl_status = QLabel("Ready. Load or drag-and-drop a thoracic CT NIfTI (.nii / .nii.gz) file.")
        self.lbl_status.setFont(QFont("Arial", 11))
        top_bar.addWidget(self.btn_load)
        top_bar.addWidget(self.lbl_status, stretch=1)
        main_layout.addLayout(top_bar)

        screen_layout = QHBoxLayout()

        sag_group = QGroupBox("Phase 1: Sagittal Scout (Stage-1 YOLOv8s-detect)")
        sag_group.setStyleSheet("QGroupBox { border: 1px solid #444; margin-top: 10px; font-weight: bold; }")
        sag_layout = QVBoxLayout(sag_group)
        self.lbl_sag_img = ClickableLabel()
        self.lbl_sag_img.setMinimumSize(400, 400)
        self.lbl_sag_img.setStyleSheet("background-color: #000000; border: 1px solid #333;")
        self.slider_sag = QSlider(Qt.Horizontal)
        self.slider_sag.valueChanged.connect(self.on_sag_slider_changed)
        self.btn_scout = QPushButton("Run Stage-1 Sagittal Detection")
        self.btn_scout.setMinimumHeight(40)
        self.btn_scout.setStyleSheet("background-color: #28A745; font-weight: bold; border-radius: 5px;")
        self.btn_scout.clicked.connect(self.run_ai_scout)
        sag_layout.addWidget(self.lbl_sag_img, stretch=1)
        sag_layout.addWidget(self.slider_sag)
        sag_layout.addWidget(self.btn_scout)

        axial_group = QGroupBox(f"Phase 2 & 3: Axial HITL ({self.crop_size}x{self.crop_size} Micro-ROI)")
        axial_group.setStyleSheet("QGroupBox { border: 1px solid #444; margin-top: 10px; font-weight: bold; }")
        axial_layout = QVBoxLayout(axial_group)
        self.lbl_axial_img = ClickableLabel()
        self.lbl_axial_img.setMinimumSize(400, 400)
        self.lbl_axial_img.setStyleSheet("background-color: #000000; border: 1px solid #333;")
        self.lbl_axial_img.clicked.connect(self.on_axial_clicked)
        self.slider_axial = QSlider(Qt.Horizontal)
        self.slider_axial.valueChanged.connect(self.on_axial_slider_changed)
        self.btn_diagnose = QPushButton("Run Spatial Decoupling & XAI Report")
        self.btn_diagnose.setMinimumHeight(40)
        self.btn_diagnose.setStyleSheet("background-color: #DC3545; font-weight: bold; border-radius: 5px;")
        self.btn_diagnose.clicked.connect(self.run_diagnosis)
        axial_layout.addWidget(self.lbl_axial_img, stretch=1)
        axial_layout.addWidget(self.slider_axial)
        axial_layout.addWidget(self.btn_diagnose)

        screen_layout.addWidget(sag_group)
        screen_layout.addWidget(axial_group)
        main_layout.addLayout(screen_layout, stretch=1)
        self.setAcceptDrops(True)

    def show_message(self, text: str, is_error: bool = False):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet("color: #FF5555; font-weight: bold;" if is_error else "color: #55FF55;")
        QApplication.processEvents()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        if files and (files[0].endswith(".nii") or files[0].endswith(".nii.gz")):
            self.load_nifti(files[0])

    def load_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select NIfTI CT Volume", "", "NIfTI Files (*.nii *.nii.gz)")
        if file_path:
            self.load_nifti(file_path)

    def load_nifti(self, path: str):
        self.show_message(f"Loading RAS-canonicalized volume: {os.path.basename(path)}...")
        try:
            self.nii_filename = os.path.basename(path)
            self.vol = load_standardized_nifti(path)
            self.slider_sag.setRange(0, self.vol.shape[0] - 1)
            self.slider_sag.setValue(self.vol.shape[0] // 2)
            self.slider_axial.setRange(0, self.vol.shape[2] - 1)
            self.slider_axial.setValue(self.vol.shape[2] // 2)
            self.click_point = None
            self.show_message("Volume loaded. Click 'Run Stage-1 Sagittal Detection' on the left panel.")
        except Exception as exc:
            self.show_message(f"Failed to load NIfTI: {exc}", is_error=True)

    @staticmethod
    def cv2_to_qpixmap(cv_img: np.ndarray) -> QPixmap:
        h, w, ch = cv_img.shape
        qimg = QImage(cv_img.data, w, h, ch * w, QImage.Format_BGR888)
        return QPixmap.fromImage(qimg.copy())

    def on_sag_slider_changed(self, val: int):
        if self.vol is None:
            return
        slice_2d = np.rot90(self.vol[val, :, :].T, k=2)
        bgr = cv2.cvtColor(normalize_slice(slice_2d), cv2.COLOR_GRAY2BGR)
        self.lbl_sag_img.setPixmap(self.cv2_to_qpixmap(bgr))

    def on_axial_slider_changed(self, val: int):
        if self.vol is None:
            return
        self.click_point = None
        slice_2d = np.rot90(self.vol[:, :, val].T, k=1)
        self.current_axial_bgr = cv2.cvtColor(normalize_slice(slice_2d), cv2.COLOR_GRAY2BGR)
        self.refresh_axial_view()

    def refresh_axial_view(self):
        if self.current_axial_bgr is None:
            return
        display = self.current_axial_bgr.copy()
        if self.click_point:
            cx, cy = self.click_point
            cv2.drawMarker(display, (cx, cy), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=15, thickness=2)
            half = self.crop_size // 2
            cv2.rectangle(display, (cx - half, cy - half), (cx + half, cy + half), (0, 255, 0), 2)
        self.lbl_axial_img.setPixmap(self.cv2_to_qpixmap(display))

    def on_axial_clicked(self, x: int, y: int):
        if self.current_axial_bgr is None:
            return
        self.click_point = (x, y)
        self.refresh_axial_view()
        self.show_message("Spinal canal micro-ROI centered. Click 'Run Spatial Decoupling & XAI Report'.")

    def run_ai_scout(self):
        if self.vol is None:
            return
        self.show_message("Running Stage-1 YOLOv8s-detect sagittal scan...")
        if self.det_model is None:
            self.det_model = YOLO(self.det_weights)

        sag_slices = self.vol.shape[0]
        best_conf, z_start, z_end, best_sag_idx, best_box = 0.0, -1, -1, -1, None
        for x in range(int(sag_slices * 0.2), int(sag_slices * 0.8)):
            slice_2d = np.rot90(self.vol[x, :, :].T, k=2)
            bgr = cv2.cvtColor(normalize_slice(slice_2d), cv2.COLOR_GRAY2BGR)
            res = self.det_model.predict(bgr, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                for box in res.boxes:
                    conf = float(box.conf[0])
                    if conf > best_conf:
                        best_conf = conf
                        best_sag_idx = x
                        xyxy = box.xyxy[0].cpu().numpy()
                        z_start, z_end = min(int(xyxy[1]), int(xyxy[3])), max(int(xyxy[1]), int(xyxy[3]))
                        best_box = xyxy

        if z_start == -1:
            self.show_message("No candidate sagittal lesion detected; scroll manually on the axial panel.", is_error=True)
            return

        self.slider_sag.setValue(best_sag_idx)
        slice_2d = np.rot90(self.vol[best_sag_idx, :, :].T, k=2)
        bgr = cv2.cvtColor(normalize_slice(slice_2d), cv2.COLOR_GRAY2BGR)
        cv2.rectangle(bgr, (int(best_box[0]), int(best_box[1])), (int(best_box[2]), int(best_box[3])), (0, 255, 0), 2)
        self.lbl_sag_img.setPixmap(self.cv2_to_qpixmap(bgr))

        z_center = (z_start + z_end) // 2
        actual_z = int(np.clip(self.vol.shape[2] - z_center, 0, self.vol.shape[2] - 1))
        self.slider_axial.setValue(actual_z)
        self.show_message(f"Target localized (conf={best_conf:.2f}). Click spinal canal center on the axial panel.")

    def run_diagnosis(self):
        if self.current_axial_bgr is None or self.click_point is None:
            self.show_message("Click the spinal canal center on the axial panel first.", is_error=True)
            return

        self.show_message("Running Stage-2 YOLO11x-seg + 10%-padded crop + Stage-3 YOLO11x-cls + Grad-CAM...")
        if self.seg_model is None:
            self.seg_model = YOLO(self.seg_weights)
        if self.cls_engine is None:
            self.cls_engine = GradCAMEngine(self.cls_weights, imgsz=224, do_index=0)

        cx, cy = self.click_point
        roi_pure = strip_color_artifacts(get_safe_crop(self.current_axial_bgr, cx, cy, size=self.crop_size))
        seg_res = self.seg_model.predict(source=roi_pure, imgsz=self.crop_size, conf=self.seg_conf, verbose=False)[0]

        canvas_ori = roi_pure.copy()
        canvas_seg = roi_pure.copy()
        canvas_cam = roi_pure.copy()

        if seg_res.masks is not None and seg_res.boxes is not None and len(seg_res.boxes) > 0:
            union_mask = np.zeros((self.crop_size, self.crop_size), dtype=np.uint8)
            raw_cam_full = np.zeros((self.crop_size, self.crop_size), dtype=np.float32)
            probs_do = []

            for m_raw, box_xyxy in zip(seg_res.masks.data.cpu().numpy(), seg_res.boxes.xyxy.cpu().numpy()):
                m_bin = (cv2.resize(m_raw, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
                union_mask = np.maximum(union_mask, m_bin)

                x1, y1, x2, y2 = [float(v) for v in box_xyxy]
                px, py = (x2 - x1) * self.pad_ratio, (y2 - y1) * self.pad_ratio
                nx1, ny1 = max(0, int(np.floor(x1 - px))), max(0, int(np.floor(y1 - py)))
                nx2, ny2 = min(self.crop_size, int(np.ceil(x2 + px))), min(self.crop_size, int(np.ceil(y2 + py)))
                crop = roi_pure[ny1:ny2, nx1:nx2]
                if crop.size == 0:
                    continue
                cam_crop, _, _, prob_do = self.cls_engine.get_heatmap(crop)
                probs_do.append(prob_do)
                raw_cam_full[ny1:ny2, nx1:nx2] = np.maximum(raw_cam_full[ny1:ny2, nx1:nx2], cam_crop)

            contours, _ = cv2.findContours(union_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_L1)
            color_mask = np.zeros_like(roi_pure)
            color_mask[union_mask == 1] = (0, 0, 255)
            blended_inner = cv2.addWeighted(roi_pure, 1.0, color_mask, 0.35, 0)
            canvas_seg = np.where(union_mask[:, :, np.newaxis] == 1, blended_inner, roi_pure)
            cv2.drawContours(canvas_seg, contours, -1, (0, 0, 255), 1, lineType=cv2.LINE_AA)

            hadamard = raw_cam_full * union_mask.astype(np.float32)
            if hadamard.max() > 0:
                hadamard /= hadamard.max()
            hm_color = cv2.applyColorMap(np.uint8(255 * hadamard), cv2.COLORMAP_JET)
            blended_cam = cv2.addWeighted(roi_pure, 0.45, hm_color, 0.55, 0)
            canvas_cam = np.where(union_mask[:, :, np.newaxis] == 1, blended_cam, roi_pure)

            max_prob_do = max(probs_do) if probs_do else 0.0
            diag_text = "DO+TOLF" if max_prob_do >= 0.5 else "Isolated TOLF"
            conf_display = max_prob_do if max_prob_do >= 0.5 else (1.0 - max_prob_do)
        else:
            diag_text = "Normal (Safety Fallback)"
            conf_display = 1.0

        title_text = f"Diagnosis: {diag_text} | Conf: {conf_display:.2f} | Z-Layer: {self.slider_axial.value()}"
        final_canvas = np.hstack([canvas_ori, canvas_seg, canvas_cam])
        banner = np.zeros((56, final_canvas.shape[1], 3), dtype=np.uint8)
        cv2.putText(banner, title_text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        final_canvas = np.vstack([banner, final_canvas])

        stem = self.nii_filename.replace(".nii.gz", "").replace(".nii", "")
        out_path = self.output_dir / f"HITL_Report_{stem}_Z{self.slider_axial.value()}.png"
        cv2.imwrite(str(out_path), final_canvas)
        self.show_message(f"Report saved to: {out_path}")

        dlg = QDialog(self)
        dlg.setWindowTitle("Spatial Decoupling Diagnostic Report")
        layout = QVBoxLayout(dlg)
        lbl = QLabel()
        lbl.setPixmap(self.cv2_to_qpixmap(final_canvas))
        layout.addWidget(lbl)
        btn = QPushButton("Close")
        btn.clicked.connect(dlg.accept)
        layout.addWidget(btn)
        dlg.exec_()


def parse_args():
    parser = argparse.ArgumentParser(description="Launch DeepSpine AI HITL Workstation GUI.")
    parser.add_argument("--det_weights", default="weights/stage1_yolov8s_detect.pt")
    parser.add_argument("--seg_weights", default="weights/stage2_yolo11x_seg.pt")
    parser.add_argument("--cls_weights", default="weights/stage3_yolo11x_cls.pt")
    parser.add_argument("--output_dir", default="outputs/hitl_reports")
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--seg_conf", type=float, default=0.25)
    parser.add_argument("--pad_ratio", type=float, default=0.10)
    return parser.parse_args()


def main():
    args = parse_args()
    app = QApplication(sys.argv)
    window = DeepSpineWorkstation(
        det_weights=args.det_weights,
        seg_weights=args.seg_weights,
        cls_weights=args.cls_weights,
        output_dir=args.output_dir,
        crop_size=args.crop_size,
        seg_conf=args.seg_conf,
        pad_ratio=args.pad_ratio,
    )
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
