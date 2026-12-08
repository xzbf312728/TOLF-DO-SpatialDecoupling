#!/usr/bin/env python3
"""
Stage-3 Fine-Grained Classification Training, Patient-Level 5-Fold CV, and Uncropped Baseline (YOLO11x-cls)

Supports three exact experimental modes matching the manuscript checkpoints:
  1. main_70_30       : Locked 7:3 patient-level split on 10%-padded lesion crops
                        (epochs=100, imgsz=224, batch=64, optimizer='auto', patience=100, seed=0)
  2. cv_5fold         : Patient-level stratified 5-fold CV (zero patient overlap across folds)
                        (epochs=60, imgsz=224, batch=64, optimizer='auto', patience=20, seeds=43..47)
  3. uncropped_baseline: Uncropped single-branch YOLO11x-cls baseline on raw 256x256 micro-ROIs
                        (epochs=100, imgsz=224, batch=32, optimizer='auto', patience=100, seed=42)

Expected directory structure (Ultralytics classification format):
  <data_dir>/
    train/
      DO/
      TOLF/
    val/
      DO/
      TOLF/
For cv_5fold, --data_dir should contain fold_1/, fold_2/, ..., fold_5/ in the same format,
or supply --source_dir with patient-prefixed filenames to automatically build patient-level folds.
"""

import argparse
import shutil
from pathlib import Path
from typing import List, Tuple
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from ultralytics import YOLO

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def extract_patient_id(filepath: Path, delimiter: str = "_") -> str:
    """Extract patient-level root identifier from slice filename (e.g., PatientID_slice01.png -> PatientID)."""
    stem = filepath.stem
    return stem.split(delimiter)[0] if delimiter in stem else stem


def create_patient_level_5fold_splits(
    source_dir: Path,
    out_dir: Path,
    n_splits: int = 5,
    delimiter: str = "_",
) -> Path:
    """Build zero-leakage patient-level stratified K-fold classification folders."""
    samples: List[Tuple[Path, int, str, str]] = []
    for cls_idx, cls_name in enumerate(["DO", "TOLF"]):
        cls_dir = source_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory not found: {cls_dir}")
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                pid = extract_patient_id(p, delimiter=delimiter)
                samples.append((p, cls_idx, cls_name, pid))

    y = np.array([s[1] for s in samples])
    groups = np.array([s[3] for s in samples])
    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(samples)), y, groups), start=1):
        tr_pids = set(groups[tr_idx])
        va_pids = set(groups[va_idx])
        assert tr_pids.isdisjoint(va_pids), f"Patient overlap detected in fold_{fold_idx}!"

        fold_root = out_dir / f"fold_{fold_idx}"
        for split_name, indices in [("train", tr_idx), ("val", va_idx)]:
            for i in indices:
                src_p, _, cls_name, _ = samples[i]
                dst = fold_root / split_name / cls_name / src_p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst)

    print(f"Created zero-overlap patient-level {n_splits}-fold splits in: {out_dir}")
    return out_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage-3 YOLO11x-cls (main 7:3, 5-fold CV, or uncropped ablation).")
    parser.add_argument(
        "--mode",
        choices=["main_70_30", "cv_5fold", "uncropped_baseline"],
        default="main_70_30",
        help="Training protocol matching manuscript checkpoints.",
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Classification dataset root (or 5-fold parent dir).")
    parser.add_argument("--build_cv_from", type=str, default="", help="Optional raw DO/TOLF folder to auto-split into patient-level 5 folds.")
    parser.add_argument("--weights", type=str, default="yolo11x-cls.pt")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=0, help="Override default epochs (0 uses protocol default).")
    parser.add_argument("--batch", type=int, default=0, help="Override default batch size (0 uses protocol default).")
    parser.add_argument("--patience", type=int, default=0, help="Override default patience (0 uses protocol default).")
    parser.add_argument("--optimizer", type=str, default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/stage3_classify")
    parser.add_argument("--name", type=str, default="")
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)

    if args.mode == "cv_5fold":
        if args.build_cv_from:
            create_patient_level_5fold_splits(Path(args.build_cv_from), data_dir)
        epochs = args.epochs or 60
        batch = args.batch or 64
        patience = args.patience or 20
        fold_seeds = [43, 44, 45, 46, 47]
        for fold_idx, seed in enumerate(fold_seeds, start=1):
            fold_dir = data_dir / f"fold_{fold_idx}"
            if not fold_dir.is_dir():
                raise FileNotFoundError(f"Fold directory missing: {fold_dir}")
            print(f"=== Training Patient-Level 5-Fold CV: fold_{fold_idx} (seed={seed}) ===")
            model = YOLO(args.weights)
            model.train(
                data=str(fold_dir),
                epochs=epochs,
                imgsz=args.imgsz,
                batch=batch,
                optimizer=args.optimizer,
                lr0=args.lr0,
                patience=patience,
                seed=seed,
                workers=args.workers,
                device=args.device,
                project=str(Path(args.project) / (args.name or "Internal_5Fold_CV")),
                name=f"fold_{fold_idx}",
            )
    elif args.mode == "uncropped_baseline":
        epochs = args.epochs or 100
        batch = args.batch or 32
        patience = args.patience or 100
        model = YOLO(args.weights)
        model.train(
            data=str(data_dir),
            epochs=epochs,
            imgsz=args.imgsz,
            batch=batch,
            optimizer=args.optimizer,
            lr0=args.lr0,
            patience=patience,
            seed=42,
            workers=args.workers,
            device=args.device,
            project=args.project,
            name=args.name or "Ablation_SingleBranch_Uncropped_70_30",
        )
    else:
        epochs = args.epochs or 100
        batch = args.batch or 64
        patience = args.patience or 100
        model = YOLO(args.weights)
        model.train(
            data=str(data_dir),
            epochs=epochs,
            imgsz=args.imgsz,
            batch=batch,
            optimizer=args.optimizer,
            lr0=args.lr0,
            patience=patience,
            seed=0,
            workers=args.workers,
            device=args.device,
            project=args.project,
            name=args.name or "Model_DO_TOLF_Cls_X",
        )


if __name__ == "__main__":
    main()
