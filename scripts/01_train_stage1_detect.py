#!/usr/bin/env python3
"""
Stage-1 Sagittal Lesion Localization Training (YOLOv8s-detect)
Trains a 2.5D sagittal CT detector to localize thoracic ossification levels
and project candidate axial Z-coordinates for Phase-2 HITL micro-ROI selection.

Exact locked hyperparameters (matching detect_best.pt / train_25D_yolov8s_final):
  - Architecture: yolov8s.pt (Ultralytics v8.4.37)
  - Image size: 640 x 640
  - Epochs: 100, Batch size: 8, Early-stopping patience: 20
  - Optimizer: auto (initial lr0=0.01), Seed: 0
"""

import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO


def build_dataset_yaml(dataset_dir: Path, yaml_path: Path) -> Path:
    data_cfg = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "lesion"},
    }
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False, allow_unicode=True)
    return yaml_path


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage-1 YOLOv8s-detect on 2.5D sagittal CT slices.")
    parser.add_argument("--data_yaml", type=str, default="", help="Path to existing YOLO detection dataset YAML.")
    parser.add_argument("--dataset_dir", type=str, default="", help="Dataset root directory (auto-creates YAML if --data_yaml omitted).")
    parser.add_argument("--weights", type=str, default="yolov8s.pt", help="Pretrained base weights.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--optimizer", type=str, default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/stage1_detect")
    parser.add_argument("--name", type=str, default="yolov8s_sagittal_25d")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.data_yaml:
        yaml_path = Path(args.data_yaml)
    elif args.dataset_dir:
        ds_dir = Path(args.dataset_dir)
        yaml_path = build_dataset_yaml(ds_dir, ds_dir / "spine_25d.yaml")
    else:
        raise ValueError("Provide either --data_yaml or --dataset_dir.")

    model = YOLO(args.weights)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer=args.optimizer,
        lr0=args.lr0,
        patience=args.patience,
        seed=args.seed,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
