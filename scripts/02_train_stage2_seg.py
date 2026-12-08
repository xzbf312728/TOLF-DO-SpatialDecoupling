#!/usr/bin/env python3
"""
Stage-2 Axial Micro-ROI Lesion Segmentation Training (YOLO11x-seg)
Refactored from the original training workflow to support clean CLI/YAML configuration.

Exact locked hyperparameters (matching Model_Combined_Seg_X_Fast):
  - Architecture: yolo11x-seg.pt (Ultralytics v8.4.164)
  - Image size: 256 x 256 (matching 256 x 256 axial spinal canal micro-ROIs)
  - Epochs: 200, Batch size: 32, Early-stopping patience: 100
  - Optimizer: auto (initial lr0=0.01), Seed: 0
  - Class mapping: {0: 'Lesion'}
"""

import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO


def build_dataset_yaml(dataset_dir: Path, yaml_path: Path, class_name: str = "Lesion") -> Path:
    data_cfg = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: class_name},
    }
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False, allow_unicode=True)
    return yaml_path


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage-2 YOLO11x-seg on 256x256 axial micro-ROIs.")
    parser.add_argument("--data_yaml", type=str, default="", help="Path to existing segmentation dataset YAML.")
    parser.add_argument("--dataset_dir", type=str, default="", help="Dataset root directory (auto-creates dataset.yaml if --data_yaml omitted).")
    parser.add_argument("--weights", type=str, default="yolo11x-seg.pt", help="Pretrained base segmentation weights.")
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--optimizer", type=str, default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--box", type=float, default=7.5)
    parser.add_argument("--cls", type=float, default=0.5)
    parser.add_argument("--dfl", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/stage2_segment")
    parser.add_argument("--name", type=str, default="yolo11x_seg_256")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.data_yaml:
        yaml_path = Path(args.data_yaml)
    elif args.dataset_dir:
        ds_dir = Path(args.dataset_dir)
        yaml_path = build_dataset_yaml(ds_dir, ds_dir / "dataset.yaml")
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
        box=args.box,
        cls=args.cls,
        dfl=args.dfl,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
