# Trained Model Weights

Model weights (`.pt`) are excluded from Git version control due to repository size limits.
Place the three trained checkpoints in this directory before running end-to-end inference or the HITL GUI:

| Filename | Stage | Architecture | Input Size | Classes |
| :--- | :--- | :--- | :---: | :--- |
| `stage1_yolov8s_detect.pt` | Phase 1: Sagittal Detection | `YOLOv8s-detect` | `640 × 640` | `{0: 'lesion'}` |
| `stage2_yolo11x_seg.pt` | Phase 3 (Stage 2): Axial Segmentation | `YOLO11x-seg` | `256 × 256` | `{0: 'Lesion'}` |
| `stage3_yolo11x_cls.pt` | Phase 3 (Stage 3): Fine-Grained Classification | `YOLO11x-cls` | `224 × 224` | `{0: 'DO', 1: 'TOLF'}` |

Alternatively, pass custom checkpoint paths via CLI flags (`--det_weights`, `--seg_weights`, `--cls_weights`) or edit `configs/pipeline_config.yaml`.

Trained weights for non-commercial academic verification are available from the corresponding author upon reasonable request.
