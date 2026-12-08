# Segmentation-Guided Spatial Decoupling for Preoperative CT Detection of Dural Ossification (TOLF-DO)

Official repository for the manuscript:

> **Segmentation-guided spatial decoupling mitigates shortcut learning in preoperative CT detection of dural ossification**  
> Xu Zhai, Chen Liu*  
> Department of Spine Surgery, Qilu Hospital of Shandong University, Jinan & Qingdao, China  
> Repository: `https://github.com/zhaixu-god/TOLF-DO-SpatialDecoupling`

---

## Framework Overview

Within 256 × 256 axial thoracic spinal canal micro-regions of interest (micro-ROIs), ossified plaques occupy a mean of **0.54%** of pixels (foreground-to-background ratio 1:184), predisposing unconstrained classifiers to vertebral background shortcut learning. This repository implements the complete **three-phase human-in-the-loop (HITL) framework** integrating three sequential Ultralytics YOLO models and mask-constrained Grad-CAM attribution:

```text
3D Thoracic CT (DICOM / RAS NIfTI)
  │
  ▼ [Phase 1 — Stage-1 YOLOv8s-detect (640×640, 2.5D sagittal)]
Sagittal Ossification Localization → Target Axial Z-Coordinates
  │
  ▼ [Phase 2 — 5 s Clinician HITL Confirmation]
Standardized 256 × 256 Axial Spinal Canal Micro-ROI
  │
  ▼ [Phase 3 — Two-Stage Axial Spatial Decoupling Cascade]
  ├─► Stage-2 YOLO11x-seg (256×256, conf=0.25) ──► Binary Lesion Mask
  │       │                                             │
  │       ├─ No supra-threshold mask ──► Normal Safety Fallback
  │       └─ +10% Padded Bounding-Box Crop              │
  │               │                                     │
  │               ▼                                     │
  │       Stage-3 YOLO11x-cls (224×224, multi-lesion)   │
  │               ├─► Slice-level Max Prob(DO)          │
  │               ├─► Patient-level Top-3 Aggregation   │
  │               └─► Raw Grad-CAM (model.model[-2]) ───┴─► Hadamard Product (Grad-CAM ⊙ Mask)
```

---

## Locked Model Specifications & Hyperparameters

All hyperparameters below correspond verbatim to the locked PyTorch/Ultralytics training checkpoints reported in the paper:

| Pipeline Module | Architecture | Ultralytics Ref | Input Size | Epochs | Batch | Optimizer / LR | Patience | Seed | Classes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1** (Sagittal Detection) | `YOLOv8s-detect` | `8.4.37` | `640×640` | 100 | 8 | `auto` (`lr0=0.01`) | 20 | 0 | `{0: 'lesion'}` |
| **Stage 2** (Axial Segmentation) | `YOLO11x-seg` | `8.4.164` | `256×256` | 200 | 32 | `auto` (`lr0=0.01`) | 100 | 0 | `{0: 'Lesion'}` |
| **Stage 3** (Main 7:3 Classifier) | `YOLO11x-cls` | `8.4.164` | `224×224` | 100 | 64 | `auto` (`lr0=0.01`) | 100 | 0 | `{0: 'DO', 1: 'TOLF'}` |
| **Stage 3** (Internal 5-Fold CV) | `YOLO11x-cls` | `8.4.164` | `224×224` | 60 | 64 | `auto` (`lr0=0.01`) | 20 | 43–47 | `{0: 'DO', 1: 'TOLF'}` |
| **Ablation** (Uncropped Baseline) | `YOLO11x-cls` | `8.4.164` | `224×224` | 100 | 32 | `auto` (`lr0=0.01`) | 100 | 42 | `{0: 'DO', 1: 'TOLF'}` |

---

## Repository Structure

```text
TOLF-DO-SpatialDecoupling/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── configs/
│   └── pipeline_config.yaml               # Unified hyperparameters & inference thresholds
├── scripts/
│   ├── 01_train_stage1_detect.py          # Stage-1 YOLOv8s-detect sagittal training
│   ├── 02_train_stage2_seg.py             # Stage-2 YOLO11x-seg 256×256 training
│   ├── 03_train_stage3_cls_and_cv.py      # Stage-3 YOLO11x-cls (7:3, patient-level 5-fold CV, uncropped ablation)
│   ├── 04_three_stage_pipeline_infer.py   # End-to-end 3-model cascade, Normal fallback, Top-3 aggregation & Hadamard Grad-CAM
│   ├── 05_hitl_workstation_gui.py         # PyQt5 clinical HITL workstation (RAS NIfTI + live Grad-CAM report)
│   ├── 06_ablation_xai_and_stats.py       # Paired DeLong, McNemar (Protocol A/B), patient bootstrap, reverse-mask probe, IMAR/AER, DCA
│   └── 07_compose_fig4_triplets.py        # Publication triplet composer (CT + Binary Mask + Grad-CAM)
└── weights/
    └── README.md                          # Checkpoint placement instructions
```

---

## Quick Start

### 1. Environment Setup
```bash
conda create -n tolf_do python=3.10 -y
conda activate tolf_do
pip install -r requirements.txt
```

### 2. Training the Three Models
```bash
# Stage 1: Sagittal localization (YOLOv8s-detect)
python scripts/01_train_stage1_detect.py --dataset_dir data/sagittal_25d

# Stage 2: Axial micro-ROI segmentation (YOLO11x-seg)
python scripts/02_train_stage2_seg.py --dataset_dir data/axial_seg_256

# Stage 3: Locked 7:3 classifier (YOLO11x-cls)
python scripts/03_train_stage3_cls_and_cv.py --mode main_70_30 --data_dir data/cls_crops_70_30

# Stage 3: Patient-level stratified 5-fold cross-validation (zero patient overlap)
python scripts/03_train_stage3_cls_and_cv.py --mode cv_5fold --data_dir data/cls_5fold_patient_split

# Ablation: Uncropped single-branch baseline on raw 256x256 micro-ROIs
python scripts/03_train_stage3_cls_and_cv.py --mode uncropped_baseline --data_dir data/cls_uncropped_70_30
```

### 3. End-to-End Cascade Inference & Clinical Workstation
```bash
# Batch multi-lesion cascade inference + patient-level Top-3 aggregation + Hadamard Grad-CAM
python scripts/04_three_stage_pipeline_infer.py \
    --input_dir data/external_micro_rois \
    --output_dir outputs/external_eval \
    --seg_weights weights/stage2_yolo11x_seg.pt \
    --cls_weights weights/stage3_yolo11x_cls.pt \
    --save_visuals

# Launch interactive PyQt5 HITL clinical workstation
python scripts/05_hitl_workstation_gui.py \
    --det_weights weights/stage1_yolov8s_detect.pt \
    --seg_weights weights/stage2_yolo11x_seg.pt \
    --cls_weights weights/stage3_yolo11x_cls.pt
```

### 4. Paired Statistical & Ablation Audit
```bash
python scripts/06_ablation_xai_and_stats.py \
    --ours_csv outputs/external_eval/external_val_slice_level.csv \
    --ablation_csv outputs/ablation/ablation_no_rotate_with_xai_1077.csv
```

---

## Ethics & Data Privacy

This study was approved by the Medical Ethics Committee of Qilu Hospital of Shandong University (Approval No. `KYLL-2026036`). No patient CT scans, DICOM headers, or clinical tables are hosted in this repository.
