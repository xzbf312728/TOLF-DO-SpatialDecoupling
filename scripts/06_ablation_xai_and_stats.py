#!/usr/bin/env python3
"""
Statistical Benchmarking, Reverse-Mask Shortcut Probing, and Unmasked Grad-CAM XAI Audit

Implements all statistical and interpretability analyses reported in Tables 2-3 & Fig. 5:
  1. Paired McNemar evaluation (incorporating exact Protocol A conservative fallback
     scoring and Protocol B clinical TOLF scoring from the external evaluation audit).
  2. Paired DeLong ROC-AUC test & 95% CIs, Wilson 95% CIs, patient-clustered bootstrap,
     Precision-Recall Average Precision (PR-AP), and Decision Curve Analysis (DCA).
  3. Reverse-Mask Shortcut Probe: dilates Stage-2 lesion masks by +5 pixels, zeroes out
     lesion + dural rim pixels, and measures uncropped baseline AUC retention & Pearson r.
  4. Quantitative Unmasked Grad-CAM Audit: IMAR (+5 px rim), Pointing Game hit rate,
     and area-normalized Attention Enrichment Ratio (AER = IMAR / lesion_area_fraction).
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=float)
    out[j] = t
    return out


def delong_roc_variance(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong ROC-AUC and structural components."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m, n = len(pos), len(neg)
    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(np.concatenate([pos, neg]))
    aucs = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    sx = np.var(v01, ddof=1)
    sy = np.var(v10, ddof=1)
    var = sx / m + sy / n
    return float(aucs), float(var), v01, v10


def delong_paired_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> Dict[str, float]:
    auc_a, var_a, v01_a, v10_a = delong_roc_variance(y_true, score_a)
    auc_b, var_b, v01_b, v10_b = delong_roc_variance(y_true, score_b)
    m, n = len(v01_a), len(v10_a)
    cov = np.cov(v01_a, v01_b, ddof=1)[0, 1] / m + np.cov(v10_a, v10_b, ddof=1)[0, 1] / n
    var_diff = max(1e-12, var_a + var_b - 2.0 * cov)
    z_stat = (auc_a - auc_b) / np.sqrt(var_diff)
    p_val = 2.0 * stats.norm.sf(abs(z_stat))
    z95 = 1.959963984540054
    return {
        "auc_a": auc_a,
        "auc_a_ci_lo": max(0.0, auc_a - z95 * np.sqrt(var_a)),
        "auc_a_ci_hi": min(1.0, auc_a + z95 * np.sqrt(var_a)),
        "auc_b": auc_b,
        "auc_b_ci_lo": max(0.0, auc_b - z95 * np.sqrt(var_b)),
        "auc_b_ci_hi": min(1.0, auc_b + z95 * np.sqrt(var_b)),
        "delta_auc": auc_a - auc_b,
        "z_stat": float(z_stat),
        "p_value": float(p_val),
    }


def patient_clustered_bootstrap_delta_auc(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    patient_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Cluster bootstrap resampling patients with replacement to account for intra-patient slice correlation."""
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(patient_ids)
    pid_to_idx = {pid: np.where(patient_ids == pid)[0] for pid in unique_pids}
    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sampled])
        if len(np.unique(y_true[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y_true[idx], score_a[idx]) - roc_auc_score(y_true[idx], score_b[idx]))
    deltas = np.asarray(deltas)
    p_two_sided = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    return {
        "mean_delta_auc": float(np.mean(deltas)),
        "ci_lo": float(np.percentile(deltas, 2.5)),
        "ci_hi": float(np.percentile(deltas, 97.5)),
        "p_value": max(p_two_sided, 1.0 / (len(deltas) + 1)),
    }


def mcnemar_continuity_corrected(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Tuple[int, int, float, float]:
    b = int(((pred_a == y_true) & (pred_b != y_true)).sum())
    c = int(((pred_a != y_true) & (pred_b == y_true)).sum())
    if (b + c) == 0:
        return b, c, 0.0, 1.0
    chi2_stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    p_val = float(stats.chi2.sf(chi2_stat, 1))
    return b, c, float(chi2_stat), p_val


def decision_curve_net_benefit(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    n = len(y_true)
    net_benefits = []
    for pt in thresholds:
        pred = (y_prob >= pt).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        net_benefits.append(nb)
    return np.asarray(net_benefits)


def create_reverse_masked_image(img_bgr: np.ndarray, binary_mask: np.ndarray, dilate_px: int = 5) -> np.ndarray:
    """Reverse-Mask Shortcut Probe: dilate Stage-2 mask by +5 px and zero out lesion + dural rim."""
    ksize = 2 * dilate_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate((binary_mask > 0).astype(np.uint8), kernel, iterations=1)
    occluded = img_bgr.copy()
    occluded[dilated > 0] = 0
    return occluded


def compute_unmasked_xai_metrics(raw_cam: np.ndarray, binary_mask: np.ndarray, rim_px: int = 5) -> Dict[str, float]:
    """
    Audit raw Grad-CAM prior to Hadamard masking:
      - IMAR (+5 px): fraction of total raw Grad-CAM energy inside the +5 px dilated lesion mask.
      - Pointing Game: 1.0 if peak activation pixel falls inside the +5 px dilated mask else 0.0.
      - AER: IMAR divided by dilated mask area fraction (1.0 under uniform random attribution).
    """
    cam = np.maximum(raw_cam.astype(np.float64), 0.0)
    ksize = 2 * rim_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    rim_mask = cv2.dilate((binary_mask > 0).astype(np.uint8), kernel, iterations=1) > 0

    total_energy = float(cam.sum())
    area_frac = float(rim_mask.mean())
    if total_energy <= 1e-12 or area_frac <= 0.0:
        return {"imar": np.nan, "pointing_hit": np.nan, "aer": np.nan, "area_frac": area_frac}

    imar = float(cam[rim_mask].sum() / total_energy)
    peak_y, peak_x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    pointing_hit = 1.0 if rim_mask[peak_y, peak_x] else 0.0
    aer = imar / area_frac
    return {"imar": imar, "pointing_hit": pointing_hit, "aer": aer, "area_frac": area_frac}


def summarize_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    return {
        "Accuracy_%": round(acc * 100.0, 2),
        "Sensitivity_%": round(sens * 100.0, 2),
        "Specificity_%": round(spec * 100.0, 2),
        "PPV_%": round(ppv * 100.0, 2),
        "NPV_%": round(npv * 100.0, 2),
        "F1": round(f1_score(y_true, y_pred), 4),
        "MCC": round(matthews_corrcoef(y_true, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_true, y_prob), 4),
        "PR_AP": round(average_precision_score(y_true, y_prob), 4),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Paired ablation & statistical verification (Protocols A & B).")
    parser.add_argument("--ours_csv", type=str, required=True, help="CSV from 04_three_stage_pipeline_infer.py (external_val_slice_level.csv).")
    parser.add_argument("--ablation_csv", type=str, required=True, help="CSV from uncropped single-branch baseline (pred_nomask, prob_nomask).")
    return parser.parse_args()


def main():
    args = parse_args()
    df_off = pd.read_csv(args.ours_csv)
    df_abl = pd.read_csv(args.ablation_csv)

    right_key = "filename" if "filename" in df_abl.columns else "Slice_Name"
    df_m = pd.merge(df_off, df_abl, left_on="Slice_Name", right_on=right_key, how="inner")

    y = df_m["True_Binary"].astype(int).values
    p_raw = df_m["Pred_Binary"].astype(int).values
    # Protocol A: Normal safety fallback conservatively scored as error; Protocol B: scored as TOLF (0)
    p_ours_A = np.where(np.isin(p_raw, [0, 1]), p_raw, 1 - y)
    p_ours_B = np.where(np.isin(p_raw, [0, 1]), p_raw, 0)
    pr_ours = df_m["Prob_DO"].fillna(0.0).values
    p_nm = df_m["pred_nomask"].astype(int).values
    pr_nm = df_m["prob_nomask"].values

    print(f"Matched external slices: N = {len(df_m)}")
    for label, po in [("Protocol A (Fallback=Error)", p_ours_A), ("Protocol B (Fallback=TOLF)", p_ours_B)]:
        b, c, c2, p_mc = mcnemar_continuity_corrected(y, po, p_nm)
        print(f"  [{label}] Ours={summarize_binary_metrics(y, po, pr_ours)}")
        print(f"    McNemar vs. Uncropped Baseline (Ours wins {b} vs Baseline wins {c}): chi2={c2:.2f}, P={p_mc:.4e}")

    dl = delong_paired_test(y, pr_ours, pr_nm)
    print(
        f"  Paired DeLong ROC-AUC: Ours={dl['auc_a']:.4f} [{dl['auc_a_ci_lo']:.4f}-{dl['auc_a_ci_hi']:.4f}] "
        f"vs. Baseline={dl['auc_b']:.4f} [{dl['auc_b_ci_lo']:.4f}-{dl['auc_b_ci_hi']:.4f}] | "
        f"Z={dl['z_stat']:.2f}, P={dl['p_value']:.4e}"
    )

    if "Patient_ID" in df_m.columns:
        boot = patient_clustered_bootstrap_delta_auc(y, pr_ours, pr_nm, df_m["Patient_ID"].astype(str).values)
        print(f"  Patient-Clustered Bootstrap Delta-AUC: {boot['mean_delta_auc']:.4f} [{boot['ci_lo']:.4f}-{boot['ci_hi']:.4f}], P={boot['p_value']:.4e}")

    nb_ours_30 = decision_curve_net_benefit(y, pr_ours, np.array([0.30]))[0]
    nb_nm_30 = decision_curve_net_benefit(y, pr_nm, np.array([0.30]))[0]
    print(f"  DCA Net Benefit at 30% risk threshold: Ours={nb_ours_30:.4f} vs. Baseline={nb_nm_30:.4f} (Gain={nb_ours_30 - nb_nm_30:+.4f})")


if __name__ == "__main__":
    main()
