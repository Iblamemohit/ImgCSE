#!/usr/bin/env python3
"""
imgcase Object Detection & Object Clarity Ranking Benchmark Suite

Evaluates:
1. Salient Object Detection & Subject Bounding-Box Localization (ECSSD, N=1,000):
   - U^2-Net (176 MB, main.py backend): raw getbbox vs thresh>=0.5 vs thresh>=0.5 + LCC
   - U^2-NetP (4.6 MB, edge variant): same bbox modes
   - Client-side JS Saliency Heuristic (exact port of js/saliency.js)
   - Metrics: BBox mIoU, Det@0.50, Det@0.75, Crop Center Hit Rate, Max/Mean F_beta, MAE, Mask mIoU, p50/p95 Latency
2. Real-World Object Clarity & Blur Ranking (CUHK Blur Detection Dataset, N=1,000):
   - Within-image GT sharp vs blurred region separation (Pairwise Accuracy, ROC-AUC, Sharp/Blur Ratio)
   - U^2-Net sharp-subject localization on shallow-DOF photos
3. Object Burst Clarity Ranking (ECSSD 200 scenes x multi-level defocus, motion blur, & subject-vs-background decoy bursts):
   - Top-1 Sharpest Shot Accuracy, Spearman rho, Kendall tau
   - Subject-Masked Object Clarity vs Full-Frame Clarity on Subject-Blurred vs Background-Bokeh decoys
"""

import argparse
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score


def pct(vals: List[float], q: float) -> float:
    return float(np.percentile(vals, q)) if vals else 0.0


def mask_to_bbox(mask_bool: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Returns tight [min_x, min_y, max_x, max_y] (inclusive-exclusive style matching PIL getbbox)."""
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def largest_connected_component(mask_bool: np.ndarray) -> np.ndarray:
    """Keeps only the largest 8-connected foreground component to suppress stray edge speckles."""
    u8 = mask_bool.astype(np.uint8)
    num_labels, labels, comp_stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    if num_labels <= 1:
        return mask_bool
    areas = comp_stats[1:, cv2.CC_STAT_AREA]
    best_label = int(np.argmax(areas)) + 1
    return labels == best_label


def bbox_iou(b1: Optional[Tuple[int, int, int, int]], b2: Optional[Tuple[int, int, int, int]]) -> float:
    if b1 is None or b2 is None:
        return 0.0
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    area2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return float(inter / union) if union > 0 else 0.0


def center_in_bbox(pred_bbox: Optional[Tuple[int, int, int, int]], gt_bbox: Optional[Tuple[int, int, int, int]]) -> bool:
    if pred_bbox is None or gt_bbox is None:
        return False
    cx = 0.5 * (pred_bbox[0] + pred_bbox[2])
    cy = 0.5 * (pred_bbox[1] + pred_bbox[3])
    return (gt_bbox[0] <= cx <= gt_bbox[2]) and (gt_bbox[1] <= cy <= gt_bbox[3])


def get_ort_providers() -> List[str]:
    avail = ort.get_available_providers()
    preferred = [p for p in ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"] if p in avail]
    return preferred or ["CPUExecutionProvider"]


class U2NetONNX:
    """Direct ONNX Runtime wrapper matching rembg's exact 320x320 ImageNet preprocessing & normalization."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path: str, providers: Optional[List[str]] = None):
        self.model_path = model_path
        self.size_mb = round(os.path.getsize(model_path) / (1024 * 1024), 2)
        provs = providers or get_ort_providers()
        self.sess = ort.InferenceSession(model_path, providers=provs)
        self.active_providers = self.sess.get_providers()
        self.input_name = self.sess.get_inputs()[0].name

    def predict_mask(self, rgb_img: Image.Image) -> Tuple[np.ndarray, float]:
        """Returns continuous saliency probability map [0, 1] at original (H, W) and inference latency in ms."""
        w, h = rgb_img.size
        t0 = time.perf_counter()
        im_320 = rgb_img.resize((320, 320), Image.Resampling.LANCZOS)
        arr = np.asarray(im_320, dtype=np.float32)
        mx = float(arr.max())
        if mx > 0:
            arr = arr / mx
        arr = (arr - self.MEAN) / self.STD
        inp = np.transpose(arr, (2, 0, 1))[None, ...]

        out = self.sess.run(None, {self.input_name: inp})[0][0, 0]
        mi, ma = float(out.min()), float(out.max())
        norm = (out - mi) / max(ma - mi, 1e-8)
        mask_u8 = (norm * 255.0).clip(0, 255).astype(np.uint8)
        mask_full = np.asarray(
            Image.fromarray(mask_u8, mode="L").resize((w, h), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return mask_full, dt_ms


def js_detect_subject_bbox(rgb_arr: np.ndarray) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """Exact NumPy port of js/saliency.js detectSubjectBoundingBox."""
    orig_h, orig_w = rgb_arr.shape[:2]
    sample_size = 160
    t0 = time.perf_counter()

    small = cv2.resize(rgb_arr, (sample_size, sample_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    avg_rgb = small.mean(axis=(0, 1))
    color_dist = np.linalg.norm(small - avg_rgb, axis=2)

    lum = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    grad_x = np.zeros_like(lum)
    grad_y = np.zeros_like(lum)
    grad_x[1:-1, 1:-1] = lum[1:-1, 2:] - lum[1:-1, :-2]
    grad_y[1:-1, 1:-1] = lum[2:, 1:-1] - lum[:-2, 1:-1]
    edge_grad = np.sqrt(grad_x ** 2 + grad_y ** 2)

    coords = (np.arange(sample_size, dtype=np.float32) - sample_size / 2.0) / (sample_size / 2.0)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    center_weight = np.exp(-(xx ** 2 + yy ** 2) * 0.8)

    saliency = np.zeros((sample_size, sample_size), dtype=np.float32)
    saliency[1:-1, 1:-1] = (color_dist[1:-1, 1:-1] * 0.4 + edge_grad[1:-1, 1:-1] * 0.6) * center_weight[1:-1, 1:-1]

    max_sal = float(saliency.max())
    if max_sal <= 0:
        return None, (time.perf_counter() - t0) * 1000.0

    salient = saliency >= (max_sal * 0.45)
    salient_count = int(salient.sum())
    if salient_count < (sample_size * sample_size * 0.03):
        return None, (time.perf_counter() - t0) * 1000.0

    ys, xs = np.where(salient)
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    if min_x >= max_x or min_y >= max_y:
        return None, (time.perf_counter() - t0) * 1000.0

    scale_x = orig_w / sample_size
    scale_y = orig_h / sample_size
    bbox = (
        round(min_x * scale_x),
        round(min_y * scale_y),
        round(max_x * scale_x),
        round(max_y * scale_y),
    )
    return bbox, (time.perf_counter() - t0) * 1000.0


def extract_u2net_bbox(prob_map: np.ndarray, mode: str) -> Optional[Tuple[int, int, int, int]]:
    """Extracts bounding box from U^2-Net probability map under different post-processing modes."""
    if mode == "raw_getbbox":
        # Mirrors main.py: opaque_pixels > 10% where alpha > 0 (here > 1/255), then getbbox()
        fg = prob_map > (1.0 / 255.0)
        if fg.mean() < 0.10:
            return None
        return mask_to_bbox(fg)
    if mode == "thresh_05":
        fg = prob_map >= 0.50
        if fg.mean() < 0.02:
            return None
        return mask_to_bbox(fg)
    if mode == "thresh_05_lcc":
        fg = prob_map >= 0.50
        if fg.mean() < 0.02:
            return None
        fg = largest_connected_component(fg)
        return mask_to_bbox(fg)
    raise ValueError(f"Unknown bbox mode: {mode}")


def eval_ecssd(ecssd_dir: str, u2net: U2NetONNX, u2netp: U2NetONNX) -> Dict[str, Any]:
    """Benchmarks Salient Object Detection & Bounding Box Localization on ECSSD (1,000 images)."""
    img_dir = os.path.join(ecssd_dir, "images")
    gt_dir = os.path.join(ecssd_dir, "ground_truth_mask")
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))])

    n_imgs = len(img_files)
    thresholds = np.linspace(0.0, 1.0, 255, endpoint=False)
    beta2 = 0.3

    stats_by_model: Dict[str, Dict[str, Any]] = {}
    for name, wrapper in [("u2net", u2net), ("u2netp", u2netp)]:
        maes: List[float] = []
        mask_ious: List[float] = []
        prec_sum = np.zeros(len(thresholds), dtype=np.float64)
        rec_sum = np.zeros(len(thresholds), dtype=np.float64)
        latencies: List[float] = []
        bbox_metrics: Dict[str, Dict[str, List[float]]] = {
            m: {"ious": [], "det50": [], "det75": [], "center_hit": [], "fallback": []}
            for m in ["raw_getbbox", "thresh_05", "thresh_05_lcc"]
        }

        for idx_f, fname in enumerate(img_files, 1):
            if idx_f % 200 == 0:
                print(f"  [{name}] {idx_f}/{n_imgs}...", flush=True)
            stem = os.path.splitext(fname)[0]
            im = Image.open(os.path.join(img_dir, fname)).convert("RGB")
            gt = np.asarray(Image.open(os.path.join(gt_dir, stem + ".png")).convert("L")) > 127
            gt_bbox = mask_to_bbox(gt)

            prob, dt_ms = wrapper.predict_mask(im)
            latencies.append(dt_ms)
            maes.append(float(np.abs(prob - gt.astype(np.float32)).mean()))

            pred_bin = prob >= 0.50
            inter = np.logical_and(pred_bin, gt).sum()
            union = np.logical_or(pred_bin, gt).sum()
            mask_ious.append(float(inter / union) if union > 0 else 0.0)

            gt_sum = float(gt.sum())
            q = (prob * 255.0).clip(0, 255).astype(np.uint8)
            tp_hist = np.bincount(q[gt].ravel(), minlength=256)
            all_hist = np.bincount(q.ravel(), minlength=256)
            tp_cum = np.cumsum(tp_hist[::-1])[::-1][:255].astype(np.float64)
            p_cum = np.cumsum(all_hist[::-1])[::-1][:255].astype(np.float64)
            prec_sum += np.where(p_cum > 0, tp_cum / np.maximum(p_cum, 1.0), 0.0)
            if gt_sum > 0:
                rec_sum += tp_cum / gt_sum

            for mode in bbox_metrics:
                pb = extract_u2net_bbox(prob, mode)
                if pb is None:
                    bbox_metrics[mode]["fallback"].append(1.0)
                    # Center-crop fallback bounding box for evaluation consistency
                    w, h = im.size
                    iou = bbox_iou((w // 8, h // 8, 7 * w // 8, 7 * h // 8), gt_bbox)
                    hit = center_in_bbox((0, 0, w, h), gt_bbox)
                else:
                    bbox_metrics[mode]["fallback"].append(0.0)
                    iou = bbox_iou(pb, gt_bbox)
                    hit = center_in_bbox(pb, gt_bbox)
                bbox_metrics[mode]["ious"].append(iou)
                bbox_metrics[mode]["det50"].append(1.0 if iou >= 0.50 else 0.0)
                bbox_metrics[mode]["det75"].append(1.0 if iou >= 0.75 else 0.0)
                bbox_metrics[mode]["center_hit"].append(1.0 if hit else 0.0)

        mean_prec = prec_sum / n_imgs
        mean_rec = rec_sum / n_imgs
        f_beta_curve = (1.0 + beta2) * mean_prec * mean_rec / np.maximum(beta2 * mean_prec + mean_rec, 1e-8)

        bbox_summary = {
            mode: {
                "bbox_miou": float(np.mean(vals["ious"])),
                "det_at_50": float(np.mean(vals["det50"])),
                "det_at_75": float(np.mean(vals["det75"])),
                "center_hit_rate": float(np.mean(vals["center_hit"])),
                "fallback_rate": float(np.mean(vals["fallback"])),
            }
            for mode, vals in bbox_metrics.items()
        }

        stats_by_model[name] = {
            "model_size_mb": wrapper.size_mb,
            "providers": wrapper.active_providers,
            "n_images": n_imgs,
            "mae": float(np.mean(maes)),
            "max_f_beta": float(np.max(f_beta_curve)),
            "mean_f_beta": float(np.mean(f_beta_curve)),
            "mask_miou_at_05": float(np.mean(mask_ious)),
            "latency_p50_ms": pct(latencies, 50),
            "latency_p95_ms": pct(latencies, 95),
            "bbox_modes": bbox_summary,
        }

    # Client-side JS saliency heuristic
    js_ious, js_det50, js_det75, js_hits, js_fb, js_lat = [], [], [], [], [], []
    for fname in img_files:
        stem = os.path.splitext(fname)[0]
        rgb = np.asarray(Image.open(os.path.join(img_dir, fname)).convert("RGB"))
        gt = np.asarray(Image.open(os.path.join(gt_dir, stem + ".png")).convert("L")) > 127
        gt_bbox = mask_to_bbox(gt)

        pb, dt_ms = js_detect_subject_bbox(rgb)
        js_lat.append(dt_ms)
        h, w = rgb.shape[:2]
        if pb is None:
            js_fb.append(1.0)
            iou = bbox_iou((w // 8, h // 8, 7 * w // 8, 7 * h // 8), gt_bbox)
            hit = center_in_bbox((0, 0, w, h), gt_bbox)
        else:
            js_fb.append(0.0)
            iou = bbox_iou(pb, gt_bbox)
            hit = center_in_bbox(pb, gt_bbox)
        js_ious.append(iou)
        js_det50.append(1.0 if iou >= 0.50 else 0.0)
        js_det75.append(1.0 if iou >= 0.75 else 0.0)
        js_hits.append(1.0 if hit else 0.0)

    stats_by_model["js_saliency_heuristic"] = {
        "model_size_mb": 0.0,
        "n_images": n_imgs,
        "latency_p50_ms": pct(js_lat, 50),
        "latency_p95_ms": pct(js_lat, 95),
        "bbox_modes": {
            "js_default": {
                "bbox_miou": float(np.mean(js_ious)),
                "det_at_50": float(np.mean(js_det50)),
                "det_at_75": float(np.mean(js_det75)),
                "center_hit_rate": float(np.mean(js_hits)),
                "fallback_rate": float(np.mean(js_fb)),
            }
        },
    }
    return stats_by_model


def clarity_metrics(gray: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Computes imgcase aesthetic/clarity metrics globally or restricted to a boolean mask."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    if mask is not None and mask.sum() >= 64:
        lap_vals = lap[mask]
        gray_vals = gray[mask]
    else:
        lap_vals = lap
        gray_vals = gray
    sharpness = float(lap_vals.var())
    contrast = float(gray_vals.std())
    score = 0.7 * sharpness + 0.3 * contrast
    return {"score": score, "sharpness": sharpness, "contrast": contrast}


def eval_cuhk_blur(cuhk_dir: str, u2net: U2NetONNX) -> Dict[str, Any]:
    """Benchmarks Object Clarity Ranking & Sharp-Subject Isolation on CUHK Blur Dataset (1,000 real images)."""
    img_dir = os.path.join(cuhk_dir, "image")
    gt_dir = os.path.join(cuhk_dir, "gt")
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))])

    within_img_pass = []
    within_img_oof_pass = []
    within_img_motion_pass = []
    sharp_region_scores = []
    blur_region_scores = []
    ratios = []

    oof_salient_sharp_prec = []
    oof_baseline_sharp_frac = []
    oof_full_scores = []
    oof_subj_scores = []
    motion_full_scores = []
    motion_subj_scores = []

    for idx_f, fname in enumerate(img_files, 1):
        if idx_f % 200 == 0:
            print(f"  [cuhk_blur] {idx_f}/{len(img_files)}...", flush=True)
        stem = os.path.splitext(fname)[0]
        img_path = os.path.join(img_dir, fname)
        gt_path = os.path.join(gt_dir, stem + ".png")
        if not os.path.exists(gt_path):
            continue

        pil_im = Image.open(img_path).convert("RGB")
        rgb = np.asarray(pil_im)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gt_raw = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        # Verified polarity: gt <= 127 is sharp/in-focus, gt > 127 is blurred
        gt_sharp = gt_raw <= 127
        gt_blur = gt_raw > 127

        sharp_frac = float(gt_sharp.mean())
        blur_frac = float(gt_blur.mean())

        if sharp_frac >= 0.02 and blur_frac >= 0.02:
            s_sc = clarity_metrics(gray, gt_sharp)["score"]
            b_sc = clarity_metrics(gray, gt_blur)["score"]
            passed = 1.0 if s_sc > b_sc else 0.0
            within_img_pass.append(passed)
            sharp_region_scores.append(s_sc)
            blur_region_scores.append(b_sc)
            ratios.append(s_sc / max(b_sc, 1e-6))
            if "out_of_focus" in fname:
                within_img_oof_pass.append(passed)
            else:
                within_img_motion_pass.append(passed)

        # Subject-masked vs full-frame clarity
        prob, _ = u2net.predict_mask(pil_im)
        subj_mask = prob >= 0.50
        if subj_mask.mean() < 0.03:
            subj_mask = None

        full_c = clarity_metrics(gray, None)["score"]
        subj_c = clarity_metrics(gray, subj_mask)["score"]

        if "out_of_focus" in fname:
            oof_baseline_sharp_frac.append(sharp_frac)
            if subj_mask is not None:
                oof_salient_sharp_prec.append(float(gt_sharp[subj_mask].mean()))
            oof_full_scores.append(full_c)
            oof_subj_scores.append(subj_c)
        else:
            motion_full_scores.append(full_c)
            motion_subj_scores.append(subj_c)

    y_region = [1] * len(sharp_region_scores) + [0] * len(blur_region_scores)
    s_region = sharp_region_scores + blur_region_scores
    region_auc = float(roc_auc_score(y_region, s_region))

    return {
        "n_total_images": len(img_files),
        "n_mixed_sharp_blur_images": len(within_img_pass),
        "within_image_sharp_vs_blur": {
            "pairwise_ranking_accuracy": float(np.mean(within_img_pass)),
            "out_of_focus_subset_acc": float(np.mean(within_img_oof_pass)) if within_img_oof_pass else 0.0,
            "motion_blur_subset_acc": float(np.mean(within_img_motion_pass)) if within_img_motion_pass else 0.0,
            "region_roc_auc": region_auc,
            "median_sharp_to_blur_ratio": pct(ratios, 50),
        },
        "u2net_sharp_subject_alignment_oof": {
            "n_oof_with_subject": len(oof_salient_sharp_prec),
            "in_focus_precision_inside_u2net_mask": float(np.mean(oof_salient_sharp_prec)),
            "baseline_whole_image_sharp_fraction": float(np.mean(oof_baseline_sharp_frac)),
            "focus_concentration_lift_x": float(np.mean(oof_salient_sharp_prec) / max(np.mean(oof_baseline_sharp_frac), 1e-6)),
        },
        "oof_vs_motion_clarity_stats": {
            "oof_median_full_score": pct(oof_full_scores, 50),
            "oof_median_subject_score": pct(oof_subj_scores, 50),
            "motion_median_full_score": pct(motion_full_scores, 50),
            "motion_median_subject_score": pct(motion_subj_scores, 50),
        },
    }


def apply_motion_blur(rgb: np.ndarray, length: int) -> np.ndarray:
    if length <= 1:
        return rgb
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0 / length
    return cv2.filter2D(rgb, -1, kernel)


def eval_object_burst_ranking(ecssd_dir: str, u2net: U2NetONNX) -> Dict[str, Any]:
    """
    Tests Object Clarity Ranking on 200 diverse ECSSD objects across:
    A) Defocus burst levels (sigma in [0.0, 0.7, 1.5, 3.0, 6.0])
    B) Motion blur burst levels (kernel length in [1, 5, 9, 15, 23])
    C) Shallow-DOF Decoy Burst: Sharp Subject + Bokeh Background vs Blurred Subject + Sharp Background
       (compares Full-Frame Clarity in main.py vs U^2-Net Subject-Masked Object Clarity)
    """
    img_dir = os.path.join(ecssd_dir, "images")
    gt_dir = os.path.join(ecssd_dir, "ground_truth_mask")
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))])[:200]

    defocus_sigmas = [0.0, 0.7, 1.5, 3.0, 6.0]
    motion_lengths = [1, 5, 9, 15, 23]

    defocus_top1_full, defocus_top1_subj = [], []
    defocus_rho_full, defocus_rho_subj = [], []
    motion_top1_full, motion_top1_subj = [], []
    motion_rho_full, motion_rho_subj = [], []

    decoy_full_acc, decoy_subj_acc = [], []
    decoy_full_margins, decoy_subj_margins = [], []

    for idx_f, fname in enumerate(img_files, 1):
        if idx_f % 50 == 0:
            print(f"  [burst] {idx_f}/{len(img_files)}...", flush=True)
        stem = os.path.splitext(fname)[0]
        pil_im = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        rgb = np.asarray(pil_im)
        gt = (np.asarray(Image.open(os.path.join(gt_dir, stem + ".png")).convert("L")) > 127)

        # Predicted U^2-Net subject mask on the sharp shot (or per-frame)
        prob, _ = u2net.predict_mask(pil_im)
        subj_mask = prob >= 0.50
        if subj_mask.mean() < 0.03:
            subj_mask = None

        # A. Defocus burst
        f_scores, s_scores = [], []
        for sig in defocus_sigmas:
            if sig == 0.0:
                img_b = rgb
            else:
                k = int(2 * round(3 * sig) + 1)
                img_b = cv2.GaussianBlur(rgb, (k, k), sigmaX=sig)
            gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)
            f_scores.append(clarity_metrics(gray_b, None)["score"])
            s_scores.append(clarity_metrics(gray_b, subj_mask)["score"])

        defocus_top1_full.append(1.0 if int(np.argmax(f_scores)) == 0 else 0.0)
        defocus_top1_subj.append(1.0 if int(np.argmax(s_scores)) == 0 else 0.0)
        defocus_rho_full.append(float(stats.spearmanr([-x for x in defocus_sigmas], f_scores)[0]))
        defocus_rho_subj.append(float(stats.spearmanr([-x for x in defocus_sigmas], s_scores)[0]))

        # B. Motion blur burst
        mf_scores, ms_scores = [], []
        for L in motion_lengths:
            img_m = apply_motion_blur(rgb, L)
            gray_m = cv2.cvtColor(img_m, cv2.COLOR_RGB2GRAY)
            mf_scores.append(clarity_metrics(gray_m, None)["score"])
            ms_scores.append(clarity_metrics(gray_m, subj_mask)["score"])

        motion_top1_full.append(1.0 if int(np.argmax(mf_scores)) == 0 else 0.0)
        motion_top1_subj.append(1.0 if int(np.argmax(ms_scores)) == 0 else 0.0)
        motion_rho_full.append(float(stats.spearmanr([-x for x in motion_lengths], mf_scores)[0]))
        motion_rho_subj.append(float(stats.spearmanr([-x for x in motion_lengths], ms_scores)[0]))

        # C. Shallow-DOF Decoy Burst (using GT object vs GT background compositing)
        if 0.05 <= gt.mean() <= 0.70:
            blurred_full = cv2.GaussianBlur(rgb, (19, 19), sigmaX=3.0)
            gt_3 = gt[:, :, None]
            # Good shot: sharp object + bokeh background
            good_shot = np.where(gt_3, rgb, blurred_full)
            # Bad shot (missed focus): blurred object + sharp background
            bad_shot = np.where(gt_3, blurred_full, rgb)

            # Predict U^2-Net mask independently on each shot (realistic end-to-end!)
            p_good, _ = u2net.predict_mask(Image.fromarray(good_shot))
            p_bad, _ = u2net.predict_mask(Image.fromarray(bad_shot))
            m_good = p_good >= 0.50 if (p_good >= 0.50).mean() >= 0.03 else None
            m_bad = p_bad >= 0.50 if (p_bad >= 0.50).mean() >= 0.03 else None

            g_good = cv2.cvtColor(good_shot, cv2.COLOR_RGB2GRAY)
            g_bad = cv2.cvtColor(bad_shot, cv2.COLOR_RGB2GRAY)

            full_good = clarity_metrics(g_good, None)["score"]
            full_bad = clarity_metrics(g_bad, None)["score"]
            subj_good = clarity_metrics(g_good, m_good)["score"]
            subj_bad = clarity_metrics(g_bad, m_bad)["score"]

            decoy_full_acc.append(1.0 if full_good > full_bad else 0.0)
            decoy_subj_acc.append(1.0 if subj_good > subj_bad else 0.0)
            decoy_full_margins.append((full_good - full_bad) / max(full_bad, 1e-6) * 100.0)
            decoy_subj_margins.append((subj_good - subj_bad) / max(subj_bad, 1e-6) * 100.0)

    return {
        "n_scenes": len(img_files),
        "defocus_burst": {
            "full_frame_top1_acc": float(np.mean(defocus_top1_full)),
            "subject_masked_top1_acc": float(np.mean(defocus_top1_subj)),
            "full_frame_spearman_rho": float(np.mean(defocus_rho_full)),
            "subject_masked_spearman_rho": float(np.mean(defocus_rho_subj)),
        },
        "motion_blur_burst": {
            "full_frame_top1_acc": float(np.mean(motion_top1_full)),
            "subject_masked_top1_acc": float(np.mean(motion_top1_subj)),
            "full_frame_spearman_rho": float(np.mean(motion_rho_full)),
            "subject_masked_spearman_rho": float(np.mean(motion_rho_subj)),
        },
        "shallow_dof_missed_focus_decoy": {
            "n_decoy_pairs": len(decoy_full_acc),
            "full_frame_accuracy": float(np.mean(decoy_full_acc)),
            "subject_masked_accuracy": float(np.mean(decoy_subj_acc)),
            "full_frame_median_margin_pct": pct(decoy_full_margins, 50),
            "subject_masked_median_margin_pct": pct(decoy_subj_margins, 50),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="imgcase Object Detection & Clarity Ranking Benchmark")
    parser.add_argument("--benchmarks-dir", default="/content/benchmarks", help="Root dir containing ecssd/ and cuhk_blur/")
    parser.add_argument("--u2net-path", default="/content/models/u2net.onnx", help="Path to u2net.onnx")
    parser.add_argument("--u2netp-path", default="/content/models/u2netp.onnx", help="Path to u2netp.onnx")
    parser.add_argument("--output-json", default="/content/eval_object_clarity_results.json", help="Output JSON path")
    args, _ = parser.parse_known_args()

    print(f"Available ORT providers: {ort.get_available_providers()}")
    u2net = U2NetONNX(args.u2net_path)
    u2netp = U2NetONNX(args.u2netp_path)
    print(f"Loaded u2net ({u2net.size_mb} MB) on {u2net.active_providers}")
    print(f"Loaded u2netp ({u2netp.size_mb} MB) on {u2netp.active_providers}")

    t_start = time.perf_counter()
    print("\n[1/3] Running ECSSD Object Detection & Localization Benchmark (N=1,000)...")
    ecssd_res = eval_ecssd(os.path.join(args.benchmarks_dir, "ecssd"), u2net, u2netp)

    print("[2/3] Running CUHK Blur Real-World Object Clarity Benchmark (N=1,000)...")
    cuhk_res = eval_cuhk_blur(os.path.join(args.benchmarks_dir, "cuhk_blur"), u2net)

    print("[3/3] Running Object Burst & Missed-Focus Decoy Benchmark (N=200 scenes)...")
    burst_res = eval_object_burst_ranking(os.path.join(args.benchmarks_dir, "ecssd"), u2net)

    results = {
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "ecssd_object_detection": ecssd_res,
        "cuhk_blur_clarity_ranking": cuhk_res,
        "object_burst_clarity_ranking": burst_res,
    }

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete benchmark results to {args.output_json} in {results['runtime_seconds']}s")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
