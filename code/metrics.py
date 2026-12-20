"""Metrics. The *_code functions are copied verbatim from evaluate.py (commit f3d64d15) so that
numbers stay comparable with the submitted paper; the others are the standard definitions
the reviewers asked for (foreground/background IoU, official Boundary IoU)."""
import cv2
import numpy as np


# ---------------------------------------------------------------- as in evaluate.py
def compute_iou_code(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union


def compute_boundary_iou_code(pred_mask, gt_mask, dilation_ratio=0.02):
    h, w = pred_mask.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = int(round(dilation_ratio * img_diag))
    if dilation < 1:
        dilation = 1
    pred_mask = pred_mask.astype(np.uint8)
    gt_mask = gt_mask.astype(np.uint8)
    k_size = 2 * dilation + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    gt_boundary = cv2.bitwise_xor(cv2.dilate(gt_mask, kernel), cv2.erode(gt_mask, kernel))
    pred_boundary = cv2.bitwise_xor(cv2.dilate(pred_mask, kernel), cv2.erode(pred_mask, kernel))
    intersection = np.logical_and(gt_boundary, pred_boundary).sum()
    union = np.logical_or(gt_boundary, pred_boundary).sum()
    if union == 0:
        return 1.0
    return intersection / union


# ---------------------------------------------------------------- official Boundary IoU (Cheng et al. 2021)
def _mask_to_boundary(mask, dilation_ratio=0.02):
    """From github.com/bowenc0221/boundary-iou-api (boundary_iou/utils/boundary_utils.py)."""
    mask = mask.astype(np.uint8)
    h, w = mask.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = max(int(round(dilation_ratio * img_diag)), 1)
    new_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    new_mask_erode = cv2.erode(new_mask, kernel, iterations=dilation)
    mask_erode = new_mask_erode[1: h + 1, 1: w + 1]
    return mask - mask_erode


def boundary_iou_official(pred_mask, gt_mask, dilation_ratio=0.02):
    gb = _mask_to_boundary(gt_mask, dilation_ratio)
    pb = _mask_to_boundary(pred_mask, dilation_ratio)
    inter = ((gb * pb) > 0).sum()
    union = ((gb + pb) > 0).sum()
    if union == 0:
        return np.nan  # undefined: both masks empty
    return inter / union


# ---------------------------------------------------------------- confusion counts (for pooled IoU / 2-class mIoU)
def confusion(pred, gt, valid=None):
    if valid is None:
        valid = np.ones_like(gt, dtype=bool)
    p, g = pred & valid, gt & valid
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g & valid).sum())
    tn = int((~p & ~g & valid).sum())
    return tp, fp, fn, tn


def per_image_scores(pred, gt, void=None):
    """All per-image numbers that later tables need. Void pixels are ignored (set to background in both)."""
    valid = None if void is None else ~void
    if void is not None:
        pred = pred & ~void
        gt = gt & ~void
    tp, fp, fn, tn = confusion(pred, gt, valid)
    fg_iou = tp / (tp + fp + fn) if (tp + fp + fn) else np.nan
    bg_iou = tn / (tn + fp + fn) if (tn + fp + fn) else np.nan
    return {
        "iou_code": float(compute_iou_code(pred, gt)),
        "biou_code": float(compute_boundary_iou_code(pred, gt)),
        "fg_iou": float(fg_iou),
        "bg_iou": float(bg_iou),
        "miou_2class": float(np.nanmean([fg_iou, bg_iou])),
        "biou_official": float(boundary_iou_official(pred, gt)),
        "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
        "recall": float(tp / (tp + fn)) if (tp + fn) else np.nan,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "pred_px": int(pred.sum()), "gt_px": int(gt.sum()),
    }
