"""E1: recompute Methods 1-7 of the paper from the feature cache, per image, for any class mapping and tau.

The method logic is a line-by-line port of Evaluator.run_method in evaluate.py (commit f3d64d15).
Only the SAM2 image encoder is replaced by the cached features (set_image -> inject_features),
so no GPU is required: the SAM2 prompt decoder runs on CPU in well under a second per call.

Outputs, under <out>/<split>/<mapping>_tau<tau>/:
  per_image.csv   one row per (image, method) with every metric in metrics.per_image_scores
  prompts.jsonl   Method 7 prompt details per image (negative points, component areas, flags)
  masks/<method>/<stem>.png   predicted masks (only with --save-masks)
and a summary line per method in <out>/summary.csv.

Usage:
  python run_methods.py --cache CACHE --out RESULTS --splits rf_valid --mapping github_flower --tau 10
  python run_methods.py ... --verify 5 --device cuda:0   # compare cached path with a fresh fp32 set_image
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

import common
import metrics

METHODS = {1: "SegFormer", 2: "Mask2Former", 3: "SegFormer+SAM2", 4: "Mask2Former+SAM2",
           5: "Ensemble (intersection)", 6: "Ensemble+SAM2", 7: "Proposed"}


# ---------------------------------------------------------------- prompts (identical to evaluate.py)
def get_prompts(mask):
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    box_prompt = None
    if np.any(rows):
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        box_prompt = np.array([x_min, y_min, x_max, y_max])[None, :]
    mask_input = cv2.resize(mask.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST)
    mask_input = mask_input[None, :, :]
    mask_input_logits = np.where(mask_input > 0.5, 10.0, -10.0)[None, :, :]
    return box_prompt, mask_input_logits


def negative_points(uncertainty_mask, tau, op):
    """Connected components (8-conn) of the XOR map; centroid of each component with area op tau."""
    num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(uncertainty_mask.astype(np.uint8), connectivity=8)
    pts, areas, inside = [], [], []
    for i in range(1, num_labels):
        a = stats[i, cv2.CC_STAT_AREA]
        if (a > tau) if op == "gt" else (a >= tau):
            pts.append(centroids[i])
            areas.append(int(a))
            x, y = int(round(centroids[i][0])), int(round(centroids[i][1]))
            y = min(max(y, 0), labels_im.shape[0] - 1)
            x = min(max(x, 0), labels_im.shape[1] - 1)
            inside.append(bool(labels_im[y, x] == i))
    return pts, areas, inside


def run_methods(sf_plant_mask, mf_plant_mask, predict, tau=10, op="gt"):
    """Return {method_id: bool mask} and Method 7 prompt info. `predict(**kw)` wraps SAM2ImagePredictor.predict."""
    out = {1: sf_plant_mask, 2: mf_plant_mask}
    zeros = np.zeros_like(sf_plant_mask, dtype=bool)

    def sam(mask):
        if not np.any(mask):
            return zeros
        box, mask_logits = get_prompts(mask)
        if box is None:
            return zeros
        masks, scores, _ = predict(box=box, mask_input=mask_logits)
        return masks[np.argmax(scores)] > 0

    out[3] = sam(sf_plant_mask)
    out[4] = sam(mf_plant_mask)
    ensemble_mask = sf_plant_mask & mf_plant_mask
    out[5] = ensemble_mask
    out[6] = sam(ensemble_mask)

    uncertainty_mask = sf_plant_mask ^ mf_plant_mask
    pts, areas, inside = negative_points(uncertainty_mask, tau, op)
    box, mask_logits = get_prompts(ensemble_mask)
    info = {"n_neg": len(pts), "neg_points": [[float(p[0]), float(p[1])] for p in pts], "neg_areas": areas,
            "centroid_inside_component": inside, "consensus_empty": not bool(ensemble_mask.any()),
            "xor_px": int(uncertainty_mask.sum()), "consensus_px": int(ensemble_mask.sum())}
    if box is None and not pts:
        out[7] = zeros
        info["m7_branch"] = "no_prompt"
    else:
        point_coords = np.array(pts) if pts else None
        point_labels = np.zeros(len(pts), dtype=np.int32) if pts else None
        masks, scores, _ = predict(point_coords=point_coords, point_labels=point_labels, box=box, mask_input=mask_logits)
        out[7] = masks[np.argmax(scores)] > 0
        info["m7_branch"] = "points_only" if box is None else "box_mask_points" if pts else "box_mask"
    return out, info


# ---------------------------------------------------------------- SAM2 with cached features
def build_predictor(device):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    model = build_sam2(common.SAM2_CONFIG, common.SAM2_CHECKPOINT, device=device)
    return SAM2ImagePredictor(model), torch


def inject_features(predictor, torch, npz_path, device):
    z = np.load(npz_path)
    t = lambda a: torch.from_numpy(a.astype(np.float32)).to(device)
    predictor._features = {"image_embed": t(z["image_embed"]), "high_res_feats": [t(z["hr0"]), t(z["hr1"])]}
    predictor._orig_hw = [tuple(int(v) for v in z["orig_hw"])]
    predictor._is_image_set = True
    predictor._is_batch = False


def read_png(path):
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    return a


def base_masks(cache, split, stem, mapping):
    P = common.cache_paths(cache, split, stem)
    m = common.MAPPINGS[mapping]
    sf = np.isin(read_png(P["sf_label"]), m["sf"])
    mf = np.isin(read_png(P["m2f_label"]), m["m2f"])
    gt = read_png(P["gt"]) > 0
    void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
    return sf, mf, gt, void


def verify(args, predictor, torch):
    """Compare masks from cached features against a fresh fp32 set_image on the original image."""
    from PIL import Image
    for split in args.splits:
        meta = [json.loads(l) for l in open(os.path.join(args.cache, split, "meta.jsonl"))][: args.verify]
        agree = {m: [] for m in (3, 4, 6, 7)}
        for rec in meta:
            sf, mf, gt, void = base_masks(args.cache, split, rec["stem"], args.mapping)
            inject_features(predictor, torch, common.cache_paths(args.cache, split, rec["stem"])["sam2"], args.device)
            a, _ = run_methods(sf, mf, predictor.predict, args.tau, args.tau_op)
            predictor.set_image(np.array(Image.open(rec["image"]).convert("RGB")))
            b, _ = run_methods(sf, mf, predictor.predict, args.tau, args.tau_op)
            for m in agree:
                agree[m].append(metrics.compute_iou_code(a[m], b[m]))
        for m, v in agree.items():
            print(f"[verify {split}] method {m}: IoU(cached, fresh) mean={np.mean(v):.5f} min={np.min(v):.5f} n={len(v)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", required=True, choices=list(common.SPLITS))
    ap.add_argument("--mapping", default="github_flower", choices=list(common.MAPPINGS))
    ap.add_argument("--tau", type=int, default=10)
    ap.add_argument("--tau-op", default="gt", choices=["gt", "ge"], help="gt: area > tau (code); ge: area >= tau (paper text)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save-masks", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify", type=int, default=0, help="only run the cached-vs-fresh check on N images")
    args = ap.parse_args()

    predictor, torch = build_predictor(args.device)
    if args.verify:
        return verify(args, predictor, torch)

    tag = f"{args.mapping}_tau{args.tau}{'' if args.tau_op == 'gt' else 'ge'}"
    summary_rows = []
    for split in args.splits:
        meta = [json.loads(l) for l in open(os.path.join(args.cache, split, "meta.jsonl")) if l.strip()]
        if args.limit:
            meta = meta[: args.limit]
        out_dir = os.path.join(args.out, split, tag)
        os.makedirs(out_dir, exist_ok=True)
        rows = []
        t_start = time.time()
        with open(os.path.join(out_dir, "prompts.jsonl"), "w") as pf:
            for k, rec in enumerate(meta):
                stem = rec["stem"]
                sf, mf, gt, void = base_masks(args.cache, split, stem, args.mapping)
                inject_features(predictor, torch, common.cache_paths(args.cache, split, stem)["sam2"], args.device)
                with torch.no_grad():
                    preds, info = run_methods(sf, mf, predictor.predict, args.tau, args.tau_op)
                pf.write(json.dumps({"stem": stem, **info}) + "\n")
                for m, pred in preds.items():
                    rows.append({"split": split, "mapping": args.mapping, "tau": args.tau, "tau_op": args.tau_op,
                                 "stem": stem, "method": m, **metrics.per_image_scores(pred, gt, void)})
                    if args.save_masks:
                        p = os.path.join(out_dir, "masks", str(m), stem + ".png")
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        cv2.imwrite(p, pred.astype(np.uint8) * 255)
                if (k + 1) % 100 == 0:
                    print(f"[{split}/{tag}] {k + 1}/{len(meta)}  {time.time() - t_start:.0f}s", flush=True)
        with open(os.path.join(out_dir, "per_image.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        for m in METHODS:
            r = [x for x in rows if x["method"] == m]
            tp, fp, fn = (sum(x[c] for x in r) for c in ("tp", "fp", "fn"))
            summary_rows.append({"split": split, "mapping": args.mapping, "tau": args.tau, "tau_op": args.tau_op,
                                 "method": m, "name": METHODS[m], "n_images": len(r),
                                 "mean_iou_code": np.mean([x["iou_code"] for x in r]),
                                 "mean_biou_code": np.mean([x["biou_code"] for x in r]),
                                 "mean_fg_iou": np.nanmean([x["fg_iou"] for x in r]),
                                 "mean_miou_2class": np.nanmean([x["miou_2class"] for x in r]),
                                 "mean_biou_official": np.nanmean([x["biou_official"] for x in r]),
                                 "pooled_fg_iou": tp / (tp + fp + fn) if (tp + fp + fn) else np.nan})
        print(f"[{split}/{tag}] done")
        for s in summary_rows[-len(METHODS):]:
            print(f"  M{s['method']} {s['name']:<24} iou_code={s['mean_iou_code']:.4f} biou_code={s['mean_biou_code']:.4f} "
                  f"pooled={s['pooled_fg_iou']:.4f}")

    sp = os.path.join(args.out, "summary.csv")
    new = not os.path.exists(sp)
    with open(sp, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(summary_rows)


if __name__ == "__main__":
    main()
