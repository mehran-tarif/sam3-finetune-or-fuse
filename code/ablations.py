"""E3 (prompt ablation), E4 (disagreement vs. error), E5 (confidence baseline), E6 (tau sweep).

Everything runs from the feature cache: only the SAM2 prompt decoder is used.
Main class mapping per dataset is fixed a priori by the target concept:
  Roboflow flowers -> 'github_flower' (flower classes); GrowliFlower, PhenoBench -> 'vegetation'.

Per split, writes to <out>/<split>/:
  abl_per_image.csv  one row per (image, variant[, seed]) with confusion counts and IoU metrics
  e4_per_image.csv   one row per image: disagreement statistics against the ground truth
Variant names (prior = intersection unless stated):
  P_mask, P_box, P_boxmask (=Method 6), P_neg (=Method 7: centroid negatives),
  P_neg_interior (negative at the deepest interior point of each component),
  P_randxor_s{k} (same number of negatives, uniform in the XOR map), P_randbg_s{k} (uniform where both models say background),
  P_conf (negatives from SegFormer's most ambiguous pixels, area matched to the XOR map),
  P_neg_fallback (paper text: union prior, no negatives, when the consensus is empty),
  P_neg_single (Method 7 with multimask_output=False),
  U_boxmask, U_neg (union prior), tau_abs{t}, tau_rel{r} (Method 7 with other thresholds).
"""
import argparse
import csv
import json
import os
import time
import zlib

import cv2
import numpy as np
from scipy import ndimage

import common
import metrics
from run_methods import build_predictor, get_prompts, inject_features, read_png

MAIN_MAPPING = {"roboflow": "github_flower", "growliflower": "vegetation", "phenobench": "vegetation",
                "vegann": "vegetation", "cwfid": "vegetation"}
TAU_ABS = [0, 5, 10, 25, 50, 75, 100, 125, 200, 500]
TAU_REL = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]  # fraction of image area
SEEDS = [0, 1, 2, 3, 4]


def components(mask, tau, op="gt"):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if ((st[i, cv2.CC_STAT_AREA] > tau) if op == "gt" else (st[i, cv2.CC_STAT_AREA] >= tau))]
    return lab, cen, keep


def centroid_points(mask, tau):
    lab, cen, keep = components(mask, tau)
    return [cen[i] for i in keep]


def interior_points(mask, tau):
    lab, cen, keep = components(mask, tau)
    if not keep:
        return []
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    pos = ndimage.maximum_position(dist, lab, index=keep)
    return [np.array([p[1], p[0]], dtype=float) for p in pos]  # (x, y)


def random_points(region, k, rng):
    idx = np.flatnonzero(region)
    if k == 0 or idx.size == 0:
        return []
    pick = rng.choice(idx, size=min(k, idx.size), replace=False)
    ys, xs = np.unravel_index(pick, region.shape)
    return [np.array([x + 0.5, y + 0.5]) for x, y in zip(xs, ys)]


def label_accuracy(points, gt):
    """Share of negative points that fall on ground-truth background."""
    if not points:
        return np.nan
    h, w = gt.shape
    ok = [not gt[min(max(int(p[1]), 0), h - 1), min(max(int(p[0]), 0), w - 1)] for p in points]
    return float(np.mean(ok))


class Decoder:
    def __init__(self, predictor):
        self.p = predictor
        self.calls = 0

    def __call__(self, prior, points, use_box=True, use_mask=True, multimask=True):
        box, mask_logits = get_prompts(prior)
        if not use_box:
            box = None
        if not use_mask:
            mask_logits = None
        zeros = np.zeros(prior.shape, dtype=bool)
        if box is None and not points and (mask_logits is None or not prior.any()):
            return zeros
        pc = np.array(points, dtype=float) if points else None
        pl = np.zeros(len(points), dtype=np.int32) if points else None
        self.calls += 1
        masks, scores, _ = self.p.predict(point_coords=pc, point_labels=pl, box=box, mask_input=mask_logits,
                                          multimask_output=multimask)
        return masks[int(np.argmax(scores))] > 0


def fast_scores(pred, gt, void):
    if void is not None:
        pred = pred & ~void
    tp, fp, fn, tn = metrics.confusion(pred, gt, None if void is None else ~void)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "iou_code": float(metrics.compute_iou_code(pred, gt)),
            "biou_code": np.nan, "biou_official": np.nan}


def full_scores(pred, gt, void):
    s = fast_scores(pred, gt, void)
    p = pred & ~void if void is not None else pred
    s["biou_code"] = float(metrics.compute_boundary_iou_code(p, gt))
    s["biou_official"] = float(metrics.boundary_iou_official(p, gt))
    return s


def process_image(dec, sf, mf, gt, void, p_plant, stem, tau=10):
    H, W = gt.shape
    inter, union, xor = sf & mf, sf | mf, sf ^ mf
    both_bg = ~union
    rows, info = [], {}

    def add(variant, pred, full=True, seed=""):
        s = (full_scores if full else fast_scores)(pred, gt, void)
        rows.append({"stem": stem, "variant": variant, "seed": seed, **s})

    neg = centroid_points(xor, tau)
    neg_int = interior_points(xor, tau)
    add("P_mask", dec(inter, [], use_box=False))
    add("P_box", dec(inter, [], use_mask=False))
    add("P_boxmask", dec(inter, []))
    add("P_neg", dec(inter, neg))
    add("P_neg_interior", dec(inter, neg_int))
    add("P_neg_single", dec(inter, neg, multimask=False))
    if not inter.any() and union.any():
        add("P_neg_fallback", dec(union, []))
    else:
        add("P_neg_fallback", dec(inter, neg))
    add("U_boxmask", dec(union, []))
    add("U_neg", dec(union, neg))

    # E5: negatives from SegFormer's most ambiguous pixels, area matched to the XOR map
    amb_region = np.zeros_like(xor)
    if xor.any():
        amb = np.abs(p_plant.astype(np.float32) / 255.0 - 0.5).ravel()
        k = int(xor.sum())
        amb_region.ravel()[np.argpartition(amb, k - 1)[:k]] = True
    conf_pts = centroid_points(amb_region, tau)
    add("P_conf", dec(inter, conf_pts))

    # untargeted negatives with the same count (5 seeds)
    rand_acc = {"xor": [], "bg": []}
    for s in SEEDS:
        rng = np.random.default_rng([s, zlib.crc32(stem.encode())])
        px = random_points(xor, len(neg), rng)
        pb = random_points(both_bg, len(neg), rng)
        rand_acc["xor"].append(label_accuracy(px, gt))
        rand_acc["bg"].append(label_accuracy(pb, gt))
        add(f"P_randxor", dec(inter, px), full=False, seed=s)
        add(f"P_randbg", dec(inter, pb), full=False, seed=s)

    # E6: tau sweep (absolute and relative to image area), Method 7 otherwise unchanged
    for t in TAU_ABS:
        add(f"tau_abs{t}", dec(inter, centroid_points(xor, t)))
    for r in TAU_REL:
        add(f"tau_rel{r:g}", dec(inter, centroid_points(xor, r * H * W)))

    # E4: disagreement vs. ground truth (void pixels excluded)
    valid = ~void if void is not None else np.ones_like(gt)
    g = gt & valid
    U = xor & valid
    err_cons = (inter != gt) & valid
    L = amb_region & valid
    out_U = valid & ~xor
    info = {
        "stem": stem, "h": H, "w": W, "valid_px": int(valid.sum()), "gt_px": int(g.sum()),
        "xor_px": int(U.sum()), "xor_gt_fg_px": int((U & g).sum()),
        "sf_only_px": int((sf & ~mf & valid).sum()), "sf_only_fg_px": int((sf & ~mf & g).sum()),
        "mf_only_px": int((mf & ~sf & valid).sum()), "mf_only_fg_px": int((mf & ~sf & g).sum()),
        "outside_xor_px": int(out_U.sum()), "outside_xor_err_px": int((out_U & (inter != gt)).sum()),
        "cons_err_px": int(err_cons.sum()), "cons_err_in_xor_px": int((err_cons & U).sum()),
        "amb_px": int(L.sum()), "cons_err_in_amb_px": int((err_cons & L).sum()),
        "consensus_empty": int(not inter.any()), "union_empty": int(not union.any()),
        "n_neg": len(neg), "neg_on_bg": label_accuracy(neg, gt), "neg_interior_on_bg": label_accuracy(neg_int, gt),
        "neg_conf_on_bg": label_accuracy(conf_pts, gt), "n_neg_conf": len(conf_pts),
        "randxor_on_bg": float(np.nanmean(rand_acc["xor"])) if neg else np.nan,
        "randbg_on_bg": float(np.nanmean(rand_acc["bg"])) if neg else np.nan,
    }
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", required=True, choices=list(common.SPLITS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    predictor, torch = build_predictor(args.device)
    dec = Decoder(predictor)
    for split in args.splits:
        dataset = common.SPLITS[split][0]
        mapping = MAIN_MAPPING[dataset]
        m = common.MAPPINGS[mapping]
        meta = [json.loads(l) for l in open(os.path.join(args.cache, split, "meta.jsonl")) if l.strip()]
        if args.limit:
            meta = meta[: args.limit]
        out_dir = os.path.join(args.out, split)
        os.makedirs(out_dir, exist_ok=True)
        all_rows, infos = [], []
        t0 = time.time()
        for k, rec in enumerate(meta):
            stem = rec["stem"]
            P = common.cache_paths(args.cache, split, stem)
            sf = np.isin(read_png(P["sf_label"]), m["sf"])
            mf = np.isin(read_png(P["m2f_label"]), m["m2f"])
            gt = read_png(P["gt"]) > 0
            void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
            p_plant = read_png(P["sf_p"](mapping))
            inject_features(predictor, torch, P["sam2"], args.device)
            with torch.no_grad():
                rows, info = process_image(dec, sf, mf, gt, void, p_plant, stem)
            for r in rows:
                r.update({"split": split, "mapping": mapping})
            all_rows += rows
            infos.append({"split": split, "mapping": mapping, **info})
            if (k + 1) % 50 == 0:
                print(f"[{split}] {k + 1}/{len(meta)} {time.time() - t0:.0f}s decodes={dec.calls}", flush=True)
        for name, data in (("abl_per_image.csv", all_rows), ("e4_per_image.csv", infos)):
            with open(os.path.join(out_dir, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                w.writeheader()
                w.writerows(data)
        print(f"[{split}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
