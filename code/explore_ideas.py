"""Exploration (not for any paper yet): new ways to combine SAM2 + SegFormer + Mask2Former.

Families (all training-free, from the feature cache):
  base   M1 SF, M2 MF, M5 I, M3 sam(SF), M4 sam(MF), M6 sam(I), Ubm sam(SF|MF)
  A      SAM2 multimask output chosen by soft agreement with the semantic evidence E=(p_sf+mf)/2
  B      per-component prompting: one box+mask prompt per connected component of a prior, union
         (_v: keep a component's SAM mask only if mean E inside it >= 0.5)
  C      segment-then-classify: SAM2 automatic masks (32x32 grid) kept when their semantic score > theta
         score in {p: mean SegFormer prob, m: Mask2Former fraction, a: average}; _f adds I outside all SAM masks
  D      logit fusion: alpha*sigmoid(SAM logit) + (1-alpha)*evidence > 0.5
  O*     oracles (use ground truth, ceilings only): GT box, GT per-component boxes, AMG masks with precision >= .5
Writes <out>/<split>/explore_per_image.csv (confusion counts per image and variant).
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

import common
from ablations import MAIN_MAPPING, fast_scores
from run_methods import build_predictor, get_prompts, inject_features, read_png

THETAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
ALPHAS = [0.25, 0.5, 0.75]
MAX_COMP = 64
CHUNK = 16


def comp_list(mask, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]
    keep.sort(key=lambda i: -st[i, cv2.CC_STAT_AREA])
    return lab, keep[:MAX_COMP]


def soft_iou(m, e):
    m = m.astype(np.float32)
    den = np.maximum(m, e).sum()
    return float(np.minimum(m, e).sum() / den) if den > 0 else 0.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Runner:
    def __init__(self, pred, torch):
        self.p, self.torch = pred, torch

    def single(self, prior):
        """box+mask prompt from prior -> (logits[3,H,W], scores[3]) or None"""
        if not prior.any():
            return None
        box, ml = get_prompts(prior)
        lg, sc, _ = self.p.predict(box=box, mask_input=ml, multimask_output=True, return_logits=True)
        return lg, sc

    def per_component(self, prior, min_area, E=None):
        H, W = prior.shape
        out = np.zeros((H, W), bool)
        out_v = np.zeros((H, W), bool)
        lab, keep = comp_list(prior, min_area)
        if not keep:
            return out, out_v
        boxes, mls = [], []
        for i in keep:
            c = lab == i
            b, ml = get_prompts(c)
            boxes.append(b[0])
            mls.append(ml[0])
        for s in range(0, len(keep), CHUNK):
            bx = np.array(boxes[s:s + CHUNK], dtype=np.float32)
            mi = np.array(mls[s:s + CHUNK], dtype=np.float32)
            masks, sc, _ = self.p.predict(box=bx, mask_input=mi, multimask_output=True)
            if masks.ndim == 3:  # a single prompt comes back unbatched
                masks, sc = masks[None], sc[None]
            for j in range(masks.shape[0]):
                m = masks[j, int(np.argmax(sc[j]))] > 0
                out |= m
                if E is not None and m.any() and E[m].mean() >= 0.5:
                    out_v |= m
        return out, out_v


def process(run, amg, sf, mf, p, gt, void, H, W):
    res = {}
    E = (p + mf.astype(np.float32)) / 2.0
    I, U = sf & mf, sf | mf
    zeros = np.zeros((H, W), bool)
    min_area = max(16, int(1e-4 * H * W))

    res["M1_SF"], res["M2_MF"], res["M5_I"] = sf, mf, I
    outs = {}
    for name, prior in (("M3", sf), ("M4", mf), ("M6", I), ("Ubm", U)):
        o = run.single(prior)
        outs[name] = o
        res[name] = zeros if o is None else o[0][int(np.argmax(o[1]))] > 0

    # A: multimask choice by agreement with semantic evidence
    for name in ("M3", "Ubm"):
        o = outs[name]
        if o is None:
            res[f"A_{name}"] = zeros
            continue
        ms = o[0] > 0
        res[f"A_{name}"] = ms[int(np.argmax([soft_iou(m, E) for m in ms]))]

    # D: logit fusion with evidence p (SegFormer) or E (both)
    for name in ("M3", "Ubm"):
        o = outs[name]
        for ev_name, ev in (("p", p), ("E", E)):
            for a in ALPHAS:
                key = f"D_{name}_{ev_name}_{a}"
                if o is None:
                    res[key] = ev > 0.5
                else:
                    res[key] = a * sigmoid(o[0][int(np.argmax(o[1]))]) + (1 - a) * ev > 0.5

    # B: per-component prompting
    for name, prior in (("SF", sf), ("U", U), ("I", I)):
        b, bv = run.per_component(prior, min_area, E)
        res[f"B_{name}"], res[f"B_{name}_v"] = b, bv

    # oracles that need the prompt decoder
    if gt.any():
        o = run.single(gt)
        res["O_gtbox"] = o[0][int(np.argmax(o[1]))] > 0
        res["O_gtcomp"], _ = run.per_component(gt, min_area)
    else:
        res["O_gtbox"] = res["O_gtcomp"] = zeros

    # C: SAM2 automatic masks + semantic vote (AMG resets the predictor, so it runs last)
    anns = amg.generate(np.zeros((H, W, 3), np.uint8))
    segs = [a["segmentation"] for a in anns]
    covered = np.zeros((H, W), bool)
    sc_p, sc_m = [], []
    for s in segs:
        covered |= s
        sc_p.append(float(p[s].mean()) if s.any() else 0.0)
        sc_m.append(float(mf[s].mean()) if s.any() else 0.0)
    sc = {"p": np.array(sc_p), "m": np.array(sc_m)}
    sc["a"] = (sc["p"] + sc["m"]) / 2 if segs else np.array([])
    fill = I & ~covered
    for t in ("p", "m", "a"):
        for th in THETAS:
            u = zeros.copy()
            for s, v in zip(segs, sc[t]):
                if v > th:
                    u |= s
            res[f"C_{t}_{th}"] = u
            res[f"C_{t}_{th}_f"] = u | fill
    og = zeros.copy()
    for s in segs:
        if s.any() and gt[s].mean() >= 0.5:
            og |= s
    res["O_amg"] = og
    info = {"n_amg": len(segs), "amg_cover": float(covered.mean()), "n_comp_sf": len(comp_list(sf, min_area)[1])}
    return res, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pps", type=int, default=32)
    ap.add_argument("--ppb", type=int, default=128)
    args = ap.parse_args()

    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    torch.cuda.set_device(torch.device(args.device))
    pred, torch = build_predictor(args.device)
    amg = SAM2AutomaticMaskGenerator(pred.model, points_per_side=args.pps, points_per_batch=args.ppb,
                                     pred_iou_thresh=0.7, stability_score_thresh=0.85, box_nms_thresh=0.7,
                                     crop_n_layers=0, min_mask_region_area=0, multimask_output=True)
    amg.predictor.set_image = lambda *a, **k: None  # features are injected from the cache
    run = Runner(amg.predictor, torch)

    for split in args.splits:
        mapping = MAIN_MAPPING[common.SPLITS[split][0]]
        m = common.MAPPINGS[mapping]
        meta = [json.loads(l) for l in open(os.path.join(args.cache, split, "meta.jsonl")) if l.strip()]
        if args.limit:
            meta = meta[: args.limit]
        od = os.path.join(args.out, split)
        os.makedirs(od, exist_ok=True)
        rows, infos, t0 = [], [], time.time()
        for k, rec in enumerate(meta):
            stem = rec["stem"]
            P = common.cache_paths(args.cache, split, stem)
            sf = np.isin(read_png(P["sf_label"]), m["sf"])
            mf = np.isin(read_png(P["m2f_label"]), m["m2f"])
            p = read_png(P["sf_p"](mapping)).astype(np.float32) / 255.0
            gt = read_png(P["gt"]) > 0
            void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
            H, W = gt.shape
            inject_features(amg.predictor, torch, P["sam2"], args.device)
            with torch.no_grad():
                res, info = process(run, amg, sf, mf, p, gt, void, H, W)
            for v, pr in res.items():
                s = fast_scores(pr, gt, void)
                rows.append({"split": split, "stem": stem, "variant": v, "tp": s["tp"], "fp": s["fp"],
                             "fn": s["fn"], "tn": s["tn"], "iou_code": s["iou_code"]})
            infos.append({"split": split, "stem": stem, **info})
            if (k + 1) % 25 == 0:
                print(f"[{split}] {k + 1}/{len(meta)} {time.time() - t0:.0f}s", flush=True)
        for name, data in (("explore_per_image.csv", rows), ("explore_info.csv", infos)):
            with open(os.path.join(od, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                w.writeheader()
                w.writerows(data)
        print(f"[{split}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
