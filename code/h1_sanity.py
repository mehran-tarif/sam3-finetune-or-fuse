"""Sanity gate for H1 / H2 phase 2 (pre-registered 2026-12-16 01:45): recompute IoU of A=(p+s)/2>.5 from the dumped SAM3 maps
and the saved SegFormer maps, and compare with the sam3e2e A rows (set=agree) per image.
Usage: h1_sanity.py <cache> <sam3maps> <fsmaps> <e2e_root> <split> [...]
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

import common
from ablations import fast_scores
from run_methods import read_png


def main():
    cache, mroot, fsm, e2e = sys.argv[1:5]
    for split in sys.argv[5:]:
        vj = json.load(open(os.path.join(mroot, split, "variants.json")))
        ref = {}
        for r in csv.DictReader(open(os.path.join(e2e, split, "e2e_per_image.csv"))):
            if r["set"] == "agree" and r["method"] == "A":
                ref[(int(r["k"]), int(r["seed"]), r["stem"])] = (r["variant"], float(r["iou_code"]))
        gtc = {}
        diffs, bad_var = [], 0
        for (k, s, stem), (v, iou) in ref.items():
            if vj["picks"][f"{k}_{s}"] != v:
                bad_var += 1
            if stem not in gtc:
                P = common.cache_paths(cache, split, stem)
                gtc[stem] = (read_png(P["gt"]) > 0, read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None)
            gt, void = gtc[stem]
            H, W = gt.shape
            p = cv2.imread(os.path.join(fsm, split, f"{k}_{s}", stem + ".png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            sm = cv2.imread(os.path.join(mroot, split, v, stem + ".png"), cv2.IMREAD_GRAYSCALE)
            sm = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            diffs.append(abs(fast_scores((p + sm) / 2 > 0.5, gt, void)["iou_code"] - iou))
        d = np.array(diffs)
        ok = np.mean(d <= 1e-6)
        print(f"{split}: rows={len(d)} variant_mismatch={bad_var} frac(|diff|<=1e-6)={ok:.5f} max={d.max():.2e} "
              f"mean={d.mean():.2e} -> {'PASS' if ok >= 0.999 and bad_var == 0 else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
