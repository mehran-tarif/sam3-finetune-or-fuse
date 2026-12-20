"""R3 selection (pre-registered 2026-12-17 19:00): per dataset x k, argmax over 10 FT configs (5 lrs x mode I/S) of the
tune mean IoU over seeds 0-2. Ties -> smaller lr, then mode I. Reports both the draw-mean (mean of per-seed means) and the
pooled row mean; flags if they pick differently.
usage: python r3_select.py <sam3ft_sel> <sam3ft_sel_extra> <sam3ft_selk> [split ...]
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

CUR = {"rf_tune": "FT@0.0001_I", "gf_val": "FT@3e-06_I", "pb_tune": "FT@3e-05_S", "va_tune": "FT@1e-05_I",
       "cw_tune": "FT@0.0001_S"}


def lr_of(n):
    return float(n.split("@")[1].split("_")[0])


def main():
    sel, extra, selk = sys.argv[1:4]
    splits = sys.argv[4:] or list(CUR)
    for sp in splits:
        d = defaultdict(lambda: defaultdict(list))  # (k) -> cfg -> list of (seed, iou)
        for root, ren in ((sel, False), (extra, True), (selk, False)):
            p = os.path.join(root, sp, "sam3ft_per_image.csv")
            if not os.path.exists(p):
                continue
            for r in csv.DictReader(open(p)):
                v = r["variant"]
                if not v.startswith("FT"):
                    continue
                if ren:
                    v = v.replace("FT_", "FT@0.0001_")
                d[int(r["k"])][v].append((int(r["seed"]), float(r["iou_code"])))
        print(f"== {sp}  current single pick {CUR[sp]}")
        for k in sorted(d):
            cfgs = d[k]
            dm = {c: np.mean([np.mean([x for s2, x in v if s2 == s]) for s in sorted({s for s, _ in v})]) for c, v in cfgs.items()}
            pm = {c: np.mean([x for _, x in v]) for c, v in cfgs.items()}
            seeds = {c: sorted({s for s, _ in v}) for c, v in cfgs.items()}
            key = lambda m: (lambda c: (-round(m[c], 10), lr_of(c), 0 if c.endswith("_I") else 1))
            pd = min(cfgs, key=key(dm))
            pp = min(cfgs, key=key(pm))
            top = sorted(cfgs, key=key(dm))[:4]
            flag = "" if pd == pp else f"  [pooled-mean pick differs: {pp}]"
            chg = "same as current" if pd == CUR[sp] else "CHANGED"
            print(f"  k={k:2d} n_cfg={len(cfgs)} seeds={seeds[pd]} pick {pd} ({dm[pd]:.4f}) -> {chg}{flag}")
            print("        top: " + ", ".join(f"{c} {dm[c]:.4f}" for c in top))


if __name__ == "__main__":
    main()
