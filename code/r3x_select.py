"""R3x selection (PLAN 2026-12-20 14:30): the R3 per-k rule over the extended learning-rate grid
(1e-6 ... 1e-4 plus 3e-4 and 1e-3), tune split only. Same rule as r3_select.py / irf_select.py: per dataset x k,
argmax of the draw mean (mean over seeds 0-2 of the per-seed mean IoU) over all FT configs; ties -> smaller lr, then I.
usage (from code/): python r3x_select.py <out.json>
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

B = ".."
ROOTS = {  # split -> [(folder, rename FT_<m> as FT@1e-4_<m>)]
    "rf_tune": [("sam3ft_sel", False), ("sam3ft_sel_extra", True), ("sam3ft_selk", False), ("sam3ft_selx", False)],
    "pb_tune": [("sam3ft_sel", False), ("sam3ft_sel_extra", True), ("sam3ft_selk", False), ("sam3ft_selx", False)],
    "cw_tune": [("sam3ft_sel", False), ("sam3ft_sel_extra", True), ("sam3ft_selk", False), ("sam3ft_selx", False)],
    "irf_tune": [("sam3ft_sel_irf", False), ("sam3ft_selx", False)],
}
EV = {"rf_tune": "rf_valid", "pb_tune": "pb_val", "cw_tune": "cw_test", "irf_tune": "irf_test"}
lr_of = lambda c: float(c.split("@")[1].split("_")[0])
key = lambda m: (lambda c: (-round(m[c], 10), lr_of(c), 0 if c.endswith("_I") else 1))
NAME = {1e-6: "1e-6", 3e-6: "3e-6", 1e-5: "1e-5", 3e-5: "3e-5", 1e-4: "1e-4", 3e-4: "3e-4", 1e-3: "1e-3"}


def main():
    cfg = json.load(open(os.path.join(B, "results_bundle_20261220d", "config.json")))
    out = {}
    for sp, roots in ROOTS.items():
        d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for folder, ren in roots:
            p = os.path.join(B, folder, sp, "sam3ft_per_image.csv")
            if not os.path.exists(p):
                continue
            for r in csv.DictReader(open(p)):
                v = r["variant"]
                if not v.startswith("FT"):
                    continue
                if ren:
                    v = v.replace("FT_", "FT@0.0001_")
                if "@" not in v:
                    continue
                d[int(r["k"])][v][int(r["seed"])].append(float(r["iou_code"]))
        ev = EV[sp]
        out[ev] = {}
        for k in sorted(d):
            dm = {c: np.mean([np.mean(v) for v in sd.values()]) for c, sd in d[k].items()}
            c = min(dm, key=key(dm))
            new = [NAME[lr_of(c)], c[-1]]
            old = cfg["PICK"][ev][str(k)]
            top = sorted(dm, key=key(dm))[:4]
            out[ev][str(k)] = dict(new=new, old=old, changed=new != old, n_cfg=len(dm),
                                   top=[[t, round(float(dm[t]), 4)] for t in top])
            print(f"{ev:9s} k={k:2d} n_cfg={len(dm)} R3 {old} -> R3x {new} {'CHANGED' if new != old else 'same'}  top "
                  + ", ".join(f"{t} {dm[t]:.4f}" for t in top))
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
