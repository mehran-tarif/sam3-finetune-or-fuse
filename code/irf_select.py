"""irf FT lr selection on tune (PLAN 2026-12-19 15:20). Single pick = argmax draw-mean over k in {5,10} (6 draws);
per-k pick = r3_select rule. Ties -> smaller lr, then mode I. usage: python irf_select.py <sam3ft_sel_irf> <out.json>
"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np

LRS = {1e-6: "1e-6", 3e-6: "3e-6", 1e-5: "1e-5", 3e-5: "3e-5", 1e-4: "1e-4"}
d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # k -> cfg -> seed -> [iou]
for r in csv.DictReader(open(os.path.join(sys.argv[1], "irf_tune", "sam3ft_per_image.csv"))):
    if r["variant"].startswith("FT@"):
        d[int(r["k"])][r["variant"]][int(r["seed"])].append(float(r["iou_code"]))
lr_of = lambda c: float(c.split("@")[1].split("_")[0])
key = lambda m: (lambda c: (-round(m[c], 10), lr_of(c), 0 if c.endswith("_I") else 1))
dm = {k: {c: np.mean([np.mean(v) for v in sd.values()]) for c, sd in cfg.items()} for k, cfg in d.items()}
out = {"perk": {}, "tune_means": {str(k): {c: round(float(v), 4) for c, v in m.items()} for k, m in dm.items()}}
for k in sorted(dm):
    c = min(dm[k], key=key(dm[k]))
    out["perk"][str(k)] = [LRS[lr_of(c)], c[-1]]
both = {c: np.mean([np.mean(v) for k in (5, 10) for v in d[k][c].values()]) for c in set(d[5]) & set(d[10])}
c = min(both, key=key(both))
out["single"] = [LRS[lr_of(c)], c[-1]]
out["single_mean"] = round(float(both[c]), 4)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({"single": out["single"], "perk": out["perk"]}))
