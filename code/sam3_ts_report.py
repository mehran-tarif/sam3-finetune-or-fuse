"""Report and criteria of the teacher-student test on PB (ANALYSIS_PLAN.md, row 17). numpy only.
Usage: sam3_ts_report.py <results> <out.json>   (reads <results>/pb_val/teacher_student.csv.gz and ub.csv.gz)"""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

DRAWS = [(k, s) for k in (5, 10) for s in (0, 1, 2)]
R, outp = sys.argv[1:3]
v = defaultdict(dict)
for r in csv.DictReader(gzip.open(os.path.join(R, "pb_val", "teacher_student.csv.gz"), "rt")):
    v[(r["method"], int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
stems = sorted(v[("stuFT", 5, 0)])
assert len(stems) == 772, len(stems)
M = {}
for m in ("L800", "L1600", "stuFT", "stuZS", "T_M", "T_I", "T_S", "ZS"):
    assert all(set(v[(m, k, s)]) == set(stems) for k, s in DRAWS), m
    M[m] = np.array([[v[(m, k, s)][t] for t in stems] for k, s in DRAWS])   # draws x images
mean = {m: float(a.mean()) for m, a in M.items()}
best = "L800" if mean["L800"] >= mean["L1600"] else "L1600"
B = np.random.default_rng(0).integers(0, len(stems), (10000, len(stems)))


def diff(a, b):
    d = M[a] - M[b]
    im = d.mean(0)
    lo, hi = np.percentile(im[B].mean(1), [2.5, 97.5])
    return {"mean": float(d.mean()), "ci95": [float(lo), float(hi)], "per_draw": {f"{k}_{s}": round(float(x), 4) for (k, s), x in zip(DRAWS, d.mean(1))}}


u = [float(r["iou_code"]) for r in csv.DictReader(gzip.open(os.path.join(R, "pb_val", "ub.csv.gz"), "rt")) if r.get("variant", "UB_pix") == "UB_pix"]
res = {"means": mean, "best_L": best, "UB": float(np.mean(u)),
       **{f"stuFT-{b}": diff("stuFT", b) for b in ("L800", "L1600", "stuZS", "T_M", "ZS")}, "stuZS-L1600": diff("stuZS", "L1600")}
c1 = res[f"stuFT-{best}"]["mean"] >= 0.02
c2 = res["stuFT-stuZS"]["ci95"][0] > 0
res["pass"] = {"1_gain_over_best_L>=.02": bool(c1), "2_FT_teacher_beats_ZS_teacher": bool(c2), "stage1": bool(c1 and c2)}
json.dump(res, open(outp, "w"), indent=1)
print(json.dumps(res, indent=1))
