"""Add the per-image results of the training-step analyses and of the teacher-student test to results/. Existing files are not changed.

usage (from code/):  python export_steps_bundle.py <steps1600.csv.gz> <steps3200.csv.gz> <teacher-student rows folder> <picks3200.json> <out_dir>
  1, 2  outputs of sam3_steps_score.py and sam3_steps3200_score.py;  3  <out>/rows of sam3_ts.py;  4  picks file of sam3_steps3200.py
Same format as export_bundle.py (gzip CSV, one folder per eval split). Layout:
  <out>/<ev>/steps1600.csv.gz             k = 1 to 50, five draws. ZS (from the exported maps), L800, Fuse800, L1600, Fuse1600 (variant chosen again
                                          with the 1600-step network), Fuse1600old (variant chosen with the 800-step network).
                                          The Fuse rows are without the empty-support guard; the report script applies it.
  <out>/<ev>/steps3200.csv.gz             k >= 5, three draws, steps = 800, 1600, 3200. part=eval: L and Fuse; part=tune: L on the tune images used
                                          to select the step count
  <out>/pb_val/teacher_student.csv.gz     PB, k = 5, 10, three draws. L800, L1600; stuFT, stuZS: students of the fine-tuned and of the zero-shot
                                          SAM 3; T_M, T_I, T_S: the fine-tuned teacher (mean of both modes, mode I, mode S); ZS
  <out>/analysis/steps3200_picks.json     SAM 3 variant per draw chosen with the 800-step and the 3200-step network
"""
import csv
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

from export_bundle import write

s16, s32, ts, picks, out = sys.argv[1:6]


def save(rows, cols, name):
    d = defaultdict(list)
    for r in rows:
        d[r["split"]].append(r)
    for ev, x in d.items():
        p = os.path.join(out, ev, name)
        assert not os.path.exists(p), p
        print(p, write(x, cols, p))


rd = lambda f: csv.DictReader(gzip.open(f, "rt") if f.endswith(".gz") else open(f))
save(rd(s16), ["k", "seed", "stem", "method", "iou_code"], "steps1600.csv.gz")
save(rd(s32), ["part", "k", "seed", "stem", "method", "steps", "iou_code"], "steps3200.csv.gz")
save((r for f in sorted(glob.glob(os.path.join(ts, "*.csv"))) for r in rd(f)), ["k", "seed", "stem", "method", "iou_code"], "teacher_student.csv.gz")
P = json.load(open(picks))
p = os.path.join(out, "analysis", "steps3200_picks.json")
assert not os.path.exists(p), p
json.dump({ev: {"pick800": q["stored800"], "pick3200": q["pick3200"]} for ev, q in P.items()}, open(p, "w"), indent=1)
