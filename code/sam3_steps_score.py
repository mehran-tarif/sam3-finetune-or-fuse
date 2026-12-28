"""CPU scoring for the step-count sensitivity with 1600 steps (ANALYSIS_PLAN.md, row 18). Per-image IoU from the saved maps.
Usage: sam3_steps_score.py <root> <steps_out> <out.csv.gz>   (every k, five draws; reads every picks_*.json)
Methods: ZS (tune variant), L800, Fuse800 (stored pick), L1600, Fuse1600 (pick with L1600), Fuse1600old (stored pick)."""
import csv
import gzip
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

import common
from ablations import fast_scores
from run_methods import read_png
from sam3_dump_maps import picks
from sam3_steps import DONE_PB, SETS

root, sout, outp = sys.argv[1:4]
NEW = {}
for n in sorted(os.listdir(sout)):
    if n.startswith("picks") and n.endswith(".json"):
        for e, q in json.load(open(os.path.join(sout, n))).items():
            for d, v in q["pick1600"].items():
                assert NEW.setdefault(e, {}).setdefault(d, v) == v, (n, e, d)


def zs(ev, v):
    a = os.path.join(root, "sam3maps", ev, v)
    return a if os.path.isdir(a) else os.path.join(sout, "zs", ev, v)


def load(p, H, W):
    if not os.path.exists(p):
        return None
    x = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if x.shape != (H, W):
        x = cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR)
    return x.astype(np.float32) / 255.0


def one(a):
    ev, tv, old, t = a
    cv2.setNumThreads(1)
    P = common.cache_paths(os.path.join(root, "cache"), ev, t)
    gt = read_png(P["gt"]) > 0
    void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
    memo, rows = {}, []

    def s(v):
        if v not in memo:
            memo[v] = load(os.path.join(zs(ev, v), t + ".png"), *gt.shape) if v else None
        return memo[v]
    for d in sorted(old):
        l8 = load(os.path.join(root, "fsmaps", ev, d, t + ".png"), *gt.shape)
        m16 = os.path.join(root, "sam3ts", "maps", "L1600") if ev == "pb_val" and d in DONE_PB else os.path.join(sout, "maps")
        l16 = load(os.path.join(m16, ev, d, t + ".png"), *gt.shape)
        new = NEW.get(ev, {}).get(d)
        avg = lambda p, q: None if p is None or q is None else (p + q) / 2
        for n, x in (("ZS", s(tv)), ("L800", l8), ("Fuse800", avg(l8, s(old[d]))), ("L1600", l16),
                     ("Fuse1600", avg(l16, s(new))), ("Fuse1600old", avg(l16, s(old[d])))):
            if x is not None:
                rows.append((ev, *d.split("_"), t, n, repr(float(fast_scores(x > 0.5, gt, void)["iou_code"]))))
    return rows


if __name__ == "__main__":
    jobs = []
    for _, ev, tv in SETS:
        old = picks(os.path.join(root, "sam3promptsel_full"), ev)
        jobs += [(ev, tv, old, json.loads(l)["stem"]) for l in open(os.path.join(root, "cache", ev, "meta.jsonl")) if l.strip()]
    with Pool(8) as p, gzip.open(outp, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "k", "seed", "stem", "method", "iou_code"])
        for r in p.imap(one, jobs, chunksize=8):
            w.writerows(r)
    print("rows written", outp)
