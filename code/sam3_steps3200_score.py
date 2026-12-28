"""CPU scoring for the 800/1600/3200-step comparison (ANALYSIS_PLAN.md, row 19). Per-image IoU from the saved maps, seeds 0-2.
Usage: sam3_steps3200_score.py <root> <sam3steps> <sam3steps3200> <out.csv.gz> [eval split ...]
part=eval: L and Fuse at each step count (Fuse: variant picked with the L of that step count); part=tune: L on the images used to select FT
(first 100 tune images without the support images)."""
import csv
import gzip
import json
import os
import random
import sys
from multiprocessing import Pool

import cv2
import numpy as np

import common
from ablations import fast_scores
from run_methods import read_png
from sam3_dump_maps import picks
from sam3_steps import DONE_PB, SETS

root, s16, s32, outp = sys.argv[1:5]
only = sys.argv[5:] or [e for _, e, _ in SETS]
KS = lambda ev: (5, 10, 20) if ev in ("cw_test", "irf_test") else (5, 10, 20, 50)


def new_picks(folder, key):
    out = {}
    for n in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if n.startswith("picks") and n.endswith(".json"):
            for e, q in json.load(open(os.path.join(folder, n))).items():
                for d, v in q[key].items():
                    assert out.setdefault(e, {}).setdefault(d, v) == v, (n, e, d)
    return out


P16, P32 = new_picks(s16, "pick1600"), new_picks(s32, "pick3200")


def mapdir(n, ev, d):
    if n == 800:
        return os.path.join(root, "fsmaps", ev, d)
    if n == 1600:
        return os.path.join(root, "sam3ts", "maps", "L1600", ev, d) if ev == "pb_val" and d in DONE_PB else os.path.join(s16, "maps", ev, d)
    return os.path.join(s32, "maps", ev, d)


def load(p, H, W):
    if not os.path.exists(p):
        return None
    x = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if x.shape != (H, W):
        x = cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR)
    return x.astype(np.float32) / 255.0


def one(a):
    part, sp, ev, draws, t = a
    cv2.setNumThreads(1)
    P = common.cache_paths(os.path.join(root, "cache"), sp, t)
    gt = read_png(P["gt"]) > 0
    void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
    memo, rows = {}, []

    def zs(v):
        if v not in memo:
            c = [os.path.join(b, ev, v, t + ".png") for b in (os.path.join(root, "sam3maps"), os.path.join(s16, "zs"), os.path.join(s32, "zs"))]
            memo[v] = next((x for x in (load(q, *gt.shape) for q in c) if x is not None), None)
        return memo[v]
    for d, var in draws:
        for n in (800, 1600, 3200):
            p = load(os.path.join(mapdir(n, sp, d), t + ".png"), *gt.shape)
            if p is None:
                continue
            res = [("L", p)]
            if part == "eval" and var.get(n):
                z = zs(var[n])
                if z is not None:
                    res.append(("Fuse", (p + z) / 2))
            rows += [(part, ev, *d.split("_"), t, m, n, repr(float(fast_scores(x > 0.5, gt, void)["iou_code"]))) for m, x in res]
    return rows


if __name__ == "__main__":
    jobs = []
    for tr, ev, _ in SETS:
        if ev not in only:
            continue
        old = picks(os.path.join(root, "sam3promptsel_full"), ev)
        rd = lambda sp: [json.loads(l)["stem"] for l in open(os.path.join(root, "cache", sp, "meta.jsonl")) if l.strip()]
        ds = [f"{k}_{s}" for k in KS(ev) for s in range(3)]
        draws = [(d, {800: old[d], 1600: P16.get(ev, {}).get(d), 3200: P32.get(ev, {}).get(d)}) for d in ds]
        jobs += [("eval", ev, ev, draws, t) for t in rd(ev)]
        T = rd(tr)
        sup = {d: {T[i] for i in random.Random(1000 * int(d.split("_")[0]) + int(d.split("_")[1])).sample(range(len(T)), int(d.split("_")[0]))} for d in ds}
        jobs += [("tune", tr, ev, [(d, {}) for d in ds if t not in sup[d]], t) for t in T[:100]]
    with Pool(8) as p, gzip.open(outp, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "split", "k", "seed", "stem", "method", "steps", "iou_code"])
        for r in p.imap(one, jobs, chunksize=8):
            w.writerows(r)
    print("rows written", outp)
