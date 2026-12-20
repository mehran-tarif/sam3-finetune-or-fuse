"""R2 report (pre-registered 2026-12-16 03:55 in PLAN_compag.md): FT run-to-run variability.
usage: python r2_report.py <sam3e2e_full_root> <sam3_x_root> <support_fg.json> <ftfuse_root> <rep_root> [<rep_root> ...] [-- ev ...]
Runs: run0 = sam3ftfuse FT_<mode> rows; run1.. = sam3_ftfuse.py repeats (no --maps), same lr/draws/seeds/k.
Per dataset x k: FT mean per run; run-to-run SD of the draw-level FT mean (SD over runs per draw, then averaged over
draws); ours − FT per run (per-image seed-averaged, paired bootstrap 10k, same code path as sam3_adapt_test_analyze).
Rule: a difference is "robust" only if sign AND significance agree across all runs; otherwise "within FT variability".
ours = e2e A (agree) with the post-hoc empty-support guard (support fg < 1% -> SAM3 tune variant).
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

from sam3_adapt_test_analyze import TUNEVAR, boot

MODE = {"rf_valid": "I", "gf_test": "I", "pb_val": "S", "va_test": "I", "cw_test": "S"}
EVS = ["rf_valid", "gf_test", "pb_val", "va_test", "cw_test"]


def load(path, var):
    d = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["variant"] == var:
            d[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
    return d


def main():
    a = sys.argv[1:]
    evs = EVS
    if "--" in a:
        i = a.index("--")
        a, evs = a[:i], a[i + 1:]
    eroot, xroot, fgf, *roots = a
    fgall = json.load(open(fgf))
    rng = np.random.default_rng(0)
    for ev in evs:
        paths = [os.path.join(r, ev, "sam3ft_per_image.csv") for r in roots]
        have = [p for p in paths if os.path.exists(p)]
        if len(have) < 2:
            print(f"== {ev}: {len(have)} run(s) available, skipped")
            continue
        md = MODE[ev]
        fg = fgall[ev]
        runs = [load(p, f"FT_{md}") for p in have]
        s3 = {}
        for r in csv.DictReader(open(os.path.join(xroot, ev, "sam3_per_image.csv"))):
            if r["variant"] == TUNEVAR[ev]:
                s3[r["stem"]] = float(r["iou_code"])
        e = defaultdict(dict)
        for r in csv.DictReader(open(os.path.join(eroot, ev, "e2e_per_image.csv"))):
            if r["set"] == "agree" and r["method"] == "A":
                e[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        print(f"== {ev}  FT_{md}  runs: " + ", ".join(have))
        robust_all = []
        for k in sorted({k for k, _ in e}):
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in R for R in runs)]
            if not seeds:
                continue
            stems = sorted(set.intersection(*[set(e[(k, s)]) for s in seeds],
                                            *[set(R[(k, s)]) for R in runs for s in seeds]))
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}

            def per(fn):
                return np.array([np.mean([fn(s, st) for s in seeds]) for st in stems])
            ours = per(lambda s, st: s3[st] if g[s] else e[(k, s)][st])
            dm = np.array([[np.mean([R[(k, s)][st] for st in stems]) for s in seeds] for R in runs])  # runs x draws
            sd_draw = dm.std(axis=0, ddof=1).mean()
            sd_mean = dm.mean(axis=1).std(ddof=1)
            res = []
            for R in runs:
                B = per(lambda s, st: R[(k, s)][st])
                d, lo, hi = boot(ours - B, rng)
                sig = "+" if lo > 0 else ("-" if hi < 0 else "0")
                res.append((B.mean(), d, lo, hi, sig))
            sigs = {r[4] for r in res}
            signs = {np.sign(r[1]) for r in res}
            robust = len(sigs) == 1 and sigs != {"0"}
            label = "ROBUST " + res[0][4] if robust else ("all ns" if sigs == {"0"} else "within FT variability")
            robust_all.append(label)
            ft = " ".join(f"{r[0]:.3f}" for r in res)
            dd = "  ".join(f"{r[1]:+.4f}[{r[2]:+.4f},{r[3]:+.4f}]{'*' if r[4] != '0' else ''}" for r in res)
            print(f"  k={k:2d} seeds={len(seeds)} n={len(stems)} ours={ours.mean():.3f} FT runs {ft} | "
                  f"SD(draw) {sd_draw:.4f} SD(k-mean) {sd_mean:.4f} | ours−FT {dd} | "
                  f"{'same sign' if len(signs) == 1 else 'SIGN FLIP'}; {label}")
        print()


if __name__ == "__main__":
    main()
