"""R3 phase-2 report (pre-registered 2026-12-17 19:00 in PLAN_compag.md): ours vs FT with the lr/mode picked per k on tune.
usage: python r3_report.py <sam3e2e_full_root> <sam3_x_root> <support_fg.json> <kpick_root> <r2_root> <r2_root> <r2_root> [-- ev ...]
Per (dataset, k) the FT source is
  - pick == single pick                 -> the 3 R2 runs (sam3ftfuse, rep1, rep2), FT_<mode>  (unchanged, same as R2)
  - same lr, other mode (RF k50)        -> the 3 R2 runs, FT_<new mode>
  - other lr                            -> kpick_root/rep{0,1,2}/lr<LR>/<ev>, FT_<mode>
Same statistics and robustness rule as r2_report.py; the single-lr (R2) label is printed next to it for comparison.
"""
import os
import sys

import numpy as np

import r2_report as R2

SINGLE = {"rf_valid": ("1e-4", "I"), "gf_test": ("3e-6", "I"), "pb_val": ("3e-5", "S"),
          "va_test": ("1e-5", "I"), "cw_test": ("1e-4", "S"),
          "irf_test": ("1e-4", "S")}  # irf_runs/picks.json (irf_select.py), added 2026-12-20
PICK = {  # r3_select.py output on tune (PLAN 2026-12-18 08:30 and 11:40)
    "cw_test": {1: ("3e-6", "S"), 5: ("1e-4", "S"), 10: ("1e-4", "S"), 20: ("1e-4", "S")},
    "rf_valid": {1: ("3e-6", "S"), 5: ("1e-4", "I"), 10: ("1e-4", "I"), 20: ("3e-5", "S"), 50: ("1e-4", "S")},
    "gf_test": {1: ("1e-6", "S"), 5: ("3e-6", "I"), 10: ("3e-5", "S"), 20: ("1e-5", "I"), 50: ("1e-5", "I")},
    "va_test": {1: ("3e-6", "S"), 5: ("1e-5", "I"), 10: ("1e-5", "I"), 20: ("3e-5", "S"), 50: ("1e-5", "I")},
    "pb_val": {1: ("3e-6", "S"), 5: ("3e-5", "S"), 10: ("1e-5", "I"), 20: ("1e-4", "I"), 50: ("3e-5", "S")},
    "irf_test": {1: ("1e-6", "S"), 5: ("1e-4", "S"), 10: ("1e-4", "S"), 20: ("1e-4", "S")},  # irf_runs/picks.json
}
# R3x (PLAN_compag.md 2026-12-20 14:30 and 15:23): the same rule over the extended grid 1e-6 ... 1e-3 (adds 3e-4 and
# 1e-3), on the four datasets with a pick at the old grid edge 1e-4 (r3x_select.py -> analysis/r3x_picks.json).
# GF and VA had no edge pick and keep their R3 picks. R3x is the primary FT baseline; R3 (PICK) is reported next to it.
PICKX = {ev: dict(v) for ev, v in PICK.items()}
PICKX["rf_valid"].update({5: ("3e-4", "S"), 10: ("3e-4", "I")})
PICKX["pb_val"].update({5: ("3e-4", "S"), 10: ("3e-4", "I"), 20: ("3e-4", "S")})
PICKX["cw_test"].update({10: ("3e-4", "S")})
PICKX["irf_test"].update({10: ("3e-4", "S"), 20: ("3e-4", "S")})
GRIDMAX = {ev: ("1e-3" if ev in ("rf_valid", "pb_val", "cw_test", "irf_test") else "1e-4") for ev in PICK}


def compare(ours, runs, k, seeds, stems, rng):
    res = []
    for R in runs:
        B = np.array([np.mean([R[(k, s)][st] for s in seeds]) for st in stems])
        d, lo, hi = R2.boot(ours - B, rng)
        res.append((B.mean(), d, lo, hi, "+" if lo > 0 else ("-" if hi < 0 else "0")))
    sigs = {r[4] for r in res}
    robust = len(sigs) == 1 and sigs != {"0"}
    label = "ROBUST " + res[0][4] if robust else ("all ns" if sigs == {"0"} else "within FT variability")
    return res, label


def main():
    a = sys.argv[1:]
    evs = [e for e in PICK if e != "irf_test"]  # irf only via "-- irf_test" (keeps the 5-dataset default output)
    if "--" in a:
        i = a.index("--")
        a, evs = a[:i], a[i + 1:]
    eroot, xroot, fgf, kroot, *r2roots = a
    import csv
    import json
    from collections import defaultdict
    fgall = json.load(open(fgf))
    rng = np.random.default_rng(0)
    for ev in evs:
        s3 = {r["stem"]: float(r["iou_code"]) for r in csv.DictReader(open(os.path.join(xroot, ev, "sam3_per_image.csv")))
              if r["variant"] == R2.TUNEVAR[ev]}
        e = defaultdict(dict)
        for r in csv.DictReader(open(os.path.join(eroot, ev, "e2e_per_image.csv"))):
            if r["set"] == "agree" and r["method"] == "A":
                e[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        fg = fgall[ev]
        r2p = [os.path.join(r, ev, "sam3ft_per_image.csv") for r in r2roots]
        single = [R2.load(p, f"FT_{SINGLE[ev][1]}") for p in r2p]
        print(f"== {ev}  single pick {SINGLE[ev]}")
        for k, (lr, md) in sorted(PICK[ev].items()):
            if lr == SINGLE[ev][0]:
                src = "R2 runs" + ("" if md == SINGLE[ev][1] else f" (mode {md})")
                runs = [R2.load(p, f"FT_{md}") for p in r2p]
            else:
                ps = [os.path.join(kroot, f"rep{i}", f"lr{lr}", ev, "sam3ft_per_image.csv") for i in range(3)]
                miss = [p for p in ps if not os.path.exists(p)]
                if miss:
                    print(f"  k={k:2d} pick {lr}_{md}: missing {len(miss)} kpick run(s), skipped")
                    continue
                src = "kpick reps"
                runs = [R2.load(p, f"FT_{md}") for p in ps]
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in R for R in runs + single)]
            if not seeds:
                print(f"  k={k:2d}: no common seeds, skipped")
                continue
            stems = sorted(set.intersection(*[set(e[(k, s)]) for s in seeds],
                                            *[set(R[(k, s)]) for R in runs + single for s in seeds]))
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}
            ours = np.array([np.mean([s3[st] if g[s] else e[(k, s)][st] for s in seeds]) for st in stems])
            res, label = compare(ours, runs, k, seeds, stems, rng)
            _, old = compare(ours, single, k, seeds, stems, rng)
            ft = " ".join(f"{r[0]:.3f}" for r in res)
            dd = "  ".join(f"{r[1]:+.4f}[{r[2]:+.4f},{r[3]:+.4f}]{'*' if r[4] != '0' else ''}" for r in res)
            print(f"  k={k:2d} pick {lr}_{md} ({src}) seeds={len(seeds)} n={len(stems)} ours={ours.mean():.3f} "
                  f"FT {ft} | ours−FT {dd} | {label}   [single-lr R2: {old}]")
        print()


if __name__ == "__main__":
    main()
