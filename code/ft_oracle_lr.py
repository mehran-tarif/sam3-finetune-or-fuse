"""FT-oracle-lr (POST-HOC stress test, registered 2026-12-17 18:10 in PLAN_compag.md before computing).
FT configs chosen ON EVAL (optimistically biased). Never used for decisions.
usage: python ft_oracle_lr.py <sam3e2e_full_root> <sam3_x_root> <support_fg.json> <ftgrid_root> [extra=<ev>:<csv>:<variant>:<name> ...] -- ev ...
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

from sam3_adapt_test_analyze import TUNEVAR, boot

PICK = {"rf_valid": "FT@0.0001_I", "gf_test": "FT@3e-06_I", "va_test": "FT@1e-05_I", "cw_test": "FT@0.0001_S"}


def main():
    a = sys.argv[1:]
    i = a.index("--")
    a, evs = a[:i], a[i + 1:]
    eroot, xroot, fgf, groot = a[:4]
    extras = [x.split("=", 1)[1].split(":") for x in a[4:] if x.startswith("extra=")]
    fgall = json.load(open(fgf))
    rng = np.random.default_rng(0)
    for ev in evs:
        fg = fgall[ev]
        cfg = defaultdict(lambda: defaultdict(dict))
        for r in csv.DictReader(open(os.path.join(groot, ev, "sam3ft_per_image.csv"))):
            if r["variant"].startswith("FT@"):
                cfg[r["variant"]][(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        for e_ev, path, var, name in extras:
            if e_ev == ev:
                for r in csv.DictReader(open(path)):
                    if r["variant"] == var:
                        cfg[name][(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        s3 = {}
        for r in csv.DictReader(open(os.path.join(xroot, ev, "sam3_per_image.csv"))):
            if r["variant"] == TUNEVAR[ev]:
                s3[r["stem"]] = float(r["iou_code"])
        e = defaultdict(dict)
        for r in csv.DictReader(open(os.path.join(eroot, ev, "e2e_per_image.csv"))):
            if r["set"] == "agree" and r["method"] == "A":
                e[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        names = sorted(cfg)
        print(f"== {ev}  configs: {', '.join(names)}  (tune pick {PICK[ev]})")
        for k in sorted({k for k, _ in e}):
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in cfg[n] for n in names)]
            if not seeds:
                continue
            stems = sorted(set.intersection(*[set(e[(k, s)]) for s in seeds],
                                            *[set(cfg[n][(k, s)]) for n in names for s in seeds]))
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}

            def per(fn):
                return np.array([np.mean([fn(s, st) for s in seeds]) for st in stems])
            ours = per(lambda s, st: s3[st] if g[s] else e[(k, s)][st])
            means = {n: np.mean([np.mean([cfg[n][(k, s)][t] for t in stems]) for s in seeds]) for n in names}
            best = max(names, key=lambda n: means[n])
            A = per(lambda s, st: cfg[best][(k, s)][st])
            bestd = {s: max(names, key=lambda n: np.mean([cfg[n][(k, s)][t] for t in stems])) for s in seeds}
            B = per(lambda s, st: cfg[bestd[s]][(k, s)][st])
            P = per(lambda s, st: cfg[PICK[ev]][(k, s)][st]) if PICK[ev] in names else None
            da, la, ha = boot(ours - A, rng)
            db, lb, hb = boot(ours - B, rng)
            pick_txt = f"tunepick {P.mean():.3f} (ours−pick {(ours - P).mean():+.4f})" if P is not None else "tunepick n/a"
            print(f"  k={k:2d} seeds={len(seeds)} ours={ours.mean():.3f} | {pick_txt} | oracle-k {best} {A.mean():.3f} "
                  f"ours−oracle-k {da:+.4f}[{la:+.4f},{ha:+.4f}]{'*' if la > 0 or ha < 0 else ''} | oracle-draw {B.mean():.3f} "
                  f"ours−oracle-draw {db:+.4f}[{lb:+.4f},{hb:+.4f}]{'*' if lb > 0 or hb < 0 else ''}")
            top = sorted(names, key=lambda n: -means[n])[:4]
            print("        top configs: " + ", ".join(f"{n} {means[n]:.3f}" for n in top))
        print()


def tune_curve(paths):
    m = defaultdict(list)
    for p in paths:
        for r in csv.DictReader(open(p)):
            if r["variant"].startswith("FT"):
                key = r["variant"] if "@" in r["variant"] else r["variant"].replace("FT_", "FT@1e-04_")
                m[key].append(float(r["iou_code"]))
    return {k: (np.mean(v), len(v)) for k, v in m.items()}


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        for k, (mu, n) in sorted(tune_curve(sys.argv[2:]).items(), key=lambda x: -x[1][0]):
            print(f"  {k:14s} {mu:.4f}  (n={n})")
    else:
        main()
