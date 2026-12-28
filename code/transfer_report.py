"""Comparison with the k labels only (ANALYSIS_PLAN.md, row 21; no GPU). Same bootstrap as make_numbers.py.
usage (from code/): python transfer_report.py ../results <out_dir>   writes <out_dir>/reports/transfer.json
FT runs, in this order: the runs of the main protocol with the picked learning rate, the run of the eval grid (ftgrid), or the run made
for this comparison (ft_transfer_lr<lr>.csv.gz). The reported sign uses the first run; further stored runs are listed in sig_runs."""
import json, os, sys
import numpy as np
R, OUT = sys.argv[1:3]
from make_numbers import Data, boot, r3, TABLE_ORDER, SHORT
D = Data(R); C = D.cfg
P = json.load(open(os.path.join(R, "analysis/transfer_picks.json")))["picks"]
main = r3(D, ["cw_test", "rf_valid", "gf_test", "va_test", "pb_val"]); main.update(r3(D, ["irf_test"]))
SG = {"ROBUST +": "+", "ROBUST -": "-", "all ns": "ns", "within FT variability": "var"}
sig = lambda b: "+" if b[1] > 0 else "-" if b[2] < 0 else "0"


def stored(ev, k, lr, m):
    q = lambda R: all((k, s) in R for s in range(5))
    if lr == C["SINGLE"][ev][0]:
        return [D.ft(ev, f"ft_run{i}.csv.gz", f"FT_{m}") for i in range(3)]
    if os.path.exists(D.p(ev, f"ft_kpick_lr{lr}_rep0.csv.gz")):
        R = [D.ft(ev, f"ft_kpick_lr{lr}_rep{i}.csv.gz", f"FT_{m}") for i in range(3)]
        if all(map(q, R)):
            return R
    if os.path.exists(D.p(ev, "ftgrid.csv.gz")):
        R = D.ft(ev, "ftgrid.csv.gz", f"FT@{float(lr):g}_{m}")
        if q(R):
            return [R]
    if os.path.exists(D.p(ev, f"ft_transfer_lr{lr}.csv.gz")):
        R = D.ft(ev, f"ft_transfer_lr{lr}.csv.gz", f"FT_{m}")
        if q(R):
            return [R]
    return None


out = {}
for ev in TABLE_ORDER:
    e, s3, fg = D.e2e(ev, "agree", "A"), D.s3(ev), D.fg[ev]
    for k in sorted(map(int, P[ev])):
        lr, m = P[ev][str(k)]["pick"]
        R = stored(ev, k, lr, m)
        if R is None:
            print(f"{SHORT[ev]:3s} k={k:2d} {lr}_{m} no run yet"); continue
        st = sorted(e[(k, 0)]); S = range(5)
        for s in S:
            assert set(e[(k, s)]) == set(st) and all(set(r[(k, s)]) == set(st) for r in R)
        per = lambda X: np.array([np.mean([X[(k, s)][t] for s in S]) for t in st])
        g = {s: fg[f"{k}_{s}"]["frac"] < .01 for s in S}
        F0, F1 = per(e), np.array([np.mean([s3[t] if g[s] else e[(k, s)][t] for s in S]) for t in st])
        M = per(D.ft_runs(ev, k)[0][0]); X = [per(r) for r in R]
        b = lambda d: [float(x) for x in boot(d, np.random.default_rng(0))]
        r = {"pick": [lr, m], "main_pick": C["PICK"][ev][str(k)], "n": len(st), "guard_draws": sum(g.values()),
             "fuse": F0.mean(), "fuse_guard": F1.mean(), "ft": X[0].mean(), "ft_main_run1": M.mean(),
             "strict": b(F0 - X[0]), "strict_guard": b(F1 - X[0]), "main_run1": b(F1 - M), "noguard_main_run1": b(F0 - M),
             "ft_fixed_minus_main": b(X[0] - M), "runs": [b(F0 - x) for x in X], "main_label3": SG[main[(ev, k)]["label"]],
             "draws_pos": int(sum(np.mean([e[(k, s)][t] - R[0][(k, s)][t] for t in st]) > 0 for s in S))}
        r = {a: (float(v) if isinstance(v, np.floating) else v) for a, v in r.items()}
        for a in ("strict", "strict_guard", "main_run1", "noguard_main_run1", "ft_fixed_minus_main"):
            r["sig_" + a] = sig(r[a])
        r["sig_runs"] = [sig(x) for x in r["runs"]]
        out[f"{SHORT[ev]}.{k}"] = r
        f = lambda x: f"{x[0]:+.4f}[{x[1]:+.4f},{x[2]:+.4f}]{sig(x)}"
        print(f"{SHORT[ev]:3s} k={k:2d} {lr}_{m} Fuse {r['fuse']:.3f} FT {r['ft']:.3f} strict {f(r['strict'])} | guard {f(r['strict_guard'])} | main run1 {f(r['main_run1'])} label {r['main_label3']:3s}"
              f" | FTfixed-FTmain {f(r['ft_fixed_minus_main'])} | runs {''.join(r['sig_runs'])}")
c = lambda a: {x: sum(r[a] == x for r in out.values()) for x in "+-0"}
Z = {"cells": len(out), **{a: c("sig_" + a) for a in ("strict", "strict_guard", "main_run1", "noguard_main_run1", "ft_fixed_minus_main")},
     "changed_vs_main_run1": [f"{q} {r['sig_main_run1']}>{r['sig_strict']}" for q, r in out.items() if r["sig_main_run1"] != r["sig_strict"]],
     "changed_by_ft_only": [q for q, r in out.items() if r["sig_main_run1"] != r["sig_strict_guard"]],
     "changed_by_guard_only": [q for q, r in out.items() if r["sig_main_run1"] != r["sig_noguard_main_run1"]],
     "mean": {a: float(np.mean([r[a][0] for r in out.values()])) for a in ("strict", "strict_guard", "main_run1", "ft_fixed_minus_main")},
     "mean_k5plus": {a: float(np.mean([r[a][0] for q, r in out.items() if not q.endswith(".1")])) for a in ("strict", "main_run1", "ft_fixed_minus_main")}}
os.makedirs(os.path.join(OUT, "reports"), exist_ok=True)
json.dump({"cells": out, "summary": Z}, open(os.path.join(OUT, "reports/transfer.json"), "w"), indent=1)
print(json.dumps(Z, indent=1))
