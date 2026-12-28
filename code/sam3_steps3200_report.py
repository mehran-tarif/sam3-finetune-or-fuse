"""Report of the 800/1600/3200-step comparison and of the step selection on tune (ANALYSIS_PLAN.md, row 19). numpy only.
Usage: sam3_steps3200_report.py <results> <out.json>   (reads <results>/<split>/steps3200.csv.gz)
The rows with part=tune are the images used to select the FT configuration: the first 100 tune images without the support images of the draw."""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

R, outp = sys.argv[1:3]
cfg = json.load(open(os.path.join(R, "config.json")))
FG = json.load(open(os.path.join(R, "support_fg.json")))
DS = {"RF": ("rf_valid", "rf_tune"), "GF": ("gf_test", "gf_val"), "PB": ("pb_val", "pb_tune"), "VA": ("va_test", "va_tune"),
      "CW": ("cw_test", "cw_tune"), "IRF": ("irf_test", "irf_tune")}
S, N = (0, 1, 2), (800, 1600, 3200)
V = defaultdict(dict)
for ev, _ in DS.values():
    for r in csv.DictReader(gzip.open(os.path.join(R, ev, "steps3200.csv.gz"), "rt")):
        V[r["part"], ev, r["method"], int(r["steps"]), int(r["k"]), int(r["seed"])][r["stem"]] = float(r["iou_code"])


def rd(path, keep):
    d = defaultdict(dict)
    for r in csv.DictReader(gzip.open(path, "rt")):
        if keep(r):
            d[int(r["k"]), int(r["seed"])][r["stem"]] = float(r["iou_code"])
    return d


def boot(x, B):
    return [float(q) for q in np.percentile(np.concatenate([x[b].mean(1) for b in np.array_split(B, 20)]), [2.5, 97.5])]


def label(L):
    g = {("+" if lo > 0 else "-" if hi < 0 else "0") for _, (lo, hi) in L}
    return "ns" if g == {"0"} else g.pop() if len(g) == 1 else "var"


out = {}
for ds, (ev, tr) in DS.items():
    ours = os.path.join(R, ev, "ours.csv.gz")
    REF = {"Fuse": rd(ours, lambda r: r["set"] == "agree" and r["method"] == "A"), "L": rd(ours, lambda r: r["method"] == "B_pix")}
    s3 = {r["stem"]: float(r["iou_code"]) for r in csv.DictReader(gzip.open(os.path.join(R, ev, "s3.csv.gz"), "rt"))
          if r.get("variant", cfg["TUNEVAR"][ev]) == cfg["TUNEVAR"][ev]}
    for k in sorted({q[0] for q in REF["Fuse"]} - {1}):
        stems = sorted(REF["Fuse"][k, 0])
        lr, md = cfg["PICK"][ev][str(k)]
        fn = (lambda i: f"ft_run{i}.csv.gz") if lr == cfg["SINGLE"][ev][0] else (lambda i: f"ft_kpick_lr{lr}_rep{i}.csv.gz")
        F = [rd(os.path.join(R, ev, fn(i)), lambda r: r["variant"] == "FT_" + md) for i in range(3)]
        F = [np.array([[x[k, s][t] for t in stems] for s in S]) for x in F]
        guard = [s for s in S if FG[ev][f"{k}_{s}"]["frac"] < 0.01]
        M = {}
        for m in ("L", "Fuse"):
            for n in N:
                q = [V.get(("eval", ev, m, n, k, s), {}) for s in S]
                if all(set(x) == set(stems) for x in q):
                    M[m, n] = np.array([[x[t] for t in stems] for x in q])
        ctl = {m: float(max(abs(M[m, 800][s] - np.array([REF[m][k, s][t] for t in stems])).max() for s in S)) for m in ("L", "Fuse") if (m, 800) in M}
        for (m, n) in M:
            if m == "Fuse" and guard:
                M[m, n][guard] = [s3[t] for t in stems]
        B = np.random.default_rng(0).integers(0, len(stems), (10000, len(stems)))
        tune = {}
        ref = [set(V.get(("tune", ev, "L", 800, k, s), {})) for s in S]
        for n in N:
            q = [V.get(("tune", ev, "L", n, k, s), {}) for s in S]
            if all(set(x) == t and len(x) > 0 for t, x in zip(ref, q)):
                tune[n] = float(np.mean([np.mean(list(x.values())) for x in q]))
        sel = min(tune, key=lambda n: (-round(tune[n], 10), n)) if len(tune) == 3 else None
        c = {"n": len(stems), "guard": guard, "control800": ctl, "ft": f"{lr}/{md}", "FT": float(np.mean(F)),
             "means": {f"{m}{n}": float(x.mean()) for (m, n), x in M.items()}, "diffs": {}, "vsFT": {}, "tune_iou": tune, "selected_steps": sel,
             "at_grid_edge": sel == N[-1], "complete": len(M) == 6 and len(tune) == 3}
        for m in ("L", "Fuse"):
            for a, b in ((1600, 800), (3200, 1600), (3200, 800)):
                if (m, a) in M and (m, b) in M:
                    D = M[m, a] - M[m, b]
                    c["diffs"][f"{m}{a}-{m}{b}"] = {"mean": float(D.mean()), "ci95": boot(D.mean(0), B), "per_draw": D.mean(1).round(4).tolist()}
            for n in N:
                if (m, n) in M:
                    q = [(float((M[m, n] - x).mean()), boot((M[m, n] - x).mean(0), B)) for x in F]
                    c["vsFT"][f"{m}{n}"] = {"mean": float(np.mean([z[0] for z in q])), "runs": q, "label": label(q)}
            if sel and (m, sel) in M:
                c["vsFT"][m + "_selected"] = c["vsFT"][f"{m}{sel}"]
        out[f"{ds}.{k}"] = c
        print(f"{ds:3s} k={k:2d} {'complete' if c['complete'] else 'INCOMPLETE'} ctl {ctl} FT {c['FT']:.3f}")
        print("    means " + " ".join(f"{a} {b:.3f}" for a, b in c["means"].items()))
        print("    tune L " + " ".join(f"{a}: {b:.4f}" for a, b in tune.items()) + f"  -> selected {sel}{' (grid edge)' if sel == N[-1] else ''}")
        for a, b in c["diffs"].items():
            print(f"    {a:18s} {b['mean']:+.4f} [{b['ci95'][0]:+.4f},{b['ci95'][1]:+.4f}] {b['per_draw']}")
        print("    vs FT: " + " | ".join(f"{a} {b['mean']:+.4f} {b['label']}" for a, b in c["vsFT"].items()))
json.dump(out, open(outp, "w"), indent=1)
