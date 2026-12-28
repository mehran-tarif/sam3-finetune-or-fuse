"""Report of the step-count sensitivity with 1600 steps (ANALYSIS_PLAN.md, row 18). numpy only.
Usage: sam3_steps_report.py <results> <out.json> <number of draws, 5 or 3>   (reads <results>/<split>/steps1600.csv.gz)"""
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
DS = {"RF": "rf_valid", "GF": "gf_test", "PB": "pb_val", "VA": "va_test", "CW": "cw_test", "IRF": "irf_test"}
S = tuple(range(int(sys.argv[3])))


def rd(path, keep):
    d = defaultdict(dict)
    for r in csv.DictReader(gzip.open(path, "rt")):
        if keep(r):
            d[int(r["k"]), int(r["seed"])][r["stem"]] = float(r["iou_code"])
    return d


V = defaultdict(lambda: defaultdict(dict))
for ev in DS.values():
    for r in csv.DictReader(gzip.open(os.path.join(R, ev, "steps1600.csv.gz"), "rt")):
        V[ev, r["method"]][int(r["k"]), int(r["seed"])][r["stem"]] = float(r["iou_code"])


def boot(x, B):
    return [float(q) for q in np.percentile(np.concatenate([x[b].mean(1) for b in np.array_split(B, 20)]), [2.5, 97.5])]


def label(L):
    g = {("+" if lo > 0 else "-" if hi < 0 else "0") for _, (lo, hi) in L}
    return "ns" if g == {"0"} else g.pop() if len(g) == 1 else "var"


out = {}
for ds, ev in DS.items():
    ours = os.path.join(R, ev, "ours.csv.gz")
    A = rd(ours, lambda r: r["set"] == "agree" and r["method"] == "A")
    L = rd(ours, lambda r: r["method"] == "B_pix")
    s3 = {r["stem"]: float(r["iou_code"]) for r in csv.DictReader(gzip.open(os.path.join(R, ev, "s3.csv.gz"), "rt"))
          if r.get("variant", cfg["TUNEVAR"][ev]) == cfg["TUNEVAR"][ev]}
    for k in sorted({q[0] for q in A}):
        stems = sorted(A[k, 0])
        ctl = {}
        for n, ref in (("L800", lambda s, t: L[k, s][t]), ("Fuse800", lambda s, t: A[k, s][t]), ("ZS", lambda s, t: s3[t])):
            got = V[ev, n]
            ctl[n] = max(abs(got[k, s][t] - ref(s, t)) for s in S for t in stems) if all(set(got[k, s]) == set(stems) for s in S) else None
        lr, md = cfg["PICK"][ev][str(k)]
        f = (lambda i: f"ft_run{i}.csv.gz") if lr == cfg["SINGLE"][ev][0] else (lambda i: f"ft_kpick_lr{lr}_rep{i}.csv.gz")
        FT = [rd(os.path.join(R, ev, f(i)), lambda r: r["variant"] == "FT_" + md) for i in range(3)]
        mat = lambda d: np.array([[d[k, s][t] for t in stems] for s in S])
        M = {n: mat(V[ev, n]) for n in ("ZS", "L800", "Fuse800", "L1600", "Fuse1600", "Fuse1600old")
             if all(set(V[ev, n][k, s]) == set(stems) for s in S)}
        if "ZS" in M:   # comparisons use the stored rows behind the paper table; the map-based ZS is only a check
            c_zs = float(M["ZS"].mean())
        M["ZS"] = np.array([[s3[t] for t in stems]] * len(S))
        ctl["ZS_mean_diff"] = c_zs - float(M["ZS"].mean()) if ctl["ZS"] is not None else None
        F = [mat(x) for x in FT]
        guard = [s for s in S if FG[ev][f"{k}_{s}"]["frac"] < 0.01]   # empty-support rule of the paper
        for n in M:
            if n.startswith("Fuse"):
                M[n][guard] = M["ZS"][guard]
        B = np.random.default_rng(0).integers(0, len(stems), (10000, len(stems)))
        c = {"n": len(stems), "guard": guard, "control": ctl, "ft": f"{lr}/{md}", "ft_5draws": float(np.mean([[x[k, s][t] for s in range(5) for t in stems] for x in FT])),
             "means": {n: float(m.mean()) for n, m in M.items()} | {"FT": float(np.mean(F))}, "diffs": {}, "vsFT": {}}
        for a, b in (("L1600", "L800"), ("Fuse1600", "Fuse800"), ("Fuse1600old", "Fuse800"), ("Fuse1600", "L1600"), ("Fuse1600old", "L1600"),
                     ("Fuse800", "L800"), ("Fuse1600", "ZS"), ("Fuse1600old", "ZS"), ("L800", "ZS"), ("L1600", "ZS")):
            if a in M and b in M:
                D = M[a] - M[b]
                c["diffs"][f"{a}-{b}"] = {"mean": float(D.mean()), "ci95": boot(D.mean(0), B), "per_draw": D.mean(1).round(4).tolist()}
        for a in ("Fuse800", "Fuse1600", "Fuse1600old", "L800", "L1600"):
            if a in M:
                q = [(float((M[a] - x).mean()), boot((M[a] - x).mean(0), B)) for x in F]
                c["vsFT"][a] = {"mean": float(np.mean([z[0] for z in q])), "runs": q, "label": label(q)}
        c["complete"] = "Fuse1600" in M
        out[f"{ds}.{k}"] = c
        g = lambda n: f"{M[n].mean():.3f}" if n in M else "  -  "
        df = lambda n: "{:+.4f} [{:+.4f},{:+.4f}]".format(c["diffs"][n]["mean"], *c["diffs"][n]["ci95"]) if n in c["diffs"] else "-"
        lb = lambda n: f"{c['vsFT'][n]['mean']:+.4f} {c['vsFT'][n]['label']}" if n in c["vsFT"] else "-"
        print(f"{ds:3s} k={k:2d} n={len(stems)} ctl {ctl} ft {c['ft']} 5-draw FT {c['ft_5draws']:.4f}\n    " +
              " ".join(f"{n} {g(n)}" for n in ("ZS", "L800", "L1600", "Fuse800", "Fuse1600", "Fuse1600old")) + f" FT {c['means']['FT']:.3f}")
        for n in c["diffs"]:
            print(f"    {n:22s} {df(n)} {c['diffs'][n]['per_draw']}")
        print("    vs FT: " + " | ".join(f"{n} {lb(n)}" for n in c["vsFT"]))
json.dump(out, open(outp, "w"), indent=1)
