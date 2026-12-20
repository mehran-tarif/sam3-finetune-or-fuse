"""H2 phase 1 (pre-registered 2026-12-15 14:50 in PLAN_compag.md): does complementarity predict the fusion gain?
Unit = draw (dataset, k, seed), learner = SegFormer few-shot, EVAL split, fusion A with the agree variant (sam3e2e_full, set=agree).
  gain = mean IoU(A) - max(mean IoU(L = B_pix), mean IoU(SAM3 alone at the variant A used, from sam3_x/<eval>))
  gap  = |mean IoU(L) - mean IoU(S3)|   (label-based, analysis only)
  comp = 1 - agree of the selected variant (mean over the draw's non-support tune images; label-free)
Model: OLS gain ~ b0 + b1*comp + b2*gap ; prediction b1 > 0, b2 < 0.
Validation: leave-one-dataset-out; Spearman(predicted, actual) on held-out units pooled; CI cluster bootstrap over datasets 10k.
Supported if signs hold in the full fit AND the held-out Spearman CI excludes 0. Draw-bootstrap CI also reported.
usage: python h2_fusion_gain.py <sam3e2e_full_x> <sam3_x> <promptsel_full_x> <out.csv>
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

from h4_agree_reliability import spearman, KNOWN

EVS = ["rf_valid", "gf_test", "pb_val", "va_test", "cw_test"]


def ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return b


def main():
    eroot, xroot, psroot, out = sys.argv[1:5]
    rows = []
    for ev in EVS:
        A = defaultdict(dict)
        B = defaultdict(dict)
        var = {}
        for r in csv.DictReader(open(os.path.join(eroot, ev, "e2e_per_image.csv"))):
            d = (int(r["k"]), int(r["seed"]))
            if r["set"] == "agree" and r["method"] == "A":
                A[d][r["stem"]] = float(r["iou_code"])
                var.setdefault(d, r["variant"])
                assert var[d] == r["variant"]
            if r["method"] == "B_pix":
                B[d][r["stem"]] = float(r["iou_code"])
        s3 = defaultdict(dict)
        need = set(var.values())
        for r in csv.DictReader(open(os.path.join(xroot, ev, "sam3_per_image.csv"))):
            if r["variant"] in need:
                s3[r["variant"]][r["stem"]] = float(r["iou_code"])
        ag = defaultdict(lambda: defaultdict(list))
        for r in csv.DictReader(open(os.path.join(psroot, ev, "promptsel_scores.csv"))):
            if r["kind"] == "agree":
                ag[(int(r["k"]), int(r["seed"]))][r["variant"]].append(float(r["score"]))
        for d in sorted(A):
            stems = sorted(A[d])
            assert set(stems) == set(B[d])
            pick = max(sorted(ag[d]), key=lambda v: np.mean(ag[d][v]))
            assert pick == var[d], (ev, d, pick, var[d])
            a = np.mean([A[d][s] for s in stems])
            b = np.mean([B[d][s] for s in stems])
            s = np.mean([s3[var[d]][t] for t in stems])
            k, sd = d
            rows.append(dict(ev=ev, k=k, seed=sd, n=len(stems), variant=var[d], A=a, L=b, S3=s, gain=a - max(b, s),
                             gain_vs_L=a - b, gain_vs_S3=a - s, gap=abs(b - s), comp=1 - float(np.mean(ag[d][pick])),
                             known=int((ev, k, sd) in KNOWN)))
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("per-draw table ->", out)
    print("\n== per dataset x k (mean over seeds): A | L | S3(agree var) | gain vs best | comp | gap")
    for ev in EVS:
        for k in sorted({r["k"] for r in rows if r["ev"] == ev}):
            R = [r for r in rows if r["ev"] == ev and r["k"] == k]
            m = lambda f: np.mean([r[f] for r in R])
            print(f"  {ev:9s} k={k:2d} A={m('A'):.3f} L={m('L'):.3f} S3={m('S3'):.3f} gain={m('gain'):+.4f} "
                  f"(min {min(r['gain'] for r in R):+.4f}) comp={m('comp'):.3f} gap={m('gap'):.3f}")

    def run(name, sel):
        R = [r for r in rows if sel(r)]
        X = np.array([[r["comp"], r["gap"]] for r in R])
        y = np.array([r["gain"] for r in R])
        e = np.array([r["ev"] for r in R])
        b = ols(X, y)
        print(f"\n== H2 phase 1 [{name}] n={len(R)}  full fit: b0={b[0]:+.4f} b1(comp)={b[1]:+.4f} b2(gap)={b[2]:+.4f}")
        rng = np.random.default_rng(0)
        bb = []
        for _ in range(10000):
            pk = rng.choice(EVS, len(EVS))
            idx = np.concatenate([np.where(e == p)[0] for p in pk])
            bb.append(ols(X[idx], y[idx]))
        bb = np.array(bb)
        for j, nm in [(1, "b1(comp)"), (2, "b2(gap)")]:
            lo, hi = np.percentile(bb[:, j], [2.5, 97.5])
            print(f"  {nm} cluster-boot CI [{lo:+.4f},{hi:+.4f}]")
        print(f"  univariate Spearman: (comp,gain)={spearman(X[:, 0], y):+.3f}  (gap,gain)={spearman(X[:, 1], y):+.3f}")
        pred = np.empty(len(y))
        for ev in EVS:
            te = e == ev
            bt = ols(X[~te], y[~te])
            pred[te] = bt[0] + X[te] @ bt[1:]
            print(f"  LODO held-out {ev:9s}: Spearman(pred,gain)={spearman(pred[te], y[te]):+.3f}  "
                  f"MAE={np.abs(pred[te] - y[te]).mean():.4f}  coefs b1={bt[1]:+.4f} b2={bt[2]:+.4f}")
        rho = spearman(pred, y)
        cb, db = [], []
        for _ in range(10000):
            pk = rng.choice(EVS, len(EVS))
            idx = np.concatenate([np.where(e == p)[0] for p in pk])
            cb.append(spearman(pred[idx], y[idx]))
            ii = rng.integers(0, len(y), len(y))
            db.append(spearman(pred[ii], y[ii]))
        clo, chi = np.nanpercentile(cb, [2.5, 97.5])
        dlo, dhi = np.nanpercentile(db, [2.5, 97.5])
        print(f"  LODO pooled Spearman(pred,gain)={rho:+.3f} cluster-boot CI [{clo:+.3f},{chi:+.3f}] draw-boot CI [{dlo:+.3f},{dhi:+.3f}]")
        ok = b[1] > 0 and b[2] < 0 and clo > 0
        print(f"  criterion met: {ok}")

    run("all draws (pre-registered)", lambda r: True)
    run("excluding known cases (sensitivity)", lambda r: not r["known"])


if __name__ == "__main__":
    main()
