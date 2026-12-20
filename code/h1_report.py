"""Report H1 (error decomposition) and H2 phase 2 from h1_errdecomp.py output; pre-registered 2026-12-16 01:45 / 2026-12-15 14:50.
usage: python h1_report.py <h1_per_draw.csv> <sam3_x>
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

from h2_fusion_gain import ols, EVS
from h4_agree_reliability import spearman, KNOWN

LEARNERS = ["seg", "unet", "dlv3p"]


def boot_ci(x, rng, n=10000):
    x = np.asarray(x)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def main():
    path, xroot = sys.argv[1:3]
    R = list(csv.DictReader(open(path)))
    for r in R:
        for f in ["k", "seed", "n"]:
            r[f] = int(r[f])
        for f in ["A", "L", "S"]:
            r[f] = float(r[f])
        for f in ["nL", "nS", "nI", "nU", "nA", "nD", "nDok", "nAb", "viol", "npix", "nband"]:
            r[f] = int(float(r[f]))
        r["shared"] = r["nI"] / r["nA"] if r["nA"] else np.nan
        r["resolve"] = r["nDok"] / r["nD"] if r["nD"] else np.nan
        r["bnd"] = r["nAb"] / r["nA"] if r["nA"] else np.nan
        r["overlap"] = r["nI"] / r["nU"] if r["nU"] else np.nan
        r["known"] = int((r["ev"], r["k"], r["seed"]) in KNOWN)
    print(f"rows={len(R)}  identity violations total={sum(r['viol'] for r in R)}")
    rng = np.random.default_rng(0)

    # S3 alone from sam3_x (as in H2 phase 1)
    s3 = {}
    for ev in EVS:
        need = {r["variant"] for r in R if r["ev"] == ev}
        acc = defaultdict(list)
        for r in csv.DictReader(open(os.path.join(xroot, ev, "sam3_per_image.csv"))):
            if r["variant"] in need:
                acc[r["variant"]].append(float(r["iou_code"]))
        s3.update({(ev, v): (np.mean(x), len(x)) for v, x in acc.items()})
    dmax = 0
    for r in R:
        m, n = s3[(r["ev"], r["variant"])]
        assert n == r["n"], (r["ev"], r["variant"], n, r["n"])
        r["S3x"] = m
        dmax = max(dmax, abs(m - r["S"]))
        r["gain"] = r["A"] - max(r["L"], m)
        r["gap"] = abs(r["L"] - m)
    print(f"check: max |mean IoU S (dumped map) - S3 (sam3_x)| over draws = {dmax:.4f}")

    print("\n== H1 table: dataset x k x learner (mean over seeds; [min,max] over seeds)")
    print("   A | L | S3 | shared=|EL&ES|/|EA| | resolve=frac of disagreement A gets right | bnd=frac of EA in GT boundary band | overlap")
    for ev in EVS:
        for k in sorted({r["k"] for r in R if r["ev"] == ev}):
            for ln in LEARNERS:
                X = [r for r in R if r["ev"] == ev and r["k"] == k and r["learner"] == ln]
                if not X:
                    continue
                f = lambda q: (np.mean([r[q] for r in X]), min(r[q] for r in X), max(r[q] for r in X))
                sh, rs, bd, ov = f("shared"), f("resolve"), f("bnd"), f("overlap")
                print(f"  {ev:9s} k={k:2d} {ln:5s} A={f('A')[0]:.3f} L={f('L')[0]:.3f} S3={f('S3x')[0]:.3f} "
                      f"shared={sh[0]:.3f}[{sh[1]:.2f},{sh[2]:.2f}] resolve={rs[0]:.3f}[{rs[1]:.2f},{rs[2]:.2f}] "
                      f"bnd={bd[0]:.3f} overlap={ov[0]:.3f}")

    print("\n== P1: k>=5, seg learner: shared > 0.5 in every dataset? (mean over draws, draw-boot CI)")
    p1 = []
    for ev in EVS:
        x = [r["shared"] for r in R if r["ev"] == ev and r["k"] >= 5 and r["learner"] == "seg"]
        lo, hi = boot_ci(x, rng)
        p1.append(np.mean(x) > 0.5)
        print(f"  {ev:9s} n={len(x)} shared={np.mean(x):.3f} CI [{lo:.3f},{hi:.3f}] min={min(x):.3f}")
    cl = []
    seg5 = [r for r in R if r["k"] >= 5 and r["learner"] == "seg"]
    for _ in range(10000):
        pk = rng.choice(EVS, len(EVS))
        cl.append(np.mean([np.mean([r["shared"] for r in seg5 if r["ev"] == p]) for p in pk]))
    print(f"  pooled (dataset means) {np.mean([np.mean([r['shared'] for r in seg5 if r['ev'] == e]) for e in EVS]):.3f} "
          f"cluster CI [{np.percentile(cl, 2.5):.3f},{np.percentile(cl, 97.5):.3f}]  P1 met (point est., all 5): {all(p1)}")

    print("\n== P2: seg learner, resolve > 0.5 in every dataset x k cell except VegAnn k=1; VegAnn k=1 < 0.5")
    ok = True
    for ev in EVS:
        for k in sorted({r["k"] for r in R if r["ev"] == ev}):
            x = [r["resolve"] for r in R if r["ev"] == ev and r["k"] == k and r["learner"] == "seg"]
            m = np.mean(x)
            want_low = ev == "va_test" and k == 1
            good = (m < 0.5) if want_low else (m > 0.5)
            ok &= good
            print(f"  {ev:9s} k={k:2d} resolve={m:.3f} seeds[{min(x):.3f},{max(x):.3f}] expected {'<' if want_low else '>'}0.5 -> {good}")
    print(f"  P2 met: {ok}   (VegAnn k=1 part checks a POST-HOC interpretation)")

    print("\n== P3 (descriptive): bnd, seg learner, mean over seeds")
    for ev in EVS:
        ks = sorted({r["k"] for r in R if r["ev"] == ev})
        cells = [f"k{k}={np.mean([r['bnd'] for r in R if r['ev'] == ev and r['k'] == k and r['learner'] == 'seg']):.2f}" for k in ks]
        frac = np.mean([r["nband"] / r["npix"] for r in R if r["ev"] == ev and r["learner"] == "seg"])
        print(f"  {ev:9s} " + " ".join(cells) + f"   (band covers {frac:.3f} of valid pixels)")

    def h2(name, sel):
        X_ = [r for r in R if sel(r)]
        X = np.array([[r["overlap"], r["gap"]] for r in X_])
        y = np.array([r["gain"] for r in X_])
        e = np.array([r["ev"] for r in X_])
        b = ols(X, y)
        print(f"\n== H2 phase 2 [{name}] n={len(X_)}  full fit: b0={b[0]:+.4f} b1(overlap)={b[1]:+.4f} b2(gap)={b[2]:+.4f}")
        bb = []
        for _ in range(10000):
            pk = rng.choice(EVS, len(EVS))
            idx = np.concatenate([np.where(e == p)[0] for p in pk])
            bb.append(ols(X[idx], y[idx]))
        bb = np.array(bb)
        for j, nm in [(1, "b1(overlap)"), (2, "b2(gap)")]:
            lo, hi = np.percentile(bb[:, j], [2.5, 97.5])
            print(f"  {nm} cluster-boot CI [{lo:+.4f},{hi:+.4f}]")
        print(f"  univariate Spearman: (overlap,gain)={spearman(X[:, 0], y):+.3f}  (gap,gain)={spearman(X[:, 1], y):+.3f}")
        pred = np.empty(len(y))
        for ev in EVS:
            te = e == ev
            bt = ols(X[~te], y[~te])
            pred[te] = bt[0] + X[te] @ bt[1:]
            print(f"  LODO held-out {ev:9s}: Spearman={spearman(pred[te], y[te]):+.3f} MAE={np.abs(pred[te] - y[te]).mean():.4f} "
                  f"b1={bt[1]:+.4f} b2={bt[2]:+.4f}")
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
        print(f"  LODO pooled Spearman={rho:+.3f} cluster CI [{clo:+.3f},{chi:+.3f}] draw CI [{dlo:+.3f},{dhi:+.3f}]")
        print(f"  criterion met (b1<0, b2<0, cluster CI>0): {b[1] < 0 and b[2] < 0 and clo > 0}")

    h2("all learners, all draws (pre-registered)", lambda r: True)
    h2("all learners, excluding known cases (sensitivity)", lambda r: not r["known"])
    h2("seg only (comparable with phase 1)", lambda r: r["learner"] == "seg")


if __name__ == "__main__":
    main()
