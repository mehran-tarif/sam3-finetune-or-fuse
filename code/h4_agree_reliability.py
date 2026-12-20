"""H4 (pre-registered 2026-12-15 14:50 in PLAN_compag.md): when is the label-free 'agree' SAM3 variant selection reliable?
Unit = draw (dataset, k, seed). Images = the non-support tune images scored by sam3promptsel_full (kind=agree).
  agree_v = mean agree score of variant v; true_v = mean IoU(s_v>.5, GT) on the same images (sam3_x/<tune>/sam3_per_image.csv)
  o1 = Kendall tau-b(agree_v, true_v) across variants; o2 regret = max true_v - true_{pick}, pick = argmax agree (ties: first
  in sorted variant order, as in sam3_e2e.py)
  q_L = mean IoU(p>.5, GT) of the SegFormer learner on the same images (sam3safe B rows); fg_sup from support_fg.json.
Test: Spearman(q_L, regret) per dataset and pooled; pooled CI: cluster bootstrap over datasets (10k) + draw bootstrap (10k).
Supported if within-dataset Spearman < 0 in >=4/5 datasets AND pooled cluster-bootstrap CI excludes 0.
Analysis only: labels are used to analyse, never to select.
usage: python h4_agree_reliability.py <promptsel_full_x> <sam3_x> <sam3safe_x> <support_fg.json> <out.csv>
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

TUNE = {"rf_valid": "rf_tune", "gf_test": "gf_val", "pb_val": "pb_tune", "va_test": "va_tune", "cw_test": "cw_tune"}
KNOWN = {("gf_test", 1, 1), ("gf_test", 1, 3), ("pb_val", 1, 1)} | {("va_test", 1, s) for s in range(5)}


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def kendall_b(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    da = np.sign(a[:, None] - a[None, :])
    db = np.sign(b[:, None] - b[None, :])
    iu = np.triu_indices(len(a), 1)
    da, db = da[iu], db[iu]
    n0 = len(da)
    t1, t2 = (da == 0).sum(), (db == 0).sum()
    den = np.sqrt((n0 - t1) * (n0 - t2))
    return float((da * db).sum() / den) if den > 0 else np.nan


def main():
    psroot, xroot, sroot, fgf, out = sys.argv[1:6]
    fg = json.load(open(fgf))
    rows = []
    for ev, tu in TUNE.items():
        agree = defaultdict(lambda: defaultdict(list))
        imgs = defaultdict(set)
        for r in csv.DictReader(open(os.path.join(psroot, ev, "promptsel_scores.csv"))):
            if r["kind"] == "agree":
                d = (int(r["k"]), int(r["seed"]))
                agree[d][r["variant"]].append(float(r["score"]))
                imgs[d].add(r["stem"])
        tv = defaultdict(dict)
        for r in csv.DictReader(open(os.path.join(xroot, tu, "sam3_per_image.csv"))):
            tv[r["variant"]][r["stem"]] = float(r["iou_code"])
        ql = defaultdict(list)
        for r in csv.DictReader(open(os.path.join(sroot, tu, "safe_tune_per_image.csv"))):
            if r["method"] == "B":
                ql[(int(r["k"]), int(r["seed"]))].append(float(r["iou_code"]))
        for d, sc in sorted(agree.items()):
            vs = sorted(sc)
            ag = np.array([np.mean(sc[v]) for v in vs])
            for v in vs:
                assert len(sc[v]) == len(imgs[d])
            tr = np.array([np.mean([tv[v][s] for s in imgs[d]]) for v in vs])
            pick = max(vs, key=lambda v: np.mean(sc[v]))
            ip = vs.index(pick)
            k, s = d
            f = fg[ev][f"{k}_{s}"]["frac"]
            rows.append(dict(ev=ev, k=k, seed=s, n_img=len(imgs[d]), n_var=len(vs), pick=pick, best=vs[int(tr.argmax())],
                             tau=kendall_b(ag, tr), regret=float(tr.max() - tr[ip]), true_pick=float(tr[ip]),
                             true_best=float(tr.max()), agree_pick=float(ag[ip]), q_L=float(np.mean(ql[d])),
                             fg_sup=f, known=int((ev, k, s) in KNOWN)))
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    evs = list(TUNE)
    print("per-draw table ->", out)
    print("\n== per dataset x k (mean over seeds): tau | regret | q_L")
    for ev in evs:
        for k in sorted({r["k"] for r in rows if r["ev"] == ev}):
            R = [r for r in rows if r["ev"] == ev and r["k"] == k]
            print(f"  {ev:9s} k={k:2d} tau={np.mean([r['tau'] for r in R]):+.3f} regret={np.mean([r['regret'] for r in R]):.4f} "
                  f"(max {max(r['regret'] for r in R):.4f}) q_L={np.mean([r['q_L'] for r in R]):.3f}")

    def test(name, sel):
        R = [r for r in rows if sel(r)]
        print(f"\n== H4 test [{name}]  n_draws={len(R)}")
        neg = 0
        per = {}
        for ev in evs:
            Re = [r for r in R if r["ev"] == ev]
            rho = spearman([r["q_L"] for r in Re], [r["regret"] for r in Re])
            rt = spearman([r["q_L"] for r in Re], [r["tau"] for r in Re])
            per[ev] = rho
            neg += int(rho < 0) if not np.isnan(rho) else 0
            print(f"  {ev:9s} n={len(Re):2d} Spearman(q_L,regret)={rho:+.3f}  Spearman(q_L,tau)={rt:+.3f}")
        q = np.array([r["q_L"] for r in R])
        g = np.array([r["regret"] for r in R])
        t = np.array([r["tau"] for r in R])
        e = np.array([r["ev"] for r in R])
        rho = spearman(q, g)
        rng = np.random.default_rng(0)
        cb, db = [], []
        for _ in range(10000):
            pick = rng.choice(evs, len(evs))
            idx = np.concatenate([np.where(e == p)[0] for p in pick])
            cb.append(spearman(q[idx], g[idx]))
            ii = rng.integers(0, len(R), len(R))
            db.append(spearman(q[ii], g[ii]))
        cb, db = np.array(cb), np.array(db)
        clo, chi = np.nanpercentile(cb, [2.5, 97.5])
        dlo, dhi = np.nanpercentile(db, [2.5, 97.5])
        print(f"  pooled Spearman(q_L,regret)={rho:+.3f}  cluster-boot CI [{clo:+.3f},{chi:+.3f}]  draw-boot CI [{dlo:+.3f},{dhi:+.3f}]")
        print(f"  pooled Spearman(q_L,tau)={spearman(q, t):+.3f}")
        sup = neg >= 4 and chi < 0
        print(f"  datasets with negative rho: {neg}/5 ; criterion met: {sup}")

    test("all draws (pre-registered)", lambda r: True)
    test("excluding known cases (sensitivity)", lambda r: not r["known"])
    print("\n== known cases (not evidence):")
    for r in rows:
        if r["known"]:
            rk = sum(x["regret"] > r["regret"] for x in rows if x["ev"] == r["ev"]) + 1
            print(f"  {r['ev']} k={r['k']} s={r['seed']} fg_sup={r['fg_sup']:.4f} q_L={r['q_L']:.3f} agree_pick={r['agree_pick']:.3f} "
                  f"pick={r['pick']} regret={r['regret']:.4f} (rank {rk}/{sum(x['ev'] == r['ev'] for x in rows)} in dataset)")


if __name__ == "__main__":
    main()
