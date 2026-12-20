"""Wrap-up (PLAN 2026-12-19 11:50): (1) UB table, (2) R1 with per-k FT.
usage: python final_ub_r1b.py   (run from code/; data dirs are in ..)
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np

import r2_report as R2
import r3_report as R3
from h4_agree_reliability import spearman

B = ".."
EVS = ["cw_test", "rf_valid", "gf_test", "va_test", "pb_val"]
R2ROOTS = [f"{B}/sam3ftfuse", f"{B}/sam3ft_rep1", f"{B}/sam3ft_rep2"]


def ft_runs(ev, k):
    """per-k pick runs (3) for (ev,k), and the single-lr runs (3)."""
    lr, md = R3.PICK[ev][k]
    r2p = [os.path.join(r, ev, "sam3ft_per_image.csv") for r in R2ROOTS]
    single = [R2.load(p, f"FT_{R3.SINGLE[ev][1]}") for p in r2p]
    if lr == R3.SINGLE[ev][0]:
        runs = [R2.load(p, f"FT_{md}") for p in r2p]
    else:
        runs = [R2.load(os.path.join(B, "sam3ft_kpick", f"rep{i}", f"lr{lr}", ev, "sam3ft_per_image.csv"), f"FT_{md}")
                for i in range(3)]
    return runs, single, (lr, md) != R3.SINGLE[ev]


def main():
    fgall = json.load(open("support_fg.json"))
    rng = np.random.default_rng(0)
    cache = {}
    print("== (1) UB table: eval means; % of UB in brackets; ours−UB paired bootstrap")
    for ev in EVS:
        ub = defaultdict(list)
        for r in csv.DictReader(open(f"{B}/ub/{ev}/ub_per_image.csv")):
            ub[r["stem"]].append(float(r["iou_code"]))
        assert all(len(v) == 3 for v in ub.values())
        ub = {s: np.mean(v) for s, v in ub.items()}
        s3 = {r["stem"]: float(r["iou_code"]) for r in csv.DictReader(open(f"{B}/sam3/{ev}/sam3_per_image.csv"))
              if r["variant"] == R2.TUNEVAR[ev]}
        e = defaultdict(dict)
        for r in csv.DictReader(open(f"{B}/sam3e2e_full/{ev}/e2e_per_image.csv")):
            if r["set"] == "agree" and r["method"] == "A":
                e[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        fg = fgall[ev]
        U = np.mean(list(ub.values()))
        print(f" {ev}: UB {U:.3f} (n={len(ub)})")
        for k in sorted(R3.PICK[ev]):
            runs, single, chg = ft_runs(ev, k)
            cache[(ev, k)] = (runs, single, chg)
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in R for R in runs + single)]
            stems = sorted(set(ub) & set(s3) & set.intersection(*[set(e[(k, s)]) for s in seeds],
                                                                 *[set(R[(k, s)]) for R in runs + single for s in seeds]))
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}
            ours = np.array([np.mean([s3[t] if g[s] else e[(k, s)][t] for s in seeds]) for t in stems])
            ftk = np.mean([[np.mean([R[(k, s)][t] for s in seeds]) for t in stems] for R in runs], axis=0)
            fts = np.mean([[np.mean([R[(k, s)][t] for s in seeds]) for t in stems] for R in single], axis=0)
            ubv = np.array([ub[t] for t in stems])
            s3v = np.array([s3[t] for t in stems])
            d, lo, hi = R2.boot(ours - ubv, rng)
            pct = lambda x: f"{x.mean():.3f}({100 * x.mean() / ubv.mean():.0f}%)"
            print(f"   k={k:2d} n={len(stems)} ours {pct(ours)} FT_k {pct(ftk)} FT_1lr {pct(fts)} S3 {pct(s3v)} "
                  f"| ours−UB {d:+.4f}[{lo:+.4f},{hi:+.4f}]  FT_k−UB {ftk.mean() - ubv.mean():+.4f}")

    print("\n== (2) R1 with per-k FT (eval side only; CV side single-lr, rule picks unchanged)")
    units = []
    for ev in EVS:
        md = R2.MODE[ev]
        cv = defaultdict(lambda: defaultdict(list))
        for r in csv.DictReader(open(f"{B}/sam3supcv/{ev}/supcv_per_image.csv")):
            cv[(int(r["k"]), int(r["seed"]))][r["method"]].append(float(r["iou_code"]))
        e = defaultdict(dict)
        for r in csv.DictReader(open(f"{B}/sam3e2e_full/{ev}/e2e_per_image.csv")):
            if r["set"] == "agree" and r["method"] == "A":
                e[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        for (k, s) in sorted(cv):
            runs, single, changed = cache[(ev, k)]
            stems = sorted(e[(k, s)])
            assert set(stems) == set(single[0][(k, s)]) and set(stems) == set(runs[0][(k, s)]), (ev, k, s)
            c_ft, c_ou = np.mean(cv[(k, s)][f"FT_{md}"]), np.mean(cv[(k, s)]["A_agree"])
            ou = np.mean([e[(k, s)][t] for t in stems])
            f1 = np.mean([single[0][(k, s)][t] for t in stems])   # run0 = sam3ftfuse, as in R1
            fk = np.mean([runs[0][(k, s)][t] for t in stems])     # rep0 of the per-k pick (= run0 if unchanged)
            pick = "FT" if c_ft > c_ou else "ours"
            units.append(dict(ev=ev, k=k, s=s, changed=changed, cvd=c_ft - c_ou, ours=ou, f1=f1, fk=fk, pick=pick))

    def stats(fkey, tag):
        rule = [u[fkey] if u["pick"] == "FT" else u["ours"] for u in units]
        dft = [r - u[fkey] for r, u in zip(rule, units)]
        dou = [r - u["ours"] for r, u in zip(rule, units)]
        m1, l1, h1 = R2.boot(np.asarray(dft), rng)
        m2, l2, h2 = R2.boot(np.asarray(dou), rng)
        orc = [max(u[fkey], u["ours"]) for u in units]
        reg = np.mean(np.subtract(orc, rule))
        acc = np.mean([(u["pick"] == "FT") == (u[fkey] > u["ours"]) for u in units])
        rho = spearman(np.array([u["cvd"] for u in units]), np.array([u[fkey] - u["ours"] for u in units]))
        ok = l1 > -0.005 and l2 > -0.005 and (l1 > 0 or l2 > 0)
        print(f"  {tag}: n={len(units)} d_FT {m1:+.4f}[{l1:+.4f},{h1:+.4f}] d_ours {m2:+.4f}[{l2:+.4f},{h2:+.4f}] "
              f"regret {reg:.4f} (always-FT {np.mean(np.subtract(orc, [u[fkey] for u in units])):.4f}, always-ours "
              f"{np.mean(np.subtract(orc, [u['ours'] for u in units])):.4f}) sel.acc {acc:.3f} Spearman {rho:+.3f} criterion {ok}")
    stats("f1", "single-lr FT (original R1)")
    stats("fk", "per-k FT (R3)          ")
    print("  per changed (ev,k): FT_1lr FT_k ours | picks FT/n | rule−FT_1lr rule−FT_k")
    for ev in EVS:
        for k in sorted({u["k"] for u in units if u["ev"] == ev}):
            U = [u for u in units if u["ev"] == ev and u["k"] == k]
            if not U[0]["changed"]:
                continue
            m = lambda f: np.mean([u[f] for u in U])
            r1 = np.mean([u["f1"] if u["pick"] == "FT" else u["ours"] for u in U])
            rk = np.mean([u["fk"] if u["pick"] == "FT" else u["ours"] for u in U])
            print(f"   {ev:9s} k={k:2d} {m('f1'):.3f} {m('fk'):.3f} {m('ours'):.3f} | {sum(u['pick'] == 'FT' for u in U)}/{len(U)} "
                  f"| {r1 - m('f1'):+.4f} {rk - m('fk'):+.4f}")
    for ev in EVS:
        U = [u for u in units if u["ev"] == ev]
        for fkey in ("f1", "fk"):
            rule = [u[fkey] if u["pick"] == "FT" else u["ours"] for u in U]
            m1, l1, h1 = R2.boot(np.asarray([r - u[fkey] for r, u in zip(rule, U)]), rng)
            m2, l2, h2 = R2.boot(np.asarray([r - u["ours"] for r, u in zip(rule, U)]), rng)
            print(f"   per-dataset {ev:9s} {fkey}: d_FT {m1:+.4f}[{l1:+.4f},{h1:+.4f}] d_ours {m2:+.4f}[{l2:+.4f},{h2:+.4f}]")


if __name__ == "__main__":
    main()
