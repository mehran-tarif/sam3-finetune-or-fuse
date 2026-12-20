"""R1 report (pre-registered 2026-12-16 03:20 in PLAN_compag.md): support-only rule "FT if CV_FT > CV_ours else ours".
usage: python r1_report.py <supcv_root> <sam3ftfuse_root> <sam3e2e_full_root> <support_fg.json> [ev ...]
Eval values: FT = sam3ftfuse FT_<mode> rows; ours = e2e A rows (set=agree) — the empty-support guard never fires at k>=5
(asserted from support_fg.json). FT+L = sam3ftfuse FT_<mode>+seg (secondary).
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

from h4_agree_reliability import spearman

MODE = {"rf_valid": "I", "gf_test": "I", "pb_val": "S", "va_test": "I", "cw_test": "S"}
EVS = ["rf_valid", "gf_test", "pb_val", "va_test", "cw_test"]


def per_draw(path, key, val, filt):
    d = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(path)):
        if filt(r):
            d[(int(r["k"]), int(r["seed"]))][key(r)][r["stem"]] = float(r[val])
    return d


def main():
    sroot, froot, eroot, fgp = sys.argv[1:5]
    evs = sys.argv[5:] or EVS
    fg = json.load(open(fgp))
    units = []
    for ev in evs:
        p = os.path.join(sroot, ev, "supcv_per_image.csv")
        if not os.path.exists(p):
            print(f"{ev}: no supcv yet")
            continue
        md = MODE[ev]
        cv = per_draw(p, lambda r: r["method"], "iou_code", lambda r: True)
        ft = per_draw(os.path.join(froot, ev, "sam3ft_per_image.csv"), lambda r: r["variant"], "iou_code",
                      lambda r: r["variant"] in (f"FT_{md}", f"FT_{md}+seg"))
        e2 = per_draw(os.path.join(eroot, ev, "e2e_per_image.csv"), lambda r: "A", "iou_code",
                      lambda r: r["set"] == "agree" and r["method"] == "A")
        for d in sorted(cv):
            k, s = d
            assert fg[ev][f"{k}_{s}"]["frac"] >= 0.01, "guard would fire"
            stems = sorted(e2[d]["A"])
            assert set(stems) == set(ft[d][f"FT_{md}"]), (ev, d)
            c = {m: np.mean(list(v.values())) for m, v in cv[d].items()}
            ev_ft = np.array([ft[d][f"FT_{md}"][t] for t in stems])
            ev_ours = np.array([e2[d]["A"][t] for t in stems])
            ev_ftl = np.array([ft[d][f"FT_{md}+seg"][t] for t in stems])
            pick = "FT" if c[f"FT_{md}"] > c["A_agree"] else "ours"
            pick_t = "FT" if c[f"FT_{md}"] > c["A_tune"] else "ours"
            three = max([("FT", c[f"FT_{md}"]), ("ours", c["A_agree"]), ("FT+L", c[f"FT_{md}+L"])], key=lambda x: x[1])[0]
            evm = {"FT": ev_ft.mean(), "ours": ev_ours.mean(), "FT+L": ev_ftl.mean()}
            units.append(dict(ev=ev, k=k, seed=s, cv_ft=c[f"FT_{md}"], cv_ours=c["A_agree"], cv_ftl=c[f"FT_{md}+L"],
                              cv_L=c["L"], cv_S3=c["S3_agree"], ev_ft=evm["FT"], ev_ours=evm["ours"], ev_ftl=evm["FT+L"],
                              pick=pick, rule=evm[pick], rule_tunevar=evm[pick_t], rule3=evm[three], pick3=three,
                              oracle=max(evm["FT"], evm["ours"]), oracle3=max(evm.values())))
    if not units:
        return
    rng = np.random.default_rng(0)

    def boot(x, n=10000):
        x = np.asarray(x)
        m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
        return np.percentile(m, [2.5, 97.5])

    print("\n== per dataset x k: mean over seeds")
    print("   CV_FT CV_ours | eval FT ours | picks(FT/n) | rule  d_FT d_ours regret | sel.acc")
    for ev in evs:
        for k in sorted({u["k"] for u in units if u["ev"] == ev}):
            U = [u for u in units if u["ev"] == ev and u["k"] == k]
            m = lambda f: np.mean([u[f] for u in U])
            acc = np.mean([(u["pick"] == "FT") == (u["ev_ft"] > u["ev_ours"]) for u in U])
            print(f"  {ev:9s} k={k:2d} {m('cv_ft'):.3f} {m('cv_ours'):.3f} | {m('ev_ft'):.3f} {m('ev_ours'):.3f} | "
                  f"{sum(u['pick'] == 'FT' for u in U)}/{len(U)} | {m('rule'):.3f} {m('rule') - m('ev_ft'):+.4f} "
                  f"{m('rule') - m('ev_ours'):+.4f} {m('oracle') - m('rule'):.4f} | {acc:.2f}")
    dft = [u["rule"] - u["ev_ft"] for u in units]
    dou = [u["rule"] - u["ev_ours"] for u in units]
    reg = [u["oracle"] - u["rule"] for u in units]
    lo1, hi1 = boot(dft)
    lo2, hi2 = boot(dou)
    print(f"\n== PRIMARY (n={len(units)} draws, datasets {sorted({u['ev'] for u in units})})")
    print(f"  mean d_FT   = {np.mean(dft):+.4f}  CI [{lo1:+.4f},{hi1:+.4f}]")
    print(f"  mean d_ours = {np.mean(dou):+.4f}  CI [{lo2:+.4f},{hi2:+.4f}]")
    print(f"  mean regret = {np.mean(reg):.4f}   (always-FT regret {np.mean([u['oracle'] - u['ev_ft'] for u in units]):.4f},"
          f" always-ours regret {np.mean([u['oracle'] - u['ev_ours'] for u in units]):.4f})")
    acc = np.mean([(u["pick"] == "FT") == (u["ev_ft"] > u["ev_ours"]) for u in units])
    rho = spearman(np.array([u["cv_ft"] - u["cv_ours"] for u in units]), np.array([u["ev_ft"] - u["ev_ours"] for u in units]))
    print(f"  selection accuracy {acc:.3f}; Spearman(CV diff, eval diff) {rho:+.3f}")
    ok = lo1 > -0.005 and lo2 > -0.005 and (lo1 > 0 or lo2 > 0)
    print(f"  criterion (non-inferior to both, CI lo > -0.005, and one CI > 0): {ok}")
    evs_in = sorted({u["ev"] for u in units})
    if len(evs_in) > 1:
        cb1, cb2 = [], []
        for _ in range(10000):
            pk = rng.choice(evs_in, len(evs_in))
            sel = [u for p in pk for u in units if u["ev"] == p]
            cb1.append(np.mean([u["rule"] - u["ev_ft"] for u in sel]))
            cb2.append(np.mean([u["rule"] - u["ev_ours"] for u in sel]))
        print(f"  dataset-cluster CI: d_FT [{np.percentile(cb1, 2.5):+.4f},{np.percentile(cb1, 97.5):+.4f}] "
              f"d_ours [{np.percentile(cb2, 2.5):+.4f},{np.percentile(cb2, 97.5):+.4f}] ({len(evs_in)} clusters: descriptive)")
    print(f"\n== sensitivity: CV with tune variant: d_FT {np.mean([u['rule_tunevar'] - u['ev_ft'] for u in units]):+.4f} "
          f"d_ours {np.mean([u['rule_tunevar'] - u['ev_ours'] for u in units]):+.4f}")
    print(f"== secondary 3-way {{FT, ours, FT+L}}: rule3 − FT {np.mean([u['rule3'] - u['ev_ft'] for u in units]):+.4f}, "
          f"− ours {np.mean([u['rule3'] - u['ev_ours'] for u in units]):+.4f}, − FT+L {np.mean([u['rule3'] - u['ev_ftl'] for u in units]):+.4f}, "
          f"regret3 {np.mean([u['oracle3'] - u['rule3'] for u in units]):.4f}; picks "
          f"{ {p: sum(u['pick3'] == p for u in units) for p in ('FT', 'ours', 'FT+L')} }")
    print(f"== CV vs eval (descriptive): mean CV−eval  FT {np.mean([u['cv_ft'] - u['ev_ft'] for u in units]):+.4f}  "
          f"ours {np.mean([u['cv_ours'] - u['ev_ours'] for u in units]):+.4f}")


if __name__ == "__main__":
    main()
