"""R1-4way (POST-HOC, registered 2026-12-17 12:05 in PLAN_compag.md before computing): support-CV picks among
{FT, ours, FT+L, S3} (S3 = zero-shot SAM3 at the draw's agree variant). Descriptive only.
usage: python r1_4way.py <supcv_root> <sam3ftfuse_root> <sam3e2e_full_root> <sam3_x_root> <support_fg.json> [ev ...]
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

MODE = {"rf_valid": "I", "gf_test": "I", "pb_val": "S", "va_test": "I", "cw_test": "S"}
EVS = ["rf_valid", "gf_test", "pb_val", "va_test", "cw_test"]
ARMS = ["FT", "ours", "FT+L", "S3"]


def boot(x, rng, n=10000):
    x = np.asarray(x)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    sroot, froot, eroot, xroot, fgp = sys.argv[1:6]
    evs = sys.argv[6:] or EVS
    fg = json.load(open(fgp))
    rng = np.random.default_rng(0)
    units = []
    for ev in evs:
        p = os.path.join(sroot, ev, "supcv_per_image.csv")
        if not os.path.exists(p):
            print(f"{ev}: no supcv yet")
            continue
        md = MODE[ev]
        info = json.load(open(os.path.join(sroot, ev, "supcv_info.json")))
        cv = defaultdict(lambda: defaultdict(list))
        for r in csv.DictReader(open(p)):
            cv[(int(r["k"]), int(r["seed"]))][r["method"]].append(float(r["iou_code"]))
        ft = defaultdict(lambda: defaultdict(dict))
        for r in csv.DictReader(open(os.path.join(froot, ev, "sam3ft_per_image.csv"))):
            if r["variant"] in (f"FT_{md}", f"FT_{md}+seg"):
                ft[(int(r["k"]), int(r["seed"]))][r["variant"]][r["stem"]] = float(r["iou_code"])
        e2 = defaultdict(dict)
        e2var = defaultdict(set)
        for r in csv.DictReader(open(os.path.join(eroot, ev, "e2e_per_image.csv"))):
            if r["set"] == "agree" and r["method"] == "A":
                e2[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
                e2var[(int(r["k"]), int(r["seed"]))].add(r["variant"])
        need = {v["agree_variant"] for d, v in info.items() if (int(d.split("_")[0]), int(d.split("_")[1])) in cv}
        s3 = defaultdict(dict)
        for r in csv.DictReader(open(os.path.join(xroot, ev, "sam3_per_image.csv"))):
            if r["variant"] in need:
                s3[r["variant"]][r["stem"]] = float(r["iou_code"])
        for d in sorted(cv):
            k, s = d
            assert fg[ev][f"{k}_{s}"]["frac"] >= 0.01
            var = info[f"{k}_{s}"]["agree_variant"]
            assert e2var[d] == {var}, (ev, d, e2var[d], var)
            stems = sorted(e2[d])
            assert set(stems) == set(ft[d][f"FT_{md}"]) and set(stems) <= set(s3[var]), (ev, d)
            c = {"FT": np.mean(cv[d][f"FT_{md}"]), "ours": np.mean(cv[d]["A_agree"]),
                 "FT+L": np.mean(cv[d][f"FT_{md}+L"]), "S3": np.mean(cv[d]["S3_agree"])}
            e = {"FT": np.mean([ft[d][f"FT_{md}"][t] for t in stems]), "ours": np.mean([e2[d][t] for t in stems]),
                 "FT+L": np.mean([ft[d][f"FT_{md}+seg"][t] for t in stems]), "S3": np.mean([s3[var][t] for t in stems])}

            def pick(arms):
                return max(arms, key=lambda a: (c[a], -ARMS.index(a)))
            units.append(dict(ev=ev, k=k, s=s, c=c, e=e, p4=pick(ARMS), p2=pick(["FT", "ours"]),
                              pFS=pick(["FT", "S3"]), pOS=pick(["ours", "S3"]), best=max(ARMS, key=lambda a: e[a])))

    print("POST-HOC R1-4way (descriptive). eval means per dataset x k; picks counted over seeds")
    print(f"  {'ev':9s} {'k':>3s} | " + " ".join(f"{a:>6s}" for a in ARMS) + " | rule4 | picks4 | rule4−ours rule4−FT | oracle4")
    for ev in evs:
        for k in sorted({u["k"] for u in units if u["ev"] == ev}):
            U = [u for u in units if u["ev"] == ev and u["k"] == k]
            m = {a: np.mean([u["e"][a] for u in U]) for a in ARMS}
            r4 = np.mean([u["e"][u["p4"]] for u in U])
            pk = {a: sum(u["p4"] == a for u in U) for a in ARMS}
            o4 = np.mean([u["e"][u["best"]] for u in U])
            print(f"  {ev:9s} {k:3d} | " + " ".join(f"{m[a]:6.3f}" for a in ARMS) + f" | {r4:.3f} | "
                  + "/".join(str(pk[a]) for a in ARMS) + f" | {r4 - m['ours']:+.4f} {r4 - m['FT']:+.4f} | {o4:.3f}")
    print("  (picks order: FT/ours/FT+L/S3)")

    print(f"\n== POOLED (n={len(units)} draws, {sorted({u['ev'] for u in units})})")
    r4 = [u["e"][u["p4"]] for u in units]
    for a in ARMS:
        d, lo, hi = boot([x - u["e"][a] for x, u in zip(r4, units)], rng)
        print(f"  rule4 − {a:5s} {d:+.4f} [{lo:+.4f},{hi:+.4f}]")
    r2 = [u["e"][u["p2"]] for u in units]
    d, lo, hi = boot([a - b for a, b in zip(r4, r2)], rng)
    print(f"  rule4 − rule2(R1) {d:+.4f} [{lo:+.4f},{hi:+.4f}]")
    o4 = [u["e"][u["best"]] for u in units]
    print(f"  regret4 {np.mean(np.subtract(o4, r4)):.4f}; regret of always-arm: "
          + ", ".join(f"{a} {np.mean([u['e'][u['best']] - u['e'][a] for u in units]):.4f}" for a in ARMS))
    print(f"  picks4: " + ", ".join(f"{a} {sum(u['p4'] == a for u in units)}" for a in ARMS)
          + f"; oracle4 best: " + ", ".join(f"{a} {sum(u['best'] == a for u in units)}" for a in ARMS))
    S = [u for u in units if u["p4"] == "S3"]
    if S:
        print(f"  S3 picked {len(S)}x: S3 was oracle-best {sum(u['best'] == 'S3' for u in S)}x; "
              f"mean eval S3 − ours {np.mean([u['e']['S3'] - u['e']['ours'] for u in S]):+.4f}, "
              f"S3 − FT {np.mean([u['e']['S3'] - u['e']['FT'] for u in S]):+.4f}; draws "
              + ", ".join(f"{u['ev'][:2]}{u['k']}s{u['s']}" for u in S))
    print("\n== sensitivity (descriptive): 2-way rules")
    for nm, key, arms in [("{FT,S3}", "pFS", ["FT", "S3"]), ("{ours,S3}", "pOS", ["ours", "S3"])]:
        r = [u["e"][u[key]] for u in units]
        o = [max(u["e"][a] for a in arms) for u in units]
        print(f"  {nm:10s} mean {np.mean(r):.4f} regret {np.mean(np.subtract(o, r)):.4f} picks S3 {sum(u[key] == 'S3' for u in units)}")


if __name__ == "__main__":
    main()
