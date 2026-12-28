"""Comparison with the k labels only: FT configuration per target dataset and k from the tune scores of the other datasets (ANALYSIS_PLAN.md, row 21).
usage (from code/):
  python transfer_select.py scores <root of the run folders> ../results/analysis/transfer_picks.json   tune scores from the raw runs, then the picks
  python transfer_select.py check ../results                                                           picks again from the stored tune scores
Uses tune scores only: mean over seeds 0-2 of the mean IoU on the non-support tune images, ten configurations of the first grid. For a target
dataset and k: highest score averaged over the other datasets that have this k; ties -> smaller lr, then mode I. File: tune_scores
{eval split: {k: {"<lr>_<mode>": score}}} and picks {eval split: {k: {pick, score, second, second_score}}}."""
import csv
import json
import os
import sys
from collections import defaultdict
from statistics import mean

SP = {"rf_valid": "rf_tune", "gf_test": "gf_val", "pb_val": "pb_tune", "va_test": "va_tune", "cw_test": "cw_tune", "irf_test": "irf_tune"}
LRS = ["1e-6", "3e-6", "1e-5", "3e-5", "1e-4"]
CF = [f"{l}_{m}" for l in LRS for m in "IS"]


def scores(root):
    T = {}
    for ev, sp in SP.items():
        d = defaultdict(lambda: defaultdict(list))
        for run in ("sam3ft_sel", "sam3ft_sel_extra", "sam3ft_selk", "sam3ft_sel_irf"):
            p = os.path.join(root, run, sp, "sam3ft_per_image.csv")
            if not os.path.exists(p):
                continue
            for r in csv.DictReader(open(p)):
                v = r["variant"].replace("FT_", "FT@0.0001_") if run == "sam3ft_sel_extra" else r["variant"]
                if v.startswith("FT"):
                    lr, m = v[3:].split("_")
                    for l in LRS:
                        if float(l) == float(lr):
                            d[(int(r["k"]), f"{l}_{m}")][int(r["seed"])].append(float(r["iou_code"]))
        T[ev] = {}
        for k in (1, 5, 10, 20) + (() if ev in ("cw_test", "irf_test") else (50,)):
            n = {s: len(x) for s, x in d[(k, CF[0])].items()}
            assert sorted(n) == [0, 1, 2] and all({s: len(x) for s, x in d[(k, c)].items()} == n for c in CF), (ev, k)
            T[ev][str(k)] = {c: mean(mean(x) for x in d[(k, c)].values()) for c in CF}
    return T


def picks(T):
    out = {}
    for ev in T:
        out[ev] = {}
        for k in T[ev]:
            sc = {c: mean(T[o][k][c] for o in T if o != ev and k in T[o]) for c in CF}
            a, b = sorted(CF, key=lambda c: (-round(sc[c], 10), CF.index(c)))[:2]
            out[ev][k] = {"pick": a.split("_"), "score": sc[a], "second": b.split("_"), "second_score": sc[b]}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "scores":
        T = scores(sys.argv[2])
        json.dump({"tune_scores": T, "picks": picks(T)}, open(sys.argv[3], "w"), indent=1)
    else:
        J = json.load(open(os.path.join(sys.argv[2], "analysis", "transfer_picks.json")))
        assert picks(J["tune_scores"]) == J["picks"]
        print("picks reproduced from the stored tune scores")
