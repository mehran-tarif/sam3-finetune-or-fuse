"""Test-split comparison of our method (fusion A, agree variant; + post-hoc empty-support guard) with SAM3 adapted
by fine-tuning (FT) / prompt-tuning (PT). The FT/PT (lr, mode) per dataset is the one picked on TUNE data only
(mean IoU over k=5,10 x seeds 0-2, <=100 non-support tune images). Per-image seed-averaged, paired bootstrap.
usage: python sam3_adapt_test_analyze.py <ev> <e2e_full_root> <sam3_x_root> <support_fg.json> name=csv:variant ...
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

TUNEVAR = {"rf_valid": "S_flower_0.7", "pb_val": "S_leaves_0.5", "gf_test": "I_crop_0.6", "va_test": "S_crop_0.7", "cw_test": "I_plants_0.5"}


def boot(d, rng):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ev, eroot, xroot, fgf = sys.argv[1:5]
    fg = json.load(open(fgf))[ev]
    rng = np.random.default_rng(0)
    s3 = {}
    for r in csv.DictReader(open(os.path.join(xroot, ev, "sam3_per_image.csv"))):
        if r["variant"] == TUNEVAR[ev]:
            s3[r["stem"]] = float(r["iou_code"])
    e = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(eroot, ev, "e2e_per_image.csv"))):
        if r["set"] == "agree" and r["method"] == "A":
            e[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
    base = {}
    for a in sys.argv[5:]:
        name, rest = a.split("=", 1)
        f, var = rest.rsplit(":", 1)
        d = defaultdict(dict)
        for r in csv.DictReader(open(f)):
            if r["variant"] == var:
                d[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        base[name] = d
    print(f"== {ev}  baselines: " + ", ".join(a.split('=')[0] + '=' + a.rsplit(':', 1)[1] for a in sys.argv[5:]))
    for k in sorted({k for k, _ in e}):
        seeds = [s for s in range(5) if (k, s) in e and all((k, s) in b for b in base.values())]
        if not seeds:
            continue
        stems = sorted(set.intersection(*[set(e[(k, s)]) for s in seeds], *[set(b[(k, s)]) for b in base.values() for s in seeds]))
        g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}
        def per(fn):
            return np.array([np.mean([fn(s, st) for s in seeds]) for st in stems])
        ours = per(lambda s, st: s3[st] if g[s] else e[(k, s)][st])
        S3 = per(lambda s, st: s3[st])
        out = [f"k={k:2d} seeds={len(seeds)} n={len(stems)} ours={ours.mean():.3f} S3tune={S3.mean():.3f}"]
        for name, b in base.items():
            B = per(lambda s, st: b[(k, s)][st])
            d, lo, hi = boot(ours - B, rng)
            out.append(f"{name}={B.mean():.3f} ours-{name} {d:+.4f}[{lo:+.4f},{hi:+.4f}]{'*' if lo > 0 or hi < 0 else ''}")
        print("  " + "  ".join(out))


if __name__ == "__main__":
    main()
