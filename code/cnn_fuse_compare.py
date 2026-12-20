"""CNN learner + SAM3 fusion (A, agree variant) vs the CNN alone (B_pix), vs SegFormer+SAM3 (A, agree, sam3e2e_full) and
optionally vs FT-SAM3 (tune-picked). Per-image seed-averaged over seeds common to all, paired bootstrap 10k.
usage: python cnn_fuse_compare.py <ev> <cnn_e2e_root> <seg_e2e_root> [FT=csv:variant]
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np


def load_e2e(root, ev):
    A, B = defaultdict(dict), defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(root, ev, "e2e_per_image.csv"))):
        d = (int(r["k"]), int(r["seed"]))
        if r["set"] == "agree" and r["method"] == "A":
            A[d][r["stem"]] = float(r["iou_code"])
        if r["method"] == "B_pix":
            B[d][r["stem"]] = float(r["iou_code"])
    return A, B


def boot(x, rng):
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{x.mean():+.4f}[{lo:+.4f},{hi:+.4f}]{'*' if lo > 0 or hi < 0 else ''}"


def main():
    ev, croot, sroot = sys.argv[1:4]
    A, B = load_e2e(croot, ev)
    SA, _ = load_e2e(sroot, ev)
    ft = None
    if len(sys.argv) > 4:
        f, var = sys.argv[4].split("=", 1)[1].rsplit(":", 1)
        ft = defaultdict(dict)
        for r in csv.DictReader(open(f)):
            if r["variant"] == var:
                ft[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
    rng = np.random.default_rng(0)
    print(f"== {ev} learner={os.path.basename(croot.rstrip('/'))}")
    for k in sorted({k for k, _ in A}):
        srcs = [A, B, SA] + ([ft] if ft is not None else [])
        seeds = [s for s in range(5) if all((k, s) in m for m in srcs)]
        if not seeds:
            continue
        stems = sorted(set.intersection(*[set(m[(k, s)]) for m in srcs for s in seeds]))
        per = lambda m: np.array([np.mean([m[(k, s)][t] for s in seeds]) for t in stems])
        a, b, sa = per(A), per(B), per(SA)
        line = f"  k={k:2d} seeds={len(seeds)} n={len(stems)} CNN+S3={a.mean():.3f} CNN={b.mean():.3f} Seg+S3={sa.mean():.3f}  vsCNN {boot(a - b, rng)}  vsSeg+S3 {boot(a - sa, rng)}"
        if ft is not None:
            f_ = per(ft)
            line += f"  FT={f_.mean():.3f} vsFT {boot(a - f_, rng)}"
        print(line)


if __name__ == "__main__":
    main()
