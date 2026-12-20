"""H1 error decomposition + H2 phase 2 inputs (pre-registered 2026-12-16 01:45 in PLAN_compag.md). Runs on the server (CPU).
Per draw (split, k, seed) x learner L in {seg, unet, dlv3p}, eval split, S = dumped SAM3 map at the variant e2e used (set=agree):
pixel counts pooled over eval images, void excluded; E_X = (X>.5) != GT.
  nL=|E_L| nS=|E_S| nI=|E_L&E_S| nU=|E_L|E_S| nA=|E_A| nD=|E_L^E_S| nDok=|(E_L^E_S) & ~E_A| nAb=|E_A & band|
  viol = pixels breaking E_L&E_S <= E_A <= E_L|E_S (must be 0)
Per-image mean IoU (fast_scores) of A, L, S, plus max |IoU(A) - e2e A row| as the sanity gate.
Usage: h1_errdecomp.py <cache> <sam3maps> <out.csv> split:learner:mapdir:e2edir ...
"""
import csv
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

import common
from ablations import fast_scores
from run_methods import read_png

KER = np.ones((7, 7), np.uint8)


def job(arg):
    cache, mroot, spec = arg
    split, learner, mdir, edir = spec.split(":")
    var, ref = {}, {}
    for r in csv.DictReader(open(os.path.join(edir, split, "e2e_per_image.csv"))):
        if r["set"] == "agree" and r["method"] == "A":
            d = (int(r["k"]), int(r["seed"]))
            var.setdefault(d, r["variant"])
            assert var[d] == r["variant"]
            ref[(d, r["stem"])] = float(r["iou_code"])
    stems = sorted({s for (_, s) in ref})
    acc = {d: defaultdict(float) for d in var}
    iou = {d: defaultdict(list) for d in var}
    gate = 0.0
    smap = {}
    for stem in stems:
        P = common.cache_paths(cache, split, stem)
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        valid = ~void if void is not None else np.ones_like(gt)
        H, W = gt.shape
        g8 = gt.astype(np.uint8)
        band = (cv2.dilate(g8, KER) ^ cv2.erode(g8, KER)).astype(bool)
        smap.clear()
        for d, v in var.items():
            if (d, stem) not in ref:
                continue
            if v not in smap:
                sm = cv2.imread(os.path.join(mroot, split, v, stem + ".png"), cv2.IMREAD_GRAYSCALE)
                smap[v] = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            s = smap[v]
            p = cv2.imread(os.path.join(mdir, split, f"{d[0]}_{d[1]}", stem + ".png"),
                           cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            L, S, A = p > 0.5, s > 0.5, (p + s) / 2 > 0.5
            eL, eS, eA = (L != gt) & valid, (S != gt) & valid, (A != gt) & valid
            I, U, D = eL & eS, eL | eS, eL ^ eS
            a = acc[d]
            a["nL"] += eL.sum(); a["nS"] += eS.sum(); a["nI"] += I.sum(); a["nU"] += U.sum(); a["nA"] += eA.sum()
            a["nD"] += D.sum(); a["nDok"] += (D & ~eA).sum(); a["nAb"] += (eA & band).sum()
            a["viol"] += (I & ~eA).sum() + (eA & ~U).sum()
            a["npix"] += valid.sum(); a["nband"] += (band & valid).sum()
            ia = fast_scores(A, gt, void)["iou_code"]
            iou[d]["A"].append(ia)
            iou[d]["L"].append(fast_scores(L, gt, void)["iou_code"])
            iou[d]["S"].append(fast_scores(S, gt, void)["iou_code"])
            gate = max(gate, abs(ia - ref[(d, stem)]))
    rows = []
    for d in sorted(var):
        rows.append(dict(ev=split, learner=learner, k=d[0], seed=d[1], variant=var[d], n=len(iou[d]["A"]),
                         A=np.mean(iou[d]["A"]), L=np.mean(iou[d]["L"]), S=np.mean(iou[d]["S"]),
                         **{k: int(v) for k, v in acc[d].items()}))
    print(f"{split} {learner}: draws={len(rows)} gate max|dIoU_A|={gate:.2e} viol={sum(r['viol'] for r in rows)}", flush=True)
    return rows, (split, learner, gate)


def main():
    cache, mroot, out = sys.argv[1:4]
    specs = sys.argv[4:]
    with Pool(min(len(specs), 8)) as pool:
        res = pool.map(job, [(cache, mroot, s) for s in specs])
    rows = [r for rr, _ in res for r in rr]
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for _, (s, l, g) in res:
        print(f"GATE {s} {l} max|dIoU_A|={g:.2e} {'PASS' if g <= 1e-6 else 'CHECK'}")
    print("->", out)


if __name__ == "__main__":
    main()
