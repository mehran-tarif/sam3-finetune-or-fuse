"""End-to-end test of the fully k-shot method: every choice made from the k labelled support images (+ unlabelled
tune images), nothing from the labelled tune split.
Per draw (k, seed):
  1. SAM3 variant = argmax agreement with the few-shot SegFormer mask on unlabelled tune images (idea 3, 'agree',
     from promptsel_scores.csv);
  2. fusion A = (p + s)/2 > .5 with the saved SegFormer probability map p (fsmaps/, same draw);
  3. SAM2 gate d = argmax over the support images of IoU(RS3_d) with that variant (idea 2);
     RA_sup = A_comp where |2a - 1| < d, A elsewhere.
The same is run with the tune-selected variant ('tune' set) on the same p maps, for a paired comparison.
Writes <out>/<eval_split>/e2e_per_image.csv and choices.json.
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from types import SimpleNamespace

import cv2
import numpy as np

import common
from ablations import fast_scores
from explore_ideas import Runner
from run_methods import build_predictor, inject_features, read_png
from sam3_fuse import sam3_maps

GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def gate(soft, hard, comp, d):
    return hard if d == 0.0 else (comp if d == 1.0 else np.where(np.abs(2 * soft - 1) < d, comp, hard))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--promptsel", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--tune-variant", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch
    torch.cuda.set_device(torch.device(args.device))
    t0 = time.time()
    tune = {json.loads(l)["stem"]: json.loads(l) for l in
            open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()}
    ev = [json.loads(l) for l in open(os.path.join(args.cache, args.eval_split, "meta.jsonl")) if l.strip()]
    if args.limit:
        ev = ev[: args.limit]
    pdir = os.path.join(args.promptsel, args.eval_split)
    support = {tuple(map(int, key.split("_"))): v for key, v in json.load(open(os.path.join(pdir, "support.json"))).items()}
    agree = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(os.path.join(pdir, "promptsel_scores.csv"))):
        if r["kind"] == "agree":
            agree[(int(r["k"]), int(r["seed"]))][r["variant"]].append(float(r["score"]))
    pick = {ks: max(sorted(sc), key=lambda v: np.mean(sc[v])) for ks, sc in agree.items()}
    sets = {ks: {"agree": pick[ks], "tune": args.tune_variant} for ks in support}
    variants = sorted({v for s in sets.values() for v in s.values()})
    print("picks", {f"{k}_{s}": v for (k, s), v in pick.items()}, flush=True)

    sup_stems = sorted({s for v in support.values() for s in v})
    metas = [tune[s] for s in sup_stems] + ev
    smaps = {v: sam3_maps(SimpleNamespace(model=args.model, device=args.device, variant=v), metas) for v in variants}
    print(f"sam3 maps {len(variants)} variants {time.time() - t0:.0f}s", flush=True)

    pred, _ = build_predictor(args.device)
    run = Runner(pred, torch)

    def prep(split, rec):
        P = common.cache_paths(args.cache, split, rec["stem"])
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        inject_features(pred, torch, P["sam2"], args.device)
        return gt, void, max(16, int(1e-4 * gt.size))

    # SAM2 gate from the support images: IoU of RS3_d per variant
    sup_score = defaultdict(lambda: defaultdict(dict))  # variant -> stem -> d -> iou
    with torch.no_grad():
        for st in sup_stems:
            gt, void, ma = prep(args.train_split, tune[st])
            H, W = gt.shape
            for v in variants:
                s = cv2.resize(smaps[v][st], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                S3 = s > 0.5
                S3c = run.per_component(S3, ma)[0]
                for d in GRID:
                    sup_score[v][st][d] = fast_scores(gate(s, S3, S3c, d), gt, void)["iou_code"]
    choice = {}
    for ks, sv in sets.items():
        for name, v in sv.items():
            sc = {d: np.mean([sup_score[v][st][d] for st in support[ks]]) for d in GRID}
            choice[(ks, name)] = (v, max(GRID, key=lambda d: (sc[d], -abs(d - 0.5))))
    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    json.dump({f"{k}_{s}_{n}": c for ((k, s), n), c in choice.items()}, open(os.path.join(od, "choices.json"), "w"))
    print("choices", {f"{k}_{s}_{n}": c for ((k, s), n), c in choice.items()}, flush=True)

    rows = []
    with torch.no_grad():
        for n, rec in enumerate(ev):
            gt, void, ma = prep(args.eval_split, rec)
            H, W = gt.shape
            comp_cache = {}
            for (ks, name), (v, d) in choice.items():
                k, sd = ks
                p = cv2.imread(os.path.join(args.maps, args.eval_split, f"{k}_{sd}", rec["stem"] + ".png"),
                               cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
                s = cv2.resize(smaps[v][rec["stem"]], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                a = (p + s) / 2
                A = a > 0.5
                key = (ks, v)
                if key not in comp_cache:
                    comp_cache[key] = run.per_component(A, ma)[0]
                Ac = comp_cache[key]
                res = {"A": A, "A_comp": Ac, "RA_sup": gate(a, A, Ac, d)}
                if name == "tune":
                    res["B_pix"] = p > 0.5
                for m, pr in res.items():
                    sc = fast_scores(pr, gt, void)
                    rows.append({"k": k, "seed": sd, "stem": rec["stem"], "set": name, "variant": v, "d": d,
                                 "method": m, "iou_code": sc["iou_code"]})
            if (n + 1) % 100 == 0:
                print(f"{n + 1}/{len(ev)} {time.time() - t0:.0f}s", flush=True)

    with open(os.path.join(od, "e2e_per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[(r["k"], r["set"], r["method"])][r["seed"]].append(r["iou_code"])
    for (k, name, m), d in sorted(agg.items()):
        print(f"RESULT k={k} {name:5s} {m:7s} {np.mean([np.mean(x) for x in d.values()]):.3f}", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
