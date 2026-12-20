"""UB (pre-registered 2026-12-16 10:40 in PLAN_compag.md): full-data SegFormer upper bound.
Same recipe as fewshot_segformer.finetune; the number of steps is chosen from --grid on an 80/20 split of the train split
(random.Random(123), seed 0, mean iou_code of p>.5 on the 20%; ties -> fewer steps), then the model is retrained on the whole
train split with the chosen steps for each seed and evaluated on the eval split.
Writes <out>/<eval_split>/ub_select.json and ub_per_image.csv (variant UB_pix).
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np

import common
from ablations import fast_scores
from fewshot_segformer import finetune, load_rgb, to_tensor
from run_methods import read_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--grid", type=int, nargs="+", default=[800, 2000, 4000, 8000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap images per split")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    torch.cuda.set_device(torch.device(args.device))
    t0 = time.time()

    def load(split):
        recs = [json.loads(l) for l in open(os.path.join(args.cache, split, "meta.jsonl")) if l.strip()]
        return recs[: args.limit] if args.limit else recs

    def item(split, rec):
        P = common.cache_paths(args.cache, split, rec["stem"])
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        lab = gt.astype(np.uint8)
        if void is not None:
            lab[void] = 255
        return {"stem": rec["stem"], "rgb": load_rgb(rec["image"]), "gt": gt, "void": void, "lab": lab}

    def predict(model, it):
        H, W = it["gt"].shape
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(pixel_values=to_tensor(torch, it["rgb"], args.device)[None]).logits
        p = torch.softmax(F.interpolate(lg.float(), size=(H, W), mode="bilinear", align_corners=False), 1)[0, 1]
        return (p * 255).round().byte().cpu().numpy().astype(np.float32) / 255.0 > 0.5  # same quantisation as fsmaps

    train = [item(args.train_split, r) for r in load(args.train_split)]
    order = list(range(len(train)))
    random.Random(123).shuffle(order)
    nval = max(1, round(0.2 * len(train)))
    val, fit = [train[i] for i in order[:nval]], [train[i] for i in order[nval:]]
    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    sel = {}
    for steps in args.grid:
        model = finetune(torch, [(it["rgb"], it["lab"]) for it in fit], 0, args.device, steps=steps)
        sel[steps] = float(np.mean([fast_scores(predict(model, it), it["gt"], it["void"])["iou_code"] for it in val]))
        del model
        torch.cuda.empty_cache()
        print(f"select steps={steps} val_iou={sel[steps]:.4f} {time.time() - t0:.0f}s", flush=True)
    best = max(args.grid, key=lambda s: (round(sel[s], 10), -s))
    json.dump({"n_fit": len(fit), "n_val": len(val), "val_iou": sel, "chosen_steps": best},
              open(os.path.join(od, "ub_select.json"), "w"), indent=1)
    print(f"chosen steps={best}", flush=True)

    ev = load(args.eval_split)
    rows = []
    for s in args.seeds:
        model = finetune(torch, [(it["rgb"], it["lab"]) for it in train], s, args.device, steps=best)
        for rec in ev:
            it = item(args.eval_split, rec)
            sc = fast_scores(predict(model, it), it["gt"], it["void"])
            rows.append({"split": args.eval_split, "seed": s, "stem": rec["stem"], "variant": "UB_pix", "steps": best,
                         "tp": sc["tp"], "fp": sc["fp"], "fn": sc["fn"], "tn": sc["tn"], "iou_code": sc["iou_code"]})
        del model
        torch.cuda.empty_cache()
        print(f"seed {s}: UB mean={np.mean([r['iou_code'] for r in rows if r['seed'] == s]):.4f} {time.time() - t0:.0f}s",
              flush=True)
        with open(os.path.join(od, "ub_per_image.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
