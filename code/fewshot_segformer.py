"""Exploration baseline: full fine-tuning of SegFormer-B5 (ADE20K weights, new 2-class head) on the same k labelled
tuning images and random draws as fewshot_hires.py, then evaluation on the eval split.
Variants: FT_pix (SegFormer prediction), FT_comp (its mask -> one SAM2 prompt per component, as Q_comp).
Training: 640x640 random resized crops (scale .5-1) + flips, AdamW lr 6e-5 (head 6e-4), 800 steps, batch 4, bf16.
Writes <out>/<eval_split>/fewshot_per_image.csv.
"""
import argparse
import csv
import json
import os
import random
import time

import cv2
import numpy as np

import common
from ablations import MAIN_MAPPING, fast_scores
from explore_ideas import Runner
from run_methods import build_predictor, inject_features, read_png

KS = [5, 10, 50]
SEEDS = [0, 1, 2]
S = 640
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def to_tensor(torch, rgb, device):
    x = (cv2.resize(rgb, (S, S), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).to(device)


def sample_batch(torch, data, bs, rng, device):
    xs, ys = [], []
    for _ in range(bs):
        rgb, lab = data[rng.randrange(len(data))]
        H, W = lab.shape
        sc = rng.uniform(0.5, 1.0)
        h, w = max(8, int(H * sc)), max(8, int(W * sc))
        y0, x0 = rng.randint(0, H - h), rng.randint(0, W - w)
        im, lb = rgb[y0:y0 + h, x0:x0 + w], lab[y0:y0 + h, x0:x0 + w]
        if rng.random() < 0.5:
            im, lb = im[:, ::-1], lb[:, ::-1]
        if rng.random() < 0.5:
            im, lb = im[::-1], lb[::-1]
        xs.append(to_tensor(torch, np.ascontiguousarray(im), device))
        ys.append(torch.from_numpy(cv2.resize(np.ascontiguousarray(lb), (S, S), interpolation=cv2.INTER_NEAREST)).long().to(device))
    return torch.stack(xs), torch.stack(ys)


def finetune(torch, data, seed, device, steps=800, bs=4):
    from transformers import SegformerForSemanticSegmentation
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = SegformerForSemanticSegmentation.from_pretrained(common.SEGFORMER_WEIGHT, num_labels=2,
                                                             ignore_mismatched_sizes=True).to(device).train()
    head = [p for n, p in model.named_parameters() if n.startswith("decode_head.classifier")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("decode_head.classifier")]
    opt = torch.optim.AdamW([{"params": rest, "lr": 6e-5}, {"params": head, "lr": 6e-4}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=steps, power=1.0)
    lossf = torch.nn.CrossEntropyLoss(ignore_index=255)
    for _ in range(steps):
        x, y = sample_batch(torch, data, bs, rng, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(pixel_values=x).logits
        logits = torch.nn.functional.interpolate(logits.float(), size=(S, S), mode="bilinear", align_corners=False)
        loss = lossf(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=KS)
    ap.add_argument("--selections", default=None, help="selections.json from active_select.py (default: random draws)")
    ap.add_argument("--strategies", nargs="+", default=None, help="strategies to take from --selections")
    args = ap.parse_args()

    import torch
    torch.cuda.set_device(torch.device(args.device))
    pred, torch = build_predictor(args.device)
    run = Runner(pred, torch)
    t0 = time.time()
    meta = [json.loads(l) for l in open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()]
    models = {}
    if args.selections:
        stem2i = {r["stem"]: i for i, r in enumerate(meta)}
        draws = [(e["strategy"], e["k"], e["seed"], [stem2i[t] for t in e["stems"]])
                 for e in json.load(open(args.selections))
                 if e["k"] in args.ks and (args.strategies is None or e["strategy"] in args.strategies)]
    else:  # same draws as few_shot*.py
        draws = [("rand", k, s, random.Random(1000 * k + s).sample(range(len(meta)), k)) for k in args.ks for s in SEEDS]
    for a, k, s, idx in draws:
        if True:
            data = []
            for i in idx:
                P = common.cache_paths(args.cache, args.train_split, meta[i]["stem"])
                lab = (read_png(P["gt"]) > 0).astype(np.uint8)
                if os.path.exists(P["void"]):
                    lab[read_png(P["void"]) > 0] = 255
                data.append((load_rgb(meta[i]["image"]), lab))
            models[(a, k, s)] = finetune(torch, data, s, args.device).cpu()
            print(f"trained {a} k={k} s={s} {time.time() - t0:.0f}s", flush=True)

    ev = [json.loads(l) for l in open(os.path.join(args.cache, args.eval_split, "meta.jsonl")) if l.strip()]
    if args.limit:
        ev = ev[: args.limit]
    rows = []
    for (a, k, s), model in models.items():
        model.to(args.device)
        for n, rec in enumerate(ev):
            P = common.cache_paths(args.cache, args.eval_split, rec["stem"])
            gt = read_png(P["gt"]) > 0
            void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
            H, W = gt.shape
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(pixel_values=to_tensor(torch, load_rgb(rec["image"]), args.device)[None]).logits
            p = torch.softmax(torch.nn.functional.interpolate(lg.float(), size=(H, W), mode="bilinear",
                                                              align_corners=False), 1)[0, 1].cpu().numpy()
            inject_features(pred, torch, P["sam2"], args.device)
            with torch.no_grad():
                _, comp = run.per_component(p > 0.5, max(16, int(1e-4 * H * W)), p)
            for v, pr in (("FT_pix", p > 0.5), ("FT_comp", comp)):
                sc = fast_scores(pr, gt, void)
                rows.append({"split": args.eval_split, "strategy": a, "k": k, "seed": s, "stem": rec["stem"], "variant": v,
                             "tp": sc["tp"], "fp": sc["fp"], "fn": sc["fn"], "tn": sc["tn"], "iou_code": sc["iou_code"]})
        model.cpu()
        print(f"eval {a} k={k} s={s} {time.time() - t0:.0f}s", flush=True)

    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "fewshot_per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault((r["k"], r["variant"], r["strategy"]), {}).setdefault(r["seed"], []).append(r["iou_code"])
    for (k, v, a), d in sorted(agg.items()):
        means = [np.mean(x) for x in d.values()]
        print(f"RESULT k={k} {v} {a} mean={np.mean(means):.3f} sd={np.std(means):.3f}", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
