"""Baseline: classic CNN segmentation networks fine-tuned on the same k labelled tune images (same draws):
  unet    U-Net, ResNet-34 encoder (ImageNet)          (segmentation_models_pytorch)
  dlv3p   DeepLabv3+, ResNet-50 encoder (ImageNet)
Same data pipeline and budget as the SegFormer baseline (640x640 random resized crops + flips, 800 steps, batch 4,
bf16); AdamW lr 1e-4 encoder / 1e-3 decoder, linear decay, cross-entropy (void ignored).
Phase 1 saves the probability maps of every draw on the eval split to <maps>/<arch>/<split>/<k>_<seed>/<stem>.png
(re-used if present; they also allow fusing SAM3 with a CNN instead of SegFormer). Phase 2 scores
  <arch>_pix  map > .5        <arch>_comp  + SAM2 per-component box+mask prompting
Writes <out>/<eval_split>/cnn_per_image.csv.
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
from ablations import fast_scores
from explore_ideas import Runner
from fewshot_segformer import load_rgb, sample_batch, to_tensor
from run_methods import build_predictor, inject_features, read_png

ARCHS = {"unet": ("Unet", "resnet34"), "dlv3p": ("DeepLabV3Plus", "resnet50")}


def train(torch, smp, arch, data, seed, device, steps=800, bs=4):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cls, enc = ARCHS[arch]
    model = getattr(smp, cls)(encoder_name=enc, encoder_weights="imagenet", classes=2).to(device).train()
    e = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    d = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": e, "lr": 1e-4}, {"params": d, "lr": 1e-3}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=steps, power=1.0)
    lossf = torch.nn.CrossEntropyLoss(ignore_index=255)
    for _ in range(steps):
        x, y = sample_batch(torch, data, bs, rng, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = lossf(logits.float(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    model.zero_grad(set_to_none=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--archs", nargs="+", default=list(ARCHS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 20, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch
    import segmentation_models_pytorch as smp
    torch.cuda.set_device(torch.device(args.device))
    t0 = time.time()
    tune = [json.loads(l) for l in open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()]
    ev = [json.loads(l) for l in open(os.path.join(args.cache, args.eval_split, "meta.jsonl")) if l.strip()]
    if args.limit:
        ev = ev[: args.limit]
    draws = [(k, s, random.Random(1000 * k + s).sample(range(len(tune)), k)) for k in args.ks for s in args.seeds]

    for k, sd, idx in draws:
        for arch in args.archs:
            od = os.path.join(args.maps, arch, args.eval_split, f"{k}_{sd}")
            todo = [r for r in ev if not os.path.exists(os.path.join(od, r["stem"] + ".png"))]
            if not todo:
                continue
            data = []
            for i in idx:
                P = common.cache_paths(args.cache, args.train_split, tune[i]["stem"])
                lab = (read_png(P["gt"]) > 0).astype(np.uint8)
                if os.path.exists(P["void"]):
                    lab[read_png(P["void"]) > 0] = 255
                data.append((load_rgb(tune[i]["image"]), lab))
            model = train(torch, smp, arch, data, sd, args.device)
            os.makedirs(od, exist_ok=True)
            with torch.no_grad():
                for r in todo:
                    rgb = load_rgb(r["image"])
                    H, W = rgb.shape[:2]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(to_tensor(torch, rgb, args.device)[None])
                    p = torch.softmax(torch.nn.functional.interpolate(lg.float(), size=(H, W), mode="bilinear",
                                                                      align_corners=False), 1)[0, 1]
                    cv2.imwrite(os.path.join(od, r["stem"] + ".png"), (p * 255).round().byte().cpu().numpy())
            del model
            torch.cuda.empty_cache()
            print(f"maps {arch} k={k} s={sd} {time.time() - t0:.0f}s", flush=True)

    pred, _ = build_predictor(args.device)
    run = Runner(pred, torch)
    rows = []
    for n, rec in enumerate(ev):
        P = common.cache_paths(args.cache, args.eval_split, rec["stem"])
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        H, W = gt.shape
        min_area = max(16, int(1e-4 * H * W))
        inject_features(pred, torch, P["sam2"], args.device)
        for k, sd, _ in draws:
            for arch in args.archs:
                p = cv2.imread(os.path.join(args.maps, arch, args.eval_split, f"{k}_{sd}", rec["stem"] + ".png"),
                               cv2.IMREAD_GRAYSCALE) >= 128
                with torch.no_grad():
                    res = {f"{arch}_pix": p, f"{arch}_comp": run.per_component(p, min_area)[0]}
                for v, pm in res.items():
                    sc = fast_scores(pm, gt, void)
                    rows.append({"split": args.eval_split, "k": k, "seed": sd, "stem": rec["stem"], "variant": v,
                                 "tp": sc["tp"], "fp": sc["fp"], "fn": sc["fn"], "tn": sc["tn"],
                                 "iou_code": sc["iou_code"]})
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(ev)} {time.time() - t0:.0f}s", flush=True)

    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "cnn_per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault((r["k"], r["variant"]), {}).setdefault(r["seed"], []).append(r["iou_code"])
    for (k, v), d in sorted(agg.items()):
        m = [np.mean(x) for x in d.values()]
        print(f"RESULT k={k} {v:11s} mean={np.mean(m):.3f} sd={np.std(m):.3f}", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
