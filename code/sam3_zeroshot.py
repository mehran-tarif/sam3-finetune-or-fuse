"""Exploration: zero-shot SAM3 (text concept prompt) for plant segmentation.
Per image the vision embedding is computed once and reused for every text prompt.
Variants per prompt p:
  I_<p>_<t>   union of instance masks whose score (sigmoid(logit) * sigmoid(presence)) >= t
  S_<p>_<t>   semantic head sigmoid >= t
  plus unions over prompt pairs (I only), e.g. I_plant+leaf_<t>
Writes <out>/<split>/sam3_per_image.csv.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from PIL import Image

import common
from ablations import fast_scores
from run_methods import read_png

PROMPTS = ["plant", "plants", "leaf", "leaves", "vegetation", "green plant", "crop", "weed", "flower"]
UNIONS = [("plant", "leaf"), ("plant", "weed"), ("plant", "flower"), ("vegetation", "leaf")]
TI = [0.2, 0.3, 0.4, 0.5, 0.6]
TS = [0.3, 0.5, 0.7]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import Sam3Model, Sam3Processor
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    proc = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model).to(dev).eval()
    t0 = time.time()
    with torch.no_grad():
        txt = {}
        for p in PROMPTS:
            ti = proc(text=p, return_tensors="pt").to(dev)
            txt[p] = (model.get_text_features(**ti).pooler_output, ti.attention_mask)

    meta = [json.loads(l) for l in open(os.path.join(args.cache, args.split, "meta.jsonl")) if l.strip()]
    if args.limit:
        meta = meta[: args.limit]
    rows = []
    for n, rec in enumerate(meta):
        P = common.cache_paths(args.cache, args.split, rec["stem"])
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        H, W = gt.shape
        img = Image.open(rec["image"]).convert("RGB")
        preds = {}
        inst = {}  # prompt -> {t: low-res max logit map}
        with torch.no_grad():
            pi = proc(images=img, return_tensors="pt").to(dev)
            vis = model.get_vision_features(pixel_values=pi.pixel_values)
            for p in PROMPTS:
                te, am = txt[p]
                o = model(vision_embeds=vis, text_embeds=te, attention_mask=am)
                sc = torch.sigmoid(o.pred_logits[0])
                if o.presence_logits is not None:
                    sc = sc * torch.sigmoid(o.presence_logits[0])
                ml = o.pred_masks[0]  # (Q, h, w) logits
                inst[p] = {}
                for t in TI:
                    sel = sc >= t
                    m = ml[sel].max(0).values if bool(sel.any()) else torch.full(ml.shape[1:], -1e4, device=dev)
                    inst[p][t] = m
                    preds[f"I_{p}_{t}"] = m
                if o.semantic_seg is not None:
                    s = torch.sigmoid(o.semantic_seg[0, 0])
                    for t in TS:
                        preds[f"S_{p}_{t}"] = s - t  # >0 <=> sigmoid >= t
            for a, b in UNIONS:
                for t in TI:
                    preds[f"I_{a}+{b}_{t}"] = torch.maximum(inst[a][t], inst[b][t])
            names = list(preds)
            stack = torch.stack([preds[k] for k in names])[None].float()
            up = (F.interpolate(stack, size=(H, W), mode="bilinear", align_corners=False)[0] > 0).cpu().numpy()
        for k, pr in zip(names, up):
            s = fast_scores(pr, gt, void)
            rows.append({"split": args.split, "stem": rec["stem"], "variant": k, "tp": s["tp"], "fp": s["fp"],
                         "fn": s["fn"], "tn": s["tn"], "iou_code": s["iou_code"]})
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(meta)} {time.time() - t0:.0f}s", flush=True)

    od = os.path.join(args.out, args.split)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "sam3_per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault(r["variant"], []).append(r["iou_code"])
    for k, v in sorted(agg.items(), key=lambda kv: -np.mean(kv[1]))[:15]:
        print(f"RESULT {k:28s} {np.mean(v):.3f}", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
