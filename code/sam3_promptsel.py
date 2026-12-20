"""Idea 3: choose the SAM3 variant (prompt + head + threshold) without the labelled tune split.
Scores written per (tune image, variant), all at SAM3 mask resolution:
  cons      IoU with the pixel-wise majority vote of all variants              (k = 0, no labels at all)
  agree     IoU with the few-shot SegFormer mask p > .5, on tune images outside that draw's support (k > 0)
The k support images' own ground-truth scores are already in sam3_per_image.csv (sam3_zeroshot.py).
Side product: SegFormer probability maps for every draw on tune + eval images, saved as uint8 PNG in
<maps>/<split>/<k>_<seed>/<stem>.png so later experiments need not retrain (re-used if present).
Writes <out>/<eval_split>/promptsel_scores.csv and support.json.
"""
import argparse
import csv
import json
import os
import random
import time

import cv2
import numpy as np
from PIL import Image

import common
from fewshot_segformer import SEEDS, finetune, load_rgb, to_tensor
from run_methods import read_png
from sam3_zeroshot import PROMPTS, TI, TS, UNIONS


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    t0 = time.time()
    tune = [json.loads(l) for l in open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()]
    ev = [json.loads(l) for l in open(os.path.join(args.cache, args.eval_split, "meta.jsonl")) if l.strip()]
    if args.limit:
        tune, ev = tune[: max(args.limit, max(args.ks))], ev[: args.limit]
    draws = [(k, s, random.Random(1000 * k + s).sample(range(len(tune)), k)) for k in args.ks for s in args.seeds]
    support = {(k, s): [tune[i]["stem"] for i in idx] for k, s, idx in draws}
    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    json.dump({f"{k}_{s}": v for (k, s), v in support.items()}, open(os.path.join(od, "support.json"), "w"))

    # 1) few-shot SegFormer per draw -> probability maps on tune + eval (saved, re-used if complete)
    for k, sd, idx in draws:
        dirs = {sp: os.path.join(args.maps, sp, f"{k}_{sd}") for sp in (args.train_split, args.eval_split)}
        todo = [(sp, r) for sp, recs in ((args.train_split, tune), (args.eval_split, ev)) for r in recs
                if not os.path.exists(os.path.join(dirs[sp], r["stem"] + ".png"))]
        if not todo:
            continue
        data = []
        for i in idx:
            P = common.cache_paths(args.cache, args.train_split, tune[i]["stem"])
            lab = (read_png(P["gt"]) > 0).astype(np.uint8)
            if os.path.exists(P["void"]):
                lab[read_png(P["void"]) > 0] = 255
            data.append((load_rgb(tune[i]["image"]), lab))
        model = finetune(torch, data, sd, args.device)
        model.zero_grad(set_to_none=True)
        for d in dirs.values():
            os.makedirs(d, exist_ok=True)
        with torch.no_grad():
            for sp, r in todo:
                rgb = load_rgb(r["image"])
                H, W = rgb.shape[:2]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(pixel_values=to_tensor(torch, rgb, args.device)[None]).logits
                p = torch.softmax(F.interpolate(lg.float(), size=(H, W), mode="bilinear", align_corners=False),
                                  1)[0, 1]
                cv2.imwrite(os.path.join(dirs[sp], r["stem"] + ".png"), (p * 255).round().byte().cpu().numpy())
        del model
        torch.cuda.empty_cache()
        print(f"maps k={k} s={sd} {time.time() - t0:.0f}s", flush=True)

    # 2) every SAM3 variant on the tune images -> consensus and agreement scores
    from transformers import Sam3Model, Sam3Processor
    proc = Sam3Processor.from_pretrained(args.model)
    sam = Sam3Model.from_pretrained(args.model).to(dev).eval()
    with torch.no_grad():
        txt = {}
        for p in PROMPTS:
            ti = proc(text=p, return_tensors="pt").to(dev)
            txt[p] = (sam.get_text_features(**ti).pooler_output, ti.attention_mask)
    rows = []
    for n, rec in enumerate(tune):
        img = Image.open(rec["image"]).convert("RGB")
        preds, inst = {}, {}
        with torch.no_grad():
            vis = sam.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
            for p in PROMPTS:
                o = sam(vision_embeds=vis, text_embeds=txt[p][0], attention_mask=txt[p][1])
                sc = torch.sigmoid(o.pred_logits[0])
                if o.presence_logits is not None:
                    sc = sc * torch.sigmoid(o.presence_logits[0])
                ml = o.pred_masks[0]
                inst[p] = {}
                for t in TI:
                    sel = sc >= t
                    m = ml[sel].max(0).values if bool(sel.any()) else torch.full(ml.shape[1:], -1e4, device=dev)
                    inst[p][t] = m
                    preds[f"I_{p}_{t}"] = m > 0
                if o.semantic_seg is not None:
                    s = torch.sigmoid(o.semantic_seg[0, 0])
                    if s.shape != ml.shape[1:]:
                        s = F.interpolate(s[None, None], size=ml.shape[1:], mode="bilinear", align_corners=False)[0, 0]
                    for t in TS:
                        preds[f"S_{p}_{t}"] = s >= t
            for a, b in UNIONS:
                for t in TI:
                    preds[f"I_{a}+{b}_{t}"] = torch.maximum(inst[a][t], inst[b][t]) > 0
        names = list(preds)
        M = torch.stack([preds[v] for v in names]).cpu().numpy()
        h, w = M.shape[1:]
        cons = M.mean(0) >= 0.5
        for v, m in zip(names, M):
            rows.append({"stem": rec["stem"], "k": 0, "seed": -1, "kind": "cons", "variant": v, "score": iou(m, cons)})
        for (k, sd), sup in support.items():
            if rec["stem"] in sup:
                continue
            p = cv2.imread(os.path.join(args.maps, args.train_split, f"{k}_{sd}", rec["stem"] + ".png"),
                           cv2.IMREAD_GRAYSCALE)
            B = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) >= 128
            for v, m in zip(names, M):
                rows.append({"stem": rec["stem"], "k": k, "seed": sd, "kind": "agree", "variant": v,
                             "score": iou(m, B)})
        if (n + 1) % 50 == 0:
            print(f"{n + 1}/{len(tune)} {time.time() - t0:.0f}s", flush=True)

    with open(os.path.join(od, "promptsel_scores.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
