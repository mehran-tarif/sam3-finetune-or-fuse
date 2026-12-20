"""Dump the zero-shot SAM3 soft maps that sam3_e2e used, so error analyses (H1, H2 phase 2) can run on CPU.
For each eval split: variants = agree picks of every draw (promptsel_scores.csv, same argmax/tie rule as sam3_e2e) + the
tune variant. The soft map is computed exactly as sam3_fuse.sam3_maps (vision features shared across variants of one image).
Writes <out>/<split>/<variant>/<stem>.png (uint8 low-res, resize bilinearly at use) and <out>/<split>/variants.json.
Resumable: images whose PNG exists for every variant are skipped.
Usage: sam3_dump_maps.py --cache C --model M --promptsel P --out O --jobs rf_valid:S_flower_0.7 gf_test:I_crop_0.6 ...
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from sam3_fuse import parse_variant


def picks(promptsel, split):
    agree = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(os.path.join(promptsel, split, "promptsel_scores.csv"))):
        if r["kind"] == "agree":
            agree[(int(r["k"]), int(r["seed"]))][r["variant"]].append(float(r["score"]))
    return {f"{k}_{s}": max(sorted(sc), key=lambda v: np.mean(sc[v])) for (k, s), sc in agree.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--promptsel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", nargs="+", required=True, help="eval_split:tune_variant")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch
    from transformers import Sam3Model, Sam3Processor
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    proc = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model).to(dev).eval()
    t0 = time.time()
    txt = {}

    for job in args.jobs:
        split, tunevar = job.split(":", 1)
        pk = picks(args.promptsel, split)
        variants = sorted(set(pk.values()) | {tunevar})
        od = os.path.join(args.out, split)
        os.makedirs(od, exist_ok=True)
        json.dump({"picks": pk, "tune": tunevar, "variants": variants}, open(os.path.join(od, "variants.json"), "w"),
                  indent=1)
        for v in variants:
            os.makedirs(os.path.join(od, v), exist_ok=True)
        parsed = {v: parse_variant(v) for v in variants}
        prompts = sorted({p for _, ps, _ in parsed.values() for p in ps})
        with torch.no_grad():
            for p in prompts:
                if p not in txt:
                    ti = proc(text=p, return_tensors="pt").to(dev)
                    txt[p] = (model.get_text_features(**ti).pooler_output, ti.attention_mask)
        meta = [json.loads(l) for l in open(os.path.join(args.cache, split, "meta.jsonl")) if l.strip()]
        print(f"{split}: {len(meta)} images, {len(variants)} variants {variants}", flush=True)
        done = 0
        for n, rec in enumerate(meta):
            paths = {v: os.path.join(od, v, rec["stem"] + ".png") for v in variants}
            if all(os.path.exists(q) for q in paths.values()):
                continue
            img = Image.open(rec["image"]).convert("RGB")
            with torch.no_grad():
                vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
                outs = {p: model(vision_embeds=vis, text_embeds=txt[p][0], attention_mask=txt[p][1]) for p in prompts}
                for v, (kind, ps, t) in parsed.items():
                    soft = None
                    for p in ps:
                        o = outs[p]
                        if kind == "I":
                            sc = torch.sigmoid(o.pred_logits[0])
                            if o.presence_logits is not None:
                                sc = sc * torch.sigmoid(o.presence_logits[0])
                            ml = o.pred_masks[0]
                            sel = sc >= t
                            s = torch.sigmoid(ml[sel].max(0).values) if bool(sel.any()) else torch.zeros(ml.shape[1:], device=dev)
                        else:
                            s = torch.sigmoid(o.semantic_seg[0, 0])
                            s = torch.where(s < t, 0.5 * s / t, 0.5 + 0.5 * (s - t) / (1 - t))
                        soft = s if soft is None else torch.maximum(soft, s)
                    arr = (soft.clamp(0, 1) * 255).round().byte().cpu().numpy()
                    tmp = paths[v] + ".tmp.png"
                    cv2.imwrite(tmp, arr)
                    os.replace(tmp, paths[v])
            done += 1
            if (n + 1) % 100 == 0:
                print(f"{split} {n + 1}/{len(meta)} {time.time() - t0:.0f}s", flush=True)
        print(f"{split} done ({done} new) {time.time() - t0:.0f}s", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
