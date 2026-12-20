"""Exploration: training-free fusion of zero-shot SAM3 with (a) zero-shot SegFormer-ADE and (b) few-shot fine-tuned
SegFormer-B5, optionally refined by SAM2 per-component prompting.

SAM3 map: one fixed variant per dataset (chosen on the tune split by sam3_analyze.py), e.g. I_crop_0.6 / S_leaves_0.5.
  I_<p>_<t>: soft = sigmoid(max mask logit over queries with score >= t)  (binary at 0.5)
  S_<p>_<t>: semantic sigmoid, piecewise-linearly recalibrated so that t -> 0.5
Base B (k=0: SegFormer-ADE zero-shot label / prob; k>0: fine-tuned SegFormer prob, same draws as fewshot_segformer.py).
Variants per image: B_pix, B_comp, S3, S3_comp (k=0 only), U=B|S3, U_comp, X=B&S3, A=(pB+s)/2>.5, A_comp.
Rows are written for the eval split and for the tune split minus the support images of that draw (role=tune), so the
fusion rule can be selected on tune and reported on eval.
Writes <out>/<eval_split>/fuse_per_image.csv.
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
from ablations import MAIN_MAPPING, fast_scores
from explore_ideas import Runner
from fewshot_segformer import SEEDS, finetune, load_rgb, to_tensor
from run_methods import build_predictor, inject_features, read_png


def parse_variant(v):
    parts = v.split("_")
    return parts[0], parts[1:-1] and "_".join(parts[1:-1]).split("+"), float(parts[-1])


def sam3_maps(args, metas):
    """stem -> uint8 low-res soft map (thresholded at 128) for every image in metas"""
    import torch
    from transformers import Sam3Model, Sam3Processor
    dev = torch.device(args.device)
    proc = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model).to(dev).eval()
    kind, prompts, t = parse_variant(args.variant)
    out = {}
    with torch.no_grad():
        txt = {}
        for p in prompts:
            ti = proc(text=p, return_tensors="pt").to(dev)
            txt[p] = (model.get_text_features(**ti).pooler_output, ti.attention_mask)
        for rec in metas:
            img = Image.open(rec["image"]).convert("RGB")
            vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
            soft = None
            for p in prompts:
                o = model(vision_embeds=vis, text_embeds=txt[p][0], attention_mask=txt[p][1])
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
            out[rec["stem"]] = (soft.clamp(0, 1) * 255).round().byte().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 50])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tune-limit", type=int, default=None)
    args = ap.parse_args()

    import torch
    torch.cuda.set_device(torch.device(args.device))
    t0 = time.time()
    tune = [json.loads(l) for l in open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()]
    ev = [json.loads(l) for l in open(os.path.join(args.cache, args.eval_split, "meta.jsonl")) if l.strip()]
    if args.limit:
        ev = ev[: args.limit]
    draws = [(k, s, random.Random(1000 * k + s).sample(range(len(tune)), k)) for k in args.ks for s in SEEDS]
    tune_eval = tune[: args.tune_limit] if args.tune_limit else tune
    s3 = sam3_maps(args, tune_eval + ev)
    print(f"sam3 maps {len(s3)} {time.time() - t0:.0f}s", flush=True)

    models = {}
    for k, s, idx in draws:
        data = []
        for i in idx:
            P = common.cache_paths(args.cache, args.train_split, tune[i]["stem"])
            lab = (read_png(P["gt"]) > 0).astype(np.uint8)
            if os.path.exists(P["void"]):
                lab[read_png(P["void"]) > 0] = 255
            data.append((load_rgb(tune[i]["image"]), lab))
        models[(k, s)] = finetune(torch, data, s, args.device)
        print(f"trained k={k} s={s} {time.time() - t0:.0f}s", flush=True)
    support = {(k, s): {tune[i]["stem"] for i in idx} for k, s, idx in draws}

    pred, _ = build_predictor(args.device)
    run = Runner(pred, torch)
    rows = []
    jobs = [(args.train_split, "tune", r) for r in tune_eval] + [(args.eval_split, "eval", r) for r in ev]
    for n, (split, role, rec) in enumerate(jobs):
        stem = rec["stem"]
        P = common.cache_paths(args.cache, split, stem)
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        H, W = gt.shape
        min_area = max(16, int(1e-4 * H * W))
        mapping = MAIN_MAPPING[common.SPLITS[split][0]]
        sf = np.isin(read_png(P["sf_label"]), common.MAPPINGS[mapping]["sf"])
        pz = read_png(P["sf_p"](mapping)).astype(np.float32) / 255.0
        s = cv2.resize(s3[stem], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        S3 = s > 0.5
        inject_features(pred, torch, P["sam2"], args.device)
        rgb = load_rgb(rec["image"])
        bases = [(0, -1, sf, pz)]
        for (k, sd), model in models.items():
            if role == "tune" and stem in support[(k, sd)]:
                continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(pixel_values=to_tensor(torch, rgb, args.device)[None]).logits
            p = torch.softmax(torch.nn.functional.interpolate(lg.float(), size=(H, W), mode="bilinear",
                                                              align_corners=False), 1)[0, 1].cpu().numpy()
            bases.append((k, sd, p > 0.5, p))
        with torch.no_grad():
            s3c, _ = run.per_component(S3, min_area)
            for k, sd, B, p in bases:
                U, A = B | S3, (p + s) / 2 > 0.5
                res = {"B_pix": B, "B_comp": run.per_component(B, min_area)[0], "U": U,
                       "U_comp": run.per_component(U, min_area)[0], "X": B & S3, "A": A,
                       "A_comp": run.per_component(A, min_area)[0]}
                if k == 0:
                    res["S3"], res["S3_comp"] = S3, s3c
                for v, pr in res.items():
                    sc = fast_scores(pr, gt, void)
                    rows.append({"split": split, "role": role, "k": k, "seed": sd, "stem": stem, "variant": v,
                                 "tp": sc["tp"], "fp": sc["fp"], "fn": sc["fn"], "tn": sc["tn"],
                                 "iou_code": sc["iou_code"]})
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)

    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "fuse_per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault((r["role"], r["k"], r["variant"]), {}).setdefault(r["seed"], []).append(r["iou_code"])
    for (role, k, v), d in sorted(agg.items()):
        print(f"RESULT {role} k={k} {v:8s} {np.mean([np.mean(x) for x in d.values()]):.3f}", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
