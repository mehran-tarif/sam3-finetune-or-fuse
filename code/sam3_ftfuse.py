"""Exploration: few-shot fine-tuning of the SAM3 heads (DETR encoder/decoder, mask decoder, scoring; the vision
backbone and text encoder stay frozen) on the k labelled tuning images (same draws as fewshot_hires.py).
Text prompt per (k, seed) = best of PROMPTS (mode I) on the k support images. Loss = BCE + dice on the semantic
head and on the soft union of instance masks; h-flip augmentation.
Variants: ZS_I / ZS_S (zero-shot, same prompt), FT_I / FT_S (fine-tuned). I = union of instances with score >= .5,
S = semantic head >= .5. Writes <out>/<eval_split>/sam3ft_per_image.csv.
ftfuse (copy of sam3_ft.py + fusion): --maps name=dir ... adds, per learner L with saved probability maps
dir/<eval_split>/<k>_<seed>/<stem>.png (same draw), the variants <ZS|FT>_<I|S>+L = ((p + s)/2 > .5), with s the
SAM3 soft map built exactly as sam3_fuse.sam3_maps (I: sigmoid of max selected-instance logits, 0 if none;
S: sigmoid semantic; uint8 at low res, bilinear to full res), and L_<L> = p > .5 (sanity check vs e2e B_pix).
The csv is rewritten after every draw (no loss on a crash).
"""
import argparse
import csv
import json
import os
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

import common
from ablations import fast_scores
from run_methods import read_png

KS = [1, 5, 10]
SEEDS = [0, 1, 2]
PROMPTS = ["plant", "plants", "leaf", "leaves", "vegetation", "green plant", "crop", "weed", "flower"]
TH = 0.5
HEADS = ["detr_encoder", "detr_decoder", "mask_decoder", "dot_product_scoring"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lrs", type=float, nargs="+", default=None,
                    help="several learning rates trained per draw, evaluated in one pass; variants FT@<lr>_<mode>")
    ap.add_argument("--heads", nargs="+", default=HEADS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=KS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--maps", nargs="+", default=[], help="learner probability maps, name=dir")
    args = ap.parse_args()
    learners = dict(a.split("=", 1) for a in args.maps)

    import torch
    import torch.nn.functional as F
    from transformers import Sam3Model, Sam3Processor
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    proc = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    heads = [getattr(model, h) for h in args.heads]
    params = [p for m in heads for p in m.parameters()]
    orig = [p.detach().clone() for p in params]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    t0 = time.time()
    with torch.no_grad():
        txt = {}
        for p in PROMPTS:
            ti = proc(text=p, return_tensors="pt").to(dev)
            txt[p] = (model.get_text_features(**ti).pooler_output, ti.attention_mask)

    def maps(o):
        sc = torch.sigmoid(o.pred_logits[0])
        if o.presence_logits is not None:
            sc = sc * torch.sigmoid(o.presence_logits[0])
        union = (sc[:, None, None] * torch.sigmoid(o.pred_masks[0])).max(0).values
        sel = sc >= TH
        ml = o.pred_masks[0][sel].max(0).values if bool(sel.any()) else torch.full(o.pred_masks.shape[2:], -1e4, device=dev)
        return {"I": ml, "S": o.semantic_seg[0, 0]}, union

    def upbin(m, H, W):
        return (F.interpolate(m[None, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0).cpu().numpy()

    def gt_of(split, stem):
        P = common.cache_paths(args.cache, split, stem)
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        return gt, void

    def dice(p, y, w):
        return 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)

    meta = [json.loads(l) for l in open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()]
    ev = [json.loads(l) for l in open(os.path.join(args.cache, args.eval_split, "meta.jsonl")) if l.strip()]
    if args.limit:
        ev = ev[: args.limit]
    lrs = args.lrs or [args.lr]
    ftname = (lambda lr: "FT") if len(lrs) == 1 else (lambda lr: f"FT@{lr:g}")
    same = args.eval_split == args.train_split  # tune-split selection run: support images are left out of eval
    rows, info = [], {}
    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)

    def save(rows, info):
        if not rows:
            return
        tmp = os.path.join(od, "sam3ft_per_image.csv.tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, os.path.join(od, "sam3ft_per_image.csv"))
        json.dump(info, open(os.path.join(od, "configs.json"), "w"), indent=1)
    for k in args.ks:
        for s in args.seeds:
            with torch.no_grad():
                for p, o in zip(params, orig):
                    p.copy_(o)
            idx = random.Random(1000 * k + s).sample(range(len(meta)), k)
            sup = []
            with torch.no_grad():
                for i in idx:
                    gt, void = gt_of(args.train_split, meta[i]["stem"])
                    img = Image.open(meta[i]["image"]).convert("RGB")
                    for flip in (False, True):
                        pi = proc(images=ImageOps.mirror(img) if flip else img, return_tensors="pt").to(dev)
                        sup.append({"vis": model.get_vision_features(pixel_values=pi.pixel_values),
                                    "gt": gt[:, ::-1].copy() if flip else gt,
                                    "void": None if void is None else (void[:, ::-1].copy() if flip else void), "flip": flip})
                score = {}
                for p in PROMPTS:
                    for it in sup:
                        if not it["flip"]:
                            mp, _ = maps(model(vision_embeds=it["vis"], text_embeds=txt[p][0], attention_mask=txt[p][1]))
                            H, W = it["gt"].shape
                            score.setdefault(p, []).append(fast_scores(upbin(mp["I"], H, W), it["gt"], it["void"])["iou_code"])
            bp = max(score, key=lambda q: np.mean(score[q]))
            te, am = txt[bp]
            ft_state, info[f"{k}_{s}"] = {}, {"prompt": bp}
            for lr in lrs:
                with torch.no_grad():
                    for p, o in zip(params, orig):
                        p.copy_(o)
                for m in heads:
                    m.train()
                for p in params:
                    p.requires_grad_(True)
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
                rng, hist = random.Random(s), []
                for step in range(args.steps):
                    it = rng.choice(sup)
                    o = model(vision_embeds=it["vis"], text_embeds=te, attention_mask=am)
                    _, union = maps(o)
                    sem = o.semantic_seg[0, 0]
                    h, w = sem.shape
                    y = torch.from_numpy(np.clip(cv2.resize(it["gt"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA), 0, 1)).to(dev)
                    vm = torch.ones_like(y) if it["void"] is None else torch.from_numpy(
                        (cv2.resize(it["void"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) < 0.5).astype(np.float32)).to(dev)
                    pu = union.clamp(1e-5, 1 - 1e-5)
                    loss = (F.binary_cross_entropy_with_logits(sem, y, weight=vm) + dice(torch.sigmoid(sem), y, vm) +
                            F.binary_cross_entropy(pu, y, weight=vm) + dice(pu, y, vm))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    hist.append(loss.item())
                for m in heads:
                    m.eval()
                for p in params:
                    p.requires_grad_(False)
                ft_state[ftname(lr)] = [p.detach().clone() for p in params]
                info[f"{k}_{s}"][ftname(lr)] = [round(float(np.mean(hist[:20])), 3), round(float(np.mean(hist[-20:])), 3)]
                for p in params:
                    p.grad = None
                del opt
            del sup
            torch.cuda.empty_cache()
            print(f"k={k} s={s} prompt={bp} {info[f'{k}_{s}']} {time.time() - t0:.0f}s", flush=True)
            sup_stems = {meta[i]["stem"] for i in idx}

            with torch.no_grad():
                for n, rec in enumerate(ev):
                    if same and rec["stem"] in sup_stems:
                        continue
                    gt, void = gt_of(args.eval_split, rec["stem"])
                    H, W = gt.shape
                    pi = proc(images=Image.open(rec["image"]).convert("RGB"), return_tensors="pt").to(dev)
                    vis = model.get_vision_features(pixel_values=pi.pixel_values)
                    outs = {}
                    for p, o in zip(params, orig):
                        p.copy_(o)
                    outs["ZS"] = maps(model(vision_embeds=vis, text_embeds=te, attention_mask=am))[0]
                    for nm, stt in ft_state.items():
                        for p, o in zip(params, stt):
                            p.copy_(o)
                        outs[nm] = maps(model(vision_embeds=vis, text_embeds=te, attention_mask=am))[0]
                    pmaps = {L: cv2.imread(os.path.join(d, args.eval_split, f"{k}_{s}", rec["stem"] + ".png"),
                                           cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 for L, d in learners.items()}
                    preds = {}
                    for name, mp in outs.items():
                        for md in ("I", "S"):
                            preds[f"{name}_{md}"] = upbin(mp[md], H, W)
                            if pmaps:
                                soft = (torch.sigmoid(mp[md].float()).clamp(0, 1) * 255).round().byte().cpu().numpy()
                                sf = cv2.resize(soft, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                                for L, p in pmaps.items():
                                    preds[f"{name}_{md}+{L}"] = (p + sf) / 2 > 0.5
                    for L, p in pmaps.items():
                        preds[f"L_{L}"] = p > 0.5
                    for vname, pr in preds.items():
                        sc = fast_scores(pr, gt, void)
                        rows.append({"split": args.eval_split, "k": k, "seed": s, "stem": rec["stem"], "variant": vname,
                                     "tp": sc["tp"], "fp": sc["fp"], "fn": sc["fn"], "tn": sc["tn"], "iou_code": sc["iou_code"]})
            print(f"  eval done {time.time() - t0:.0f}s", flush=True)
            del ft_state
            save(rows, info)

    save(rows, info)
    agg = {}
    for r in rows:
        agg.setdefault((r["k"], r["variant"]), {}).setdefault(r["seed"], []).append(r["iou_code"])
    for (k, v), d in sorted(agg.items()):
        means = [np.mean(x) for x in d.values()]
        print(f"RESULT k={k} {v:5s} mean={np.mean(means):.3f} sd={np.std(means):.3f}", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
