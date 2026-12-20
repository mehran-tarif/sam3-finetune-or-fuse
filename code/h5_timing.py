"""H5 (pre-registered 2026-12-16 10:40 in PLAN_compag.md): wall-clock and memory cost of the adaptation routes.
Adaptation stages per draw (k in --ks, seed 0, --repeats repeats):
  T_L   few-shot SegFormer training (fewshot_segformer.finetune, 800 steps)
  T_FT  SAM3 support features (+ flips) + prompt choice (mode I on the support) + 300 FT steps (sam3_ftfuse recipe)
  T_sel agree selection: SegFormer inference + all-prompt SAM3 pass + scoring of every variant on each non-support tune image
Inference per eval image (--warmup + --n images, --inf-repeats repeats), from the decoded image to the binary mask at full res:
  L, S3 (agree variant of draw k=min(ks) seed 0), A = L + S3 + averaging, FT, FT+L (models of the first k in --ks).
Every timed block: torch.cuda.synchronize() before/after, time.perf_counter(); peak = max_memory_allocated after a reset.
Appends rows to --out (csv).
"""
import argparse
import csv
import json
import os
import random
import subprocess
import time
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageOps

import common
from ablations import fast_scores
from fewshot_segformer import finetune, load_rgb, to_tensor
from run_methods import read_png
from sam3_fuse import parse_variant
from sam3_zeroshot import PROMPTS, TI, TS, UNIONS

TH = 0.5
HEADS = ["detr_encoder", "detr_decoder", "mask_decoder", "dot_product_scoring"]


def other_gpu_state(dev_index):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return ";".join(l for l in out if not l.startswith(f"{dev_index},"))
    except Exception as e:  # noqa
        return f"unknown ({e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--promptsel", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--mode", choices=["I", "S"], required=True, help="FT output mode (dataset tune pick)")
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 50])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--steps-l", type=int, default=800)
    ap.add_argument("--steps-ft", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--inf-repeats", type=int, default=3)
    ap.add_argument("--sel-limit", type=int, default=None, help="smoke test only: cap tune images in T_sel")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--phys-gpu", default="0", help="physical index of the timed GPU (for the other-GPU record)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import Sam3Model, Sam3Processor
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    proc = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    heads = [getattr(model, h) for h in HEADS]
    params = [p for m in heads for p in m.parameters()]
    orig = [p.detach().clone() for p in params]
    with torch.no_grad():
        txt = {}
        for p in PROMPTS:
            ti = proc(text=p, return_tensors="pt").to(dev)
            txt[p] = (model.get_text_features(**ti).pooler_output, ti.attention_mask)
    gpu_name = torch.cuda.get_device_name(dev)
    rows = []

    def sync():
        torch.cuda.synchronize(dev)

    def record(stage, k, rep, seconds, n=1, extra=""):
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20
        r = {"train_split": args.train_split, "eval_split": args.eval_split, "stage": stage, "k": k, "repeat": rep,
             "n": n, "seconds": seconds, "ms_per_item": 1000 * seconds / n, "peak_mb": peak, "gpu": gpu_name,
             "other_gpu": other_gpu_state(args.phys_gpu), "note": extra}
        rows.append(r)
        print({x: (round(v, 3) if isinstance(v, float) else v) for x, v in r.items() if x != "gpu"}, flush=True)
        new = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r.keys()))
            if new:
                w.writeheader()
            w.writerow(r)

    def reset():
        with torch.no_grad():
            for p, o in zip(params, orig):
                p.copy_(o)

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

    def dice(p, y, w):
        return 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)

    def gt_of(split, stem):
        P = common.cache_paths(args.cache, split, stem)
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        return gt, void

    def learner_prob(model_l, rgb):
        H, W = rgb.shape[:2]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model_l(pixel_values=to_tensor(torch, rgb, args.device)[None]).logits
        return torch.softmax(F.interpolate(lg.float(), size=(H, W), mode="bilinear", align_corners=False), 1)[0, 1]

    def s3_soft(vis, variant):
        kind, ps, t = parse_variant(variant)
        soft = None
        for p in ps:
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
        return soft

    tune = [json.loads(l) for l in open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()]
    ev = [json.loads(l) for l in open(os.path.join(args.cache, args.eval_split, "meta.jsonl")) if l.strip()]
    agree = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(os.path.join(args.promptsel, args.eval_split, "promptsel_scores.csv"))):
        if r["kind"] == "agree":
            agree[(int(r["k"]), int(r["seed"]))][r["variant"]].append(float(r["score"]))
    k_inf = args.ks[0]
    var_inf = max(sorted(agree[(k_inf, 0)]), key=lambda v: np.mean(agree[(k_inf, 0)][v]))
    keep = {}

    for k in args.ks:
        idx = random.Random(1000 * k + 0).sample(range(len(tune)), k)
        data, sup_items = [], []
        for i in idx:
            gt, void = gt_of(args.train_split, tune[i]["stem"])
            lab = gt.astype(np.uint8)
            if void is not None:
                lab[void] = 255
            data.append((load_rgb(tune[i]["image"]), lab))
            sup_items.append((Image.open(tune[i]["image"]).convert("RGB"), gt, void))
        for rep in range(args.repeats):
            # T_L
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            sync()
            t = time.perf_counter()
            model_l = finetune(torch, data, 0, args.device, steps=args.steps_l)
            sync()
            record("T_L", k, rep, time.perf_counter() - t)
            model_l.zero_grad(set_to_none=True)
            # T_FT
            reset()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            sync()
            t = time.perf_counter()
            sup = []
            with torch.no_grad():
                for img, gt, void in sup_items:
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
            for m in heads:
                m.train()
            for p in params:
                p.requires_grad_(True)
            opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
            rng = random.Random(0)
            for step in range(args.steps_ft):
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
            sync()
            record("T_FT", k, rep, time.perf_counter() - t, extra=f"prompt={bp}")
            for m in heads:
                m.eval()
            for p in params:
                p.requires_grad_(False)
                p.grad = None
            ft_state = [p.detach().clone() for p in params]
            del opt, sup
            reset()
            # T_sel (zero-shot SAM3 weights)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            sup_stems = {tune[i]["stem"] for i in idx}
            todo = [r for r in tune if r["stem"] not in sup_stems][: args.sel_limit]
            sync()
            t = time.perf_counter()
            agg = defaultdict(list)
            with torch.no_grad():
                for rec in todo:
                    rgb = load_rgb(rec["image"])
                    pB = learner_prob(model_l, rgb)
                    img = Image.open(rec["image"]).convert("RGB")
                    vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
                    preds, inst = {}, {}
                    for p in PROMPTS:
                        o = model(vision_embeds=vis, text_embeds=txt[p][0], attention_mask=txt[p][1])
                        sc = torch.sigmoid(o.pred_logits[0])
                        if o.presence_logits is not None:
                            sc = sc * torch.sigmoid(o.presence_logits[0])
                        ml = o.pred_masks[0]
                        inst[p] = {}
                        for tt in TI:
                            sel = sc >= tt
                            mm = ml[sel].max(0).values if bool(sel.any()) else torch.full(ml.shape[1:], -1e4, device=dev)
                            inst[p][tt] = mm
                            preds[f"I_{p}_{tt}"] = mm > 0
                        s = torch.sigmoid(o.semantic_seg[0, 0])
                        if s.shape != ml.shape[1:]:
                            s = F.interpolate(s[None, None], size=ml.shape[1:], mode="bilinear", align_corners=False)[0, 0]
                        for tt in TS:
                            preds[f"S_{p}_{tt}"] = s >= tt
                    for a, b in UNIONS:
                        for tt in TI:
                            preds[f"I_{a}+{b}_{tt}"] = torch.maximum(inst[a][tt], inst[b][tt]) > 0
                    h, w = next(iter(preds.values())).shape
                    B = F.interpolate(pB[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0] >= 0.5
                    M = torch.stack(list(preds.values()))
                    inter = (M & B).flatten(1).sum(1).float()
                    uni = (M | B).flatten(1).sum(1).float()
                    iou = torch.where(uni > 0, inter / uni.clamp(min=1), torch.ones_like(uni)).cpu().numpy()
                    for v, x in zip(preds, iou):
                        agg[v].append(float(x))
            pick = max(sorted(agg), key=lambda v: np.mean(agg[v]))
            sync()
            record("T_sel", k, rep, time.perf_counter() - t, n=len(todo), extra=f"pick={pick}")
            if k == k_inf and rep == args.repeats - 1:
                keep = {"model_l": model_l, "ft": ft_state, "bp": bp}
            else:
                del model_l
            torch.cuda.empty_cache()

    # inference
    model_l, ft_state, bp = keep["model_l"], keep["ft"], keep["bp"]
    te, am = txt[bp]
    imgs = [(Image.open(r["image"]).convert("RGB"), load_rgb(r["image"])) for r in ev[: args.warmup + args.n]]

    def run_L(img, rgb):
        return (learner_prob(model_l, rgb) > 0.5).cpu().numpy()

    def run_S3(img, rgb):
        W, H = img.size
        vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
        s = s3_soft(vis, var_inf)
        return (F.interpolate(s[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0.5).cpu().numpy()

    def run_A(img, rgb):
        W, H = img.size
        p = learner_prob(model_l, rgb)
        vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
        s = F.interpolate(s3_soft(vis, var_inf)[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        return ((p + s) / 2 > 0.5).cpu().numpy()

    def run_FT(img, rgb):
        W, H = img.size
        vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
        mp, _ = maps(model(vision_embeds=vis, text_embeds=te, attention_mask=am))
        return upbin(mp[args.mode], H, W)

    def run_FTL(img, rgb):
        W, H = img.size
        p = learner_prob(model_l, rgb)
        vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
        mp, _ = maps(model(vision_embeds=vis, text_embeds=te, attention_mask=am))
        s = F.interpolate(torch.sigmoid(mp[args.mode].float())[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        return ((p + s) / 2 > 0.5).cpu().numpy()

    for name, fn, weights in [("inf_L", run_L, None), ("inf_S3", run_S3, orig), ("inf_A", run_A, orig),
                              ("inf_FT", run_FT, ft_state), ("inf_FT+L", run_FTL, ft_state)]:
        if weights is not None:
            with torch.no_grad():
                for p, o in zip(params, weights):
                    p.copy_(o)
        torch.cuda.empty_cache()
        with torch.no_grad():
            for img, rgb in imgs[: args.warmup]:
                fn(img, rgb)
            sync()
            torch.cuda.reset_peak_memory_stats(dev)
            for rep in range(args.inf_repeats):
                sync()
                t = time.perf_counter()
                for img, rgb in imgs[args.warmup:]:
                    fn(img, rgb)
                sync()
                record(name, k_inf, rep, time.perf_counter() - t, n=len(imgs) - args.warmup,
                       extra=f"variant={var_inf}" if "S3" in name or name == "inf_A" else "")
    print("done", flush=True)


if __name__ == "__main__":
    main()
