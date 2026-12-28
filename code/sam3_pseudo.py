"""Exploration: SAM3 as a semi-supervised teacher for few-shot plant segmentation.
Per draw (k, seed; same draws as fewshot_segformer.py):
  1. teacher T  = SegFormer-B5 fine-tuned on the k labelled tune images (as before)
  2. pseudo-labels on the remaining (unlabelled) tune images, one of
       s3     SAM3 soft map s: 1 if s>=.7, 0 if s<=.3, else ignore
       agree  1 where s>.5 and pT>.5, 0 where both <.5, else ignore
       avg    a=(pT+s)/2: 1 if a>=.5+m, 0 if a<=.5-m (m=.2), else ignore
  3. student = SegFormer-B5 trained from the ADE weights on k GT + pseudo-labelled images (half of each batch GT)
Eval variants per model M in {T, S_<pl>}: <M>_pix, <M>_comp (SAM2 per component), <M>_A (=(pM+s)/2>.5), <M>_Acomp;
plus S3 (k=0). Rows for the eval split and for the tune split minus the support (role=tune).
Writes <out>/<eval_split>/pseudo_per_image.csv.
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
from fewshot_segformer import S, SEEDS, finetune, load_rgb, to_tensor
from run_methods import build_predictor, inject_features, read_png
from sam3_fuse import sam3_maps

PLS = ["s3", "agree", "avg"]


def crop_flip(rgb, lab, rng, torch, device):
    H, W = lab.shape
    sc = rng.uniform(0.5, 1.0)
    h, w = max(8, int(H * sc)), max(8, int(W * sc))
    y0, x0 = rng.randint(0, H - h), rng.randint(0, W - w)
    im, lb = rgb[y0:y0 + h, x0:x0 + w], lab[y0:y0 + h, x0:x0 + w]
    if rng.random() < 0.5:
        im, lb = im[:, ::-1], lb[:, ::-1]
    if rng.random() < 0.5:
        im, lb = im[::-1], lb[::-1]
    x = to_tensor(torch, np.ascontiguousarray(im), device)
    y = torch.from_numpy(cv2.resize(np.ascontiguousarray(lb), (S, S), interpolation=cv2.INTER_NEAREST)).long().to(device)
    return x, y


def train_student(torch, gt_data, pl_data, seed, device, steps, bs=4):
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
        xs, ys = [], []
        for b in range(bs):
            src = gt_data if b < bs // 2 else pl_data
            x, y = crop_flip(*src[rng.randrange(len(src))], rng, torch, device)
            xs.append(x)
            ys.append(y)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(pixel_values=torch.stack(xs)).logits
        logits = torch.nn.functional.interpolate(logits.float(), size=(S, S), mode="bilinear", align_corners=False)
        loss = lossf(logits, torch.stack(ys))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def predict(torch, model, rgb, H, W, device):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(pixel_values=to_tensor(torch, rgb, device)[None]).logits
    return torch.softmax(torch.nn.functional.interpolate(lg.float(), size=(H, W), mode="bilinear",
                                                         align_corners=False), 1)[0, 1].cpu().numpy()


def pseudo(kind, s, p):
    lab = np.full(s.shape, 255, np.uint8)
    if kind == "s3":
        lab[s >= 0.7], lab[s <= 0.3] = 1, 0
    elif kind == "agree":
        lab[(s > 0.5) & (p > 0.5)], lab[(s < 0.5) & (p < 0.5)] = 1, 0
    else:
        a = (p + s) / 2
        lab[a >= 0.7], lab[a <= 0.3] = 1, 0
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ks", type=int, nargs="+", default=[5])
    ap.add_argument("--pls", nargs="+", default=PLS)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--tsteps", type=int, default=800)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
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
    pool = tune[: args.tune_limit] if args.tune_limit else tune
    draws = [(k, s, random.Random(1000 * k + s).sample(range(len(tune)), k)) for k in args.ks for s in args.seeds]
    s3 = sam3_maps(args, tune + ev)
    print(f"sam3 maps {len(s3)} {time.time() - t0:.0f}s", flush=True)

    rgbs = {r["stem"]: load_rgb(r["image"]) for r in tune}
    models = {}
    for k, sd, idx in draws:
        sup = {tune[i]["stem"] for i in idx}
        gt_data = []
        for i in idx:
            P = common.cache_paths(args.cache, args.train_split, tune[i]["stem"])
            lab = (read_png(P["gt"]) > 0).astype(np.uint8)
            if os.path.exists(P["void"]):
                lab[read_png(P["void"]) > 0] = 255
            gt_data.append((rgbs[tune[i]["stem"]], lab))
        T = finetune(torch, gt_data, sd, args.device, steps=args.tsteps)
        T.zero_grad(set_to_none=True); T.eval()
        models[(k, sd, "T")] = T
        unl = [r for r in pool if r["stem"] not in sup]
        pT = {}
        for r in unl:
            H, W = rgbs[r["stem"]].shape[:2]
            pT[r["stem"]] = predict(torch, T, rgbs[r["stem"]], H, W, args.device)
        print(f"teacher k={k} s={sd} {time.time() - t0:.0f}s", flush=True)
        for kind in args.pls:
            pl_data, cover = [], []
            for r in unl:
                H, W = rgbs[r["stem"]].shape[:2]
                sm = cv2.resize(s3[r["stem"]], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                lab = pseudo(kind, sm, pT[r["stem"]])
                cover.append(float((lab != 255).mean()))
                pl_data.append((rgbs[r["stem"]], lab))
            St = train_student(torch, gt_data, pl_data, sd, args.device, args.steps)
            St.zero_grad(set_to_none=True); St.eval()
            models[(k, sd, f"S_{kind}")] = St
            del St, pl_data
            torch.cuda.empty_cache()
            print(f"student {kind} k={k} s={sd} labelled-frac={np.mean(cover):.3f} {time.time() - t0:.0f}s", flush=True)
        del pT
    support = {(k, sd): {tune[i]["stem"] for i in idx} for k, sd, idx in draws}

    pred, _ = build_predictor(args.device)
    run = Runner(pred, torch)
    rows = []
    jobs = [(args.train_split, "tune", r) for r in pool] + [(args.eval_split, "eval", r) for r in ev]
    for n, (split, role, rec) in enumerate(jobs):
        stem = rec["stem"]
        P = common.cache_paths(args.cache, split, stem)
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        H, W = gt.shape
        min_area = max(16, int(1e-4 * H * W))
        s = cv2.resize(s3[stem], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        rgb = rgbs.get(stem)
        if rgb is None:
            rgb = load_rgb(rec["image"])
        inject_features(pred, torch, P["sam2"], args.device)
        res = {}
        with torch.no_grad():
            res[(0, -1, "S3")] = s > 0.5
            for (k, sd, name), model in models.items():
                if role == "tune" and stem in support[(k, sd)]:
                    continue
                p = predict(torch, model, rgb, H, W, args.device)
                A = (p + s) / 2 > 0.5
                res[(k, sd, f"{name}_pix")] = p > 0.5
                res[(k, sd, f"{name}_comp")] = run.per_component(p > 0.5, min_area)[0]
                res[(k, sd, f"{name}_A")] = A
                res[(k, sd, f"{name}_Acomp")] = run.per_component(A, min_area)[0]
        for (k, sd, v), pr in res.items():
            sc = fast_scores(pr, gt, void)
            rows.append({"split": split, "role": role, "k": k, "seed": sd, "stem": stem, "variant": v,
                         "tp": sc["tp"], "fp": sc["fp"], "fn": sc["fn"], "tn": sc["tn"], "iou_code": sc["iou_code"]})
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)

    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "pseudo_per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault((r["role"], r["k"], r["variant"]), {}).setdefault(r["seed"], []).append(r["iou_code"])
    for (role, k, v), d in sorted(agg.items()):
        m = [np.mean(x) for x in d.values()]
        print(f"RESULT {role} k={k} {v:14s} mean={np.mean(m):.3f} sd={np.std(m):.3f}", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
