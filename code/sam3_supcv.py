"""R1 (pre-registered 2026-12-16 03:20 in PLAN_compag.md): K-fold cross-validation INSIDE the k labelled support images,
to decide between fine-tuning SAM3 (FT) and training-free fusion (A = (p + s)/2 > .5) without any other labels.
Per draw (same draws as everywhere: random.Random(1000k+s).sample over the train split) and fold (K = min(5, k);
assignment random.Random(7000 + 1000k + s).shuffle):
  L  = few-shot SegFormer trained on the fold-train images (fewshot_segformer.finetune, seed s, 800 steps)
  FT = SAM3 heads fine-tuned on the fold-train images, recipe identical to sam3_ftfuse.py (prompt = best mode-I IoU on fold-train)
  S3 = zero-shot SAM3 soft map at the draw's agree variant (and at the tune variant), formula of sam3_fuse.sam3_maps
Held-out images get rows for FT_I, FT_S, FT_I+L, FT_S+L, A_agree, A_tune, L, S3_agree, S3_tune (iou_code).
Writes <out>/<eval_split>/supcv_per_image.csv (rewritten after every draw; finished draws are skipped on restart).
"""
import argparse
import csv
import json
import os
import random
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

PROMPTS = ["plant", "plants", "leaf", "leaves", "vegetation", "green plant", "crop", "weed", "flower"]
TH = 0.5
HEADS = ["detr_encoder", "detr_decoder", "mask_decoder", "dot_product_scoring"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--promptsel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True, help="only names the promptsel dir / output dir")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--tune-variant", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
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
    t0 = time.time()
    with torch.no_grad():
        txt = {}
        for p in PROMPTS:
            ti = proc(text=p, return_tensors="pt").to(dev)
            txt[p] = (model.get_text_features(**ti).pooler_output, ti.attention_mask)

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

    def soft_up(arr_u8, H, W):
        return cv2.resize(arr_u8, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0

    def zs_soft(vis, variant):
        """identical to sam3_fuse.sam3_maps (uint8 low-res)"""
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
        return (soft.clamp(0, 1) * 255).round().byte().cpu().numpy()

    def dice(p, y, w):
        return 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)

    meta = [json.loads(l) for l in open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()]
    pdir = os.path.join(args.promptsel, args.eval_split)
    support_ref = json.load(open(os.path.join(pdir, "support.json")))
    agree = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(os.path.join(pdir, "promptsel_scores.csv"))):
        if r["kind"] == "agree":
            agree[(int(r["k"]), int(r["seed"]))][r["variant"]].append(float(r["score"]))
    pick = {ks: max(sorted(sc), key=lambda v: np.mean(sc[v])) for ks, sc in agree.items()}

    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    out_csv = os.path.join(od, "supcv_per_image.csv")
    rows, info = [], {}
    if os.path.exists(out_csv):
        rows = list(csv.DictReader(open(out_csv)))
        info = json.load(open(os.path.join(od, "supcv_info.json")))
    done = {(int(r["k"]), int(r["seed"])) for r in rows}

    def save():
        tmp = out_csv + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, out_csv)
        json.dump(info, open(os.path.join(od, "supcv_info.json"), "w"), indent=1)

    for k in args.ks:
        for s in args.seeds:
            if (k, s) in done:
                continue
            idx = random.Random(1000 * k + s).sample(range(len(meta)), k)
            stems = [meta[i]["stem"] for i in idx]
            assert stems == support_ref[f"{k}_{s}"], (k, s)
            var_ag = pick[(k, s)]
            order = list(range(k))
            random.Random(7000 + 1000 * k + s).shuffle(order)
            K = min(args.folds, k)
            folds = [order[f::K] for f in range(K)]
            # per support image: gt/void/rgb
            items = []
            for i in idx:
                P = common.cache_paths(args.cache, args.train_split, meta[i]["stem"])
                gt = read_png(P["gt"]) > 0
                void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
                lab = gt.astype(np.uint8)
                if void is not None:
                    lab[void] = 255
                items.append({"stem": meta[i]["stem"], "gt": gt, "void": void, "lab": lab, "rgb": load_rgb(meta[i]["image"])})
            info[f"{k}_{s}"] = {"agree_variant": var_ag, "folds": [[items[j]["stem"] for j in f] for f in folds], "fold": {}}
            # phase A (v2, 2026-12-16 09:10, memory): all fold learners first, while no SAM3 features occupy the GPU
            pmap = {}
            for fi, test in enumerate(folds):
                train = [j for j in range(k) if j not in test]
                model_l = finetune(torch, [(items[j]["rgb"], items[j]["lab"]) for j in train], s, args.device)
                with torch.no_grad():
                    for j in test:
                        rgb = items[j]["rgb"]
                        H, W = rgb.shape[:2]
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = model_l(pixel_values=to_tensor(torch, rgb, args.device)[None]).logits
                        pr = torch.softmax(F.interpolate(lg.float(), size=(H, W), mode="bilinear", align_corners=False), 1)[0, 1]
                        pmap[j] = (pr * 255).round().byte().cpu().numpy().astype(np.float32) / 255.0  # same quantisation as fsmaps
                del model_l
                torch.cuda.empty_cache()
                print(f"  k={k} s={s} fold {fi}: learner {time.time() - t0:.0f}s", flush=True)
            # phase B: SAM3 vision features (+ flip) and zero-shot soft maps, then FT per fold
            reset()
            with torch.no_grad():
                for i, it in zip(idx, items):
                    img = Image.open(meta[i]["image"]).convert("RGB")
                    vis = {}
                    for flip in (False, True):
                        pi = proc(images=ImageOps.mirror(img) if flip else img, return_tensors="pt").to(dev)
                        vis[flip] = model.get_vision_features(pixel_values=pi.pixel_values)
                    it.update({"vis": vis, "s_ag": zs_soft(vis[False], var_ag), "s_tu": zs_soft(vis[False], args.tune_variant)})
            print(f"k={k} s={s} support prepared {time.time() - t0:.0f}s", flush=True)
            for fi, test in enumerate(folds):
                train = [j for j in range(k) if j not in test]
                # FT: prompt on fold-train (zero-shot, mode I), then 300 steps on fold-train (+ flips)
                reset()
                with torch.no_grad():
                    score = {}
                    for p in PROMPTS:
                        for j in train:
                            mp, _ = maps(model(vision_embeds=items[j]["vis"][False], text_embeds=txt[p][0], attention_mask=txt[p][1]))
                            H, W = items[j]["gt"].shape
                            score.setdefault(p, []).append(fast_scores(upbin(mp["I"], H, W), items[j]["gt"], items[j]["void"])["iou_code"])
                bp = max(score, key=lambda q: np.mean(score[q]))
                te, am = txt[bp]
                sup = []
                for j in train:
                    it = items[j]
                    for flip in (False, True):
                        sup.append({"vis": it["vis"][flip], "gt": it["gt"][:, ::-1].copy() if flip else it["gt"],
                                    "void": None if it["void"] is None else (it["void"][:, ::-1].copy() if flip else it["void"])})
                for m in heads:
                    m.train()
                for p in params:
                    p.requires_grad_(True)
                opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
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
                    p.grad = None
                del opt, sup
                print(f"  k={k} s={s} fold {fi}: FT prompt={bp} {time.time() - t0:.0f}s", flush=True)
                info[f"{k}_{s}"]["fold"][str(fi)] = {"prompt": bp, "loss": [round(float(np.mean(hist[:20])), 3),
                                                                              round(float(np.mean(hist[-20:])), 3)]}
                with torch.no_grad():
                    for j in test:
                        it = items[j]
                        gt, void = it["gt"], it["void"]
                        H, W = gt.shape
                        mp, _ = maps(model(vision_embeds=it["vis"][False], text_embeds=te, attention_mask=am))
                        p = pmap[j]
                        sag, stu = soft_up(it["s_ag"], H, W), soft_up(it["s_tu"], H, W)
                        preds = {"L": p > 0.5, "S3_agree": sag > 0.5, "S3_tune": stu > 0.5,
                                 "A_agree": (p + sag) / 2 > 0.5, "A_tune": (p + stu) / 2 > 0.5}
                        for md in ("I", "S"):
                            preds[f"FT_{md}"] = upbin(mp[md], H, W)
                            sf = soft_up((torch.sigmoid(mp[md].float()).clamp(0, 1) * 255).round().byte().cpu().numpy(), H, W)
                            preds[f"FT_{md}+L"] = (p + sf) / 2 > 0.5
                        for m_, pr in preds.items():
                            rows.append({"k": k, "seed": s, "fold": fi, "stem": it["stem"], "method": m_,
                                         "iou_code": fast_scores(pr, gt, void)["iou_code"]})
                reset()
                torch.cuda.empty_cache()
            del items
            torch.cuda.empty_cache()
            save()
            R = defaultdict(list)
            for r in rows:
                if int(r["k"]) == k and int(r["seed"]) == s:
                    R[r["method"]].append(float(r["iou_code"]))
            print(f"k={k} s={s} var={var_ag} " + " ".join(f"{m}={np.mean(v):.3f}" for m, v in sorted(R.items())) +
                  f" {time.time() - t0:.0f}s", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
