"""Masks for the qualitative figure (Fig. masks): for a few (eval split, k) cells, seed 0, one eval image per cell,
the masks of SAM3 (frozen, agreement-selected variant), the SegFormer learner L, fusion (Fuse) and fine-tuning (FT).

Image rule (fixed before looking at any mask): in the cell (k, seed 0), per-image difference d = IoU(Fuse) - IoU(FT,
first run of the per-k pick) from the released per-image results; the image whose d is closest to the median d of
the cell (ties: first stem in sorted order). So the panel shows a typical image of that cell, not a chosen success.

Fuse and L are rebuilt exactly as sam3_e2e.py (saved SegFormer map p of the same draw, SAM3 soft map s of the
agreement-selected variant, (p + s)/2 > .5). FT is trained again with the code of sam3_ftfuse.py (same draw, prompt
rule, learning rate, mode, 300 steps); repeated FT runs are not bit-identical (Section R2), so the script prints the
IoU of the re-run next to the logged one.
usage (code/ on rigel): python fig_masks.py --bundle B --cache ../cache --model ../models/sam3 --maps ../fsmaps
                        --promptsel ../sam3promptsel_full --out ../fig_masks --device cuda:1
Writes <out>/<SHORT>_k<k>/{img.jpg, gt.png, void.png, S3.png, L.png, Fuse.png, FT.png} and <out>/panels.json.
"""
import argparse
import csv
import gzip
import json
import os
import random
import time
from collections import defaultdict
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageOps

import common
from ablations import fast_scores
from run_methods import read_png
from sam3_fuse import sam3_maps

CELLS = [("rf_valid", "rf_tune", 5), ("va_test", "va_tune", 1), ("va_test", "va_tune", 5), ("irf_test", "irf_tune", 5)]
SHORT = {"rf_valid": "RF", "va_test": "VA", "irf_test": "IRF"}
SEED = 0
PROMPTS = ["plant", "plants", "leaf", "leaves", "vegetation", "green plant", "crop", "weed", "flower"]
HEADS = ["detr_encoder", "detr_decoder", "mask_decoder", "dot_product_scoring"]
TH = 0.5
STEPS = 300


def rows(path):
    with gzip.open(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def pick_image(bundle, ev, k):
    cfg = json.load(open(os.path.join(bundle, "config.json")))
    lr, md = cfg["PICK"][ev][str(k)]
    name = "ft_run0.csv.gz" if [lr, md] == cfg["SINGLE"][ev] else f"ft_kpick_lr{lr}_rep0.csv.gz"
    ft = {r["stem"]: float(r["iou_code"]) for r in rows(os.path.join(bundle, ev, name))
          if r["variant"] == f"FT_{md}" and int(r["k"]) == k and int(r["seed"]) == SEED}
    fu = {r["stem"]: float(r["iou_code"]) for r in rows(os.path.join(bundle, ev, "ours.csv.gz"))
          if r["set"] == "agree" and r["method"] == "A" and int(r["k"]) == k and int(r["seed"]) == SEED}
    L = {r["stem"]: float(r["iou_code"]) for r in rows(os.path.join(bundle, ev, "ours.csv.gz"))
         if r["set"] == "tune" and r["method"] == "B_pix" and int(r["k"]) == k and int(r["seed"]) == SEED}
    stems = sorted(set(ft) & set(fu))
    d = np.array([fu[s] - ft[s] for s in stems])
    med = float(np.median(d))
    st = stems[int(np.argmin(np.abs(d - med)))]
    return dict(stem=st, lr=float(lr), mode=md, logged=dict(FT=ft[st], Fuse=fu[st], L=L.get(st)), median_d=med, n=len(stems))


def agree_pick(promptsel, ev, k):
    sc = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(promptsel, ev, "promptsel_scores.csv"))):
        if r["kind"] == "agree" and int(r["k"]) == k and int(r["seed"]) == SEED:
            sc[r["variant"]].append(float(r["score"]))
    return max(sorted(sc), key=lambda v: np.mean(sc[v]))


def main():
    ap = argparse.ArgumentParser()
    for a in ("--bundle", "--cache", "--model", "--maps", "--promptsel", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import Sam3Model, Sam3Processor
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    t0 = time.time()

    def gt_of(split, stem):
        P = common.cache_paths(args.cache, split, stem)
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        return gt, void

    panels = []
    for ev, tr, k in CELLS:
        sel = pick_image(args.bundle, ev, k)
        sel.update(ev=ev, train=tr, k=k, variant=agree_pick(args.promptsel, ev, k))
        fg = json.load(open(os.path.join(args.bundle, "support_fg.json")))[ev][f"{k}_{SEED}"]["frac"]
        assert fg >= 0.01, "empty-support draw: the guard would replace fusion, choose another cell"
        panels.append(sel)
        print(ev, k, sel, flush=True)

    # SAM3 component of fusion (frozen, agreement-selected variant) + Fuse + L: deterministic, exact rebuild
    evmeta = {}
    for p in panels:
        evmeta[p["ev"]] = {json.loads(l)["stem"]: json.loads(l) for l in open(os.path.join(args.cache, p["ev"], "meta.jsonl")) if l.strip()}
    masks = {}
    for p in panels:
        rec = evmeta[p["ev"]][p["stem"]]
        s_low = sam3_maps(SimpleNamespace(model=args.model, device=args.device, variant=p["variant"]), [rec])[p["stem"]]
        gt, void = gt_of(p["ev"], p["stem"])
        H, W = gt.shape
        s = cv2.resize(s_low, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        pm = cv2.imread(os.path.join(args.maps, p["ev"], f"{p['k']}_{SEED}", p["stem"] + ".png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        masks[(p["ev"], p["k"])] = dict(S3=s > 0.5, L=pm > 0.5, Fuse=(pm + s) / 2 > 0.5, gt=gt, void=void, image=rec["image"])

    # FT: same training as sam3_ftfuse.py
    proc = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model).to(dev).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    heads = [getattr(model, h) for h in HEADS]
    params = [q for m in heads for q in m.parameters()]
    orig = [q.detach().clone() for q in params]
    with torch.no_grad():
        txt = {}
        for q in PROMPTS:
            ti = proc(text=q, return_tensors="pt").to(dev)
            txt[q] = (model.get_text_features(**ti).pooler_output, ti.attention_mask)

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

    for p in panels:
        k, s = p["k"], SEED
        meta = [json.loads(l) for l in open(os.path.join(args.cache, p["train"], "meta.jsonl")) if l.strip()]
        with torch.no_grad():
            for q, o in zip(params, orig):
                q.copy_(o)
        idx = random.Random(1000 * k + s).sample(range(len(meta)), k)
        sup = []
        with torch.no_grad():
            for i in idx:
                gt, void = gt_of(p["train"], meta[i]["stem"])
                img = Image.open(meta[i]["image"]).convert("RGB")
                for flip in (False, True):
                    pi = proc(images=ImageOps.mirror(img) if flip else img, return_tensors="pt").to(dev)
                    sup.append({"vis": model.get_vision_features(pixel_values=pi.pixel_values),
                                "gt": gt[:, ::-1].copy() if flip else gt,
                                "void": None if void is None else (void[:, ::-1].copy() if flip else void), "flip": flip})
            score = {}
            for q in PROMPTS:
                for it in sup:
                    if not it["flip"]:
                        mp, _ = maps(model(vision_embeds=it["vis"], text_embeds=txt[q][0], attention_mask=txt[q][1]))
                        H, W = it["gt"].shape
                        score.setdefault(q, []).append(fast_scores(upbin(mp["I"], H, W), it["gt"], it["void"])["iou_code"])
        bp = max(score, key=lambda q: np.mean(score[q]))
        te, am = txt[bp]
        for m in heads:
            m.train()
        for q in params:
            q.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=p["lr"], weight_decay=0.01)
        rng = random.Random(s)
        for step in range(STEPS):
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
        for m in heads:
            m.eval()
        for q in params:
            q.requires_grad_(False)
            q.grad = None
        del opt, sup
        torch.cuda.empty_cache()
        M = masks[(p["ev"], k)]
        H, W = M["gt"].shape
        with torch.no_grad():
            pi = proc(images=Image.open(M["image"]).convert("RGB"), return_tensors="pt").to(dev)
            vis = model.get_vision_features(pixel_values=pi.pixel_values)
            M["FT"] = upbin(maps(model(vision_embeds=vis, text_embeds=te, attention_mask=am))[0][p["mode"]], H, W)
        p["prompt"] = bp
        p["rerun"] = {n: fast_scores(M[n], M["gt"], M["void"])["iou_code"] for n in ("S3", "L", "Fuse", "FT")}
        d = os.path.join(args.out, f"{SHORT[p['ev']]}_k{k}")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, "img.jpg"), cv2.imread(M["image"], cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        for n in ("gt", "S3", "L", "Fuse", "FT"):
            cv2.imwrite(os.path.join(d, f"{n}.png"), M[n].astype(np.uint8) * 255)
        if M["void"] is not None:
            cv2.imwrite(os.path.join(d, "void.png"), M["void"].astype(np.uint8) * 255)
        print(f"{p['ev']} k={k} {p['stem']} logged {p['logged']} rerun {p['rerun']} {time.time() - t0:.0f}s", flush=True)
    json.dump(panels, open(os.path.join(args.out, "panels.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
