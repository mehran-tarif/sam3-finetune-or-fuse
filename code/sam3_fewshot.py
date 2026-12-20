"""Exploration: few-shot adaptation of SAM3 for plant segmentation, with the same k labelled tuning images
(same random draws) as fewshot_hires.py / fewshot_segformer.py. Nothing outside the k images is used to adapt.

Per (k, seed):
  prompt selection  the text prompt and output mode (I = union of instance masks with score >= .5,
                    S = semantic head >= .5) with the best mean IoU on the k support images
  ZS_<m>            zero-shot SAM3 with that prompt, mode m in {I, S}
  EX_<m>            + exemplar concept: one geometry token per ground-truth component box of the support
                    images (largest components, at most MAXEX in all) plus the mean cls token, encoded on
                    the support image and injected at query time (cross-image exemplars), with the text prompt
  PT_<m>            prompt tuning: a residual on the text embedding of that prompt (L x 256 parameters)
                    trained on the support images (h-flip augmented), loss = BCE + dice on the semantic head
                    and on the soft union of instance masks
  *_sel             mode chosen on the support images
Writes <out>/<eval_split>/sam3fs_per_image.csv.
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
VISUAL = "visual"
MAXEX = 20
TH = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lrs", type=float, nargs="+", default=None,
                    help="several prompt-tuning learning rates per draw; variants PT@<lr>_<mode>")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=KS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import Sam3Model, Sam3Processor
    from transformers.models.sam3.modeling_sam3 import Sam3GeometryEncoderOutput
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    proc = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.time()

    with torch.no_grad():
        txt = {}
        for p in PROMPTS + [VISUAL]:
            ti = proc(text=p, return_tensors="pt").to(dev)
            txt[p] = (model.get_text_features(**ti).pooler_output, ti.attention_mask)

    state = {"geo": None}

    def hook(_m, _a, _o):
        return Sam3GeometryEncoderOutput(last_hidden_state=state["geo"][0], attention_mask=state["geo"][1])
    model.geometry_encoder.register_forward_hook(lambda m, a, o: hook(m, a, o) if state["geo"] is not None else o)

    def run(vis, te, am, geo=None):
        extra = {}
        state["geo"] = geo
        if geo is not None:
            n = geo[0].shape[1] - 1
            extra = {"input_boxes": torch.full((1, n, 4), 0.5, device=dev),
                     "input_boxes_labels": torch.ones((1, n), dtype=torch.long, device=dev)}
        o = model(vision_embeds=vis, text_embeds=te, attention_mask=am, **extra)
        state["geo"] = None
        return o

    def maps(o):
        """-> dict mode -> low-res logit-like map (>0 = plant), plus differentiable probabilities"""
        sc = torch.sigmoid(o.pred_logits[0])
        if o.presence_logits is not None:
            sc = sc * torch.sigmoid(o.presence_logits[0])
        pm = torch.sigmoid(o.pred_masks[0])  # (Q,h,w)
        union = (sc[:, None, None] * pm).max(0).values
        sel = sc >= TH
        ml = o.pred_masks[0][sel].max(0).values if bool(sel.any()) else torch.full(pm.shape[1:], -1e4, device=dev)
        sem = o.semantic_seg[0, 0]
        return {"I": ml, "S": sem}, union, sem

    def upbin(m, H, W):
        return (F.interpolate(m[None, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0).cpu().numpy()

    def gt_of(split, stem):
        P = common.cache_paths(args.cache, split, stem)
        gt = read_png(P["gt"]) > 0
        void = read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None
        return gt, void

    meta = [json.loads(l) for l in open(os.path.join(args.cache, args.train_split, "meta.jsonl")) if l.strip()]
    lrs = args.lrs or [args.lr]
    ptname = (lambda lr: "PT") if len(lrs) == 1 else (lambda lr: f"PT@{lr:g}")
    same = args.eval_split == args.train_split  # tune-split selection run: support images are left out of eval
    configs = {}
    for k in args.ks:
        for s in args.seeds:
            idx = random.Random(1000 * k + s).sample(range(len(meta)), k)  # same draws as few_shot*.py
            sup = []
            with torch.no_grad():
                for i in idx:
                    rec = meta[i]
                    gt, void = gt_of(args.train_split, rec["stem"])
                    img = Image.open(rec["image"]).convert("RGB")
                    for flip in (False, True):
                        im = ImageOps.mirror(img) if flip else img
                        g = gt[:, ::-1] if flip else gt
                        v = None if void is None else (void[:, ::-1] if flip else void)
                        pi = proc(images=im, return_tensors="pt").to(dev)
                        sup.append({"vis": model.get_vision_features(pixel_values=pi.pixel_values), "gt": g,
                                    "void": v, "img": im, "flip": flip})
            # ---- prompt / mode selection on the support images (unflipped)
            score = {}
            with torch.no_grad():
                for p in PROMPTS:
                    for it in sup:
                        if it["flip"]:
                            continue
                        mp, _, _ = maps(run(it["vis"], *txt[p]))
                        H, W = it["gt"].shape
                        for m in ("I", "S"):
                            score.setdefault((p, m), []).append(fast_scores(upbin(mp[m], H, W), it["gt"], it["void"])["iou_code"])
            (bp, bm) = max(score, key=lambda q: np.mean(score[q]))
            # ---- exemplar concept from GT components
            comps = []
            for j, it in enumerate(sup):
                if it["flip"]:
                    continue
                n, lab, st, _ = cv2.connectedComponentsWithStats(it["gt"].astype(np.uint8), connectivity=8)
                H, W = it["gt"].shape
                for c in range(1, n):
                    x, y, w, h, a = st[c]
                    if a >= max(16, 1e-4 * H * W):
                        comps.append((a, j, [float(x), float(y), float(x + w), float(y + h)]))
            comps.sort(key=lambda z: -z[0])
            per = max(1, MAXEX // max(1, sum(1 for it in sup if not it["flip"])))
            chosen, cnt = [], {}
            for a, j, b in comps:
                if cnt.get(j, 0) < per and len(chosen) < MAXEX:
                    chosen.append((j, b))
                    cnt[j] = cnt.get(j, 0) + 1
            geo = None
            if chosen:
                bt, ct = [], []
                with torch.no_grad():
                    for j, b in chosen:
                        it = sup[j]
                        pi = proc(images=it["img"], input_boxes=[[b]], input_boxes_labels=[[1]], return_tensors="pt").to(dev)
                        g = model.geometry_encoder(box_embeddings=pi.input_boxes, box_mask=torch.ones_like(pi.input_boxes_labels, dtype=torch.bool),
                                                   box_labels=pi.input_boxes_labels, img_feats=it["vis"].fpn_hidden_states[:-1],
                                                   img_pos_embeds=it["vis"].fpn_position_encoding[:-1])
                        bt.append(g.last_hidden_state[:, :1])
                        ct.append(g.last_hidden_state[:, 1:2])
                feats = torch.cat(bt + [torch.stack(ct).mean(0)], dim=1)
                geo = (feats, torch.ones(1, feats.shape[1], dtype=torch.bool, device=dev))
            # ---- prompt tuning
            base, am = txt[bp]
            te_pt = {}
            for lr in lrs:
                delta = torch.zeros_like(base, requires_grad=True)
                opt = torch.optim.Adam([delta], lr=lr)
                rng = random.Random(s)
                hist = []
                for step in range(args.steps):
                    it = rng.choice(sup)
                    o = run(it["vis"], base + delta, am)
                    _, union, sem = maps(o)
                    h, w = sem.shape
                    y = torch.from_numpy(np.clip(cv2.resize(it["gt"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA), 0, 1)).to(dev)
                    vm = torch.ones_like(y) if it["void"] is None else \
                        torch.from_numpy((cv2.resize(it["void"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) < 0.5).astype(np.float32)).to(dev)
                    ps = torch.sigmoid(sem)
                    pu = union.clamp(1e-5, 1 - 1e-5)
                    loss = (F.binary_cross_entropy_with_logits(sem, y, weight=vm) +
                            1 - (2 * (ps * y * vm).sum() + 1) / ((ps * vm).sum() + (y * vm).sum() + 1) +
                            F.binary_cross_entropy(pu, y, weight=vm) +
                            1 - (2 * (pu * y * vm).sum() + 1) / ((pu * vm).sum() + (y * vm).sum() + 1))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    hist.append(float(loss))
                te_pt[ptname(lr)] = (base + delta).detach()
                m_ = am[0].bool()
                print(f"  PT loss {np.mean(hist[:20]):.3f} -> {np.mean(hist[-20:]):.3f}  |delta|/|base| "
                      f"{float(delta.detach()[0][m_].norm() / base[0][m_].norm()):.3f}", flush=True)
            # ---- modes for EX / PT chosen on support
            sel = {}
            with torch.no_grad():
                for name, kw in (("EX", {"geo": geo}), ("EXv", {"geo": geo, "te": txt[VISUAL][0], "am": txt[VISUAL][1]}),
                                 *[(nm, {"te": t}) for nm, t in te_pt.items()]):
                    sc = {"I": [], "S": []}
                    for it in sup:
                        if it["flip"]:
                            continue
                        te = kw.get("te", base)
                        if name.startswith("EX") and geo is None:
                            continue
                        mp, _, _ = maps(run(it["vis"], te, kw.get("am", am), kw.get("geo")))
                        H, W = it["gt"].shape
                        for m in ("I", "S"):
                            sc[m].append(fast_scores(upbin(mp[m], H, W), it["gt"], it["void"])["iou_code"])
                    sel[name] = max(sc, key=lambda m: np.mean(sc[m]) if sc[m] else 0)
            sel["ZS"] = bm
            configs[(k, s)] = {"prompt": bp, "geo": geo, "te_pt": te_pt, "sel": sel, "nex": len(chosen),
                               "sup": {meta[i]["stem"] for i in idx}}
            print(f"k={k} s={s} prompt={bp} mode={bm} nex={len(chosen)} sel={sel} {time.time() - t0:.0f}s", flush=True)
            del sup
            torch.cuda.empty_cache()

    ev = [json.loads(l) for l in open(os.path.join(args.cache, args.eval_split, "meta.jsonl")) if l.strip()]
    if args.limit:
        ev = ev[: args.limit]
    rows = []
    for n, rec in enumerate(ev):
        gt, void = gt_of(args.eval_split, rec["stem"])
        H, W = gt.shape
        with torch.no_grad():
            pi = proc(images=Image.open(rec["image"]).convert("RGB"), return_tensors="pt").to(dev)
            vis = model.get_vision_features(pixel_values=pi.pixel_values)
            for (k, s), c in configs.items():
                if same and rec["stem"] in c["sup"]:
                    continue
                base, am = txt[c["prompt"]]
                outs = {"ZS": maps(run(vis, base, am))[0]}
                for nm, t in c["te_pt"].items():
                    outs[nm] = maps(run(vis, t, am))[0]
                if c["geo"] is not None:
                    outs["EX"] = maps(run(vis, base, am, c["geo"]))[0]
                    outs["EXv"] = maps(run(vis, *txt[VISUAL], c["geo"]))[0]
                for name, mp in outs.items():
                    res = {f"{name}_I": upbin(mp["I"], H, W), f"{name}_S": upbin(mp["S"], H, W)}
                    res[f"{name}_sel"] = res[f"{name}_{c['sel'][name]}"]
                    for v, pr in res.items():
                        sc = fast_scores(pr, gt, void)
                        rows.append({"split": args.eval_split, "k": k, "seed": s, "stem": rec["stem"], "variant": v,
                                     "tp": sc["tp"], "fp": sc["fp"], "fn": sc["fn"], "tn": sc["tn"], "iou_code": sc["iou_code"]})
        if (n + 1) % 100 == 0:
            print(f"eval {n + 1}/{len(ev)} {time.time() - t0:.0f}s", flush=True)

    od = os.path.join(args.out, args.eval_split)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "sam3fs_per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({f"{k}_{s}": {"prompt": c["prompt"], "sel": c["sel"], "nex": c["nex"]} for (k, s), c in configs.items()},
              open(os.path.join(od, "configs.json"), "w"), indent=1)
    agg = {}
    for r in rows:
        agg.setdefault((r["k"], r["variant"]), {}).setdefault(r["seed"], []).append(r["iou_code"])
    for (k, v), d in sorted(agg.items()):
        means = [np.mean(x) for x in d.values()]
        print(f"RESULT k={k} {v:7s} mean={np.mean(means):.3f} sd={np.std(means):.3f}", flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
