"""Teacher-student stage 1 (ANALYSIS_PLAN.md, row 17). SAM3 fine-tuned on the k support images labels the other tuning
images; a SegFormer-B5 student is trained on the k true labels + these pseudo-labels.
Draws: random.Random(1000k+s).sample over the train split, as everywhere.
Stages per draw, each skipped when its files are complete (restart = same command):
  zsmaps   zero-shot SAM3 soft maps of the tune images at the draw's agree pick (sam3maps/<eval>/variants.json)
  teacher  sam3_ft.py recipe (lr 1e-5, 300 steps), then soft maps I, S and M = (I+S)/2 on unlabelled tune + eval images
  L1600    fewshot_segformer.finetune with 1600 steps on the k images
  stuFT / stuZS   sam3_pseudo.train_student, 1600 steps, hard labels (map > .5) on every pixel, no filter
  score    per-image rows from the saved maps: L800 (fsmaps), L1600, stuFT, stuZS, T_M, T_I, T_S, ZS
Labels of unlabelled tune images are never opened. All maps are uint8 PNG; every method is scored from its PNG (> .5).
Writes only under <out>: maps/, weights/, info/, rows/<k>_<s>.csv.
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
from fewshot_segformer import finetune, load_rgb
from run_methods import read_png
from sam3_ft import HEADS, PROMPTS, TH
from sam3_fuse import sam3_maps
from sam3_pseudo import predict, train_student


def put(path, m):
    """atomic PNG write, so a killed run leaves no half file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp.png"
    if not cv2.imwrite(tmp, m):
        raise IOError(path)
    os.replace(tmp, path)


def u8(t):
    return (t.float().clamp(0, 1) * 255).round().byte().cpu().numpy()


def load_map(path, H, W):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    return m.astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="..", help="folder that holds cache/, models/, fsmaps/, sam3maps/, sam3promptsel_full/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", default="pb_tune")
    ap.add_argument("--eval-split", default="pb_val")
    ap.add_argument("--draws", nargs="+", default=["5_0", "5_1", "5_2", "10_0", "10_1", "10_2"])
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--ft-steps", type=int, default=300)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--unl-limit", type=int, default=None, help="smoke only")
    ap.add_argument("--limit", type=int, default=None, help="smoke only")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--score-only", action="store_true", help="CPU: score whatever maps exist")
    args = ap.parse_args()
    tr, evs = args.train_split, args.eval_split
    args.cache, args.model = os.path.join(args.root, "cache"), os.path.join(args.root, "models", "sam3")
    t0 = time.time()
    rd = lambda sp: [json.loads(l) for l in open(os.path.join(args.cache, sp, "meta.jsonl")) if l.strip()]
    tune, ev = rd(tr), rd(evs)
    if args.limit:
        ev = ev[: args.limit]
    picks = json.load(open(os.path.join(args.root, "sam3maps", evs, "variants.json")))["picks"]
    sm = os.path.join(args.out, "maps")
    peak = lambda: "" if args.score_only else (f" | peak alloc {torch.cuda.max_memory_allocated() / 2**30:.1f}"
                                               f" reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {m}{peak()}", flush=True)

    def gt_of(split, stem):
        P = common.cache_paths(args.cache, split, stem)
        return read_png(P["gt"]) > 0, (read_png(P["void"]) > 0 if os.path.exists(P["void"]) else None)

    if not args.score_only:
        import torch
        import torch.nn.functional as F
        dev = torch.device(args.device)
        torch.cuda.set_device(dev)

    def teacher(k, s, idx, unl, d):
        """identical recipe to sam3_ft.py for one lr"""
        from transformers import Sam3Model, Sam3Processor
        proc = Sam3Processor.from_pretrained(args.model)
        model = Sam3Model.from_pretrained(args.model).to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        heads = [getattr(model, h) for h in HEADS]
        named = [(f"{h}.{n}", p) for h in HEADS for n, p in getattr(model, h).named_parameters()]
        params = [p for _, p in named]
        wpath, ipath = os.path.join(args.out, "weights", d, "teacher.pt"), os.path.join(args.out, "info", f"teacher_{d}.json")

        def maps(o):
            sc = torch.sigmoid(o.pred_logits[0])
            if o.presence_logits is not None:
                sc = sc * torch.sigmoid(o.presence_logits[0])
            union = (sc[:, None, None] * torch.sigmoid(o.pred_masks[0])).max(0).values
            sel = sc >= TH
            ml = o.pred_masks[0][sel].max(0).values if bool(sel.any()) else torch.full(o.pred_masks.shape[2:], -1e4, device=dev)
            return ml, o.semantic_seg[0, 0], union

        def dice(p, y, w):
            return 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)

        def text(p):
            ti = proc(text=p, return_tensors="pt").to(dev)
            return model.get_text_features(**ti).pooler_output, ti.attention_mask

        if os.path.exists(wpath) and os.path.exists(ipath):
            info = json.load(open(ipath))
            st = torch.load(wpath, map_location=dev)
            with torch.no_grad():
                for n, p in named:
                    p.copy_(st[n])
                te, am = text(info["prompt"])
            log(f"{d} teacher weights re-used, prompt={info['prompt']}")
        else:
            sup, score = [], {}
            with torch.no_grad():
                txt = {p: text(p) for p in PROMPTS}
                for i in idx:
                    gt, void = gt_of(tr, tune[i]["stem"])
                    img = Image.open(tune[i]["image"]).convert("RGB")
                    for flip in (False, True):
                        pi = proc(images=ImageOps.mirror(img) if flip else img, return_tensors="pt").to(dev)
                        sup.append({"vis": model.get_vision_features(pixel_values=pi.pixel_values),
                                    "gt": gt[:, ::-1].copy() if flip else gt,
                                    "void": None if void is None else (void[:, ::-1].copy() if flip else void), "flip": flip})
                for p in PROMPTS:
                    for it in sup:
                        if not it["flip"]:
                            ml, _, _ = maps(model(vision_embeds=it["vis"], text_embeds=txt[p][0], attention_mask=txt[p][1]))
                            H, W = it["gt"].shape
                            b = (F.interpolate(ml[None, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0).cpu().numpy()
                            score.setdefault(p, []).append(fast_scores(b, it["gt"], it["void"])["iou_code"])
            bp = max(score, key=lambda q: np.mean(score[q]))
            te, am = txt[bp]
            for m in heads:
                m.train()
            for p in params:
                p.requires_grad_(True)
            opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
            rng, hist = random.Random(s), []
            for _ in range(args.ft_steps):
                it = rng.choice(sup)
                _, sem, union = maps(model(vision_embeds=it["vis"], text_embeds=te, attention_mask=am))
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
            torch.cuda.empty_cache()
            os.makedirs(os.path.dirname(wpath), exist_ok=True)
            os.makedirs(os.path.dirname(ipath), exist_ok=True)
            torch.save({n: p.detach().cpu() for n, p in named}, wpath + ".tmp")
            os.replace(wpath + ".tmp", wpath)
            json.dump({"prompt": bp, "lr": args.lr, "steps": args.ft_steps, "support": [tune[i]["stem"] for i in idx],
                       "loss_first20": float(np.mean(hist[:20])), "loss_last20": float(np.mean(hist[-20:]))}, open(ipath, "w"), indent=1)
            log(f"{d} teacher trained prompt={bp} loss {np.mean(hist[:20]):.3f}->{np.mean(hist[-20:]):.3f}")
        with torch.no_grad():
            for sp, r in [(tr, r) for r in unl] + [(evs, r) for r in ev]:
                q = {m: os.path.join(sm, f"T_{m}", sp, d, r["stem"] + ".png") for m in "ISM"}
                if all(os.path.exists(v) for v in q.values()):
                    continue
                pi = proc(images=Image.open(r["image"]).convert("RGB"), return_tensors="pt").to(dev)
                ml, sem, _ = maps(model(vision_embeds=model.get_vision_features(pixel_values=pi.pixel_values),
                                        text_embeds=te, attention_mask=am))
                I, Sm = torch.sigmoid(ml.float()), torch.sigmoid(sem.float())
                if Sm.shape != I.shape:
                    Sm = F.interpolate(Sm[None, None], size=I.shape, mode="bilinear", align_corners=False)[0, 0]
                for m, v in (("I", I), ("S", Sm), ("M", (I + Sm) / 2)):
                    put(q[m], u8(v))
        del model, named, params, heads
        torch.cuda.empty_cache()
        log(f"{d} teacher maps done")

    def segformer(name, d, train):
        od = os.path.join(sm, name, evs, d)
        todo = [r for r in ev if not os.path.exists(os.path.join(od, r["stem"] + ".png"))]
        if not todo:
            return
        net = train()
        net.zero_grad(set_to_none=True)
        w = os.path.join(args.out, "weights", d, name + ".pt")
        os.makedirs(os.path.dirname(w), exist_ok=True)
        torch.save(net.state_dict(), w + ".tmp")
        os.replace(w + ".tmp", w)
        log(f"{d} {name} trained")
        for r in ev:   # all images from this one network, never a mix with an earlier interrupted run
            rgb = load_rgb(r["image"])
            put(os.path.join(od, r["stem"] + ".png"), (predict(torch, net, rgb, *rgb.shape[:2], args.device) * 255).round().astype(np.uint8))
        del net
        torch.cuda.empty_cache()
        log(f"{d} {name} eval maps done")

    for d in args.draws:
        k, s = map(int, d.split("_"))
        idx = random.Random(1000 * k + s).sample(range(len(tune)), k)
        sup = {tune[i]["stem"] for i in idx}
        assert len(sup) == k
        unl = [r for r in tune if r["stem"] not in sup][: args.unl_limit]
        var = picks[d]
        zp = lambda st: os.path.join(sm, "ZS", tr, var, st + ".png")
        tp = lambda st: os.path.join(sm, "T_M", tr, d, st + ".png")
        if not args.score_only:
            need = [r for r in unl if not os.path.exists(zp(r["stem"]))]
            if need:
                args.variant = var
                for st, m in sam3_maps(args, need).items():
                    put(zp(st), m)
                log(f"{d} zero-shot maps {len(need)} at {var}")
            chk = [os.path.join(sm, f"T_{m}", sp, d, r["stem"] + ".png") for m in "ISM" for sp, L in ((tr, unl), (evs, ev)) for r in L]
            if not all(map(os.path.exists, chk)):
                teacher(k, s, idx, unl, d)
            gt_data = []
            for i in idx:
                gt, void = gt_of(tr, tune[i]["stem"])
                lab = gt.astype(np.uint8)
                if void is not None:
                    lab[void] = 255
                gt_data.append((load_rgb(tune[i]["image"]), lab))
            segformer("L1600", d, lambda: finetune(torch, gt_data, s, args.device, steps=args.steps))
            for name, pf in (("stuFT", tp), ("stuZS", zp)):
                def train(pf=pf, name=name):
                    pl = []
                    for r in unl:
                        rgb = load_rgb(r["image"])
                        pl.append((rgb, (load_map(pf(r["stem"]), *rgb.shape[:2]) > 0.5).astype(np.uint8)))
                    log(f"{d} {name} pseudo-label foreground {np.mean([l.mean() for _, l in pl]):.4f}")
                    return train_student(torch, gt_data, pl, s, args.device, args.steps)
                segformer(name, d, train)
        src = {"L800": os.path.join(args.root, "fsmaps", evs, d), "ZS": os.path.join(args.root, "sam3maps", evs, var)}
        src.update({m: os.path.join(sm, m, evs, d) for m in ("L1600", "stuFT", "stuZS", "T_M", "T_I", "T_S")})
        rows = []
        for r in ev:
            gt, void = gt_of(evs, r["stem"])
            for m, dr in src.items():
                p = os.path.join(dr, r["stem"] + ".png")
                if args.score_only and not os.path.exists(p):
                    continue
                sc = fast_scores(load_map(p, *gt.shape) > 0.5, gt, void)
                rows.append({"split": evs, "k": k, "seed": s, "stem": r["stem"], "method": m,
                             **{c: sc[c] for c in ("tp", "fp", "fn", "tn", "iou_code")}})
        rp = os.path.join(args.out, "rows", d + ".csv")
        os.makedirs(os.path.dirname(rp), exist_ok=True)
        with open(rp + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        os.replace(rp + ".tmp", rp)
        log(f"RESULT {d} " + " ".join(f"{m}={np.mean([x['iou_code'] for x in rows if x['method'] == m]):.4f}"
                                      for m in src if any(x["method"] == m for x in rows)))
    log("done")


if __name__ == "__main__":
    main()
