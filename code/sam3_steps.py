"""Small network (few-shot SegFormer) with 1600 training steps (ANALYSIS_PLAN.md, row 18). Restart = same command.
The six PB draws with k=5,10 and seeds 0-2 are the 1600-step networks of sam3_ts.py (folder <root>/sam3ts) and are re-used.
Stages: masks   92 zero-shot SAM3 variants on every tune image, packed bits (as sam3_promptsel.py)
        train   L1600 per draw, weights + probability maps on tune and eval (seed 0 on all datasets, then 1, then 2)
        pick    CPU: agreement picks with L1600; the L800 picks are recomputed as a control
        dump    zero-shot soft maps on eval for the picks that have none yet (as sam3_dump_maps.py)
Training stops when the next draw would not leave <reserve> seconds before the deadline.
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
from fewshot_segformer import finetune, load_rgb
from run_methods import read_png
from sam3_dump_maps import picks
from sam3_fuse import parse_variant
from sam3_promptsel import iou
from sam3_pseudo import predict
from sam3_ts import put
from sam3_zeroshot import PROMPTS, TI, TS, UNIONS

SETS = [("rf_tune", "rf_valid", "S_flower_0.7"), ("gf_val", "gf_test", "I_crop_0.6"), ("va_tune", "va_test", "S_crop_0.7"),
        ("cw_tune", "cw_test", "I_plants_0.5"), ("irf_tune", "irf_test", "S_plant_0.5"), ("pb_tune", "pb_val", "S_leaves_0.5")]
DONE_PB = {f"{k}_{s}" for k in (5, 10) for s in (0, 1, 2)}
NAMES = []
for _p in PROMPTS:
    NAMES += [f"I_{_p}_{t}" for t in TI] + [f"S_{_p}_{t}" for t in TS]
NAMES += [f"I_{a}+{b}_{t}" for a, b in UNIONS for t in TI]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="..", help="folder that holds cache/, models/, fsmaps/, sam3maps/, sam3promptsel_full/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", nargs="+", default=["masks", "train", "pick", "dump"])
    ap.add_argument("--sets", nargs="+", default=[e for _, e, _ in SETS])
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--deadline", type=float, default=None, help="epoch seconds")
    ap.add_argument("--reserve", type=float, default=900)
    ap.add_argument("--picks-name", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke only")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0, R, dev = time.time(), args.root, args.device
    sets = [x for x in SETS if x[1] in args.sets]
    cache = os.path.join(R, "cache")

    def rd(sp):
        L = [json.loads(l) for l in open(os.path.join(cache, sp, "meta.jsonl")) if l.strip()]
        return L

    cut = lambda L: L[: args.limit] if args.limit else L
    import torch
    import torch.nn.functional as F
    if set(args.stages) - {"pick"}:
        torch.cuda.set_device(torch.device(dev))

    def log(m):
        pk = f" | peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB" if set(args.stages) - {"pick"} else ""
        print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {m}{pk}", flush=True)

    sam = {}

    def get_sam():
        if not sam:
            from transformers import Sam3Model, Sam3Processor
            mp = os.path.join(R, "models", "sam3")
            sam["proc"] = Sam3Processor.from_pretrained(mp)
            sam["model"] = Sam3Model.from_pretrained(mp).to(dev).eval()
            sam["txt"] = {}
            with torch.no_grad():
                for p in PROMPTS:
                    ti = sam["proc"](text=p, return_tensors="pt").to(dev)
                    sam["txt"][p] = (sam["model"].get_text_features(**ti).pooler_output, ti.attention_mask)
        return sam["proc"], sam["model"], sam["txt"]

    def free_sam():
        sam.clear()
        torch.cuda.empty_cache()

    mpath = lambda sp, st: os.path.join(args.out, "masks", sp, st + ".npz")

    def masks():
        for tr, _, _ in sets:
            todo = [r for r in cut(rd(tr)) if not os.path.exists(mpath(tr, r["stem"]))]
            if not todo:
                continue
            proc, model, txt = get_sam()
            os.makedirs(os.path.join(args.out, "masks", tr), exist_ok=True)
            for rec in todo:
                img, preds, inst = Image.open(rec["image"]).convert("RGB"), {}, {}
                with torch.no_grad():
                    vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values)
                    for p in PROMPTS:
                        o = model(vision_embeds=vis, text_embeds=txt[p][0], attention_mask=txt[p][1])
                        sc = torch.sigmoid(o.pred_logits[0])
                        if o.presence_logits is not None:
                            sc = sc * torch.sigmoid(o.presence_logits[0])
                        ml, inst[p] = o.pred_masks[0], {}
                        for t in TI:
                            sel = sc >= t
                            m = ml[sel].max(0).values if bool(sel.any()) else torch.full(ml.shape[1:], -1e4, device=dev)
                            inst[p][t] = m
                            preds[f"I_{p}_{t}"] = m > 0
                        s = torch.sigmoid(o.semantic_seg[0, 0])
                        if s.shape != ml.shape[1:]:
                            s = F.interpolate(s[None, None], size=ml.shape[1:], mode="bilinear", align_corners=False)[0, 0]
                        for t in TS:
                            preds[f"S_{p}_{t}"] = s >= t
                    for a, b in UNIONS:
                        for t in TI:
                            preds[f"I_{a}+{b}_{t}"] = torch.maximum(inst[a][t], inst[b][t]) > 0
                M = torch.stack([preds[v] for v in NAMES]).cpu().numpy()
                q = mpath(tr, rec["stem"])
                np.savez(q + ".tmp.npz", bits=np.packbits(M), shape=M.shape)
                os.replace(q + ".tmp.npz", q)
            log(f"masks {tr} {len(todo)}")
        free_sam()

    def draw(tr, k, s):
        return random.Random(1000 * k + s).sample(range(len(tr)), k)

    def l1600(ev, d):
        """folder of the eval maps"""
        if ev == "pb_val" and d in DONE_PB:
            return os.path.join(R, "sam3ts", "maps", "L1600", ev, d)
        return os.path.join(args.out, "maps", ev, d)

    def write_maps(net, sp, od, recs):
        for r in recs:
            q = os.path.join(od, r["stem"] + ".png")
            if not os.path.exists(q):
                rgb = load_rgb(r["image"])
                put(q, (predict(torch, net, rgb, *rgb.shape[:2], dev) * 255).round().astype(np.uint8))

    def train():
        from transformers import SegformerForSemanticSegmentation
        longest = 0.0
        for s in args.seeds:
            for tr, ev, _ in sets:
                T, E = rd(tr), cut(rd(ev))
                for k in args.ks:
                    d, idx = f"{k}_{s}", draw(T, k, s)
                    sup = {T[i]["stem"] for i in idx}
                    unl = [r for r in cut(T) if r["stem"] not in sup]
                    jobs = [(tr, os.path.join(args.out, "maps", tr, d), unl), (ev, l1600(ev, d), E)]
                    if all(os.path.exists(os.path.join(o, r["stem"] + ".png")) for _, o, L in jobs for r in L):
                        continue
                    w = (os.path.join(R, "sam3ts", "weights", d, "L1600.pt") if ev == "pb_val" and d in DONE_PB
                         else os.path.join(args.out, "weights", ev, d + ".pt"))
                    a = time.time()
                    if os.path.exists(w):
                        net = SegformerForSemanticSegmentation.from_pretrained(common.SEGFORMER_WEIGHT, num_labels=2, ignore_mismatched_sizes=True)
                        net.load_state_dict(torch.load(w, map_location="cpu"))
                        net.to(dev).eval()
                    else:
                        assert ev != "pb_val" or d not in DONE_PB, w
                        if args.deadline and a + max(longest, 600) * 1.1 + args.reserve > args.deadline:
                            log(f"STOP before {ev} {d}: time cap")
                            return
                        data = []
                        for i in idx:
                            P = common.cache_paths(cache, tr, T[i]["stem"])
                            lab = (read_png(P["gt"]) > 0).astype(np.uint8)
                            if os.path.exists(P["void"]):
                                lab[read_png(P["void"]) > 0] = 255
                            data.append((load_rgb(T[i]["image"]), lab))
                        net = finetune(torch, data, s, dev, steps=args.steps)
                        net.zero_grad(set_to_none=True)
                        os.makedirs(os.path.dirname(w), exist_ok=True)
                        torch.save(net.state_dict(), w + ".tmp")
                        os.replace(w + ".tmp", w)
                    for sp, o, L in jobs:
                        write_maps(net, sp, o, L)
                    del net
                    torch.cuda.empty_cache()
                    longest = max(longest, time.time() - a)
                    log(f"DRAW {ev} {d} done in {time.time() - a:.0f}s")

    def agree(tr, folders):
        """draw -> variant -> mean IoU with the network's mask on the unlabelled tune images"""
        T, res = rd(tr), {}
        sc = {d: {v: [] for v in NAMES} for d in folders}
        for r in cut(T):
            z = np.load(mpath(tr, r["stem"]))
            n, h, w = z["shape"]
            M = np.unpackbits(z["bits"], count=n * h * w).reshape(n, h, w).astype(bool)
            for d, (fo, sup) in folders.items():
                if r["stem"] in sup:
                    continue
                p = cv2.imread(os.path.join(fo, r["stem"] + ".png"), cv2.IMREAD_GRAYSCALE)
                B = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) >= 128
                for v, m in zip(NAMES, M):
                    sc[d][v].append(iou(m, B))
        for d in folders:
            res[d] = {v: float(np.mean(x)) for v, x in sc[d].items()}
        return res

    def pick():
        out = {}
        for tr, ev, tv in sets:
            T = rd(tr)
            f8, f16 = {}, {}
            for k in args.ks:
                for s in args.seeds:
                    d = f"{k}_{s}"
                    sup = {T[i]["stem"] for i in draw(T, k, s)}
                    f8[d] = (os.path.join(R, "fsmaps", tr, d), sup)
                    o = os.path.join(args.out, "maps", tr, d)
                    if all(os.path.exists(os.path.join(o, r["stem"] + ".png")) for r in cut(T) if r["stem"] not in sup):
                        f16[d] = (o, sup)
            A8, A16 = agree(tr, f8), agree(tr, f16)
            best = lambda sc: max(sorted(sc), key=lambda v: sc[v])
            old = picks(os.path.join(R, "sam3promptsel_full"), ev)
            out[ev] = {"tune": tv, "stored800": {d: old[d] for d in f8}, "again800": {d: best(A8[d]) for d in f8},
                       "pick1600": {d: best(A16[d]) for d in f16}, "agree1600": A16}
            log(f"PICK {ev} control {'OK' if out[ev]['stored800'] == out[ev]['again800'] else 'DIFFERENT'} "
                f"800 {out[ev]['stored800']} 1600 {out[ev]['pick1600']}")
        json.dump(out, open(os.path.join(args.out, args.picks_name), "w"), indent=1)

    def dump():
        P = json.load(open(os.path.join(args.out, args.picks_name)))
        for tr, ev, tv in sets:
            q = P[ev]
            vs = [v for v in sorted({tv, *q["stored800"].values(), *q["pick1600"].values()})
                  if not os.path.isdir(os.path.join(R, "sam3maps", ev, v))]
            od = os.path.join(args.out, "zs", ev)
            E = [r for r in cut(rd(ev)) if any(not os.path.exists(os.path.join(od, v, r["stem"] + ".png")) for v in vs)]
            if not E:
                continue
            proc, model, txt = get_sam()
            for r in E:
                with torch.no_grad():
                    vis = model.get_vision_features(pixel_values=proc(images=Image.open(r["image"]).convert("RGB"), return_tensors="pt").to(dev).pixel_values)
                    outs = {}
                    for v in vs:
                        kind, ps, t = parse_variant(v)
                        soft = None
                        for p in ps:
                            if p not in outs:
                                outs[p] = model(vision_embeds=vis, text_embeds=txt[p][0], attention_mask=txt[p][1])
                            o = outs[p]
                            if kind == "I":
                                sc = torch.sigmoid(o.pred_logits[0])
                                if o.presence_logits is not None:
                                    sc = sc * torch.sigmoid(o.presence_logits[0])
                                sel = sc >= t
                                s = torch.sigmoid(o.pred_masks[0][sel].max(0).values) if bool(sel.any()) else torch.zeros(o.pred_masks.shape[2:], device=dev)
                            else:
                                s = torch.sigmoid(o.semantic_seg[0, 0])
                                s = torch.where(s < t, 0.5 * s / t, 0.5 + 0.5 * (s - t) / (1 - t))
                            soft = s if soft is None else torch.maximum(soft, s)
                        put(os.path.join(od, v, r["stem"] + ".png"), (soft.clamp(0, 1) * 255).round().byte().cpu().numpy())
            log(f"dump {ev} {len(E)} images, variants {vs}")
        free_sam()

    os.makedirs(args.out, exist_ok=True)
    for st in args.stages:
        log(f"stage {st}")
        {"masks": masks, "train": train, "pick": pick, "dump": dump}[st]()
    log("done")


if __name__ == "__main__":
    main()
