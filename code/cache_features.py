"""E2 (+ input for E1): run every GPU model once per image and cache its raw outputs.

For each image of each requested split this writes, under <out>/<split>/:
  gt/<stem>.png         ground-truth plant mask (0/255)
  void/<stem>.png       ignore region (GrowliFlower only)
  sf_label/<stem>.png   SegFormer argmax label (0..149) at original resolution
  sf_conf/<stem>.png    SegFormer max softmax probability, 0..255
  sf_p_<map>/<stem>.png SegFormer probability mass of the mapping's plant classes, 0..255
  m2f_label/<stem>.png  Mask2Former panoptic label id per pixel (255 = no segment)
  sam2/<stem>.npz       SAM2 image features (image_embed, hr0, hr1) + orig_hw
  meta.jsonl            one line per image: size, GPU timings, Mask2Former segments
The SegFormer / Mask2Former / SAM2 calls copy evaluate.py (commit f3d64d15) exactly,
so any method can later be recomputed from the cache without a GPU.

Usage:
  python cache_features.py --out ../cache --splits rf_valid --device cuda:0
  python cache_features.py ... --limit 5          # smoke test
"""
import argparse
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

import common


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def load_models(dev):
    from transformers import (Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor,
                              SegformerForSemanticSegmentation, SegformerImageProcessor)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    sf_proc = SegformerImageProcessor.from_pretrained(common.SEGFORMER_WEIGHT)
    sf_model = SegformerForSemanticSegmentation.from_pretrained(common.SEGFORMER_WEIGHT).to(dev).eval()
    mf_proc = Mask2FormerImageProcessor.from_pretrained(common.MASK2FORMER_WEIGHT)
    mf_model = Mask2FormerForUniversalSegmentation.from_pretrained(common.MASK2FORMER_WEIGHT).to(dev).eval()
    sam2 = build_sam2(common.SAM2_CONFIG, common.SAM2_CHECKPOINT, device=str(dev))
    return sf_proc, sf_model, mf_proc, mf_model, SAM2ImagePredictor(sam2)


def check_labels(sf_model, mf_model):
    """Fail loudly if the checkpoints' label dictionaries differ from the indices we map."""
    sf = sf_model.config.id2label
    mf = mf_model.config.id2label
    expect_sf = {4: "tree", 9: "grass", 17: "plant", 29: "field", 66: "flower", 72: "palm", 125: "pot"}
    expect_mf = {58: "potted plant", 88: "flower", 116: "tree-merged", 125: "grass-merged"}
    for k, v in expect_sf.items():
        assert v in sf[k].lower(), f"SegFormer id {k} is {sf[k]!r}, expected {v!r}"
    for k, v in expect_mf.items():
        assert mf[k].lower() == v, f"Mask2Former id {k} is {mf[k]!r}, expected {v!r}"
    return {"segformer_num_labels": len(sf), "mask2former_num_labels": len(mf),
            "segformer_mapped": {k: sf[k] for k in expect_sf}, "mask2former_mapped": {k: mf[k] for k in expect_mf}}


def save_png(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, arr):
        raise IOError(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", required=True, choices=list(common.SPLITS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--feat-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N images per split (smoke test)")
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    sf_proc, sf_model, mf_proc, mf_model, predictor = load_models(dev)
    labels_info = check_labels(sf_model, mf_model)
    sf_sets = {name: torch.tensor(m["sf"], device=dev) for name, m in common.MAPPINGS.items()}

    os.makedirs(args.out, exist_ok=True)
    import sam2 as _sam2, transformers as _tf
    info = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "transformers": _tf.__version__, "sam2_path": os.path.dirname(_sam2.__file__),
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
            "segformer": common.SEGFORMER_WEIGHT, "mask2former": common.MASK2FORMER_WEIGHT,
            "sam2_config": common.SAM2_CONFIG, "sam2_checkpoint": common.SAM2_CHECKPOINT,
            "feat_dtype": args.feat_dtype, "mappings": common.MAPPINGS, **labels_info}
    with open(os.path.join(args.out, f"run_info_{'_'.join(args.splits)}.json"), "w") as f:
        json.dump(info, f, indent=2)

    np_dtype = np.float16 if args.feat_dtype == "float16" else np.float32
    for split in args.splits:
        items = common.list_items(split)
        if args.limit:
            items = items[: args.limit]
        meta_path = os.path.join(args.out, split, "meta.jsonl")
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)
        done = set()
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                done = {json.loads(l)["stem"] for l in f if l.strip()}
        print(f"[{split}] {len(items)} images, {len(done)} already cached", flush=True)

        with open(meta_path, "a") as meta_f:
            for k, item in enumerate(items):
                if item["stem"] in done:
                    continue
                P = common.cache_paths(args.out, split, item["stem"])
                image = Image.open(item["image"]).convert("RGB")
                W, H = image.size
                gt, void = common.load_gt(item)
                assert gt.shape == (H, W), (item["stem"], gt.shape, (H, W))
                save_png(P["gt"], gt.astype(np.uint8) * 255)
                if void is not None:
                    save_png(P["void"], void.astype(np.uint8) * 255)
                t = {}

                # SegFormer (as evaluate.py: processor -> logits -> bilinear upsample -> argmax)
                sync(dev); t0 = time.perf_counter()
                with torch.no_grad():
                    inputs = {k_: v.to(dev) for k_, v in sf_proc(images=image, return_tensors="pt").items()}
                    logits = sf_model(**inputs).logits
                    up = torch.nn.functional.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
                    sf_label = up.argmax(dim=1)[0]
                    prob = up.softmax(dim=1)[0]
                    conf = prob.max(dim=0).values
                    p_maps = {name: prob.index_select(0, idx).sum(0) for name, idx in sf_sets.items()}
                sync(dev); t["segformer_ms"] = (time.perf_counter() - t0) * 1000
                save_png(P["sf_label"], sf_label.to(torch.uint8).cpu().numpy())
                save_png(P["sf_conf"], (conf * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy())
                for name, pm in p_maps.items():
                    save_png(P["sf_p"](name), (pm * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy())
                del logits, up, prob, conf, p_maps

                # Mask2Former (as evaluate.py: panoptic post-processing with default thresholds)
                sync(dev); t0 = time.perf_counter()
                with torch.no_grad():
                    inputs = {k_: v.to(dev) for k_, v in mf_proc(images=image, return_tensors="pt").items()}
                    out = mf_model(**inputs)
                    res = mf_proc.post_process_panoptic_segmentation(out, target_sizes=[(H, W)])[0]
                sync(dev); t["mask2former_ms"] = (time.perf_counter() - t0) * 1000
                seg = res["segmentation"].cpu().numpy()
                m2f_label = np.full((H, W), common.M2F_NO_SEGMENT, dtype=np.uint8)
                segments = []
                for s in res["segments_info"]:
                    m2f_label[seg == s["id"]] = s["label_id"]
                    segments.append({"id": int(s["id"]), "label_id": int(s["label_id"]), "score": float(s["score"])})
                save_png(P["m2f_label"], m2f_label)

                # SAM2 image encoder (same call as evaluate.py: set_image on the RGB uint8 array)
                sync(dev); t0 = time.perf_counter()
                with torch.no_grad():
                    predictor.set_image(np.array(image))
                sync(dev); t["sam2_encoder_ms"] = (time.perf_counter() - t0) * 1000
                feats = predictor._features
                os.makedirs(os.path.dirname(P["sam2"]), exist_ok=True)
                np.savez(P["sam2"],
                         image_embed=feats["image_embed"].cpu().numpy().astype(np_dtype),
                         hr0=feats["high_res_feats"][0].cpu().numpy().astype(np_dtype),
                         hr1=feats["high_res_feats"][1].cpu().numpy().astype(np_dtype),
                         orig_hw=np.array(predictor._orig_hw[0], dtype=np.int32))

                rec = {"stem": item["stem"], "image": item["image"], "h": H, "w": W,
                       "gt_fg_frac": float(gt.mean()), "void_px": int(void.sum()) if void is not None else 0,
                       "m2f_segments": segments, **t}
                meta_f.write(json.dumps(rec) + "\n")
                meta_f.flush()
                if (k + 1) % 50 == 0:
                    print(f"[{split}] {k + 1}/{len(items)}", flush=True)
        print(f"[{split}] done", flush=True)


if __name__ == "__main__":
    main()
