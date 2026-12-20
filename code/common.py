"""Shared definitions for the ICT Express revision experiments (E1/E2).

Datasets, splits, class mappings and ground-truth loading live here so that the
GPU cache step and the offline method step agree on every choice.
"""
import json
import os
import random

import cv2
import numpy as np

# --------------------------------------------------------------------------- paths
# Default data locations (relative to the repository root). Override with environment variables.
ROBOFLOW_DIR = os.environ.get("ICTE_ROBOFLOW", "data/roboflow_flower")
GROWLI_DIR = os.environ.get("ICTE_GROWLI", "data/GrowliFlowerL")
PHENO_DIR = os.environ.get("ICTE_PHENO", "data/PhenoBench")
VEGANN_DIR = os.environ.get("ICTE_VEGANN", "data/VegAnn")  # HF mirror simonMadec/VegAnn, CC-BY
CWFID_DIR = os.environ.get("ICTE_CWFID", "data/CWFID")  # github.com/cwfid/dataset
IRF_DIR = os.environ.get("ICTE_IRF", "data/IRF")  # own data (separate Zenodo record)

# --------------------------------------------------------------------------- models
SEGFORMER_WEIGHT = "nvidia/segformer-b5-finetuned-ade-640-640"
MASK2FORMER_WEIGHT = "facebook/mask2former-swin-large-coco-panoptic"
SAM2_CONFIG = "sam2_hiera_l.yaml"
SAM2_CHECKPOINT = os.environ.get("ICTE_SAM2_CKPT", "models/sam2_hiera_large.pt")

# --------------------------------------------------------------------------- splits
# name: (dataset, folder, subsample size or None). Tune splits are used only to choose
# tau and other settings; final numbers are reported on the eval splits.
SPLITS = {
    "rf_valid": ("roboflow", "valid", None),   # paper's evaluation set (1,058 images)
    "rf_tune": ("roboflow", "train", 300),     # held-out tuning subset (no base-name overlap with valid)
    "gf_val": ("growliflower", "Val", None),   # GrowliFlower tuning split (326)
    "gf_test": ("growliflower", "Test", None), # GrowliFlower evaluation split (330)
    "pb_tune": ("phenobench", "train", 300),   # PhenoBench tuning subset
    "pb_val": ("phenobench", "val", None),     # PhenoBench evaluation split (772; test labels are private)
    "va_tune": ("vegann", "Validation", None),  # VegAnn official TVT-split1 Validation (204)
    "va_test": ("vegann", "Test", None),        # VegAnn official TVT-split1 Test (486)
    "cw_tune": ("cwfid", "train", None),        # CWFID official train list minus image 28 (also in test) -> 39
    "cw_test": ("cwfid", "test", None),         # CWFID official test list (21)
    "irf_tune": ("irf", "tune", None),          # own IRF ranunculus tiles, tune bed blocks (30, labelled)
    "irf_test": ("irf", "eval", None),          # own IRF ranunculus tiles, eval bed blocks (50)
}
SUBSAMPLE_SEED = 0

# --------------------------------------------------------------------------- class mappings
# Indices are 0-based model label ids (SegFormer ADE20K: 150 classes, Mask2Former COCO panoptic: 133).
# 'github_flower' = code on GitHub (commit f3d64d15); 'paper_text' = Sec. 3.2.1 of the submitted paper;
# 'rigel_broad' = commits 03997563 and 379d433d; 'vegetation' = rule fixed before seeing any result:
# every class whose name denotes living vegetation (tree, grass, plant, flower, palm / potted plant,
# flower, tree-merged, grass-merged), excluding 'field' (land) and 'pot' (container).
MAPPINGS = {
    "github_flower": {"sf": [66], "m2f": [88]},
    "paper_text": {"sf": [17, 66], "m2f": [58, 88]},
    "rigel_broad": {"sf": [4, 9, 17, 29, 66, 72, 125], "m2f": [58, 88, 116, 125]},
    "vegetation": {"sf": [4, 9, 17, 66, 72], "m2f": [58, 88, 116, 125]},
}
M2F_NO_SEGMENT = 255  # value in the cached Mask2Former label map where no segment was predicted

# GrowliFlower colour masks (BGR as read by cv2.imread)
GROWLI_BG = (168, 38, 62)  # background colour in maskPlants and maskVoid


def list_items(split):
    """Return a list of dicts: {stem, image, dataset, ...gt info} for a split."""
    dataset, folder, n = SPLITS[split]
    if dataset == "roboflow":
        ann = os.path.join(ROBOFLOW_DIR, folder, "_annotations.coco.json")
        with open(ann) as f:
            coco = json.load(f)
        items = [{"stem": os.path.splitext(im["file_name"])[0], "image": os.path.join(ROBOFLOW_DIR, folder, im["file_name"]),
                  "dataset": dataset, "ann": ann, "img_id": im["id"], "h": im["height"], "w": im["width"]}
                 for im in coco["images"]]
    elif dataset == "growliflower":
        img_dir = os.path.join(GROWLI_DIR, "images", folder)
        items = [{"stem": os.path.splitext(f)[0], "image": os.path.join(img_dir, f), "dataset": dataset,
                  "label_dir": os.path.join(GROWLI_DIR, "labels", folder)}
                 for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    elif dataset == "phenobench":
        img_dir = os.path.join(PHENO_DIR, folder, "images")
        items = [{"stem": os.path.splitext(f)[0], "image": os.path.join(img_dir, f), "dataset": dataset,
                  "sem": os.path.join(PHENO_DIR, folder, "semantics", f.rsplit(".", 1)[0] + ".png")}
                 for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    elif dataset == "vegann":
        import csv as _csv
        with open(os.path.join(VEGANN_DIR, "meta.csv")) as f:
            items = [{"stem": r["stem"], "image": os.path.join(VEGANN_DIR, "images", r["stem"] + ".png"), "dataset": dataset,
                      "mask": os.path.join(VEGANN_DIR, "masks", r["stem"] + ".png"), "species": r["Species"],
                      "system": r["System"]}
                     for r in _csv.DictReader(f) if r["TVT-split1"] == folder]
    elif dataset == "cwfid":
        import yaml as _yaml
        with open(os.path.join(CWFID_DIR, "train_test_split.yaml")) as f:
            sp = _yaml.safe_load(f)
        ids = sorted(set(sp[folder]) - (set(sp["test"]) if folder == "train" else set()))
        items = [{"stem": f"{i:03d}", "image": os.path.join(CWFID_DIR, "images", f"{i:03d}_image.png"), "dataset": dataset,
                  "mask": os.path.join(CWFID_DIR, "masks", f"{i:03d}_mask.png")} for i in ids]
    elif dataset == "irf":
        with open(os.path.join(IRF_DIR, "irf_meta.json")) as f:
            meta = json.load(f)["tiles"]
        items = [{"stem": m["id"], "image": os.path.join(IRF_DIR, m["id"] + ".jpg"), "dataset": dataset,
                  "mask": os.path.join(IRF_DIR, m["id"] + "_gt.png"), "date": m["date"], "block": m["block"]}
                 for m in meta if m["split"] == folder]
    else:
        raise ValueError(dataset)
    items.sort(key=lambda x: x["stem"])
    if n is not None and n < len(items):
        items = sorted(random.Random(SUBSAMPLE_SEED).sample(items, n), key=lambda x: x["stem"])
    return items


_COCO_CACHE = {}


def load_gt(item):
    """Return (gt, void): boolean HxW arrays. void is None when the dataset has no ignore region.

    roboflow:     union of all polygons of the image (as evaluate.py does).
    growliflower: plant = maskPlants colour != background; void = maskVoid colour != background.
                  (rigel's evaluate.py used grayscale != 60, which counts void pixels as plant.)
    phenobench:   plant = semantics in {1,2,3,4} (crop, weed, partial crop, partial weed); no void.
    """
    ds = item["dataset"]
    if ds == "roboflow":
        from pycocotools.coco import COCO
        coco = _COCO_CACHE.get(item["ann"])
        if coco is None:
            coco = _COCO_CACHE[item["ann"]] = COCO(item["ann"])
        gt = np.zeros((item["h"], item["w"]), dtype=bool)
        for a in coco.loadAnns(coco.getAnnIds(imgIds=item["img_id"])):
            gt |= coco.annToMask(a).astype(bool)
        return gt, None
    if ds == "growliflower":
        d = item["label_dir"]
        def find(kind):
            for name in (f"{item['stem']}_Label_{kind}.png", f"{item['stem']}_Label_NoPlants_{kind}.png"):
                p = os.path.join(d, kind, name)
                if os.path.exists(p):
                    return p
            raise FileNotFoundError(f"{kind} for {item['stem']}")
        plants = cv2.imread(find("maskPlants"), cv2.IMREAD_COLOR)
        void = cv2.imread(find("maskVoid"), cv2.IMREAD_COLOR)
        bg = np.array(GROWLI_BG, dtype=np.uint8)
        gt = np.any(plants != bg, axis=-1)
        vd = np.any(void != bg, axis=-1)
        return gt & ~vd, vd
    if ds == "phenobench":
        sem = cv2.imread(item["sem"], cv2.IMREAD_UNCHANGED)
        return sem > 0, None
    if ds == "vegann":  # binary mask, 255 = vegetation
        return cv2.imread(item["mask"], cv2.IMREAD_UNCHANGED) > 0, None
    if ds == "cwfid":  # binary mask, 0 = vegetation, 255 = soil (checked against excess-green: green pixels
        return cv2.imread(item["mask"], cv2.IMREAD_UNCHANGED) == 0, None  # concentrate in the 0 region)
    if ds == "irf":  # binary mask from the annotation tool, 255 = plant
        return cv2.imread(item["mask"], cv2.IMREAD_UNCHANGED) > 127, None
    raise ValueError(ds)


def cache_paths(cache_root, split, stem):
    base = os.path.join(cache_root, split)
    return {
        "gt": os.path.join(base, "gt", stem + ".png"),
        "void": os.path.join(base, "void", stem + ".png"),
        "sf_label": os.path.join(base, "sf_label", stem + ".png"),
        "sf_conf": os.path.join(base, "sf_conf", stem + ".png"),
        "m2f_label": os.path.join(base, "m2f_label", stem + ".png"),
        "sam2": os.path.join(base, "sam2", stem + ".npz"),
        "sf_p": lambda mapping: os.path.join(base, f"sf_p_{mapping}", stem + ".png"),
    }
