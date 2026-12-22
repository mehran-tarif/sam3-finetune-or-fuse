"""Put the IRF ranunculus dataset from Zenodo (https://doi.org/10.5281/zenodo.25539662) into the
layout the experiment code reads (common.py, dataset "irf").

usage: python code/prepare_irf.py <unzipped Zenodo folder> [<output folder, default data/IRF>]

The Zenodo folder holds images/rXX.jpg (from the four images_*.zip), masks/rXX.png (from masks.zip)
and splits.json. The output holds rXX.jpg, rXX_gt.png and irf_meta.json (= splits.json).
Files are copied unchanged.
"""
import json
import os
import shutil
import sys

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("ICTE_IRF", "data/IRF")
os.makedirs(out, exist_ok=True)

meta = json.load(open(os.path.join(src, "splits.json")))
for t in meta["tiles"]:
    shutil.copyfile(os.path.join(src, "images", t["id"] + ".jpg"), os.path.join(out, t["id"] + ".jpg"))
    shutil.copyfile(os.path.join(src, "masks", t["id"] + ".png"), os.path.join(out, t["id"] + "_gt.png"))
shutil.copyfile(os.path.join(src, "splits.json"), os.path.join(out, "irf_meta.json"))
print(f"{len(meta['tiles'])} tiles written to {out}")
