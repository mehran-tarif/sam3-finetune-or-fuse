"""Read-out of the 80-tile annotation (PLAN 13:40/14:05): per tile time, IoU(pre-mask v3, final), % pixels added/removed;
writes final masks <id>_gt.png. usage: python irf_readout.py <export.json> <tile_dir>
"""
import base64, io, json, os, statistics, sys
import numpy as np
from PIL import Image
d = json.load(open(sys.argv[1])); D = sys.argv[2]
meta = {m["id"]: m for m in json.load(open(os.path.join(D, "irf_meta.json")))["tiles"]}
rows = []
for t in d["tiles"]:
    m = np.asarray(Image.open(io.BytesIO(base64.b64decode(t["mask_png"].split(",")[1]))).convert("L")) > 127
    p = np.asarray(Image.open(os.path.join(D, t["id"] + "_pre3.png"))) > 127
    Image.fromarray(m.astype(np.uint8) * 255).save(os.path.join(D, t["id"] + "_gt.png"))
    iou = (m & p).sum() / max((m | p).sum(), 1)
    rows.append(dict(id=t["id"], split=meta[t["id"]]["split"], s=t["active_seconds"], iou=iou, add=(m & ~p).mean(), rem=(~m & p).mean(), fg=m.mean(),
                     changed=int((m ^ p).sum())))
for r in rows:
    print(f"{r['id']} {r['split']:4s} {r['s']:4d}s IoU {r['iou']:.4f} +{100*r['add']:.2f}% -{100*r['rem']:.2f}% fg {100*r['fg']:.1f}% px {r['changed']}")
ious = [r["iou"] for r in rows]
print("IoU(pre,final): median %.4f mean %.4f min %.4f; tiles with IoU==1 (untouched): %d; <0.95: %d"
      % (statistics.median(ious), statistics.mean(ious), min(ious), sum(r['changed'] == 0 for r in rows), sum(i < .95 for i in ious)))
print("time: total %.1f min, median %d s" % (sum(r['s'] for r in rows) / 60, statistics.median(r['s'] for r in rows)))
for sp in ("tune", "eval"):
    R = [r for r in rows if r["split"] == sp]
    print(sp, len(R), "median IoU %.4f, untouched %d" % (statistics.median(r['iou'] for r in R), sum(r['changed'] == 0 for r in R)))
