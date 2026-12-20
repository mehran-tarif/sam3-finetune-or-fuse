"""Final irf labels (PLAN 2026-12-19 14:55): annotator export 13:47 UTC + one automatic clean-up rule:
remove thin elongated yellow strips (irrigation hose) from the mask: mask & hue 40-68 & sat>0.3 & val>0.55, closing(1),
components >= 150 px with covariance eigen-ratio > 40, dilated by 1 px (inside the mask only); then any remaining mask
component < 300 px within 6 px of a removed strip is dropped, and thin mask parts (removed by opening(2)) within 12 px
of a removed strip are dropped; finally, within 15 px of a removed strip, mask pixels whose ExG is below the tile's Otsu
threshold (weak, hysteresis-only pixels) are dropped (residual hose edge line).
usage: python irf_finalize.py <export.json> <prev_export.json> <tile_dir>
"""
import base64, io, json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage
from pilot_premask_v2 import hsv

E, P, D = sys.argv[1:4]
dec = lambda s: np.asarray(Image.open(io.BytesIO(base64.b64decode(s.split(",")[1]))).convert("L")) > 127
prev = {t["id"]: t for t in json.load(open(P))["tiles"]}
log = []
for t in json.load(open(E))["tiles"]:
    tid = t["id"]; m = dec(t["mask_png"]); a = np.asarray(Image.open(os.path.join(D, tid + ".jpg")).convert("RGB"))
    d_prev = int((m ^ dec(prev[tid]["mask_png"])).sum())
    h, s, v = hsv(a)
    yl = m & (h > 40) & (h < 68) & (s > 0.3) & (v > 0.55)
    lab, n = ndimage.label(ndimage.binary_closing(yl, iterations=1))
    rm = np.zeros_like(m)
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(ys) < 150:
            continue
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]))))
        if ev[1] / max(ev[0], 1e-6) > 40:
            rm |= lab == k
    rm = ndimage.binary_dilation(rm, iterations=1) & m
    final = m & ~rm
    if rm.any():
        near = ndimage.binary_dilation(rm, iterations=6)
        lab2, n2 = ndimage.label(final)
        for k in range(1, n2 + 1):
            c = lab2 == k
            if c.sum() < 300 and (c & near).any():
                final &= ~c
        thin = final & ~ndimage.binary_opening(final, iterations=2)
        final &= ~(thin & ndimage.binary_dilation(rm, iterations=12))
        x = a.astype(np.float32); sm = x.sum(2) + 1e-6
        exg = (2 * x[..., 1] - x[..., 0] - x[..., 2]) / sm
        from pilot_premask_v2 import otsu
        final &= ~(ndimage.binary_dilation(rm, iterations=15) & (exg < otsu(exg)))
        rm = m & ~final
    Image.fromarray(final.astype(np.uint8) * 255).save(os.path.join(D, tid + "_gt.png"))
    if d_prev or rm.sum():
        log.append(dict(id=tid, annotator_change_vs_prev=d_prev, auto_removed=int(rm.sum())))
json.dump(dict(export=os.path.basename(E), rule=__doc__, changes=log), open(os.path.join(D, "irf_finalize_log.json"), "w"), indent=1)
for r in log:
    print(r)
