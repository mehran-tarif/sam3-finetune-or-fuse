"""Pre-mask v2 for the pilot tiles (rule-based, no neural network). PLAN 2026-12-19 amendment.
usage: python pilot_premask_v2.py <tile_dir>   -> <tile>_pre2.png + premask_v1_v2.jpg (comparison sheet)
Steps: ExG (2g-r-b on chromaticity) + Otsu -> hysteresis (weak = ExG > 0.6*t connected to strong) -> remove elongated
saturated yellow / pink objects (plastic stakes, labels) -> fill holes < 1500 px -> open(1) -> drop blobs < 50 px -> close(2).
"""
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def otsu(v):
    h, e = np.histogram(v, bins=256)
    p = h / h.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * (e[:-1] + e[1:]) / 2)
    return e[1:][np.argmax((mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12))]


def hsv(a):
    x = a.astype(np.float32) / 255
    mx, mn = x.max(2), x.min(2)
    d = mx - mn + 1e-6
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return h, d / (mx + 1e-6), mx


def elongated(comp_mask):
    ys, xs = np.nonzero(comp_mask)
    if len(ys) < 20:
        return False
    c = np.cov(np.vstack([xs, ys]))
    ev = np.sort(np.linalg.eigvalsh(c))
    return ev[1] / max(ev[0], 1e-6) > 6  # axis ratio > ~2.5


def premask_v2(a):
    x = a.astype(np.float32)
    s = x.sum(2) + 1e-6
    e = (2 * x[..., 1] - x[..., 0] - x[..., 2]) / s
    t = otsu(e)
    strong = e > t
    weak = e > 0.6 * t
    lab, n = ndimage.label(weak)
    keep = np.unique(lab[strong])
    m = np.isin(lab, keep[keep > 0])
    h, sat, v = hsv(a)
    color = (((h > 35) & (h < 65)) | (h > 290) | (h < 15)) & (sat > 0.45) & (v > 0.35)
    color = ndimage.binary_closing(color, iterations=2)
    lab, n = ndimage.label(color)
    for i in range(1, n + 1):
        cm = lab == i
        if cm.sum() >= 60 and elongated(cm):
            m &= ~ndimage.binary_dilation(cm, iterations=3)
    holes = ndimage.binary_fill_holes(m) & ~m
    lab, n = ndimage.label(holes)
    if n:
        sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        m |= np.isin(lab, 1 + np.flatnonzero(sz < 1500))
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n:
        sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(sz >= 50))
    return ndimage.binary_closing(m, iterations=2)


def tint(a, m):
    o = a.astype(np.float32).copy()
    o[m] = 0.45 * o[m] + 0.55 * np.array([255, 0, 255])
    return Image.fromarray(o.astype(np.uint8))


def main():
    d = sys.argv[1]
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "t??_*.jpg"))):
        name = os.path.basename(p)[:-4]
        a = np.asarray(Image.open(p).convert("RGB"))
        m1 = np.asarray(Image.open(os.path.join(d, name + "_pre.png"))) > 127
        m2 = premask_v2(a)
        Image.fromarray(m2.astype(np.uint8) * 255).save(os.path.join(d, name + "_pre2.png"))
        inter, uni = (m1 & m2).sum(), (m1 | m2).sum()
        print(f"{name}: v1 {m1.mean():.3f} v2 {m2.mean():.3f} IoU(v1,v2) {inter / max(uni, 1):.3f}")
        rows.append((name, [Image.fromarray(a), tint(a, m1), tint(a, m2)]))
    sz = 420
    sheet = Image.new("RGB", (3 * sz + 20, len(rows) * (sz + 22)), "white")
    dr = ImageDraw.Draw(sheet)
    for r, (name, ims) in enumerate(rows):
        y = r * (sz + 22)
        dr.text((4, y + 4), f"{name}   [tile | v1 ExG+Otsu | v2 rules]", fill="black")
        for c, im in enumerate(ims):
            sheet.paste(im.resize((sz, sz)), (c * (sz + 10), y + 20))
    sheet.save(os.path.join(d, "premask_v1_v2.jpg"), quality=88)


if __name__ == "__main__":
    main()
