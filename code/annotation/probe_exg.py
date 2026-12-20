"""ExG + Otsu plant mask (helper used by irf_make_tiles_v2.py)."""
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw


def exg_otsu(rgb):
    x = rgb.astype(np.float32)
    s = x.sum(2) + 1e-6
    r, g, b = x[..., 0] / s, x[..., 1] / s, x[..., 2] / s
    e = 2 * g - r - b
    h, edges = np.histogram(e, bins=256)
    p = h / h.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    between = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    t = edges[1:][np.argmax(between)]
    return e > t, t


