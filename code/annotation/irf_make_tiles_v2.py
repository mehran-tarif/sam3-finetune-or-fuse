"""IRF ranunculus labelled tiles (PLAN 2026-12-19 13:40 + 14:05 amendment: first 20 capture dates). Read-only.
usage: python irf_make_tiles.py <library_root> <pilot_meta.json> <out_dir>
"""
import json
import os
import random
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from pilot_premask_v2 import hsv, premask_v2  # noqa: E402
from probe_exg import exg_otsu  # noqa: E402
SUB = os.environ.get("IRF_SUBDIR", "top-view")  # sub-folder with the top-view photos of each date


def premask_v3(a):
    m = premask_v2(a)
    h, sat, v = hsv(a)
    yel = ((h > 35) & (h < 65)) & (sat > 0.45) & (v > 0.35)
    yel = ndimage.binary_closing(yel, iterations=2)
    lab, n = ndimage.label(yel)
    if n:
        sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        big = np.isin(lab, 1 + np.flatnonzero(sz >= 60))
        m &= ~ndimage.binary_dilation(big, iterations=3)
    return m


def main():
    lib, pmeta, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    pilot = {(m["date"], m["photo"].split(".")[0]) for m in json.load(open(pmeta))}
    dates = sorted(d for d in os.listdir(lib) if os.path.isdir(os.path.join(lib, d, SUB)))
    assert len(dates) == 35
    dates = dates[:20]
    rng = random.Random(2026)
    blocks = list(range(1, 25))
    rng.shuffle(blocks)
    tuneB, evalB = sorted(blocks[:8]), sorted(blocks[8:])

    def photo(d, b):
        for ext in (".JPG", ".jpg", ".jpeg", ".JPEG", ".png"):
            p = os.path.join(lib, d, SUB, f"{b}{ext}")
            if os.path.exists(p):
                return p
        return None

    picks = []
    used = {}
    for i in range(30):
        d = dates[round(i * 19 / 29)]
        cand = [b for b in tuneB if photo(d, b) and (d, str(b)) not in pilot and b not in used.get(d, set())]
        b = rng.choice(cand)
        used.setdefault(d, set()).add(b)
        picks.append(("tune", d, b))
    for i in range(50):
        d = dates[round(i * 19 / 49)]
        cand = [b for b in evalB if photo(d, b) and (d, str(b)) not in pilot and b not in used.get(d, set())]
        b = rng.choice(cand)
        used.setdefault(d, set()).add(b)
        picks.append(("eval", d, b))
    assert len(set((d, b) for _, d, b in picks)) == 80
    meta = []
    for split, d, b in picks:
        p = photo(d, b)
        im = Image.open(p).convert("RGB")
        W0, H0 = im.size
        im = im.resize((2048, round(H0 * 2048 / W0)), Image.LANCZOS)
        a = np.asarray(im)
        H, W = a.shape[:2]
        best = None
        for _ in range(50):
            y, x = rng.randrange(0, H - 1024 + 1), rng.randrange(0, W - 1024 + 1)
            fr = exg_otsu(a[y:y + 1024, x:x + 1024])[0].mean()
            if best is None or abs(fr - 0.3) < abs(best[2] - 0.3):
                best = (y, x, fr)
            if 0.05 <= fr <= 0.80:
                best = (y, x, fr)
                break
        y, x, fr = best
        meta.append(dict(split=split, date=d, block=b, photo=os.path.basename(p), orig_size=[W0, H0], resized=[W, H],
                         crop_yx=[y, x], exg_frac=float(fr)))
    order = list(range(80))
    rng.shuffle(order)
    for n, j in enumerate(order):
        m = meta[j]
        m["id"] = f"r{n + 1:02d}"
        im = Image.open(photo(m["date"], m["block"])).convert("RGB")
        im = im.resize(tuple(m["resized"]), Image.LANCZOS)
        y, x = m["crop_yx"]
        c = np.asarray(im)[y:y + 1024, x:x + 1024]
        pm = premask_v3(c)
        m["premask_frac"] = float(pm.mean())
        Image.fromarray(c).save(os.path.join(out, m["id"] + ".jpg"), quality=88)
        Image.fromarray(pm.astype(np.uint8) * 255).save(os.path.join(out, m["id"] + "_pre3.png"))
        Image.fromarray(c).resize((96, 96)).save(os.path.join(out, m["id"] + "_th.jpg"), quality=80)
    meta.sort(key=lambda m: m["id"])
    json.dump(dict(tune_blocks=tuneB, eval_blocks=evalB, tiles=meta), open(os.path.join(out, "irf_meta.json"), "w"), indent=1)
    print("tune blocks", tuneB, "eval blocks", evalB)
    print("splits in annotation order:", "".join("T" if m["split"] == "tune" else "E" for m in meta))


if __name__ == "__main__":
    main()
