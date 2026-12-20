"""Figure 2 of the paper: one eval image per dataset (RF, VA, IRF) with the outline of its reference mask.
usage (from code/, data paths as in common.py):  python make_fig_examples.py <out_dir>
The image is the eval item whose plant fraction is closest to the median of its split (a fixed rule, no
selection by any model result). Each panel is a centred square crop
resized to 480x480; the reference plant region is outlined in yellow and lightly tinted.
"""
import os
import sys

import cv2
import numpy as np

import common

# only datasets whose licence allows reproducing an image (RF, VA: CC BY 4.0; IRF: own data)
EVS = [("rf_valid", "RF"), ("va_test", "VA"), ("irf_test", "IRF")]
S = 480


def square(a):
    h, w = a.shape[:2]
    m = min(h, w)
    y, x = (h - m) // 2, (w - m) // 2
    return a[y:y + m, x:x + m]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for ev, short in EVS:
        items = common.list_items(ev)
        fr = [common.load_gt(x)[0].mean() for x in items]
        med = float(np.median(fr))
        it = items[int(np.argmin([abs(f - med) for f in fr]))]
        img = cv2.imread(it["image"], cv2.IMREAD_COLOR)
        gt, void = common.load_gt(it)
        if gt.shape != img.shape[:2]:
            gt = cv2.resize(gt.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        img, gt = square(img), square(gt)
        void = square(void) if void is not None else None
        img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
        gt = cv2.resize(gt.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
        vis = img.astype(np.float32)
        vis[gt] = 0.8 * vis[gt] + 0.2 * np.array([0, 255, 255], np.float32)      # light yellow tint (BGR)
        if void is not None:
            void = cv2.resize(void.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
            vis[void] *= 0.35
        vis = vis.clip(0, 255).astype(np.uint8)
        cnt, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnt, -1, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out, f"{short}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(short, it["stem"], f"plant fraction {gt.mean():.2f}")


if __name__ == "__main__":
    main()
