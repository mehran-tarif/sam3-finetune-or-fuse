"""Compose the qualitative figure from the masks written by fig_masks.py (CPU).
usage: python make_fig_masks.py <fig_masks_dir> <out_dir>
Writes <out_dir>/<cell>_<col>.jpg (centre square crop, 400 px) and <out_dir>/grid.tex (rows = cells, columns =
image with reference outline, SAM 3, learner, Fuse, FT; the IoU under each panel is the one of the shown mask on the
full image, as computed by fig_masks.py). Colours: green = correct plant, red = false plant, blue = missed plant.
"""
import json
import os
import sys

import cv2
import numpy as np

S = 400
COLS = [("S3", "SAM\\,3"), ("L", "Learner"), ("Fuse", "Fuse"), ("FT", "FT")]
SHORT = {"rf_valid": "RF", "va_test": "VA", "irf_test": "IRF"}


def square(a):
    h, w = a.shape[:2]
    m = min(h, w)
    y, x = (h - m) // 2, (w - m) // 2
    return a[y:y + m, x:x + m]


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    panels = json.load(open(os.path.join(src, "panels.json")))
    tex = []
    for p in panels:
        cell = f"{SHORT[p['ev']]}_k{p['k']}"
        d = os.path.join(src, cell)
        img = cv2.imread(os.path.join(d, "img.jpg"), cv2.IMREAD_COLOR)
        gt = cv2.imread(os.path.join(d, "gt.png"), cv2.IMREAD_GRAYSCALE) > 0
        if gt.shape != img.shape[:2]:
            img = cv2.resize(img, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
        vp = os.path.join(d, "void.png")
        void = cv2.imread(vp, cv2.IMREAD_GRAYSCALE) > 0 if os.path.exists(vp) else np.zeros_like(gt)
        sq = lambda a, interp: cv2.resize(square(a.astype(np.uint8)), (S, S), interpolation=interp)
        I = sq(img, cv2.INTER_AREA)
        G = sq(gt, cv2.INTER_NEAREST) > 0
        V = sq(void, cv2.INTER_NEAREST) > 0
        vis = I.copy()
        cnt, _ = cv2.findContours(G.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnt, -1, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out, f"{cell}_img.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        for c, _ in COLS:
            M = sq(cv2.imread(os.path.join(d, f"{c}.png"), cv2.IMREAD_GRAYSCALE) > 0, cv2.INTER_NEAREST) > 0
            v = (0.45 * I.astype(np.float32) + 0.55 * 255 * 0.0)
            col = np.zeros_like(v)
            col[M & G] = (60, 190, 60)        # BGR green: correct plant
            col[M & ~G] = (40, 40, 220)       # red: false plant
            col[~M & G] = (220, 120, 30)      # blue: missed plant
            sel = (M | G) & ~V
            v[sel] = 0.35 * v[sel] + 0.65 * col[sel] + 0.0
            v[V] *= 0.5
            cv2.imwrite(os.path.join(out, f"{cell}_{c}.jpg"), v.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
        row = [f"\\raisebox{{0.085\\textwidth}}{{\\rotatebox{{90}}{{\\fontsize{{7.5}}{{9}}\\selectfont\\bfseries {SHORT[p['ev']]}, $k={p['k']}$}}}}",
               f"\\includegraphics[width=0.18\\textwidth]{{figures/masks/{cell}_img.jpg}}"]
        row += [f"\\includegraphics[width=0.18\\textwidth]{{figures/masks/{cell}_{c}.jpg}}" for c, _ in COLS]
        tex.append(" & ".join(row) + " \\\\[-0.6mm]")
        lab = ["", "\\fontsize{7}{8}\\selectfont reference"]
        lab += [f"\\fontsize{{7}}{{8}}\\selectfont IoU {p['rerun'][c]:.3f}" for c, _ in COLS]
        tex.append(" & ".join(lab) + " \\\\[1.2mm]")
    head = " & \\fontsize{8}{9}\\selectfont\\bfseries Image & " + " & ".join(f"\\fontsize{{8}}{{9}}\\selectfont\\bfseries {n}" for _, n in COLS) + " \\\\[0.5mm]"
    with open(os.path.join(out, "grid.tex"), "w") as f:
        dev = max(abs(p["rerun"]["FT"] - p["logged"]["FT"]) for p in panels)
        f.write(f"% written by make_fig_masks.py\n\\def\\figmasksftdev{{{dev:.3f}}}\n")
        f.write("\\setlength{\\tabcolsep}{0.8pt}\n\\begin{tabular}{cccccc}\n" + head + "\n" +
                "\n".join(tex) + "\n\\end{tabular}\n")
    print("written", len(panels), "rows")


if __name__ == "__main__":
    main()
