"""Export the per-image results that the paper's numbers are computed from into one small folder (results/).

usage (from code/, raw run folders in ..):  python export_bundle.py <out_dir>

Only rows and columns that make_numbers.py needs are kept; files are gzip-compressed CSVs with the same column names
as the raw run outputs, so every number can be recomputed without a GPU. Layout:
  <out>/config.json                       tune-selected settings (TUNEVAR, FT mode, single and per-k FT picks:
                                          PICK = R3x, PICK_R3 = R3, GRIDMAX = largest lr tried)
  <out>/support_fg.json                   support foreground fraction per draw (empty-support guard)
  <out>/h5_timing.csv                     cost measurements (H5)
  <out>/<ev>/ours.csv.gz                  e2e rows: set=agree method=A (fusion) and set=tune method=B_pix (learner L alone)
  <out>/<ev>/s3.csv.gz                    zero-shot SAM 3 at the tune-selected variant
  <out>/<ev>/ft_run{0,1,2}.csv.gz         FT runs at the single tune-picked lr (run0 also holds FT+L and L_seg)
  <out>/<ev>/ft_kpick_lr<LR>_rep{0,1,2}.csv.gz   FT runs at a per-k pick with another lr
  <out>/<ev>/ub.csv.gz                    full-tune-split SegFormer reference (3 seeds)
  <out>/<ev>/supcv.csv.gz                 support cross-validation (R1)
  <out>/<ev>/gt_fg.csv.gz                 reference foreground fraction of every eval image
  <out>/irf_test/blocks.csv.gz            bed block and date of every IRF eval tile
  <out>/<ev>/ftgrid.csv.gz                RF, GF, VA, CW: FT at every grid config on eval, one run, and its untrained
                                          start ZS_I / ZS_S (post-hoc FT-oracle-lr stress test only)
  five public datasets only (secondary baselines and post-hoc analyses):
  <out>/<ev>/ours_{unet,dlv3p}.csv.gz     fusion with a U-Net / DeepLabv3+ learner (A) and the CNN alone (B_pix)
  <out>/<ev>/sam3fs.csv.gz                SAM 3 adapted without fine-tuning: ZS_sel, EX_sel, PT (tune-picked lr)
  <out>/<ev>/supcv_info.json, s3_agree.csv.gz   agree variant per R1 draw and zero-shot SAM 3 at those variants
  ours.csv.gz also holds the SAM 2 refinement rows (A_comp, RA_sup).
"""
import csv
import gzip
import io
import json
import os
import shutil
import sys

import r2_report as R2
import r3_report as R3

B = ".."
EVS = ["rf_valid", "gf_test", "pb_val", "va_test", "cw_test", "irf_test"]
ORACLE = ("rf_valid", "gf_test", "va_test", "cw_test")   # datasets with an FT learning-rate grid on eval (PB has none)
# prompt-tuning pick per dataset (selected on tune at k in {5,10}; PLAN_compag.md 2026-12-14/16): (run folder, variant)
SECONDARY = {"rf_valid": ("sam3fs_full_pick", "PT_sel"), "gf_test": ("sam3fs_full", "PT@0.008_I"),
             "pb_val": ("sam3fs_full_pick", "PT_S"), "va_test": ("sam3fs_full_pick", "PT_S"),
             "cw_test": ("sam3fs_full_pick", "PT_S")}


def write(rows, cols, path):
    with io.TextIOWrapper(gzip.GzipFile(path, "wb", mtime=0), newline="") as f:   # mtime=0: byte-identical reruns
        w = csv.writer(f)
        w.writerow(cols)
        n = 0
        for r in rows:
            w.writerow([r[c] for c in cols])
            n += 1
    assert n > 0, path
    return n


def rows(path, keep):
    for r in csv.DictReader(open(path)):
        if keep(r):
            yield r


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    cfg = {"TUNEVAR": {e: R2.TUNEVAR[e] for e in EVS}, "MODE": {e: R2.MODE[e] for e in EVS},
           "SINGLE": {e: list(R3.SINGLE[e]) for e in EVS},
           "PICK": {e: {str(k): list(v) for k, v in R3.PICKX[e].items()} for e in EVS},     # R3x (primary)
           "PICK_R3": {e: {str(k): list(v) for k, v in R3.PICK[e].items()} for e in EVS},   # R3 (reported next to it)
           "GRIDMAX": {e: R3.GRIDMAX[e] for e in EVS}}
    x = json.load(open(os.path.join(B, "analysis", "r3x_picks.json")))   # PICKX must equal the r3x_select.py output
    assert all(cfg["PICK"][e][k] == v["new"] for e in x for k, v in x[e].items()), "PICKX != r3x_picks.json"
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    fg = json.load(open("support_fg.json"))
    json.dump({e: fg[e] for e in EVS}, open(os.path.join(out, "support_fg.json"), "w"), indent=1)
    shutil.copy(os.path.join(B, "h5", "timing.csv"), os.path.join(out, "h5_timing.csv"))
    FT = ("k", "seed", "stem", "variant", "iou_code")
    for ev in EVS:
        d = os.path.join(out, ev)
        os.makedirs(d, exist_ok=True)
        md = R2.MODE[ev]
        n = {}
        n["ours"] = write(rows(f"{B}/sam3e2e_full/{ev}/e2e_per_image.csv",
                               lambda r: (r["set"], r["method"]) in {("agree", "A"), ("tune", "B_pix"),
                                                                     ("agree", "A_comp"), ("agree", "RA_sup")}),
                          ("k", "seed", "stem", "set", "method", "iou_code"), f"{d}/ours.csv.gz")
        if ev in SECONDARY:
            # secondary baselines (five public datasets only)
            for arch in ("unet", "dlv3p"):
                n[f"ours_{arch}"] = write(rows(f"{B}/sam3e2e_{arch}/{ev}/e2e_per_image.csv",
                                               lambda r: (r["set"], r["method"]) in {("agree", "A"), ("tune", "B_pix")}),
                                          ("k", "seed", "stem", "set", "method", "iou_code"), f"{d}/ours_{arch}.csv.gz")
            src, ptvar = SECONDARY[ev]

            def fs_rows():
                for r in rows(f"{B}/sam3fs_full/{ev}/sam3fs_per_image.csv", lambda r: r["variant"] in {"ZS_sel", "EX_sel"}):
                    yield r
                for r in rows(f"{B}/{src}/{ev}/sam3fs_per_image.csv", lambda r: r["variant"] == ptvar):
                    yield dict(r, variant="PT")
            n["sam3fs"] = write(fs_rows(), FT, f"{d}/sam3fs.csv.gz")
            shutil.copy(f"{B}/sam3supcv/{ev}/supcv_info.json", f"{d}/supcv_info.json")
            need = {v["agree_variant"] for v in json.load(open(f"{B}/sam3supcv/{ev}/supcv_info.json")).values()}
            n["s3agree"] = write(rows(f"{B}/sam3/{ev}/sam3_per_image.csv", lambda r: r["variant"] in need),
                                 ("stem", "variant", "iou_code"), f"{d}/s3_agree.csv.gz")
        n["s3"] = write(rows(f"{B}/sam3/{ev}/sam3_per_image.csv", lambda r: r["variant"] == R2.TUNEVAR[ev]),
                        ("stem", "variant", "iou_code"), f"{d}/s3.csv.gz")
        keep0 = {"FT_I", "FT_S", f"FT_{md}+seg", "L_seg"}
        for i, root in enumerate(["sam3ftfuse", "sam3ft_rep1", "sam3ft_rep2"]):
            keep = keep0 if i == 0 else {"FT_I", "FT_S"}
            n[f"ft_run{i}"] = write(rows(f"{B}/{root}/{ev}/sam3ft_per_image.csv", lambda r: r["variant"] in keep),
                                    FT, f"{d}/ft_run{i}.csv.gz")
        for lr in sorted({lr for P in (R3.PICK, R3.PICKX) for lr, _ in P[ev].values()} - {R3.SINGLE[ev][0]}):
            for i in range(3):
                n[f"kpick_{lr}_{i}"] = write(
                    rows(f"{B}/sam3ft_kpick/rep{i}/lr{lr}/{ev}/sam3ft_per_image.csv", lambda r: r["variant"] in {"FT_I", "FT_S"}),
                    FT, f"{d}/ft_kpick_lr{lr}_rep{i}.csv.gz")
        if ev in ORACLE:   # post-hoc FT-oracle-lr stress test (PLAN 2026-12-17 18:10): one FT run per config on eval
            def grid():      # FT@<lr>_<mode> and the untrained start ZS_I / ZS_S of the same runs (same prompt rule)
                yield from rows(f"{B}/sam3ft_full/{ev}/sam3ft_per_image.csv", lambda r: r["variant"].startswith(("FT@", "ZS_")))
                if ev == "cw_test":   # CW lr 1e-4 ran separately
                    for r in rows(f"{B}/sam3ft_full_extra/{ev}/sam3ft_per_image.csv", lambda r: r["variant"] in {"FT_I", "FT_S"}):
                        yield dict(r, variant="FT@0.0001_" + r["variant"][-1])
            n["ftgrid"] = write(grid(), FT, f"{d}/ftgrid.csv.gz")
        # reference foreground fraction per eval image (empty-reference sensitivity analysis)
        import common
        def fg_rows():
            for it in common.list_items(ev):
                gt, void = common.load_gt(it)
                valid = gt.size if void is None else int((~void).sum())
                yield dict(stem=it["stem"], fg_frac=f"{gt.sum() / max(valid, 1):.6f}", fg_pixels=int(gt.sum()))
        n["gt_fg"] = write(fg_rows(), ("stem", "fg_frac", "fg_pixels"), f"{d}/gt_fg.csv.gz")
        if ev == "irf_test":   # bed block and capture date of every IRF eval tile (cluster resampling)
            n["blocks"] = write(({"stem": it["stem"], "block": it["block"], "date": it["date"]} for it in common.list_items(ev)),
                                ("stem", "block", "date"), f"{d}/blocks.csv.gz")
        n["ub"] = write(rows(f"{B}/ub/{ev}/ub_per_image.csv", lambda r: True),
                        ("seed", "stem", "variant", "steps", "iou_code"), f"{d}/ub.csv.gz")
        n["supcv"] = write(rows(f"{B}/sam3supcv/{ev}/supcv_per_image.csv", lambda r: True),
                           ("k", "seed", "fold", "stem", "method", "iou_code"), f"{d}/supcv.csv.gz")
        print(ev, n)


if __name__ == "__main__":
    main()
