"""Compute every result number and table of the paper from the exported per-image results (no GPU).

usage:  python make_numbers.py <results_dir> <latex_dir>
  <results_dir>  folder written by export_bundle.py (github/results)
  <latex_dir>    receives numbers.tex, tables/*.tex and numbers_list.txt (every key = value, for checking)

The statistics replicate the pre-registered report scripts exactly (same loops, same order of random draws):
  r3_report.py (ours vs FT, per-k FT pick, robustness rule of R2), r2 labels (single-lr FT),
  final_ub_r1b.py (UB reference; R1 with per-k FT), r1_report.py (R1 primary).
Paired bootstrap: 10,000 resamples of the per-image, seed-averaged difference, 95% percentile interval.
In the text a number is used as \\res{key} (\\num is taken by siunitx); an unknown key prints ??key?? and a LaTeX warning.
"""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

PUBLIC_R3_ORDER = ["cw_test", "rf_valid", "gf_test", "va_test", "pb_val"]   # order of r3_report.PICK
PUBLIC_UB_ORDER = ["cw_test", "rf_valid", "gf_test", "va_test", "pb_val"]   # order of final_ub_r1b.EVS
PUBLIC_R1_ORDER = ["rf_valid", "gf_test", "pb_val", "va_test", "cw_test"]   # order of r1_report.EVS
TABLE_ORDER = ["rf_valid", "gf_test", "pb_val", "va_test", "cw_test", "irf_test"]
SHORT = {"rf_valid": "RF", "gf_test": "GF", "pb_val": "PB", "va_test": "VA", "cw_test": "CW", "irf_test": "IRF"}
NBOOT = 10000


# ---------------------------------------------------------------- loading
def rows(path):
    with gzip.open(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


class Data:
    def __init__(self, root):
        self.root = root
        self.cfg = json.load(open(os.path.join(root, "config.json")))
        self.fg = json.load(open(os.path.join(root, "support_fg.json")))
        self._c = {}

    def p(self, ev, name):
        return os.path.join(self.root, ev, name)

    def ft(self, ev, name, var):
        key = (ev, name, var)
        if key not in self._c:
            d = defaultdict(dict)
            for r in rows(self.p(ev, name)):
                if r["variant"] == var:
                    d[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
            self._c[key] = d
        return self._c[key]

    def e2e(self, ev, st, method):
        key = (ev, "ours", st, method)
        if key not in self._c:
            d = defaultdict(dict)
            for r in rows(self.p(ev, "ours.csv.gz")):
                if r["set"] == st and r["method"] == method:
                    d[(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
            self._c[key] = d
        return self._c[key]

    def s3(self, ev):
        tv = self.cfg["TUNEVAR"][ev]
        return {r["stem"]: float(r["iou_code"]) for r in rows(self.p(ev, "s3.csv.gz")) if r["variant"] == tv}

    def ub(self, ev):
        u = defaultdict(list)
        for r in rows(self.p(ev, "ub.csv.gz")):
            u[r["stem"]].append(float(r["iou_code"]))
        assert all(len(v) == 3 for v in u.values())
        return {s: np.mean(v) for s, v in u.items()}

    def supcv(self, ev):
        cv = defaultdict(lambda: defaultdict(dict))
        for r in rows(self.p(ev, "supcv.csv.gz")):
            cv[(int(r["k"]), int(r["seed"]))][r["method"]][r["stem"]] = float(r["iou_code"])
        return cv

    def single(self, ev):
        return [self.ft(ev, f"ft_run{i}.csv.gz", f"FT_{self.cfg['SINGLE'][ev][1]}") for i in range(3)]

    def ft_runs(self, ev, k, key="PICK"):
        """per-k pick runs (3), single-lr runs (3), changed?  (= final_ub_r1b.ft_runs / r3_report source rule)
        key: "PICK" = primary per-k pick (R3x in bundles from 21 Dec 2026), "PICK_R3" = the R3 pick"""
        lr, md = self.cfg[key][ev][str(k)]
        if lr == self.cfg["SINGLE"][ev][0]:
            runs = [self.ft(ev, f"ft_run{i}.csv.gz", f"FT_{md}") for i in range(3)]
        else:
            runs = [self.ft(ev, f"ft_kpick_lr{lr}_rep{i}.csv.gz", f"FT_{md}") for i in range(3)]
        return runs, self.single(ev), [lr, md] != self.cfg["SINGLE"][ev]


# ---------------------------------------------------------------- statistics (identical to the report scripts)
def boot(d, rng):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NBOOT)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def compare(ours, runs, k, seeds, stems, rng):
    res = []
    for R in runs:
        B = np.array([np.mean([R[(k, s)][st] for s in seeds]) for st in stems])
        d, lo, hi = boot(ours - B, rng)
        res.append(dict(ft=B.mean(), d=d, lo=lo, hi=hi, sig="+" if lo > 0 else ("-" if hi < 0 else "0")))
    sigs = {r["sig"] for r in res}
    label = ("ROBUST " + res[0]["sig"]) if (len(sigs) == 1 and sigs != {"0"}) else ("all ns" if sigs == {"0"} else "within FT variability")
    return res, label


# ---------------------------------------------------------------- R3 (and R2 labels): r3_report.py main loop
def r3(D, evs, key="PICK"):
    rng = np.random.default_rng(0)
    out = {}
    for ev in evs:
        s3 = D.s3(ev)
        e = D.e2e(ev, "agree", "A")
        L = D.e2e(ev, "tune", "B_pix")
        ftl = D.ft(ev, "ft_run0.csv.gz", f"FT_{D.cfg['SINGLE'][ev][1]}+seg")
        fg = D.fg[ev]
        ub = D.ub(ev)
        for k in sorted(int(x) for x in D.cfg[key][ev]):
            runs, single, chg = D.ft_runs(ev, k, key)
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in R for R in runs + single)]
            stems = sorted(set.intersection(*[set(e[(k, s)]) for s in seeds],
                                            *[set(R[(k, s)]) for R in runs + single for s in seeds]))
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}
            ours = np.array([np.mean([s3[st] if g[s] else e[(k, s)][st] for s in seeds]) for st in stems])
            res, label = compare(ours, runs, k, seeds, stems, rng)
            res1, label1 = compare(ours, single, k, seeds, stems, rng)
            per = lambda X: np.array([np.mean([X[(k, s)][st] for s in seeds]) for st in stems])
            out[(ev, k)] = dict(
                seeds=len(seeds), n=len(stems), ours=ours.mean(), res=res, label=label, res1=res1, label1=label1,
                pick=D.cfg[key][ev][str(k)], changed=chg, guard=sum(g.values()),
                s3=np.mean([s3[st] for st in stems]), L=per(L).mean(), ftl=per(ftl).mean(),
                ft=np.mean([r["ft"] for r in res]), ft1=np.mean([r["ft"] for r in res1]),
                ub=np.mean([ub[st] for st in stems]))
    return out


# ---------------------------------------------------------------- post-hoc FT-oracle-lr stress test (= ft_oracle_lr.py)
ORACLE_ORDER = ["gf_test", "rf_valid", "va_test", "cw_test"]
LRNAME = {1e-06: "1e-6", 3e-06: "3e-6", 1e-05: "1e-5", 3e-05: "3e-5", 1e-04: "1e-4"}


def oracle(D):
    """PLAN 2026-12-17 18:10 (post-hoc, registered before computing): FT configuration chosen ON EVAL (biased towards
    FT). oracle-k: the config with the best eval mean at that k; oracle-draw: the best config per draw. Fusion with the
    guard against both, paired image bootstrap. Also FT's untrained start (ZS of the FT run's prompt, mode of the pick)."""
    rng = np.random.default_rng(0)
    out = {}
    for ev in ORACLE_ORDER:
        if not os.path.exists(D.p(ev, "ftgrid.csv.gz")):
            continue
        cfg = defaultdict(lambda: defaultdict(dict))
        for r in rows(D.p(ev, "ftgrid.csv.gz")):
            cfg[r["variant"]][(int(r["k"]), int(r["seed"]))][r["stem"]] = float(r["iou_code"])
        s3, e, fg = D.s3(ev), D.e2e(ev, "agree", "A"), D.fg[ev]
        names = sorted(n for n in cfg if n.startswith("FT@"))
        for k in sorted({k for k, _ in e}):
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in cfg[n] for n in names)]
            if not seeds:
                continue
            stems = sorted(set.intersection(*[set(e[(k, s)]) for s in seeds],
                                            *[set(cfg[n][(k, s)]) for n in names for s in seeds]))
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}
            per = lambda fn: np.array([np.mean([fn(s, st) for s in seeds]) for st in stems])
            ours = per(lambda s, st: s3[st] if g[s] else e[(k, s)][st])
            means = {n: np.mean([np.mean([cfg[n][(k, s)][t] for t in stems]) for s in seeds]) for n in names}
            best = max(names, key=lambda n: means[n])
            A = per(lambda s, st: cfg[best][(k, s)][st])
            bestd = {s: max(names, key=lambda n: np.mean([cfg[n][(k, s)][t] for t in stems])) for s in seeds}
            Bd = per(lambda s, st: cfg[bestd[s]][(k, s)][st])
            da, la, ha = boot(ours - A, rng)
            db, lb, hb = boot(ours - Bd, rng)
            md = D.cfg["PICK"][ev][str(k)][1] if str(k) in D.cfg["PICK"][ev] else None
            zs = per(lambda s, st: cfg[f"ZS_{md}"][(k, s)][st]).mean() if md and f"ZS_{md}" in cfg else None
            lr, m = best[3:].split("_")
            out[(ev, k)] = dict(ours=ours.mean(), best=f"{LRNAME[float(lr)]}\\,{m}", A=A.mean(), da=da, la=la, ha=ha,
                                B=Bd.mean(), db=db, lb=lb, hb=hb, zs=zs)
    return out


# ---------------------------------------------------------------- sensitivity analyses requested in internal review (20 Dec 2026)
def gt_fg(D, ev):
    return {r["stem"]: int(r["fg_pixels"]) for r in rows(D.p(ev, "gt_fg.csv.gz"))}


def r3_sens(D, evs, guard_fuse=True, guard_ft=False, nonempty=False):
    """Same statistics as r3(), with (a) the empty-support guard on/off for fusion, (b) the same guard given to FT
    (FT replaced by zero-shot SAM 3 at the tune variant when the support has < 1% foreground), (c) only eval images
    whose reference mask is not empty. Also returns draw-level quantities (per-draw Fuse - FT, mean of the runs)."""
    rng = np.random.default_rng(0)
    out = {}
    for ev in evs:
        s3 = D.s3(ev)
        e = D.e2e(ev, "agree", "A")
        fg = D.fg[ev]
        keep = {st for st, n in gt_fg(D, ev).items() if n > 0} if nonempty else None
        for k in sorted(int(x) for x in D.cfg["PICK"][ev]):
            runs, single, chg = D.ft_runs(ev, k)
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in R for R in runs + single)]
            stems = sorted(set.intersection(*[set(e[(k, s)]) for s in seeds],
                                            *[set(R[(k, s)]) for R in runs + single for s in seeds]))
            if keep is not None:
                stems = [st for st in stems if st in keep]
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}
            gf = {s: g[s] and guard_fuse for s in seeds}
            gt = {s: g[s] and guard_ft for s in seeds}
            ours = np.array([np.mean([s3[st] if gf[s] else e[(k, s)][st] for s in seeds]) for st in stems])
            res = []
            for R in runs:
                B = np.array([np.mean([s3[st] if gt[s] else R[(k, s)][st] for s in seeds]) for st in stems])
                d, lo, hi = boot(ours - B, rng)
                res.append(dict(ft=B.mean(), d=d, lo=lo, hi=hi, sig="+" if lo > 0 else ("-" if hi < 0 else "0")))
            sigs = {r["sig"] for r in res}
            label = ("ROBUST " + res[0]["sig"]) if (len(sigs) == 1 and sigs != {"0"}) else ("all ns" if sigs == {"0"} else "within FT variability")
            per_draw = []
            for s in seeds:
                o = np.mean([s3[st] if gf[s] else e[(k, s)][st] for st in stems])
                f = np.mean([np.mean([s3[st] if gt[s] else R[(k, s)][st] for st in stems]) for R in runs])
                per_draw.append(o - f)
            out[(ev, k)] = dict(n=len(stems), ours=ours.mean(), ft=np.mean([r["ft"] for r in res]), res=res, label=label,
                                d=np.mean([r["d"] for r in res]), draw=per_draw)
    return out


def hboot(Dm, rng, nb=NBOOT, groups=None, chunk=250):
    """Two-level bootstrap of the mean of Dm (draws x images): resample draws, then images (or, if groups is given,
    clusters of images, e.g. IRF bed blocks). Returns mean and 95% percentile interval."""
    S, T = Dm.shape
    means = []
    if groups is not None:
        ids = sorted(set(groups))
        members = [np.where(np.asarray(groups) == g)[0] for g in ids]
    for start in range(0, nb, chunk):
        b = min(chunk, nb - start)
        di = rng.integers(0, S, (b, S))
        for i in range(b):
            if groups is None:
                ii = rng.integers(0, T, T)
            else:
                ii = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
            means.append(Dm[di[i]][:, ii].mean())
    return Dm.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def r3_hier(D, evs):
    """R3 cells with the two-level (draw x image) bootstrap; IRF resamples bed blocks instead of single images.
    Also L alone vs FT (same rule, image-level bootstrap as in r3)."""
    rng = np.random.default_rng(0)
    out = {}
    for ev in evs:
        s3 = D.s3(ev)
        e = D.e2e(ev, "agree", "A")
        L = D.e2e(ev, "tune", "B_pix")
        fg = D.fg[ev]
        blocks = None
        if ev == "irf_test":
            blocks = {r["stem"]: r["block"] for r in rows(D.p(ev, "blocks.csv.gz"))}
        for k in sorted(int(x) for x in D.cfg["PICK"][ev]):
            runs, single, chg = D.ft_runs(ev, k)
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in R for R in runs + single)]
            stems = sorted(set.intersection(*[set(e[(k, s)]) for s in seeds],
                                            *[set(R[(k, s)]) for R in runs + single for s in seeds]))
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}
            O = np.array([[s3[t] if g[s] else e[(k, s)][t] for t in stems] for s in seeds])
            grp = [blocks[t] for t in stems] if blocks else None
            hres, lres = [], []
            for R in runs:
                F = np.array([[R[(k, s)][t] for t in stems] for s in seeds])
                m, lo, hi = hboot(O - F, rng, groups=grp)
                hres.append("+" if lo > 0 else ("-" if hi < 0 else "0"))
                Lv = np.array([np.mean([L[(k, s)][t] for s in seeds]) for t in stems])
                Fv = F.mean(axis=0)
                d, lo2, hi2 = boot(Lv - Fv, rng)
                lres.append(dict(d=d, sig="+" if lo2 > 0 else ("-" if hi2 < 0 else "0")))
            lab = lambda sigs: ("ROBUST " + sigs[0]) if (len(set(sigs)) == 1 and sigs[0] != "0") else ("all ns" if set(sigs) == {"0"} else "within FT variability")
            out[(ev, k)] = dict(hlabel=lab(hres), llabel=lab([r["sig"] for r in lres]), ld=np.mean([r["d"] for r in lres]))
    return out


# ---------------------------------------------------------------- final_ub_r1b.py: (1) UB table, (2) R1 with per-k FT
def ub_r1b(D, evs):
    rng = np.random.default_rng(0)
    cache, ubt = {}, {}
    for ev in evs:
        ub = D.ub(ev)
        s3 = D.s3(ev)
        e = D.e2e(ev, "agree", "A")
        fg = D.fg[ev]
        ubt[ev] = dict(U=np.mean(list(ub.values())), n=len(ub), k={})
        for k in sorted(int(x) for x in D.cfg["PICK"][ev]):
            runs, single, chg = D.ft_runs(ev, k)
            cache[(ev, k)] = (runs, single, chg)
            seeds = [s for s in range(5) if (k, s) in e and all((k, s) in R for R in runs + single)]
            stems = sorted(set(ub) & set(s3) & set.intersection(*[set(e[(k, s)]) for s in seeds],
                                                                 *[set(R[(k, s)]) for R in runs + single for s in seeds]))
            g = {s: fg[f"{k}_{s}"]["frac"] < 0.01 for s in seeds}
            ours = np.array([np.mean([s3[t] if g[s] else e[(k, s)][t] for s in seeds]) for t in stems])
            ftk = np.mean([[np.mean([R[(k, s)][t] for s in seeds]) for t in stems] for R in runs], axis=0)
            fts = np.mean([[np.mean([R[(k, s)][t] for s in seeds]) for t in stems] for R in single], axis=0)
            ubv = np.array([ub[t] for t in stems])
            s3v = np.array([s3[t] for t in stems])
            d, lo, hi = boot(ours - ubv, rng)
            ubt[ev]["k"][k] = dict(n=len(stems), ours=ours.mean(), ftk=ftk.mean(), fts=fts.mean(), s3=s3v.mean(),
                                   ubv=ubv.mean(), d=d, lo=lo, hi=hi)
    units = []
    for ev in evs:
        md = D.cfg["MODE"][ev]
        cv = defaultdict(lambda: defaultdict(list))
        for r in rows(D.p(ev, "supcv.csv.gz")):
            cv[(int(r["k"]), int(r["seed"]))][r["method"]].append(float(r["iou_code"]))
        e = D.e2e(ev, "agree", "A")
        for (k, s) in sorted(cv):
            runs, single, changed = cache[(ev, k)]
            stems = sorted(e[(k, s)])
            assert set(stems) == set(single[0][(k, s)]) and set(stems) == set(runs[0][(k, s)]), (ev, k, s)
            c_ft, c_ou = np.mean(cv[(k, s)][f"FT_{md}"]), np.mean(cv[(k, s)]["A_agree"])
            ou = np.mean([e[(k, s)][t] for t in stems])
            f1 = np.mean([single[0][(k, s)][t] for t in stems])
            fk = np.mean([runs[0][(k, s)][t] for t in stems])
            units.append(dict(ev=ev, k=k, s=s, changed=changed, cvd=c_ft - c_ou, ours=ou, f1=f1, fk=fk,
                              pick="FT" if c_ft > c_ou else "ours"))

    def stats(U, fkey):
        rule = [u[fkey] if u["pick"] == "FT" else u["ours"] for u in U]
        m1, l1, h1 = boot(np.asarray([r - u[fkey] for r, u in zip(rule, U)]), rng)
        m2, l2, h2 = boot(np.asarray([r - u["ours"] for r, u in zip(rule, U)]), rng)
        orc = [max(u[fkey], u["ours"]) for u in U]
        return dict(n=len(U), dft=m1, dftlo=l1, dfthi=h1, dou=m2, doulo=l2, douhi=h2,
                    regret=np.mean(np.subtract(orc, rule)),
                    regft=np.mean(np.subtract(orc, [u[fkey] for u in U])),
                    regou=np.mean(np.subtract(orc, [u["ours"] for u in U])),
                    acc=np.mean([(u["pick"] == "FT") == (u[fkey] > u["ours"]) for u in U]),
                    rho=spearman(np.array([u["cvd"] for u in U]), np.array([u[fkey] - u["ours"] for u in U])),
                    crit=l1 > -0.005 and l2 > -0.005 and (l1 > 0 or l2 > 0),
                    pickft=sum(u["pick"] == "FT" for u in U))
    r1 = {"f1": stats(units, "f1"), "fk": stats(units, "fk")}
    per = {}
    for ev in evs:
        U = [u for u in units if u["ev"] == ev]
        for fkey in ("f1", "fk"):
            rule = [u[fkey] if u["pick"] == "FT" else u["ours"] for u in U]
            m1, l1, h1 = boot(np.asarray([r - u[fkey] for r, u in zip(rule, U)]), rng)
            m2, l2, h2 = boot(np.asarray([r - u["ours"] for r, u in zip(rule, U)]), rng)
            per[(ev, fkey)] = dict(dft=m1, dftlo=l1, dfthi=h1, dou=m2, doulo=l2, douhi=h2)
    return ubt, r1, per


# ---------------------------------------------------------------- r1_report.py PRIMARY block (single-lr FT = run0)
def r1_primary(D, evs, run="ft_run0.csv.gz"):
    units = []
    for ev in evs:
        md = D.cfg["MODE"][ev]
        cv = D.supcv(ev)
        ft = D.ft(ev, run, f"FT_{md}")
        ftl = D.ft(ev, "ft_run0.csv.gz", f"FT_{md}+seg")
        e2 = D.e2e(ev, "agree", "A")
        for d in sorted(cv):
            k, s = d
            assert D.fg[ev][f"{k}_{s}"]["frac"] >= 0.01, "guard would fire"
            stems = sorted(e2[d])
            assert set(stems) == set(ft[d])
            c = {m: np.mean(list(v.values())) for m, v in cv[d].items()}
            evm = {"FT": np.mean([ft[d][t] for t in stems]), "ours": np.mean([e2[d][t] for t in stems]),
                   "FT+L": np.mean([ftl[d][t] for t in stems])}
            pick = "FT" if c[f"FT_{md}"] > c["A_agree"] else "ours"
            pick_t = "FT" if c[f"FT_{md}"] > c["A_tune"] else "ours"
            three = max([("FT", c[f"FT_{md}"]), ("ours", c["A_agree"]), ("FT+L", c[f"FT_{md}+L"])], key=lambda x: x[1])[0]
            units.append(dict(ev=ev, k=k, cv_ft=c[f"FT_{md}"], cv_ours=c["A_agree"], ev_ft=evm["FT"], ev_ours=evm["ours"],
                              ev_ftl=evm["FT+L"], pick=pick, rule=evm[pick], rule_t=evm[pick_t], rule3=evm[three],
                              pick3=three, oracle=max(evm["FT"], evm["ours"]), oracle3=max(evm.values())))
    rng = np.random.default_rng(0)

    def bci(x):
        x = np.asarray(x)
        return np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(NBOOT)], [2.5, 97.5])
    dft = [u["rule"] - u["ev_ft"] for u in units]
    dou = [u["rule"] - u["ev_ours"] for u in units]
    lo1, hi1 = bci(dft)
    lo2, hi2 = bci(dou)
    out = dict(n=len(units), dft=np.mean(dft), dftlo=lo1, dfthi=hi1, dou=np.mean(dou), doulo=lo2, douhi=hi2,
               regret=np.mean([u["oracle"] - u["rule"] for u in units]),
               regft=np.mean([u["oracle"] - u["ev_ft"] for u in units]),
               regou=np.mean([u["oracle"] - u["ev_ours"] for u in units]),
               acc=np.mean([(u["pick"] == "FT") == (u["ev_ft"] > u["ev_ours"]) for u in units]),
               rho=spearman(np.array([u["cv_ft"] - u["cv_ours"] for u in units]),
                            np.array([u["ev_ft"] - u["ev_ours"] for u in units])),
               crit=lo1 > -0.005 and lo2 > -0.005 and (lo1 > 0 or lo2 > 0),
               pickft=sum(u["pick"] == "FT" for u in units),
               three_ft=np.mean([u["rule3"] - u["ev_ft"] for u in units]),
               three_ftl=np.mean([u["rule3"] - u["ev_ftl"] for u in units]),
               ftl_oracle=sum(u["oracle3"] == u["ev_ftl"] for u in units))
    evs_in = sorted({u["ev"] for u in units})
    if len(evs_in) > 1:
        cb1, cb2 = [], []
        for _ in range(NBOOT):
            pk = rng.choice(evs_in, len(evs_in))
            sel = [u for p in pk for u in units if u["ev"] == p]
            cb1.append(np.mean([u["rule"] - u["ev_ft"] for u in sel]))
            cb2.append(np.mean([u["rule"] - u["ev_ours"] for u in sel]))
        out.update(cdftlo=np.percentile(cb1, 2.5), cdfthi=np.percentile(cb1, 97.5),
                   cdoulo=np.percentile(cb2, 2.5), cdouhi=np.percentile(cb2, 97.5))
    out["units"] = units
    return out


# ---------------------------------------------------------------- H5 cost
def h5(root):
    t = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(root, "h5_timing.csv"))):
        t[(r["eval_split"], r["stage"], int(r["k"]))].append(r)
    out = {}
    for (ev, st, k), R in t.items():
        out[(ev, st, k)] = dict(s=np.mean([float(r["seconds"]) for r in R]), ms=np.mean([float(r["ms_per_item"]) for r in R]),
                                gb=max(float(r["peak_mb"]) for r in R) / 1024)
    return out


# ---------------------------------------------------------------- explanatory analyses H4, H2, H1 (five public datasets)
H_EVS = ["rf_valid", "gf_test", "pb_val", "va_test", "cw_test"]          # EVS of h2_fusion_gain.py / h1_report.py
KNOWN = {("gf_test", 1, 1), ("gf_test", 1, 3), ("pb_val", 1, 1)} | {("va_test", 1, s) for s in range(5)}


def ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return b


def h4_test(root, sel):
    """h4_agree_reliability.py test(): Spearman(q_L, regret) per dataset and pooled, cluster/draw bootstrap."""
    rows = [dict(r, k=int(r["k"]), seed=int(r["seed"]), q_L=float(r["q_L"]), regret=float(r["regret"]), tau=float(r["tau"]),
                 known=int(r["known"])) for r in csv.DictReader(open(os.path.join(root, "analysis", "h4_per_draw.csv")))]
    R = [r for r in rows if sel(r)]
    per, neg = {}, 0
    for ev in H_EVS:
        Re = [r for r in R if r["ev"] == ev]
        rho = spearman([r["q_L"] for r in Re], [r["regret"] for r in Re])
        per[ev] = rho
        neg += int(rho < 0) if not np.isnan(rho) else 0
    q = np.array([r["q_L"] for r in R]); g = np.array([r["regret"] for r in R]); t = np.array([r["tau"] for r in R])
    e = np.array([r["ev"] for r in R])
    rng = np.random.default_rng(0)
    cb, db = [], []
    for _ in range(NBOOT):
        pick = rng.choice(H_EVS, len(H_EVS))
        idx = np.concatenate([np.where(e == p)[0] for p in pick])
        cb.append(spearman(q[idx], g[idx]))
        ii = rng.integers(0, len(R), len(R))
        db.append(spearman(q[ii], g[ii]))
    clo, chi = np.nanpercentile(cb, [2.5, 97.5])
    dlo, dhi = np.nanpercentile(db, [2.5, 97.5])
    perk = {}
    for ev in H_EVS:
        for k in sorted({r["k"] for r in rows if r["ev"] == ev}):
            X = [r for r in rows if r["ev"] == ev and r["k"] == k]
            perk[(ev, k)] = dict(regret=np.mean([r["regret"] for r in X]), regmax=max(r["regret"] for r in X),
                                 tau=np.mean([r["tau"] for r in X]), qL=np.mean([r["q_L"] for r in X]))
    known = [r for r in rows if r["known"] and r["ev"] != "va_test"]
    return dict(n=len(R), per=per, neg=neg, rho=spearman(q, g), clo=clo, chi=chi, dlo=dlo, dhi=dhi,
                rhotau=spearman(q, t), met=neg >= 4 and chi < 0, perk=perk,
                knownregret=[r["regret"] for r in known])


def h2p1(root, sel):
    """h2_fusion_gain.py run(): OLS gain ~ comp + gap, LODO Spearman with cluster bootstrap."""
    rows = [dict(r, k=int(r["k"]), seed=int(r["seed"]), gain=float(r["gain"]), gap=float(r["gap"]), comp=float(r["comp"]),
                 known=int(r["known"])) for r in csv.DictReader(open(os.path.join(root, "analysis", "h2p1_per_draw.csv")))]
    R = [r for r in rows if sel(r)]
    X = np.array([[r["comp"], r["gap"]] for r in R]); y = np.array([r["gain"] for r in R]); e = np.array([r["ev"] for r in R])
    b = ols(X, y)
    rng = np.random.default_rng(0)
    bb = []
    for _ in range(NBOOT):
        pk = rng.choice(H_EVS, len(H_EVS))
        idx = np.concatenate([np.where(e == p)[0] for p in pk])
        bb.append(ols(X[idx], y[idx]))
    bb = np.array(bb)
    pred = np.empty(len(y))
    for ev in H_EVS:
        te = e == ev
        bt = ols(X[~te], y[~te])
        pred[te] = bt[0] + X[te] @ bt[1:]
    cb = []
    for _ in range(NBOOT):
        pk = rng.choice(H_EVS, len(H_EVS))
        idx = np.concatenate([np.where(e == p)[0] for p in pk])
        cb.append(spearman(pred[idx], y[idx]))
        rng.integers(0, len(y), len(y))      # draw-bootstrap stream of the original script (kept for identical numbers)
    clo, chi = np.nanpercentile(cb, [2.5, 97.5])
    return dict(n=len(R), b1=b[1], b2=b[2], b1lo=np.percentile(bb[:, 1], 2.5), b1hi=np.percentile(bb[:, 1], 97.5),
                b2lo=np.percentile(bb[:, 2], 2.5), b2hi=np.percentile(bb[:, 2], 97.5), rho=spearman(pred, y), clo=clo, chi=chi,
                met=b[1] > 0 and b[2] < 0 and clo > 0)


def h1(root):
    """h1_report.py: error decomposition (P1, P2, P3) and H2 phase 2 (OLS gain ~ overlap + gap, LODO)."""
    R = list(csv.DictReader(open(os.path.join(root, "analysis", "h1_per_draw.csv"))))
    for r in R:
        for f in ["k", "seed", "n"]:
            r[f] = int(r[f])
        for f in ["A", "L", "S"]:
            r[f] = float(r[f])
        for f in ["nL", "nS", "nI", "nU", "nA", "nD", "nDok", "nAb", "viol", "npix", "nband"]:
            r[f] = int(float(r[f]))
        r["shared"] = r["nI"] / r["nA"] if r["nA"] else np.nan
        r["resolve"] = r["nDok"] / r["nD"] if r["nD"] else np.nan
        r["bnd"] = r["nAb"] / r["nA"] if r["nA"] else np.nan
        r["overlap"] = r["nI"] / r["nU"] if r["nU"] else np.nan
        r["known"] = int((r["ev"], r["k"], r["seed"]) in KNOWN)
    s3 = {(r["ev"], r["variant"]): (float(r["mean_iou"]), int(r["n"]))
          for r in csv.DictReader(open(os.path.join(root, "analysis", "s3_variant_means.csv")))}
    for r in R:
        m, n = s3[(r["ev"], r["variant"])]
        assert n == r["n"]
        r["gain"] = r["A"] - max(r["L"], m)
        r["gap"] = abs(r["L"] - m)
    out = dict(viol=sum(r["viol"] for r in R), rows=len(R))
    rng = np.random.default_rng(0)
    out["P1"] = {}
    for ev in H_EVS:
        x = np.asarray([r["shared"] for r in R if r["ev"] == ev and r["k"] >= 5 and r["learner"] == "seg"])
        lo, hi = np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(NBOOT)], [2.5, 97.5])
        out["P1"][ev] = (x.mean(), lo, hi)
    seg5 = [r for r in R if r["k"] >= 5 and r["learner"] == "seg"]
    cl = []
    for _ in range(NBOOT):
        pk = rng.choice(H_EVS, len(H_EVS))
        cl.append(np.mean([np.mean([r["shared"] for r in seg5 if r["ev"] == p]) for p in pk]))
    out["P1pool"] = (np.mean([np.mean([r["shared"] for r in seg5 if r["ev"] == e]) for e in H_EVS]),
                     np.percentile(cl, 2.5), np.percentile(cl, 97.5))
    out["P1met"] = all(out["P1"][e][0] > 0.5 for e in H_EVS)
    out["resolve"], out["bnd"], out["band"] = {}, {}, {}
    for ev in H_EVS:
        for k in sorted({r["k"] for r in R if r["ev"] == ev}):
            seg = [r for r in R if r["ev"] == ev and r["k"] == k and r["learner"] == "seg"]
            out["resolve"][(ev, k)] = (np.mean([r["resolve"] for r in seg]), min(r["resolve"] for r in seg), max(r["resolve"] for r in seg))
            out["bnd"][(ev, k)] = np.mean([r["bnd"] for r in seg])
        out["band"][ev] = np.mean([r["nband"] / r["npix"] for r in R if r["ev"] == ev and r["learner"] == "seg"])
    out["P2met"] = all((m < 0.5) if (ev == "va_test" and k == 1) else (m > 0.5) for (ev, k), (m, _, _) in out["resolve"].items())

    def h2(sel):
        X_ = [r for r in R if sel(r)]
        X = np.array([[r["overlap"], r["gap"]] for r in X_]); y = np.array([r["gain"] for r in X_]); e = np.array([r["ev"] for r in X_])
        b = ols(X, y)
        bb = []
        for _ in range(NBOOT):
            pk = rng.choice(H_EVS, len(H_EVS))
            idx = np.concatenate([np.where(e == p)[0] for p in pk])
            bb.append(ols(X[idx], y[idx]))
        bb = np.array(bb)
        pred = np.empty(len(y))
        for ev in H_EVS:
            te = e == ev
            bt = ols(X[~te], y[~te])
            pred[te] = bt[0] + X[te] @ bt[1:]
        cb = []
        for _ in range(NBOOT):
            pk = rng.choice(H_EVS, len(H_EVS))
            idx = np.concatenate([np.where(e == p)[0] for p in pk])
            cb.append(spearman(pred[idx], y[idx]))
            rng.integers(0, len(y), len(y))
        clo, chi = np.nanpercentile(cb, [2.5, 97.5])
        return dict(n=len(X_), b1=b[1], b2=b[2], b1lo=np.percentile(bb[:, 1], 2.5), b1hi=np.percentile(bb[:, 1], 97.5),
                    b2lo=np.percentile(bb[:, 2], 2.5), b2hi=np.percentile(bb[:, 2], 97.5), rho=spearman(pred, y), clo=clo, chi=chi,
                    uover=spearman(X[:, 0], y), ugap=spearman(X[:, 1], y), met=b[1] < 0 and b[2] < 0 and clo > 0)
    out["H2"] = h2(lambda r: True)
    out["H2nk"] = h2(lambda r: not r["known"])
    out["H2seg"] = h2(lambda r: r["learner"] == "seg")
    return out


# ---------------------------------------------------------------- supplementary: secondary baselines, post-hoc four-way rule
def paired_by_k(ev_e, other, g_fn, rng, s3=None):
    """ours-style comparison: per k, seeds present in both, common stems, per-image seed average, paired bootstrap."""
    out = {}
    for k in sorted({k for k, _ in ev_e}):
        seeds = [s for s in range(5) if (k, s) in ev_e and (k, s) in other]
        if not seeds:
            continue
        stems = sorted(set.intersection(*[set(ev_e[(k, s)]) for s in seeds], *[set(other[(k, s)]) for s in seeds]))
        g = {s: g_fn(k, s) for s in seeds}
        a = np.array([np.mean([s3[t] if g[s] else ev_e[(k, s)][t] for s in seeds]) for t in stems])
        b = np.array([np.mean([other[(k, s)][t] for s in seeds]) for t in stems])
        d, lo, hi = boot(a - b, rng)
        out[k] = dict(a=a.mean(), b=b.mean(), d=d, lo=lo, hi=hi, seeds=len(seeds), n=len(stems))
    return out


def secondary(D, ev):
    rng = np.random.default_rng(0)
    e = D.e2e(ev, "agree", "A")
    s3 = D.s3(ev)
    fg = D.fg[ev]
    guard = lambda k, s: fg[f"{k}_{s}"]["frac"] < 0.01
    noguard = lambda k, s: False
    res = {}
    for nm in ("ZS_sel", "EX_sel", "PT"):
        res[nm] = paired_by_k(e, D.ft(ev, "sam3fs.csv.gz", nm), guard, rng, s3)
    for arch in ("unet", "dlv3p"):
        A = defaultdict(dict); Bp = defaultdict(dict)
        for r in rows(D.p(ev, f"ours_{arch}.csv.gz")):
            d = (int(r["k"]), int(r["seed"]))
            (A if r["method"] == "A" else Bp)[d][r["stem"]] = float(r["iou_code"])
        res[f"{arch}_fused_vs_alone"] = paired_by_k(A, Bp, noguard, rng)
        res[f"{arch}_fused_vs_seg"] = paired_by_k(A, e, noguard, rng)
    for m in ("A_comp", "RA_sup"):
        res[m] = paired_by_k(e, D.e2e(ev, "agree", m), noguard, rng)
    return res


def r1_4way(D, evs):
    """r1_4way.py (POST-HOC): support-CV pick among {FT, ours, FT+L, S3}."""
    ARMS = ["FT", "ours", "FT+L", "S3"]
    rng = np.random.default_rng(0)
    units = []
    for ev in evs:
        md = D.cfg["MODE"][ev]
        info = json.load(open(D.p(ev, "supcv_info.json")))
        cv = defaultdict(lambda: defaultdict(list))
        for r in rows(D.p(ev, "supcv.csv.gz")):
            cv[(int(r["k"]), int(r["seed"]))][r["method"]].append(float(r["iou_code"]))
        ft = D.ft(ev, "ft_run0.csv.gz", f"FT_{md}")
        ftl = D.ft(ev, "ft_run0.csv.gz", f"FT_{md}+seg")
        e2 = D.e2e(ev, "agree", "A")
        s3 = defaultdict(dict)
        for r in rows(D.p(ev, "s3_agree.csv.gz")):
            s3[r["variant"]][r["stem"]] = float(r["iou_code"])
        for d in sorted(cv):
            k, s = d
            var = info[f"{k}_{s}"]["agree_variant"]
            stems = sorted(e2[d])
            c = {"FT": np.mean(cv[d][f"FT_{md}"]), "ours": np.mean(cv[d]["A_agree"]),
                 "FT+L": np.mean(cv[d][f"FT_{md}+L"]), "S3": np.mean(cv[d]["S3_agree"])}
            e = {"FT": np.mean([ft[d][t] for t in stems]), "ours": np.mean([e2[d][t] for t in stems]),
                 "FT+L": np.mean([ftl[d][t] for t in stems]), "S3": np.mean([s3[var][t] for t in stems])}
            pick = lambda arms: max(arms, key=lambda a: (c[a], -ARMS.index(a)))
            units.append(dict(ev=ev, k=k, e=e, p4=pick(ARMS), p2=pick(["FT", "ours"]), best=max(ARMS, key=lambda a: e[a])))
    r4 = [u["e"][u["p4"]] for u in units]
    out = dict(n=len(units))
    for a in ARMS:
        out[a] = boot(np.asarray([x - u["e"][a] for x, u in zip(r4, units)]), rng)
    r2 = [u["e"][u["p2"]] for u in units]
    out["rule2"] = boot(np.asarray([a - b for a, b in zip(r4, r2)]), rng)
    o4 = [u["e"][u["best"]] for u in units]
    out["regret4"] = np.mean(np.subtract(o4, r4))
    out["regret_always"] = {a: np.mean([u["e"][u["best"]] - u["e"][a] for u in units]) for a in ARMS}
    out["picks"] = {a: sum(u["p4"] == a for u in units) for a in ARMS}
    out["best"] = {a: sum(u["best"] == a for u in units) for a in ARMS}
    return out


# ---------------------------------------------------------------- output helpers
class Num:
    def __init__(self):
        self.v = {}

    def put(self, key, val):
        assert key not in self.v, key
        self.v[key] = val

    def tex(self):
        lines = ["% generated by make_numbers.py -- do not edit by hand",
                 r"\makeatletter",
                 r"\newcommand{\res}[1]{\@ifundefined{num@#1}{\textbf{??#1??}\PackageWarning{numbers}{undefined number #1}}{\csname num@#1\endcsname}}"]
        for k, v in self.v.items():
            lines.append(rf"\expandafter\def\csname num@{k}\endcsname{{{v}}}")
        lines.append(r"\makeatother")
        return "\n".join(lines) + "\n"


def f3(x):
    return f"{x:.3f}"


def sg(x, nd=3):
    s = f"{x:+.{nd}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def sgt(x, nd=3):   # for text: proper minus sign
    return sg(x, nd)


LAB = {"ROBUST +": r"$+$", "ROBUST -": r"$-$", "all ns": "ns", "within FT variability": "var"}


def main():
    root, latex = sys.argv[1], sys.argv[2]
    D = Data(root)
    N = Num()
    os.makedirs(os.path.join(latex, "tables"), exist_ok=True)

    R3pub = r3(D, PUBLIC_R3_ORDER)
    R3irf = r3(D, ["irf_test"])
    R3 = {**R3pub, **R3irf}
    UBpub, R1pub, R1per = ub_r1b(D, PUBLIC_UB_ORDER)
    UBirf, R1irf, _ = ub_r1b(D, ["irf_test"])
    _, R1all6, _ = ub_r1b(D, PUBLIC_UB_ORDER + ["irf_test"])
    P_pub = r1_primary(D, PUBLIC_R1_ORDER)
    P_irf = r1_primary(D, ["irf_test"])
    P_all6 = r1_primary(D, PUBLIC_R1_ORDER + ["irf_test"])
    H5 = h5(root)

    # ---- per-cell numbers
    for (ev, k), c in R3.items():
        b = f"{SHORT[ev]}.{k}"
        for key in ("ours", "ft", "ft1", "s3", "L", "ftl", "ub"):
            N.put(f"{b}.{key}", f3(c[key]))
        ds = [r["d"] for r in c["res"]]
        N.put(f"{b}.d", sgt(np.mean(ds)))
        N.put(f"{b}.dmin", sgt(min(ds)))
        N.put(f"{b}.dmax", sgt(max(ds)))
        N.put(f"{b}.label", LAB[c["label"]])
        N.put(f"{b}.label1", LAB[c["label1"]])
        N.put(f"{b}.pick", f"{c['pick'][0]}\\,{c['pick'][1]}")
        N.put(f"{b}.guard", str(c["guard"]))
        N.put(f"{b}.seeds", str(c["seeds"]))
    for ev in TABLE_ORDER:
        U = (UBirf if ev == "irf_test" else UBpub)[ev]
        N.put(f"{SHORT[ev]}.UB", f3(U["U"]))
        for k, c in U["k"].items():
            b = f"{SHORT[ev]}.{k}"
            N.put(f"{b}.oursUBpct", f"{100 * c['ours'] / c['ubv']:.0f}")
            N.put(f"{b}.ftUBpct", f"{100 * c['ftk'] / c['ubv']:.0f}")
            N.put(f"{b}.oursmUB", sgt(c["d"]))
            N.put(f"{b}.oursmUBsig", "yes" if (c["lo"] > 0 or c["hi"] < 0) else "no")

    # ---- UB steps chosen on tune (grid 800/2000/4000/8000): how often the largest value was picked
    edge = []
    for ev in TABLE_ORDER:
        st = {int(r["steps"]) for r in rows(D.p(ev, "ub.csv.gz"))}
        assert len(st) == 1
        N.put(f"{SHORT[ev]}.UBsteps", str(st.pop()))
        if int(N.v[f"{SHORT[ev]}.UBsteps"]) == 8000:
            edge.append(SHORT[ev])
    N.put("UB.edge.n", str(len(edge))); N.put("UB.edge.list", ", ".join(edge))
    N.put("guard.total", str(sum(c["guard"] for c in R3.values())))
    N.put("guard.cells", ", ".join(f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in sorted(R3, key=lambda c: (TABLE_ORDER.index(c[0]), c[1]))
                                   if R3[(ev, k)]["guard"]))
    below = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in sorted(R3, key=lambda c: (TABLE_ORDER.index(c[0]), c[1]))
             if R3[(ev, k)]["ours"] < R3[(ev, k)]["s3"]]
    N.put("FuseBelowS3.list", ", ".join(below) if below else "none")
    # ---- robustness counts
    def count(cells, key):
        labs = [R3[c][key] for c in cells]
        return dict(n=len(labs), robust=sum(l.startswith("ROBUST") for l in labs),
                    fuse=sum(l == "ROBUST +" for l in labs), ft=sum(l == "ROBUST -" for l in labs),
                    ns=sum(l == "all ns" for l in labs), var=sum(l == "within FT variability" for l in labs))
    pub = [c for c in R3 if c[0] != "irf_test"]
    for tag, cells in (("pub", pub), ("irf", list(R3irf)), ("all", list(R3))):
        for key, nm in (("label", "R3"), ("label1", "R2")):
            for f, v in count(cells, key).items():
                N.put(f"{nm}.{tag}.{f}", str(v))
    fusewins = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in sorted(pub, key=lambda c: (TABLE_ORDER.index(c[0]), c[1]))
                if R3[(ev, k)]["label"] == "ROBUST +"]
    N.put("R3.pub.fusecells", ", ".join(fusewins))
    flips = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in sorted(pub, key=lambda c: (TABLE_ORDER.index(c[0]), c[1]))
             if R3[(ev, k)]["label"] != R3[(ev, k)]["label1"]]
    N.put("R3.pub.changedcells", ", ".join(flips) if flips else "none")
    for nm, key in (("R2", "label1"), ("R3", "label")):
        cells = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in sorted(pub, key=lambda c: (TABLE_ORDER.index(c[0]), c[1]))
                 if R3[(ev, k)][key] == "within FT variability"]
        N.put(f"{nm}.pub.varcells", ", ".join(cells) if cells else "none")

    # ---- R1
    def r1put(tag, S, prim=None):
        for f in ("dft", "dftlo", "dfthi", "dou", "doulo", "douhi"):
            N.put(f"R1.{tag}.{f}", sgt(S[f], 4))
        for f in ("regret", "regft", "regou"):
            N.put(f"R1.{tag}.{f}", f"{S[f]:.4f}")
        N.put(f"R1.{tag}.acc", f"{S['acc']:.2f}")
        N.put(f"R1.{tag}.rho", sgt(S["rho"], 2))
        N.put(f"R1.{tag}.n", str(S["n"]))
        N.put(f"R1.{tag}.pickft", str(S["pickft"]))
        N.put(f"R1.{tag}.crit", "met" if S["crit"] else "not met")
    r1put("pub", P_pub)
    for f in ("cdftlo", "cdfthi", "cdoulo", "cdouhi"):
        N.put(f"R1.pub.{f}", sgt(P_pub[f], 4))
    N.put("R1.pub.threeft", sgt(P_pub["three_ft"], 4))
    N.put("R1.pub.threeftl", sgt(P_pub["three_ftl"], 4))
    N.put("R1.pub.ftloracle", str(P_pub["ftl_oracle"]))
    r1put("pubk", R1pub["fk"])
    r1put("irf", P_irf)
    r1put("all", P_all6)
    r1put("allk", R1all6["fk"])
    for ev in PUBLIC_UB_ORDER:
        for fkey, tg in (("f1", "1"), ("fk", "k")):
            for f, v in R1per[(ev, fkey)].items():
                N.put(f"R1.{SHORT[ev]}{tg}.{f}", sgt(v, 4))
    # consistency: final_ub_r1b single-lr stats must equal r1_report primary (same data, different rng stream)
    assert abs(R1pub["f1"]["dft"] - P_pub["dft"]) < 1e-12 and abs(R1pub["f1"]["dou"] - P_pub["dou"]) < 1e-12

    # ---- H5 cost
    for ev in PUBLIC_UB_ORDER:
        kk = sorted({k for (e, st, k) in H5 if e == ev and st == "T_L"})
        for k in kk:
            for st in ("T_L", "T_FT", "T_sel"):
                N.put(f"H5.{SHORT[ev]}.{k}.{st}", f"{H5[(ev, st, k)]['s']:.0f}")
                N.put(f"H5.{SHORT[ev]}.{k}.{st}.gb", f"{H5[(ev, st, k)]['gb']:.1f}")
        for st in ("inf_S3", "inf_L", "inf_A", "inf_FT", "inf_FT+L"):
            N.put(f"H5.{SHORT[ev]}.{st}", f"{H5[(ev, st, 5)]['ms']:.0f}")
    TL = [v["s"] for (e, st, k), v in H5.items() if st == "T_L"]
    TF = [v["s"] for (e, st, k), v in H5.items() if st == "T_FT"]
    TS = [v["s"] for (e, st, k), v in H5.items() if st == "T_sel"]
    N.put("H5.TL.min", f"{min(TL):.0f}"); N.put("H5.TL.max", f"{max(TL):.0f}")
    N.put("H5.TFT.min", f"{min(TF):.0f}"); N.put("H5.TFT.max", f"{max(TF):.0f}")
    N.put("H5.Tsel.min", f"{min(TS):.0f}"); N.put("H5.Tsel.max", f"{max(TS):.0f}")

    # ---- explanatory analyses (five public datasets)
    for tag, sel in (("all", lambda r: True), ("nk", lambda r: not r["known"])):
        H4 = h4_test(root, sel)
        N.put(f"H4.{tag}.n", str(H4["n"]))
        N.put(f"H4.{tag}.rho", sgt(H4["rho"]))
        N.put(f"H4.{tag}.clo", sgt(H4["clo"])); N.put(f"H4.{tag}.chi", sgt(H4["chi"]))
        N.put(f"H4.{tag}.dlo", sgt(H4["dlo"])); N.put(f"H4.{tag}.dhi", sgt(H4["dhi"]))
        N.put(f"H4.{tag}.neg", str(H4["neg"]))
        N.put(f"H4.{tag}.met", "met" if H4["met"] else "not met")
        if tag == "all":
            N.put("H4.rhotau", sgt(H4["rhotau"]))
            for ev in H_EVS:
                N.put(f"H4.{SHORT[ev]}.rho", "undefined" if np.isnan(H4["per"][ev]) else sgt(H4["per"][ev]))
            for (ev, k), v in H4["perk"].items():
                N.put(f"H4.{SHORT[ev]}.{k}.regret", f"{v['regret']:.3f}")
                N.put(f"H4.{SHORT[ev]}.{k}.regmax", f"{v['regmax']:.3f}")
            N.put("H4.knownmin", f"{min(H4['knownregret']):.2f}"); N.put("H4.knownmax", f"{max(H4['knownregret']):.2f}")
    for tag, sel in (("all", lambda r: True), ("nk", lambda r: not r["known"])):
        P = h2p1(root, sel)
        for f in ("b1", "b1lo", "b1hi", "b2", "b2lo", "b2hi", "rho", "clo", "chi"):
            N.put(f"H2a.{tag}.{f}", sgt(P[f]))
        N.put(f"H2a.{tag}.met", "met" if P["met"] else "not met")
    H1 = h1(root)
    N.put("H1.rows", str(H1["rows"])); N.put("H1.viol", str(H1["viol"]))
    for ev in H_EVS:
        m, lo, hi = H1["P1"][ev]
        N.put(f"H1.{SHORT[ev]}.shared", f"{m:.3f}"); N.put(f"H1.{SHORT[ev]}.sharedlo", f"{lo:.3f}"); N.put(f"H1.{SHORT[ev]}.sharedhi", f"{hi:.3f}")
        ks5 = [k for (e, k) in H1["bnd"] if e == ev and k >= 5]
        N.put(f"H1.{SHORT[ev]}.bndmin", f"{min(H1['bnd'][(ev, k)] for k in ks5):.2f}")
        N.put(f"H1.{SHORT[ev]}.bndmax", f"{max(H1['bnd'][(ev, k)] for k in ks5):.2f}")
        N.put(f"H1.{SHORT[ev]}.band", f"{100 * H1['band'][ev]:.0f}")
    N.put("H1.P1pool", f"{H1['P1pool'][0]:.3f}"); N.put("H1.P1poollo", f"{H1['P1pool'][1]:.3f}"); N.put("H1.P1poolhi", f"{H1['P1pool'][2]:.3f}")
    N.put("H1.P1met", "met" if H1["P1met"] else "not met"); N.put("H1.P2met", "met" if H1["P2met"] else "not met")
    for (ev, k), (m, lo, hi) in H1["resolve"].items():
        N.put(f"H1.{SHORT[ev]}.{k}.resolve", f"{m:.3f}"); N.put(f"H1.{SHORT[ev]}.{k}.resolvemin", f"{lo:.2f}")
        N.put(f"H1.{SHORT[ev]}.{k}.resolvemax", f"{hi:.2f}")
    other = [m for (ev, k), (m, _, _) in H1["resolve"].items() if (ev, k) not in {("va_test", 1), ("gf_test", 1)}]
    N.put("H1.resolve.othermin", f"{min(other):.2f}"); N.put("H1.resolve.othermax", f"{max(other):.2f}")
    for tag in ("H2", "H2nk", "H2seg"):
        S = H1[tag]
        for f in ("b1", "b1lo", "b1hi", "b2", "b2lo", "b2hi", "rho", "clo", "chi", "uover", "ugap"):
            N.put(f"{tag}.{f}", sgt(S[f]))
        N.put(f"{tag}.n", str(S["n"])); N.put(f"{tag}.met", "met" if S["met"] else "not met")

    # ---- tables
    write_main_table(os.path.join(latex, "tables", "main.tex"), R3, UBpub, UBirf)
    write_r1_table(os.path.join(latex, "tables", "r1.tex"), [
        ("Five public datasets, single-lr FT (primary)", P_pub),
        ("Five public datasets, per-$k$ FT", R1pub["fk"]),
        ("IRF", P_irf),
        ("Six datasets, single-lr FT (secondary)", P_all6)])
    write_cost_table(os.path.join(latex, "tables", "cost.tex"), H5)
    # ---- data for Figure 3 (Fuse - FT per dataset and k; mean and range over the three FT runs)
    with open(os.path.join(latex, "tables", "fig_diff.dat"), "w") as f:
        f.write("ds k d dmin dmax ep em label\n")
        for ev in TABLE_ORDER:
            for k in sorted(k for (e, k) in R3 if e == ev):
                c = R3[(ev, k)]
                ds = [r["d"] for r in c["res"]]
                lab = {"ROBUST +": "fuse", "ROBUST -": "ft", "all ns": "ns", "within FT variability": "var"}[c["label"]]
                f.write(f"{SHORT[ev]} {k} {np.mean(ds):.4f} {min(ds):.4f} {max(ds):.4f} {max(ds) - np.mean(ds):.4f} {np.mean(ds) - min(ds):.4f} {lab}\n")

    # ---- data for the H2 figure: per draw, SegFormer learner, five public datasets (definitions as in h1()):
    #      x = L - S3 (signed accuracy difference), y = gain = A - max(L, S3); known failure draws flagged
    s3m = {(r["ev"], r["variant"]): float(r["mean_iou"])
           for r in csv.DictReader(open(os.path.join(root, "analysis", "s3_variant_means.csv")))}
    with open(os.path.join(latex, "tables", "fig_h2.dat"), "w") as f:
        f.write("ds k seed x gain known\n")
        for r in csv.DictReader(open(os.path.join(root, "analysis", "h1_per_draw.csv"))):
            if r["learner"] != "seg":
                continue
            A, L, m = float(r["A"]), float(r["L"]), s3m[(r["ev"], r["variant"])]
            kn = int((r["ev"], int(r["k"]), int(r["seed"])) in KNOWN)
            f.write(f"{SHORT[r['ev']]} {r['k']} {r['seed']} {L - m:.4f} {A - max(L, m):.4f} {kn}\n")

    # ---- sensitivity analyses (internal review, 20 Dec 2026)
    ALL = PUBLIC_R3_ORDER + ["irf_test"]
    SEN = {"main": r3_sens(D, ALL), "ng": r3_sens(D, ALL, guard_fuse=False), "sg": r3_sens(D, ALL, guard_ft=True),
           "ne": r3_sens(D, ["gf_test", "va_test"], nonempty=True)}
    for tag in ("ng", "sg"):
        labs = [c["label"] for c in SEN[tag].values()]
        N.put(f"S.{tag}.robust", str(sum(l.startswith("ROBUST") for l in labs)))
        N.put(f"S.{tag}.fuse", str(sum(l == "ROBUST +" for l in labs)))
        N.put(f"S.{tag}.ft", str(sum(l == "ROBUST -" for l in labs)))
        for ev, k in (("gf_test", 1), ("pb_val", 1)):
            c = SEN[tag][(ev, k)]
            N.put(f"S.{tag}.{SHORT[ev]}.{k}.d", sgt(c["d"])); N.put(f"S.{tag}.{SHORT[ev]}.{k}.label", LAB[c["label"]])
            N.put(f"S.{tag}.{SHORT[ev]}.{k}.ours", f3(c["ours"])); N.put(f"S.{tag}.{SHORT[ev]}.{k}.ft", f3(c["ft"]))
    for (ev, k), c in SEN["ne"].items():
        b = f"S.ne.{SHORT[ev]}.{k}"
        N.put(f"{b}.d", sgt(c["d"])); N.put(f"{b}.label", LAB[c["label"]]); N.put(f"{b}.ours", f3(c["ours"])); N.put(f"{b}.ft", f3(c["ft"]))
    nechanged = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k), c in sorted(SEN["ne"].items(), key=lambda x: (TABLE_ORDER.index(x[0][0]), x[0][1]))
                 if c["label"] != R3[(ev, k)]["label"]]
    N.put("S.ne.changed", ", ".join(nechanged) if nechanged else "none")
    for ev in TABLE_ORDER:
        f = gt_fg(D, ev)
        N.put(f"Empty.{SHORT[ev]}.n", str(sum(v == 0 for v in f.values()))); N.put(f"Empty.{SHORT[ev]}.total", str(len(f)))
    # draw level: in how many of the draws is Fuse above FT (mean of the FT runs), and the SD over draws
    dl_mixed = []
    for (ev, k), c in SEN["main"].items():
        pos = sum(x > 0 for x in c["draw"])
        N.put(f"DL.{SHORT[ev]}.{k}.pos", str(pos)); N.put(f"DL.{SHORT[ev]}.{k}.n", str(len(c["draw"])))
        N.put(f"DL.{SHORT[ev]}.{k}.sd", f"{np.std(c['draw'], ddof=1):.3f}")
        if R3[(ev, k)]["label"].startswith("ROBUST") and 0 < pos < len(c["draw"]):
            dl_mixed.append(f"{SHORT[ev]}~$k{{=}}{k}$")
    N.put("DL.mixed.n", str(len(dl_mixed))); N.put("DL.mixed.list", ", ".join(dl_mixed) if dl_mixed else "none")
    # R1 with each of the three FT runs on the eval side
    for i in (1, 2):
        P = r1_primary(D, PUBLIC_R1_ORDER, f"ft_run{i}.csv.gz")
        for f in ("dft", "dftlo", "dfthi", "dou", "doulo", "douhi"):
            N.put(f"R1.run{i}.{f}", sgt(P[f], 4))
        N.put(f"R1.run{i}.crit", "met" if P["crit"] else "not met")
    for fkey, tg in (("f1", "single"), ("fk", "perk")):
        fails = []
        for ev in PUBLIC_UB_ORDER:
            r = R1per[(ev, fkey)]
            if r["dftlo"] <= -0.005:
                fails.append(f"{SHORT[ev]} (vs FT)")
            if r["doulo"] <= -0.005:
                fails.append(f"{SHORT[ev]} (vs Fuse)")
        N.put(f"R1.fail.{tg}", ", ".join(sorted(fails, key=lambda x: TABLE_ORDER.index([e for e in TABLE_ORDER if SHORT[e] == x.split()[0]][0]))) or "none")
    for ev in PUBLIC_R1_ORDER:
        r = R1per[(ev, "f1")]
        N.put(f"R1.{SHORT[ev]}1.dftlo3", sgt(r["dftlo"], 4))
    # FT learning-rate selection cost (estimate): 5 learning rates x 3 seeds per support size, each one FT run
    for ev in PUBLIC_UB_ORDER:
        N.put(f"H5.{SHORT[ev]}.ftsel", f"{15 * H5[(ev, 'T_FT', 5)]['s'] / 60:.0f}")
    TS5 = [H5[(e, "T_L", 5)]["s"] + H5[(e, "T_sel", 5)]["s"] for e in PUBLIC_UB_ORDER]
    N.put("H5.fuse5.min", f"{min(TS5) / 60:.0f}"); N.put("H5.fuse5.max", f"{max(TS5) / 60:.0f}")
    write_sens_table(os.path.join(latex, "supp_tables", "sens.tex"), R3, SEN)
    HI = r3_hier(D, ALL)
    labs = {c: HI[c]["hlabel"] for c in HI}
    N.put("HB.robust", str(sum(l.startswith("ROBUST") for l in labs.values())))
    N.put("HB.fuse", str(sum(l == "ROBUST +" for l in labs.values()))); N.put("HB.ft", str(sum(l == "ROBUST -" for l in labs.values())))
    lost = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in sorted(HI, key=lambda c: (TABLE_ORDER.index(c[0]), c[1]))
            if R3[(ev, k)]["label"].startswith("ROBUST") and not labs[(ev, k)].startswith("ROBUST")]
    N.put("HB.lost.n", str(len(lost))); N.put("HB.lost.list", ", ".join(lost) if lost else "none")
    N.put("HB.irf", "all robust for fusion" if all(labs[("irf_test", k)] == "ROBUST +" for k in (1, 5, 10, 20)) else "not all robust")
    lw = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in sorted(HI, key=lambda c: (TABLE_ORDER.index(c[0]), c[1])) if HI[(ev, k)]["llabel"] == "ROBUST +"]
    N.put("LvsFT.lwins.n", str(len(lw))); N.put("LvsFT.lwins.list", ", ".join(lw) if lw else "none")
    for k in (5, 10, 20):
        N.put(f"LvsFT.IRF.{k}.d", sgt(HI[("irf_test", k)]["ld"])); N.put(f"LvsFT.IRF.{k}.label", LAB[HI[("irf_test", k)]["llabel"]])
    with open(os.path.join(latex, "supp_tables", "hier.tex"), "w") as f:
        rb = defaultdict(list)
        for ev in TABLE_ORDER:
            for k in sorted(k for (e, k) in R3 if e == ev):
                rb[ev].append(f"{k} & {LAB[R3[(ev, k)]['label']]} & {LAB[HI[(ev, k)]['hlabel']]} & {sg(HI[(ev, k)]['ld'])} ({LAB[HI[(ev, k)]['llabel']]})")
    tab(os.path.join(latex, "supp_tables", "hier.tex"), "llccr",
        r"Dataset & $k$ & Fuse vs FT (main) & Fuse vs FT (draws $\times$ images) & L$-$FT \\", grouped(rb))
    N.put("IRF.blocks.n", str(len({r["block"] for r in rows(D.p("irf_test", "blocks.csv.gz"))})))
    order = sorted(R3, key=lambda c: (TABLE_ORDER.index(c[0]), c[1]))
    gmax = D.cfg.get("GRIDMAX", {ev: "1e-4" for ev in D.cfg["PICK"]})   # bundles before R3x: grid 1e-6 ... 1e-4
    top = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in order if D.cfg["PICK"][ev][str(k)][0] == gmax[ev]]
    N.put("PICK.top.n", str(len(top))); N.put("PICK.top.list", ", ".join(top) if top else "none")
    N.put("PICK.bottom.n", str(sum(D.cfg["PICK"][ev][str(k)][0] == "1e-6" for (ev, k) in R3)))
    if "PICK_R3" in D.cfg:   # R3x (PLAN 2026-12-20 14:30): primary pick over the extended grid, R3 next to it
        r3top = [f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in order if D.cfg["PICK_R3"][ev][str(k)][0] == "1e-4"]
        N.put("R3X.r3top.n", str(len(r3top))); N.put("R3X.r3top.list", ", ".join(r3top))
        ext = [ev for ev in TABLE_ORDER if gmax[ev] != "1e-4"]
        N.put("R3X.ext.list", ", ".join(SHORT[ev] for ev in ext))
        N.put("R3X.ext.cells", str(sum(1 for (ev, k) in R3 if ev in ext)))
        N.put("R3X.at3e4.n", str(sum(D.cfg["PICK"][ev][str(k)][0] == "3e-4" for (ev, k) in R3)))
        chg = [(ev, k) for (ev, k) in order if D.cfg["PICK"][ev][str(k)] != D.cfg["PICK_R3"][ev][str(k)]]
        N.put("R3X.chg.n", str(len(chg)))
        N.put("R3X.chg.list", ", ".join(f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in chg))
        R3o = {**r3(D, PUBLIC_R3_ORDER, "PICK_R3"), **r3(D, ["irf_test"], "PICK_R3")}
        flip = [(ev, k) for (ev, k) in order if R3o[(ev, k)]["label"] != R3[(ev, k)]["label"]]
        assert all(c in chg for c in flip)
        N.put("R3X.flip.n", str(len(flip)))
        N.put("R3X.flip.list", ", ".join(f"{SHORT[ev]}~$k{{=}}{k}$ ({LAB[R3o[c]['label']]} $\\to$ {LAB[R3[c]['label']]})"
                                          for c in flip for ev, k in [c]) if flip else "none")
        for tag, cells in (("pub", [c for c in R3 if c[0] != "irf_test"]), ("irf", [c for c in R3 if c[0] == "irf_test"]),
                           ("all", list(R3))):
            labs = [R3o[c]["label"] for c in cells]
            N.put(f"R3o.{tag}.fuse", str(sum(l == "ROBUST +" for l in labs)))
            N.put(f"R3o.{tag}.ft", str(sum(l == "ROBUST -" for l in labs)))
            N.put(f"R3o.{tag}.robust", str(sum(l.startswith("ROBUST") for l in labs)))
    O = oracle(D)   # post-hoc FT-oracle-lr stress test (only bundles with ftgrid files)
    if O:
        sig = lambda d, lo, hi: "$^{*}$" if (lo > 0 or hi < 0) else ""
        for (ev, k), c in O.items():
            b = f"Oracle.{SHORT[ev]}.{k}"
            N.put(f"{b}.d", sgt(c["da"])); N.put(f"{b}.lo", sgt(c["la"])); N.put(f"{b}.hi", sgt(c["ha"]))
            N.put(f"{b}.ft", f3(c["A"])); N.put(f"{b}.cfg", c["best"])
            if c["zs"] is not None:
                N.put(f"ZSstart.{SHORT[ev]}.{k}", f3(c["zs"]))
        wins = [(ev, k) for (ev, k) in order if (ev, k) in O and R3[(ev, k)]["label"] == "ROBUST +"]
        kept = [c for c in wins if O[c]["la"] > 0]
        lost = [c for c in wins if O[c]["la"] <= 0]
        fmt = lambda cs: ", ".join(f"{SHORT[ev]}~$k{{=}}{k}$" for (ev, k) in cs) if cs else "none"
        N.put("Oracle.wins.n", str(len(wins))); N.put("Oracle.kept.n", str(len(kept))); N.put("Oracle.kept.list", fmt(kept))
        N.put("Oracle.lost.n", str(len(lost))); N.put("Oracle.lost.list", fmt(lost))
        N.put("Oracle.draw.kept.list", fmt([c for c in wins if O[c]["lb"] > 0]))
        rb = defaultdict(list)
        for (ev, k) in sorted(O, key=lambda c: (TABLE_ORDER.index(c[0]), c[1])):
            c = O[(ev, k)]
            rb[ev].append(f"{k} & {f3(c['ours'])} & {f3(R3[(ev, k)]['ft'])} & {c['best']} & {f3(c['A'])} & "
                          f"{sg(c['da'])}{sig(c['da'], c['la'], c['ha'])} & {f3(c['B'])} & {sg(c['db'])}{sig(c['db'], c['lb'], c['hb'])}")
        os.makedirs(os.path.join(latex, "supp_tables"), exist_ok=True)
        tab(os.path.join(latex, "supp_tables", "oracle.tex"), "llrrcrrrr",
            r"Dataset & $k$ & Fuse & FT (tune) & oracle config & FT (oracle-$k$) & Fuse$-$oracle-$k$ & FT (oracle-draw) & Fuse$-$oracle-draw \\",
            grouped(rb))
    if "PICK_R3" in D.cfg:
        N.put("R3X.maxdft", f"{max(abs(R3[c]['ft'] - R3o[c]['ft']) for c in chg):.3f}")   # eval FT change, R3x vs R3
        rb = defaultdict(list)
        for (ev, k) in chg:
            o, c = R3o[(ev, k)], R3[(ev, k)]
            b = f"{SHORT[ev]}.{k}"
            N.put(f"{b}.r3.ft", f3(o["ft"])); N.put(f"{b}.r3.d", sgt(np.mean([r["d"] for r in o["res"]])))
            N.put(f"{b}.r3.label", LAB[o["label"]]); N.put(f"{b}.r3.pick", f"{o['pick'][0]}\\,{o['pick'][1]}")
            rb[ev].append(f"{k} & {o['pick'][0]}\\,{o['pick'][1]} & {f3(o['ft'])} & {sg(np.mean([r['d'] for r in o['res']]))} & "
                          f"{LAB[o['label']]} & {c['pick'][0]}\\,{c['pick'][1]} & {f3(c['ft'])} & "
                          f"{sg(np.mean([r['d'] for r in c['res']]))} & {LAB[c['label']]}")
        tab(os.path.join(latex, "supp_tables", "r3x.tex"), "llcrrccrrc",
            r"& & \multicolumn{4}{c}{R3 (grid $10^{-6}$--$10^{-4}$)} & \multicolumn{4}{c}{R3x (grid $10^{-6}$--$10^{-3}$)} \\"
            "\n" r"Dataset & $k$ & lr & FT & Fuse$-$FT & R & lr & FT & Fuse$-$FT & R \\", grouped(rb))
    for ev in PUBLIC_UB_ORDER:
        N.put(f"H5.{SHORT[ev]}.r1cost", f"{5 * (H5[(ev, 'T_L', 5)]['s'] + H5[(ev, 'T_FT', 5)]['s']) / 60:.0f}")

    # ---- supplementary
    sd = os.path.join(latex, "supp_tables")
    os.makedirs(sd, exist_ok=True)
    SEC = {ev: secondary(D, ev) for ev in PUBLIC_R1_ORDER}
    for nm in ("ZS_sel", "EX_sel", "PT", "A_comp", "RA_sup", "unet_fused_vs_alone", "dlv3p_fused_vs_alone",
               "unet_fused_vs_seg", "dlv3p_fused_vs_seg"):
        cells = [c for ev in PUBLIC_R1_ORDER for c in SEC[ev][nm].values()]
        tag = nm.replace("_", "")
        N.put(f"S.{tag}.n", str(len(cells)))
        N.put(f"S.{tag}.better", str(sum(c["lo"] > 0 for c in cells)))
        N.put(f"S.{tag}.worse", str(sum(c["hi"] < 0 for c in cells)))
        N.put(f"S.{tag}.dmin", sgt(min(c["d"] for c in cells)))
        N.put(f"S.{tag}.dmax", sgt(max(c["d"] for c in cells)))
    F4 = r1_4way(D, PUBLIC_R1_ORDER)
    N.put("S.4way.n", str(F4["n"]))
    for a, tg in (("FT", "ft"), ("ours", "fuse"), ("FT+L", "ftl"), ("S3", "s3"), ("rule2", "rule2")):
        m, lo, hi = F4[a]
        N.put(f"S.4way.{tg}", sgt(m, 4)); N.put(f"S.4way.{tg}lo", sgt(lo, 4)); N.put(f"S.4way.{tg}hi", sgt(hi, 4))
    N.put("S.4way.regret", f"{F4['regret4']:.4f}")
    for a, tg in (("FT", "ft"), ("ours", "fuse"), ("FT+L", "ftl"), ("S3", "s3")):
        N.put(f"S.4way.reg{tg}", f"{F4['regret_always'][a]:.4f}")
        N.put(f"S.4way.pick{tg}", str(F4["picks"][a]))
        N.put(f"S.4way.best{tg}", str(F4["best"][a]))
    ua = [c["b"] for c in SEC["cw_test"]["unet_fused_vs_alone"].values()]
    N.put("S.unetalone.CW.min", f3(min(ua))); N.put("S.unetalone.CW.max", f3(max(ua)))
    write_supp_tables(sd, R3, P_pub, P_irf, SEC, H1)
    H4p = h4_test(root, lambda r: True)["perk"]
    write_supp_h(os.path.join(sd, "h.tex"), H4p, H1)

    open(os.path.join(latex, "numbers.tex"), "w").write(N.tex())
    with open(os.path.join(latex, "numbers_list.txt"), "w") as f:
        for k, v in N.v.items():
            f.write(f"{k} = {v}\n")
    print(f"{len(N.v)} numbers written")


def star(c):
    return r"$^{*}$" if (c["lo"] > 0 or c["hi"] < 0) else ""


def tab(path, spec, head, body):
    L = [r"% generated by make_numbers.py -- do not edit by hand", rf"\begin{{tabular}}{{{spec}}}", r"\toprule", head, r"\midrule"]
    L += body
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def grouped(rows_by_ev):
    body = []
    evs = [ev for ev in TABLE_ORDER if ev in rows_by_ev]
    for i, ev in enumerate(evs):
        for j, line in enumerate(rows_by_ev[ev]):
            body.append((SHORT[ev] if j == 0 else "") + " & " + line + r" \\")
        if i < len(evs) - 1:
            body.append(r"\midrule")
    return body


def write_supp_tables(sd, R3, P_pub, P_irf, SEC, H1):
    # S-R2: single-lr FT, three runs
    rb = defaultdict(list)
    for ev in TABLE_ORDER:
        for k in sorted(k for (e, k) in R3 if e == ev):
            c = R3[(ev, k)]
            runs = " & ".join(f"{sg(r['d'])}{star(r)}" for r in c["res1"])
            rb[ev].append(f"{k} & {f3(c['ours'])} & {' / '.join(f3(r['ft']) for r in c['res1'])} & {runs} & {LAB[c['label1']]}")
    tab(os.path.join(sd, "r2.tex"), "llrcrrrc",
        r"Dataset & $k$ & Fuse & FT runs 1 / 2 / 3 & \multicolumn{3}{c}{Fuse$-$FT per run} & R \\", grouped(rb))
    # S-R1: per dataset x k
    rb = defaultdict(list)
    for P in (P_pub, P_irf):
        U = P["units"]
        for ev in TABLE_ORDER:
            for k in sorted({u["k"] for u in U if u["ev"] == ev}):
                X = [u for u in U if u["ev"] == ev and u["k"] == k]
                m = lambda f: np.mean([u[f] for u in X])
                rb[ev].append(f"{k} & {f3(m('cv_ft'))} & {f3(m('cv_ours'))} & {f3(m('ev_ft'))} & {f3(m('ev_ours'))} & "
                              f"{sum(u['pick'] == 'FT' for u in X)}/{len(X)} & {sg(m('rule') - m('ev_ft'), 4)} & "
                              f"{sg(m('rule') - m('ev_ours'), 4)}")
    tab(os.path.join(sd, "r1.tex"), "llrrrrcrr",
        r"Dataset & $k$ & CV FT & CV Fuse & Eval FT & Eval Fuse & FT picked & Rule$-$FT & Rule$-$Fuse \\", grouped(rb))
    # S-sec: adaptation without fine-tuning
    rb = defaultdict(list)
    for ev in PUBLIC_R1_ORDER:
        R = SEC[ev]
        for k in sorted(R["PT"]):
            cells = []
            for nm in ("ZS_sel", "EX_sel", "PT"):
                c = R[nm].get(k)
                cells.append(f"{f3(c['b'])} ({sg(c['d'])}{star(c)})" if c else "--")
            rb[ev].append(f"{k} & {f3(R['PT'][k]['a'])} & " + " & ".join(cells))
    tab(os.path.join(sd, "sec.tex"), "llrrrr",
        r"Dataset & $k$ & Fuse & ZS-sel (Fuse$-$) & EX (Fuse$-$) & PT (Fuse$-$) \\", grouped(rb))
    # S-cnn: other learners
    rb = defaultdict(list)
    for ev in PUBLIC_R1_ORDER:
        R = SEC[ev]
        for k in sorted(R["unet_fused_vs_alone"]):
            u, d = R["unet_fused_vs_alone"][k], R["dlv3p_fused_vs_alone"][k]
            us, ds = R["unet_fused_vs_seg"][k], R["dlv3p_fused_vs_seg"][k]
            rb[ev].append(f"{k} & {f3(us['b'])} & {f3(u['b'])} & {f3(u['a'])} ({sg(us['d'])}{star(us)}) & "
                          f"{f3(d['b'])} & {f3(d['a'])} ({sg(ds['d'])}{star(ds)})")
    tab(os.path.join(sd, "cnn.tex"), "llrrrrr",
        r"Dataset & $k$ & Fuse (SegFormer) & U-Net & Fuse (U-Net) & DLv3+ & Fuse (DLv3+) \\", grouped(rb))
    # S-ref: SAM 2 refinement
    rb = defaultdict(list)
    for ev in PUBLIC_R1_ORDER:
        R = SEC[ev]
        for k in sorted(R["A_comp"]):
            a, b = R["A_comp"][k], R["RA_sup"][k]
            rb[ev].append(f"{k} & {f3(a['a'])} & {f3(a['b'])} ({sg(-a['d'])}{star(a)}) & {f3(b['b'])} ({sg(-b['d'])}{star(b)})")
    tab(os.path.join(sd, "ref.tex"), "llrrr",
        r"Dataset & $k$ & Fuse & + SAM\,2 refinement ($-$Fuse) & + gated refinement ($-$Fuse) \\", grouped(rb))


def write_sens_table(path, R3, SEN):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rb = defaultdict(list)
    for ev in TABLE_ORDER:
        for k in sorted(k for (e, kk) in [x for x in R3] if e == ev for k in [kk]):
            c, ng, sg_, m = R3[(ev, k)], SEN["ng"][(ev, k)], SEN["sg"][(ev, k)], SEN["main"][(ev, k)]
            ne = SEN["ne"].get((ev, k))
            d = np.mean([r["d"] for r in c["res"]])
            cell = lambda x: f"{sg(x['d'])} ({LAB[x['label']]})"
            pos = sum(x > 0 for x in m["draw"])
            rb[ev].append(f"{k} & {sg(d)} ({LAB[c['label']]}) & {cell(ng)} & {cell(sg_)} & {cell(ne) if ne else '--'} & "
                          f"{pos}/{len(m['draw'])} & {np.std(m['draw'], ddof=1):.3f}")
    tab(path, "llrrrrcr",
        r"Dataset & $k$ & Fuse$-$FT (main) & no guard & guard for both & non-empty refs & draws Fuse$>$FT & SD over draws \\",
        grouped(rb))


def write_supp_h(path, H4p, H1):
    rb = defaultdict(list)
    for ev in H_EVS:
        for k in sorted(k for (e, k) in H4p if e == ev):
            h = H4p[(ev, k)]
            rs = H1["resolve"][(ev, k)][0]
            rb[ev].append(f"{k} & {h['qL']:.3f} & {sg(h['tau'], 2)} & {h['regret']:.3f} & {rs:.2f} & {H1['bnd'][(ev, k)]:.2f}")
    tab(path, "llrrrrr",
        r"Dataset & $k$ & Learner IoU (tune) & $\tau$ & Regret & Resolved & Boundary share \\", grouped(rb))


def write_main_table(path, R3, UBpub, UBirf):
    L = [r"% generated by make_numbers.py -- do not edit by hand",
         r"\begin{tabular}{llrrrrrcr}", r"\toprule",
         r"Dataset & $k$ & S3 & L & Fuse & FT & Fuse$-$FT [range over runs] & R & FT+L \\", r"\midrule"]
    for i, ev in enumerate(TABLE_ORDER):
        U = (UBirf if ev == "irf_test" else UBpub)[ev]["U"]
        ks = sorted(k for (e, k) in R3 if e == ev)
        for j, k in enumerate(ks):
            c = R3[(ev, k)]
            ds = [r["d"] for r in c["res"]]
            fuse, ft = f3(c["ours"]), f3(c["ft"])
            if c["label"] == "ROBUST +":
                fuse = rf"\textbf{{{fuse}}}"
            elif c["label"] == "ROBUST -":
                ft = rf"\textbf{{{ft}}}"
            name = rf"{SHORT[ev]} ({f3(U)})" if j == 0 else ""
            dcol = f"{sg(np.mean(ds))}" + (rf" {{\scriptsize[{sg(min(ds))}, {sg(max(ds))}]}}")
            L.append(rf"{name} & {k} & {f3(c['s3'])} & {f3(c['L'])} & {fuse} & {ft} & {dcol} & {LAB[c['label']]} & {f3(c['ftl'])} \\")
        if i < len(TABLE_ORDER) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def write_r1_table(path, items):
    L = [r"% generated by make_numbers.py -- do not edit by hand",
         r"\begin{tabular}{lrrrrrrl}", r"\toprule",
         r"Pool & Draws & Rule$-$FT [95\% CI] & Rule$-$Fuse [95\% CI] & Regret & Acc. & $\rho$ & Criterion \\", r"\midrule"]
    for name, S in items:
        L.append(rf"{name} & {S['n']} & {sg(S['dft'], 4)} [{sg(S['dftlo'], 4)}, {sg(S['dfthi'], 4)}] & "
                 rf"{sg(S['dou'], 4)} [{sg(S['doulo'], 4)}, {sg(S['douhi'], 4)}] & {S['regret']:.4f} & {S['acc']:.2f} & "
                 rf"{sg(S['rho'], 2)} & {'met' if S['crit'] else 'not met'} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def write_cost_table(path, H5):
    L = [r"% generated by make_numbers.py -- do not edit by hand",
         r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{Adaptation at $k=5$ (s)} & \multicolumn{5}{c}{Inference (ms per image)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}",
         r"Dataset & L & Variant choice & FT & S3 & L & Fuse & FT & FT+L \\", r"\midrule"]
    for ev in TABLE_ORDER:
        if (ev, "T_L", 5) not in H5:
            continue
        g = lambda st: f"{H5[(ev, st, 5)]['s']:.0f}"
        m = lambda st: f"{H5[(ev, st, 5)]['ms']:.0f}"
        L.append(rf"{SHORT[ev]} & {g('T_L')} & {g('T_sel')} & {g('T_FT')} & {m('inf_S3')} & {m('inf_L')} & {m('inf_A')} & "
                 rf"{m('inf_FT')} & {m('inf_FT+L')} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
