"""Foreground fraction of the support images of every draw (uses only support labels, which the method may use).
usage: python support_fg.py <promptsel_full_root> <out.json>"""
import json
import os
import sys

from common import list_items, load_gt

TR = {"rf_valid": "rf_tune", "gf_test": "gf_val", "pb_val": "pb_tune", "va_test": "va_tune", "cw_test": "cw_tune", "irf_test": "irf_tune"}
out = {}
for ev, tr in TR.items():
    it = {x["stem"]: x for x in list_items(tr)}
    sup = json.load(open(os.path.join(sys.argv[1], ev, "support.json")))
    cache = {}
    def fg(s):
        if s not in cache:
            g = load_gt(it[s])[0]
            cache[s] = (int(g.sum()), int(g.size))
        return cache[s]
    out[ev] = {}
    for key, sts in sup.items():
        f = [fg(s) for s in sts]
        out[ev][key] = {"frac": sum(a for a, _ in f) / sum(b for _, b in f), "max_img": max(a / b for a, b in f)}
json.dump(out, open(sys.argv[2], "w"), indent=1)
