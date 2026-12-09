"""PRE-REGISTERED round 10: trailing stop ("buy on rise, sell when it drops off the peak"; mirrored for shorts in the simulator).
Production model (no recency, no self-pause), thr 0.65, x2, horizon 6, full history (NT_DATA=data_cache/old), OOS from bar 12000.
fixed   = SL 2% / TP 4%            (control)
T1      = initial SL 2%, trail 1.5% below highest high since entry, TP 4%
T2      = initial SL 2%, trail 1.5%, NO take-profit (TP 50%)
Trail is updated only from bars already finished (pessimistic). ACCEPT a variant only if: dev ret/|dev maxDD| > fixed's AND holdout ret >= fixed's holdout
AND >= 4 of 6 equal OOS slices positive. Then it still must be confirmed on the 15 fresh coins (research8 data) before adoption. Two comparisons.
usage: NT_DATA=data_cache/old python research10.py"""
import sysutil  # noqa: F401
import json, os
import numpy as np
from dataclasses import replace
import research as R, research2 as X, research4 as Z
from features import make_labels

os.environ["OMP_NUM_THREADS"] = "1"
dfs, _ = X.load_all(X.CFG.symbols)
n = len(dfs["BTC/USDT"]); F = R.feats(dfs)
Y = {s: make_labels(d, X.CFG.horizon, X.CFG.label_margin) for s, d in dfs.items()}
a, b = 12000, n; de = a + int((b - a) * 0.7)
P = Z.walk(dfs, F, Y, "hgb", 6000, 0, a)
edges = np.linspace(a, b, 7).astype(int)
V = {"fixed": dict(trail=0.0), "T1": dict(trail=0.015), "T2": dict(trail=0.015, take_profit=0.5)}
out = {}
for k, kw in V.items():
    c = replace(X.CFG, threshold=0.65, **kw)
    out[k] = {"dev": X.evaluate(dfs, P, None, c, a, de), "hold": X.evaluate(dfs, P, None, c, de, b),
              "slices": [X.evaluate(dfs, P, None, c, edges[i], edges[i + 1])["ret"] for i in range(6)]}
    print(f"{k:6s} DEV {X.fmt(out[k]['dev'])}\n{'':6s} HOLD {X.fmt(out[k]['hold'])}\n{'':6s} slices {[round(x, 2) for x in out[k]['slices']]}", flush=True)
f = out["fixed"]
for k in ("T1", "T2"):
    v = out[k]
    v["accept"] = bool(v["dev"]["ret"] / abs(v["dev"]["dd"]) > f["dev"]["ret"] / abs(f["dev"]["dd"]) and v["hold"]["ret"] >= f["hold"]["ret"]
                       and sum(r > 0 for r in v["slices"]) >= 4)
    print(k, "ACCEPT (needs fresh-coin confirmation)" if v["accept"] else "reject")
json.dump(out, open("research_logs/research10.json", "w"), indent=1, default=float)
