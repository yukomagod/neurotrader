"""PRE-REGISTERED round 7: short model on the full history (NT_DATA=data_cache/old), with accepted improvements (recency half-life 2000,
self-pause K=20), down-label margin 0.01, horizon 6, SL 2% / TP 4%, x2, short thr 0.55 (fixed, NOT searched; down moves are rarer
so 0.65 yields almost no signals), short funding = 0 (conservative). Two comparisons:
 S     short-only. ACCEPT if dev trades>=100 AND dev avg trade>0 AND holdout ret>=0 AND >=4 of 6 equal OOS slices positive.
 COMBO long(0.65)+short(0.55). ACCEPT if S accepted AND dev ret/|dev maxDD| >= long-only AND holdout ret >= long-only holdout ret.
usage: NT_DATA=data_cache/old python research7.py"""
import sysutil  # noqa: F401
import json, os
import numpy as np
from dataclasses import replace
import research as R, research2 as X, research4 as Z
from features import make_labels, make_labels_down

os.environ["OMP_NUM_THREADS"] = "1"
dfs, _ = X.load_all(X.CFG.symbols)
n = len(dfs["BTC/USDT"]); F = R.feats(dfs)
Yl = {s: make_labels(d, X.CFG.horizon, X.CFG.label_margin) for s, d in dfs.items()}
Ys = {s: make_labels_down(d, X.CFG.horizon, X.CFG.label_margin) for s, d in dfs.items()}
a, b = 12000, n; de = a + int((b - a) * 0.7)
Pl = Z.walk(dfs, F, Yl, "hgb", 6000, 2000, a)
Ps = Z.walk(dfs, F, Ys, "hgb", 6000, 2000, a)
cl = replace(X.CFG, threshold=0.65, selfpause_k=20)
edges = np.linspace(a, b, 7).astype(int)
out = {}
out["long"] = {"dev": X.evaluate(dfs, Pl, None, cl, a, de), "hold": X.evaluate(dfs, Pl, None, cl, de, b)}
cs = replace(X.CFG, threshold=0.55, selfpause_k=20)
out["S"] = {"dev": X.evaluate(dfs, None, Ps, cs, a, de, thr_s=0.55), "hold": X.evaluate(dfs, None, Ps, cs, de, b, thr_s=0.55),
            "slices": [X.evaluate(dfs, None, Ps, cs, edges[i], edges[i + 1], thr_s=0.55)["ret"] for i in range(6)]}
out["COMBO"] = {"dev": X.evaluate(dfs, Pl, Ps, cl, a, de, thr_s=0.55), "hold": X.evaluate(dfs, Pl, Ps, cl, de, b, thr_s=0.55)}
for k, v in out.items():
    print(f"{k:6s} DEV {X.fmt(v['dev'])}\n{'':6s} HOLD {X.fmt(v['hold'])}" + (f"\n{'':6s} slices {[round(x,2) for x in v['slices']]}" if "slices" in v else ""), flush=True)
S, L, C = out["S"], out["long"], out["COMBO"]
S["accept"] = bool(S["dev"]["n"] >= 100 and S["dev"]["avg"] > 0 and S["hold"]["ret"] >= 0 and sum(r > 0 for r in S["slices"]) >= 4)
C["accept"] = bool(S["accept"] and C["dev"]["ret"] / abs(C["dev"]["dd"]) >= L["dev"]["ret"] / abs(L["dev"]["dd"]) and C["hold"]["ret"] >= L["hold"]["ret"])
print("S", "ACCEPT" if S["accept"] else "reject", "| COMBO", "ACCEPT" if C["accept"] else "reject")
json.dump(out, open("research_logs/research7.json", "w"), indent=1, default=float)
