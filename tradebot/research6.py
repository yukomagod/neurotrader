"""PRE-REGISTERED round 6: position sizing (cfg.size_mode), full history, production model, thr 0.65, x2, self-pause K=20 on.
Size never exceeds position_frac (20%). Variants vs fixed: "vol" (smaller when 12h vol is above its 90-day median, floor 0.4),
"volconf" (vol + 0.6..1.0 by distance of p above threshold). ACCEPT only if dev return/|dev maxDD| is higher than fixed AND
holdout return >= 0 AND dev return >= 0.7 * fixed dev return. Two variants compared.
usage: NT_DATA=data_cache/old python research6.py"""
import sysutil  # noqa: F401
import json, os
from dataclasses import replace
import research as R, research2 as X, research4 as Z
from features import make_labels

os.environ["OMP_NUM_THREADS"] = "1"
dfs, _ = X.load_all(X.CFG.symbols)
n = len(dfs["BTC/USDT"]); F = R.feats(dfs)
Y = {s: make_labels(d, X.CFG.horizon, X.CFG.label_margin) for s, d in dfs.items()}
a, b = 12000, n; de = a + int((b - a) * 0.7)
P = Z.walk(dfs, F, Y, "hgb", 6000, 2000, a)
out = {}
for m in ("", "vol", "volconf"):
    c = replace(X.CFG, threshold=0.65, selfpause_k=20, size_mode=m)
    out[m or "fixed"] = {"dev": X.evaluate(dfs, P, None, c, a, de), "hold": X.evaluate(dfs, P, None, c, de, b)}
    print(f"{m or 'fixed':8s} DEV {X.fmt(out[m or 'fixed']['dev'])}\n{'':8s} HOLD {X.fmt(out[m or 'fixed']['hold'])}", flush=True)
f = out["fixed"]
for m in ("vol", "volconf"):
    v = out[m]
    ok = (v["dev"]["ret"] / abs(v["dev"]["dd"]) > f["dev"]["ret"] / abs(f["dev"]["dd"]) and v["hold"]["ret"] >= 0
          and v["dev"]["ret"] >= 0.7 * f["dev"]["ret"])
    v["accept"] = bool(ok); print(m, "ACCEPT" if ok else "reject")
json.dump(out, open("research_logs/research6.json", "w"), indent=1, default=float)
