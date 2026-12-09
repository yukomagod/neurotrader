"""PRE-REGISTERED round 5: self-pause (cfg.selfpause_k) on the full history (NT_DATA=data_cache/old), production model incl. recency
weighting, thr 0.65, x2. Variants: K in {12, 20} vs off. ACCEPT a K only if: holdout return >= off holdout return AND dev maxDD >= off dev maxDD
(not deeper) AND dev return >= 0.8 * off dev return. Two variants compared. usage: NT_DATA=data_cache/old python research5.py"""
import sysutil  # noqa: F401
import json, os
from dataclasses import replace
import research as R, research2 as X
import research4 as Z
from features import make_labels

os.environ["OMP_NUM_THREADS"] = "1"
dfs, _ = X.load_all(X.CFG.symbols)
n = len(dfs["BTC/USDT"]); F = R.feats(dfs)
Y = {s: make_labels(d, X.CFG.horizon, X.CFG.label_margin) for s, d in dfs.items()}
a, b = 12000, n; de = a + int((b - a) * 0.7)
P = Z.walk(dfs, F, Y, "hgb", 6000, 2000, a)
out = {}
for k in (0, 12, 20):
    c = replace(X.CFG, threshold=0.65, selfpause_k=k)
    out[k] = {"dev": X.evaluate(dfs, P, None, c, a, de), "hold": X.evaluate(dfs, P, None, c, de, b), "all": X.evaluate(dfs, P, None, c, a, b)}
    print(f"K={k:2d} DEV {X.fmt(out[k]['dev'])}\n     HOLD {X.fmt(out[k]['hold'])}\n     ALL {X.fmt(out[k]['all'])}", flush=True)
for k in (12, 20):
    o, v = out[0], out[k]
    ok = v["hold"]["ret"] >= o["hold"]["ret"] and v["dev"]["dd"] >= o["dev"]["dd"] and v["dev"]["ret"] >= 0.8 * o["dev"]["ret"]
    out[k]["accept"] = bool(ok); print("K", k, "ACCEPT" if ok else "reject")
json.dump({str(k): v for k, v in out.items()}, open("research_logs/research5.json", "w"), indent=1, default=float)
