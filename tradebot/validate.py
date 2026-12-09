"""Out-of-universe check: run the chosen config on coins never used for selection."""
import json
import sys
from dataclasses import replace

import research as R
from config import Config
from data import fetch_ohlcv

NEW = ["AVAX/USDT", "DOT/USDT", "LTC/USDT", "TRX/USDT", "ATOM/USDT", "NEAR/USDT", "UNI/USDT"]
SYMS = ["BTC/USDT"] + NEW
cfg0 = Config()
for s in SYMS:
    p = f"data_cache/{s.replace('/', '_')}_1h.csv"
    try:
        open(p)
    except FileNotFoundError:
        try:
            fetch_ohlcv(replace(cfg0, timeframe="1h"), bars=20000, symbol=s).to_csv(p)
        except Exception as e:
            print(s, "fetch error", e)
import os
SYMS = [s for s in SYMS if os.path.exists(f"data_cache/{s.replace('/', '_')}_1h.csv")]
R.SYMS = SYMS
dfs = R.load("1h")
F = R.feats(dfs)
n = len(next(iter(dfs.values())))
tw, step, horizon, margin = 6000, 500, 6, 0.01
P = R.walk_pooled(dfs, F, horizon, margin, tw, step)
out = []
for thr, sl, tp in [(0.65, 0.02, 0.04), (0.7, 0.015, 0.03), (0.7, 0.02, 0.04), (0.6, 0.02, 0.04), (0.65, 0.015, 0.03)]:
    cfg = replace(cfg0, timeframe="1h", horizon=horizon, label_margin=margin, threshold=thr, stop_loss=sl, take_profit=tp)
    r = R.evaluate(dfs, P, cfg, tw, n)
    mid = tw + (n - tw) // 2
    r1, r2 = R.evaluate(dfs, P, cfg, tw, mid), R.evaluate(dfs, P, cfg, mid, n)
    print(thr, sl, tp, "ALL", {k: round(v, 2) for k, v in r.items()}, "| H1", round(r1["ret"], 2), "H2", round(r2["ret"], 2), flush=True)
    out.append({"thr": thr, "sl": sl, "tp": tp, "all": r, "h1": r1, "h2": r2})
json.dump({"symbols": SYMS, "results": out}, open("validate_results.json", "w"))
