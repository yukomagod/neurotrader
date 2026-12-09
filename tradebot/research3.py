"""PRE-REGISTERED single test (written before looking at 2020-21 data): is the baseline's edge confined to high-volatility regimes?
Rule (fixed, nothing tuned): trade only when BTC 24h realized vol (std of 1h log returns over 24 bars) is above the
median of its own previous 2160 bars (90 days, shifted by 1 bar). Model/thresholds = production: HGB pooled, thr 0.65,
SL 2%, TP 4%, x2 futures, horizon 6.
Accept ONLY IF on the untouched old window (NT_DATA=data_cache/old) the filtered run has return>0, avg trade>0 and
beats the unfiltered run. Otherwise the hypothesis is rejected. The 2021-11..2026 data are contaminated (the idea came from them).
usage: NT_DATA=data_cache/old NT_TAG=_old python research3.py"""
import sysutil  # noqa: F401
import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd

import research as R
import research2 as X

TAG = os.environ.get("NT_TAG", "")


def vol_gate(btc):
    v = np.log(btc["close"]).diff().rolling(24).std()
    return (v > v.rolling(2160).median().shift(1)).fillna(False)


def main():
    dfs, _ = X.load_all(X.CFG.symbols)
    n = len(dfs["BTC/USDT"])
    F = R.feats(dfs)
    P = R.walk_pooled(dfs, F, X.CFG.horizon, X.CFG.label_margin, X.TW, X.STEP)
    g = vol_gate(dfs["BTC/USDT"])
    Pg = {s: p.where(g, 0.0) for s, p in P.items()}
    cfg = replace(X.CFG, threshold=0.65)
    mid = X.TW + (n - X.TW) // 2
    print("bars", n, "from", pd.to_datetime(dfs["BTC/USDT"].index[0], unit="ms").date(),
          "OOS from", pd.to_datetime(dfs["BTC/USDT"].index[X.TW], unit="ms").date(), "gate on %.0f%% of bars" % (100 * g.iloc[X.TW:].mean()))
    out = {}
    for name, PP in (("unfiltered", P), ("vol_gate", Pg)):
        out[name] = {k: X.evaluate(dfs, PP, None, cfg, a, b) for k, (a, b) in
                     {"all": (X.TW, n), "h1": (X.TW, mid), "h2": (mid, n)}.items()}
        print(f"{name:11s} ALL {X.fmt(out[name]['all'])}\n{'':11s} H1 {out[name]['h1']['ret']:6.2f}  H2 {out[name]['h2']['ret']:6.2f}")
    json.dump(out, open(f"research_logs/research3_volgate{TAG}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
