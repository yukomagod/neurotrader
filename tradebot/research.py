"""Honest research loop. Pooled model over all symbols, walk-forward (train on past only).
Selection uses DEV part only; HOLDOUT (last 30% of out-of-sample) is reported, never selected on.
usage: python research.py 1h 4h"""
import sysutil  # noqa: F401  (limits threads / priority)
import itertools
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from backtest import simulate
from config import Config
from features import make_features_ext, make_labels

CFG = Config()
SYMS = CFG.symbols


DATA = os.environ.get("NT_DATA", "data_cache")   # set NT_DATA=data_cache/long for the long-history diagnostics


def load(tf):
    dfs = {s: pd.read_csv(f"{DATA}/{s.replace('/', '_')}_{tf}.csv", index_col=0) for s in SYMS}
    idx = None
    for d in dfs.values():
        idx = d.index if idx is None else idx.intersection(d.index)
    return {s: d.loc[idx] for s, d in dfs.items()}


def feats(dfs):
    return {s: make_features_ext(d, dfs["BTC/USDT"]) for s, d in dfs.items()}


def model():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                          l2_regularization=5.0, min_samples_leaf=200, random_state=0)


def walk_pooled(dfs, F, horizon, margin, tw, step, purge=True, half=None):
    """purge=True drops the last horizon+1 training rows: their labels look into the block being predicted."""
    half = CFG.recency_half if half is None else half
    n = len(next(iter(dfs.values())))
    Y = {s: make_labels(d, horizon, margin) for s, d in dfs.items()}
    P = {s: pd.Series(0.0, index=d.index) for s, d in dfs.items()}
    for s0 in range(tw, n, step):
        Xs, ys, ws = [], [], []
        for s in SYMS:
            hi = s0 - (horizon + 1 if purge else 0)
            X = F[s].iloc[s0 - tw:hi]
            y = Y[s].iloc[s0 - tw:hi]
            m = X.notna().all(axis=1) & (y >= 0)
            Xs.append(X[m])
            ys.append(y[m])
            ws.append(0.5 ** (np.arange(len(X))[::-1][m.values] / half) if half else np.ones(int(m.sum())))
        X, y, w = pd.concat(Xs), pd.concat(ys), np.concatenate(ws)
        if y.nunique() < 2:
            continue
        mdl = model().fit(X.values, y.values, sample_weight=w) if half else model().fit(X.values, y.values)
        e = min(s0 + step, n)
        for s in SYMS:
            Xt = F[s].iloc[s0:e]
            ok = Xt.notna().all(axis=1)
            arr = np.zeros(e - s0)
            if ok.any():
                arr[ok.values] = mdl.predict_proba(Xt[ok].values)[:, 1]
            P[s].iloc[s0:e] = arr
    return P


def evaluate(dfs, P, cfg, a, b):
    rets, trs, dds = [], [], []
    for s in SYMS:
        d, p = dfs[s].iloc[a:b], P[s].iloc[a:b]
        curve, t = simulate(d, p, cfg)
        rets.append(curve.iloc[-1] - 1)
        dds.append((curve / curve.cummax() - 1).min())
        trs.append(t)
    allt = np.concatenate(trs) if trs else np.array([])
    return {"ret": float(np.mean(rets)) * 100, "pos_syms": int(sum(r > 0 for r in rets)),
            "dd": float(min(dds)) * 100, "n": int(len(allt)),
            "avg": float(allt.mean()) * 100 if len(allt) else 0.0,
            "win": float((allt > 0).mean()) * 100 if len(allt) else 0.0}


def main(tfs):
    results = []
    for tf in tfs:
        dfs = load(tf)
        F = feats(dfs)
        n = len(next(iter(dfs.values())))
        tw = 6000 if tf == "1h" else 3000
        step = 500 if tf == "1h" else 250
        oos = n - tw
        dev_end = tw + int(oos * 0.7)
        grids = {"1h": [6, 12, 24], "4h": [3, 6, 12]}.get(tf, [8, 16])
        for horizon, margin in itertools.product(grids, (0.004, 0.01)):
            P = walk_pooled(dfs, F, horizon, margin, tw, step)
            for thr, (sl, tp) in itertools.product((0.5, 0.55, 0.6, 0.65, 0.7),
                                                   ((0.015, 0.03), (0.02, 0.04), (0.03, 0.06), (0.02, 0.06))):
                cfg = replace(CFG, timeframe=tf, horizon=horizon, label_margin=margin, threshold=thr,
                              stop_loss=sl, take_profit=tp)
                dev = evaluate(dfs, P, cfg, tw, dev_end)
                hold = evaluate(dfs, P, cfg, dev_end, n)
                results.append({"tf": tf, "horizon": horizon, "margin": margin, "thr": thr, "sl": sl,
                                "tp": tp, "dev": dev, "hold": hold})
            print(tf, horizon, margin, "done", flush=True)
            json.dump(results, open("research_results.json", "w"))
    return results


if __name__ == "__main__":
    main(sys.argv[1:] or ["1h"])
