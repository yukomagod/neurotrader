"""PRE-REGISTERED round 4 (criteria written before the run). Data: full history, 8 symbols, common index (NT_DATA=data_cache/old,
~55k hourly bars from 2020-08). Production rule fixed: thr 0.65, SL 2%, TP 4%, horizon 6, x2 futures; NO threshold search.
Variants vs control (production HGB, 6000-bar window):
  B  LightGBM (same shape: 8 leaves, lr .05, 150 trees, l2 5, min leaf 200)  -- speed; quality must not drop
  D  recency weights (half-life 2000 bars) on the 6000-bar window           -- regime drift
  E  12000-bar training window                                                -- more regimes in the training set
  DE both.
dev = first 70% of out-of-sample, holdout = last 30%. ACCEPT a variant only if ALL: holdout return > 0, holdout avg trade > 0,
dev return >= control dev return, and positive in at least 4 of 6 equal OOS slices. 4 variants compared, nothing else tried.
usage: NT_DATA=data_cache/old python research4.py"""
import sysutil  # noqa: F401
import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import research as R
import research2 as X
from features import make_labels


def mk(kind):
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(num_leaves=8, max_depth=3, learning_rate=0.05, n_estimators=150, reg_lambda=5.0,
                              min_child_samples=200, random_state=0, verbose=-1, n_jobs=1)
    return X.pooled_model()


def block(syms, F, Y, kind, tw, half, s0, n, step):
    Xs, ys, ws = [], [], []
    for s in syms:
        lo, hi = max(0, s0 - tw), s0 - X.CFG.horizon - 1
        x, y = F[s].iloc[lo:hi], Y[s].iloc[lo:hi]
        m = x.notna().all(axis=1) & (y >= 0)
        age = np.arange(len(x))[::-1][m.values]
        Xs.append(x[m]); ys.append(y[m]); ws.append(0.5 ** (age / half) if half else np.ones(len(age)))
    x, y, w = pd.concat(Xs), pd.concat(ys), np.concatenate(ws)
    mdl = mk(kind)
    mdl.fit(x.values, y.values, sample_weight=w) if half else mdl.fit(x.values, y.values)
    e = min(s0 + step, n)
    out = {}
    for s in syms:
        xt = F[s].iloc[s0:e]
        ok = xt.notna().all(axis=1)
        a = np.zeros(e - s0)
        if ok.any():
            a[ok.values] = mdl.predict_proba(xt[ok].values)[:, 1]
        out[s] = a
    return s0, out


def walk(dfs, F, Y, kind, tw, half, start, step=500):
    n = len(next(iter(dfs.values())))
    res = Parallel(n_jobs=os.cpu_count())(delayed(block)(list(dfs), F, Y, kind, tw, half, s0, n, step)
                                          for s0 in range(start, n, step))
    P = {s: pd.Series(0.0, index=d.index) for s, d in dfs.items()}
    for s0, out in res:
        for s, a in out.items():
            P[s].iloc[s0:s0 + len(a)] = a
    return P


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    dfs, _ = X.load_all(X.CFG.symbols)
    n = len(dfs["BTC/USDT"])
    F = R.feats(dfs)
    Y = {s: make_labels(d, X.CFG.horizon, X.CFG.label_margin) for s, d in dfs.items()}
    start = 12000                      # same OOS start for every variant (needed by E)
    a, b = start, n
    dev_end = a + int((b - a) * 0.7)
    cfg = replace(X.CFG, threshold=0.65)
    V = {"control": ("hgb", 6000, 0), "B_lgbm": ("lgbm", 6000, 0), "D_recency": ("hgb", 6000, 2000),
         "E_win12k": ("hgb", 12000, 0), "DE": ("hgb", 12000, 2000)}
    out = {}
    print("bars", n, "OOS from", pd.to_datetime(dfs["BTC/USDT"].index[a], unit="ms").date(), "dev_end", pd.to_datetime(dfs["BTC/USDT"].index[dev_end], unit="ms").date())
    for name, (kind, tw, half) in V.items():
        P = walk(dfs, F, Y, kind, tw, half, start)
        dv, ho = X.evaluate(dfs, P, None, cfg, a, dev_end), X.evaluate(dfs, P, None, cfg, dev_end, b)
        edges = np.linspace(a, b, 7).astype(int)
        sl = [X.evaluate(dfs, P, None, cfg, edges[i], edges[i + 1])["ret"] for i in range(6)]
        out[name] = {"dev": dv, "hold": ho, "slices": sl}
        print(f"{name:10s} DEV {X.fmt(dv)}\n{'':10s} HOLD {X.fmt(ho)}\n{'':10s} slices " + " ".join(f"{v:6.2f}" for v in sl), flush=True)
    c = out["control"]
    for name in list(V)[1:]:
        v = out[name]
        v["accept"] = bool(v["hold"]["ret"] > 0 and v["hold"]["avg"] > 0 and v["dev"]["ret"] >= c["dev"]["ret"]
                           and sum(r > 0 for r in v["slices"]) >= 4)
        print(name, "ACCEPT" if v["accept"] else "reject")
    json.dump(out, open("research_logs/research4.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
