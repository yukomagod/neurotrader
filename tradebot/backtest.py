import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from config import Config
import fastsim
from model import fit, predict_proba

FAST = True   # numba kernel for the common path; set False to force the reference Python loop


def simulate(df, proba, cfg, proba_short=None, thr_short=None):
    """Enter at next open when proba>=threshold, exit on SL/TP/timeout. SL is checked before TP inside a bar
    (pessimistic). Long by default. If proba_short is given, a SHORT (SL above, TP below) is opened when
    proba_short>=thr_short (default cfg.threshold) and it beats the long signal. One position per symbol.
    Shorts are charged NO funding (conservative: they would normally receive it when funding is positive).
    Returns (equity series, trades)."""
    cost = cfg.fee + cfg.slippage
    lev = max(1.0, cfg.leverage)
    sl_d = min(cfg.stop_loss, 1 / lev - 0.005) if lev > 1 else cfg.stop_loss  # never below liquidation
    funding = cfg.funding_8h if getattr(cfg, "market", "spot") == "futures" else 0.0
    if (proba_short is None and not getattr(cfg, "selfpause_k", 0) and not getattr(cfg, "size_mode", "") and not getattr(cfg, "trail", 0.0)
            and fastsim.kernel is not None and FAST):
        curve, tr = fastsim.kernel(df["open"].values.astype(float), df["high"].values.astype(float),
                                   df["low"].values.astype(float), df["close"].values.astype(float),
                                   proba.values.astype(float), (df.index.values // 86_400_000).astype(np.int64),
                                   cfg.threshold, cost, sl_d, cfg.take_profit, cfg.horizon, funding, cfg.bar_hours,
                                   lev, cfg.position_frac, cfg.max_drawdown, cfg.daily_loss_limit)
        return pd.Series(curve, index=df.index), tr
    thr_s = cfg.threshold if thr_short is None else thr_short
    eq, peak, day_start, cur_day = 1.0, 1.0, 1.0, None
    halted = False
    K = getattr(cfg, "selfpause_k", 0)
    recent = []      # last K trade returns, real AND virtual (paused trades are simulated but do not touch equity)
    trail = getattr(cfg, "trail", 0.0)
    ext = 0.0        # best price since entry (highest high for longs / lowest low for shorts), updated AFTER the bar's checks
    pos = None  # (entry_price, entry_i, side, virtual) side=+1 long / -1 short
    curve, trades = [], []
    idx = df.index
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    p = proba.values
    mode = getattr(cfg, "size_mode", "")
    if mode:
        lr = np.log(df["close"]).diff()
        v12 = lr.rolling(12).std()
        ref = v12.rolling(2160, min_periods=240).median().shift(1)
        vscale = (ref / v12).clip(0.4, 1.0).fillna(1.0).values   # calmer than usual -> full size, wilder -> smaller
    ps = proba_short.values if proba_short is not None else None
    for i in range(len(df)):
        day = idx[i] // 86_400_000
        if day != cur_day:
            cur_day, day_start = day, eq
        if pos is not None:
            ep, ei, side, virt, frac = pos
            exit_p = None
            if i > ei:
                if side > 0:
                    sl, tp = ep * (1 - sl_d), ep * (1 + cfg.take_profit)
                    if trail:
                        sl = max(sl, ext * (1 - trail))
                    if l[i] <= sl:
                        exit_p = min(sl, o[i]) if trail else sl
                    elif h[i] >= tp:
                        exit_p = tp
                else:
                    sl, tp = ep * (1 + sl_d), ep * (1 - cfg.take_profit)
                    if trail:
                        sl = min(sl, ext * (1 + trail))
                    if h[i] >= sl:
                        exit_p = max(sl, o[i]) if trail else sl
                    elif l[i] <= tp:
                        exit_p = tp
                if exit_p is None and i - ei >= cfg.horizon:
                    exit_p = c[i]
                if exit_p is None and trail:
                    ext = max(ext, h[i]) if side > 0 else min(ext, l[i])
            if exit_p is not None:
                if side > 0:
                    r = (exit_p * (1 - cost)) / (ep * (1 + cost)) - 1
                    r -= funding * (i - ei) * cfg.bar_hours / 8
                else:
                    r = (ep * (1 - cost)) / (exit_p * (1 + cost)) - 1
                r = max(r, -1.0 / lev)  # isolated margin: loss capped at the margin
                if K:
                    recent.append(r)
                    del recent[:-K]
                if not virt:
                    eq *= 1 + frac * lev * r
                    trades.append(r)
                pos = None
        peak = max(peak, eq)
        if eq < peak * (1 - cfg.max_drawdown):
            halted = True
        curve.append(eq)
        if pos is None and not halted and i + 1 < len(df) and eq > day_start * (1 - cfg.daily_loss_limit):
            go_l = p[i] >= cfg.threshold
            go_s = ps is not None and ps[i] >= thr_s
            if go_l and go_s:
                go_l, go_s = (p[i] - cfg.threshold) >= (ps[i] - thr_s), (p[i] - cfg.threshold) < (ps[i] - thr_s)
            fr = cfg.position_frac
            if mode:
                conf = 1.0
                if mode == "volconf":
                    conf = 0.6 + 0.4 * min(1.0, max(0.0, (max(p[i] - cfg.threshold, 0.0)) / 0.15))
                fr = cfg.position_frac * vscale[i] * conf
            paused = bool(K and len(recent) >= K and np.mean(recent) < 0)
            if go_l:
                pos = (o[i + 1], i + 1, 1, paused, fr)
                ext = o[i + 1]
            elif go_s:
                pos = (o[i + 1], i + 1, -1, paused, fr)
                ext = o[i + 1]
    return pd.Series(curve, index=idx), np.array(trades)


def stats(curve, trades):
    dd = (curve / curve.cummax() - 1).min()
    return {
        "return_pct": round((curve.iloc[-1] - 1) * 100, 2),
        "max_drawdown_pct": round(dd * 100, 2),
        "trades": int(len(trades)),
        "win_rate_pct": round(float((trades > 0).mean() * 100), 1) if len(trades) else 0.0,
        "avg_trade_pct": round(float(trades.mean() * 100), 3) if len(trades) else 0.0,
    }


def walk_forward(df, cfg):
    """Retrain periodically on past data only; predict the next block out-of-sample."""
    proba = pd.Series(0.0, index=df.index)
    for s in range(cfg.train_window, len(df), cfg.retrain_every):
        train = df.iloc[max(0, s - cfg.train_window): s]
        mdl = fit(train, cfg)
        if mdl is None:
            continue
        e = min(s + cfg.retrain_every, len(df))
        ctx = df.iloc[max(0, s - 100): e]  # warm-up rows for rolling features
        proba.iloc[s:e] = predict_proba(mdl, ctx).iloc[-(e - s):].values
    return proba


def run(df, cfg):
    proba = walk_forward(df, cfg)
    oos = slice(cfg.train_window, None)
    curve, trades = simulate(df.iloc[oos], proba.iloc[oos], cfg)
    bh = df["close"].iloc[-1] / df["close"].iloc[cfg.train_window] - 1
    res = stats(curve, trades)
    res["buy_hold_pct"] = round(bh * 100, 2)
    res["passed"] = bool(res["return_pct"] > 0 and res["trades"] >= cfg.min_backtest_trades
                         and res["max_drawdown_pct"] > -cfg.max_drawdown * 100
                         and res["avg_trade_pct"] > 0)
    return res


def pooled_main(use_cache=False):
    """Production check: pooled walk-forward over all cfg.symbols, same code as research.
    Data: live exchange (ccxt) by default; use_cache=True reads data_cache/ (see fetch_vision.py)."""
    import research as R
    cfg = Config()
    R.SYMS = list(cfg.symbols)
    if use_cache:
        dfs = R.load("1h")
    else:
        from data import fetch_ohlcv
        dfs = {s: fetch_ohlcv(cfg, bars=20000, symbol=s) for s in R.SYMS}
        idx = None
        for d in dfs.values():
            idx = d.index if idx is None else idx.intersection(d.index)
        dfs = {s: d.loc[idx] for s, d in dfs.items()}
    F = R.feats(dfs)
    n, tw = len(dfs["BTC/USDT"]), cfg.pooled_window
    P = R.walk_pooled(dfs, F, cfg.horizon, cfg.label_margin, tw, 500)
    per, ok = {}, []
    for s in R.SYMS:
        curve, t = simulate(dfs[s].iloc[tw:], P[s].iloc[tw:], cfg)
        per[s] = stats(curve, t)
        if per[s]["return_pct"] > 0 and per[s]["avg_trade_pct"] > 0:
            ok.append(s)
    mid = tw + (n - tw) // 2
    table, best = {}, None
    for L in (1.0, 2.0, 3.0):
        cL = replace(cfg, leverage=L, fee=cfg.futures_fee if cfg.market == "futures" else cfg.fee)
        a_all, a1, a2 = R.evaluate(dfs, P, cL, tw, n), R.evaluate(dfs, P, cL, tw, mid), R.evaluate(dfs, P, cL, mid, n)
        good = bool(a_all["ret"] > 0 and a_all["avg"] > 0 and a1["ret"] > 0 and a2["ret"] > 0
                    and a_all["pos_syms"] >= len(R.SYMS) // 2 + 1 and a_all["n"] >= cfg.min_backtest_trades
                    and a_all["dd"] > -cfg.max_drawdown * 50)  # drawdown within half the kill-switch limit
        table[str(int(L))] = {"ret": round(a_all["ret"], 2), "dd": round(a_all["dd"], 2), "h1": round(a1["ret"], 2),
                              "h2": round(a2["ret"], 2), "ok": good}
        print("leverage", L, table[str(int(L))], flush=True)
        if good:
            best = (L, cL, a_all)
    passed = best is not None
    L, cL, agg = best if best else (1.0, replace(cfg, leverage=1.0), R.evaluate(dfs, P, cfg, tw, n))
    per, ok = {}, []
    for s_ in R.SYMS:
        curve, t = simulate(dfs[s_].iloc[tw:], P[s_].iloc[tw:], cL)
        per[s_] = stats(curve, t)
        if per[s_]["return_pct"] > 0 and per[s_]["avg_trade_pct"] > 0:
            ok.append(s_)
    result = {"symbols": per, "passed_symbols": ok if passed else [], "passed": passed, "timeframe": cfg.timeframe,
              "market": cfg.market, "leverage": L, "by_leverage": table,
              "return_pct": round(agg["ret"], 2), "max_drawdown_pct": round(agg["dd"], 2), "trades": agg["n"],
              "win_rate_pct": round(agg["win"], 1), "avg_trade_pct": round(agg["avg"], 3),
              "buy_hold_pct": round(float(np.mean([d["close"].iloc[-1] / d["close"].iloc[tw] - 1 for d in dfs.values()])) * 100, 2)}
    with open("backtest_result.json", "w") as f:
        json.dump(result, f)
    print(json.dumps({k: v for k, v in result.items() if k != "symbols"}, indent=1))
    return passed


if __name__ == "__main__":
    import sysutil  # noqa: F401
    sys.exit(0 if pooled_main(use_cache="--cache" in sys.argv) else 1)
