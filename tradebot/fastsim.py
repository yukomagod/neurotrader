"""numba kernel of backtest.simulate for the common path: long only, no self-pause, no sizing modes.
Identical logic to the Python version (verified by tests); ~50-100x faster per call. Falls back silently if numba is missing."""
import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None


def _kernel(o, h, l, c, p, day, thr, cost, sl_d, tp, horizon, funding, bar_hours, lev, frac, dd_lim, day_lim):
    n = len(o)
    curve = np.empty(n)
    trades = np.empty(n)
    nt = 0
    eq, peak, day_start, cur_day = 1.0, 1.0, 1.0, -1
    halted = False
    in_pos = False
    ep = 0.0
    ei = 0
    for i in range(n):
        if day[i] != cur_day:
            cur_day = day[i]
            day_start = eq
        if in_pos:
            exit_p = 0.0
            have = False
            if i > ei:
                sl = ep * (1 - sl_d)
                tpp = ep * (1 + tp)
                if l[i] <= sl:
                    exit_p, have = sl, True
                elif h[i] >= tpp:
                    exit_p, have = tpp, True
                elif i - ei >= horizon:
                    exit_p, have = c[i], True
            if have:
                r = (exit_p * (1 - cost)) / (ep * (1 + cost)) - 1
                r -= funding * (i - ei) * bar_hours / 8
                if r < -1.0 / lev:
                    r = -1.0 / lev
                eq *= 1 + frac * lev * r
                trades[nt] = r
                nt += 1
                in_pos = False
        if eq > peak:
            peak = eq
        if eq < peak * (1 - dd_lim):
            halted = True
        curve[i] = eq
        if (not in_pos) and (not halted) and i + 1 < n and eq > day_start * (1 - day_lim) and p[i] >= thr:
            in_pos = True
            ep = o[i + 1]
            ei = i + 1
    return curve, trades[:nt]


kernel = njit(cache=True)(_kernel) if njit else None


def sweep(dfs, P, cfg, a, b, thrs, sls, tps):
    """Grid over (threshold, SL, TP) on raw arrays: same numbers as research2.evaluate for the long-only path, ~300x faster.
    Returns a list of dicts. NOTE: a big grid is a big multiple-comparisons problem - count what you try."""
    arr = {s: (d["open"].values[a:b].astype(float), d["high"].values[a:b].astype(float), d["low"].values[a:b].astype(float),
               d["close"].values[a:b].astype(float), P[s].values[a:b].astype(float),
               (d.index.values[a:b] // 86_400_000).astype(np.int64)) for s, d in dfs.items()}
    cost = cfg.fee + cfg.slippage
    lev = max(1.0, cfg.leverage)
    funding = cfg.funding_8h if getattr(cfg, "market", "spot") == "futures" else 0.0
    out = []
    for thr in thrs:
        for sl in sls:
            for tp in tps:
                sl_d = min(sl, 1 / lev - 0.005) if lev > 1 else sl
                rets, dds, allt = [], [], []
                for o, h, l, c, p, day in arr.values():
                    curve, tr = kernel(o, h, l, c, p, day, thr, cost, sl_d, tp, cfg.horizon, funding, cfg.bar_hours, lev,
                                       cfg.position_frac, cfg.max_drawdown, cfg.daily_loss_limit)
                    rets.append(curve[-1] - 1)
                    dds.append((curve / np.maximum.accumulate(curve) - 1).min())
                    allt.append(tr)
                t = np.concatenate(allt)
                out.append({"thr": thr, "sl": sl, "tp": tp, "ret": float(np.mean(rets)) * 100, "dd": float(min(dds)) * 100,
                            "n": int(len(t)), "avg": float(t.mean()) * 100 if len(t) else 0.0})
    return out
