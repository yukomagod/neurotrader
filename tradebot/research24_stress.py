"""Stress test of round 24 (no selection, nothing is tuned here; the rule stays as registered). For T1/T2/T3:
trade 1 or 2 days AFTER the signal, double cost, the six other weekdays, and the CONTROL 'always long' (same coins, same size rule, score = 1),
which shows how much comes from timing the trend and how much from just holding crypto. usage: python research24_stress.py"""
import json
import warnings

import numpy as np

import research24 as R

warnings.simplefilter("ignore")
c, v, names, day = R.data()
btc, eth = names.index("BTCUSDT"), names.index("ETHUSDT")
with np.errstate(all="ignore"):
    lr = np.log(c / R.lag(c, 1))
    win = np.lib.stride_tricks.sliding_window_view(np.vstack([np.full((59, c.shape[1]), np.nan), lr]), 60, axis=0)
    vol = np.maximum(win.std(-1) * 365 ** .5, 0.05)
    score = sum(np.sign(c / R.lag(c, k) - 1) for k in R.LB) / 3
i0, i1 = int(np.searchsorted(day, np.datetime64("2018-07-01"))), len(day) - 1
c23 = int(np.searchsorted(day, np.datetime64("2023-12-31")))


def run(coins, wd=6, delay=0, cost=0.0012, always=False):
    w = {}
    for i in range(200, len(day) - delay):
        if (day[i].astype(int) + 3) % 7 != wd:
            continue
        if coins is None:
            ok = np.flatnonzero(~np.isnan(c[i]) & ~np.isnan(c[i - 199]) & ~np.isnan(vol[i]))
            js = ok[np.argsort(-np.median(v[i - 89:i + 1, ok], 0))][:R.TOP]
        else:
            js = [j for j in coins if not np.isnan(vol[i, j]) and not np.isnan(score[i, j])]
        x = np.zeros(c.shape[1])
        for j in js:
            if not np.isnan(c[i + delay, j]):
                x[j] = (1 if always else max(np.nan_to_num(score[i, j]), 0)) * min(1, R.VOL_T / vol[i, j]) / len(js)
        w[i + delay] = x
    R.COST = cost
    r, _ = R.simulate(c, w, i0, i1)
    a, b = R.stats(r), R.stats(r[c23 - i0:])
    return a, b, r


out = {}
for nm, coins in (("T1", None), ("T2", [btc]), ("T3", [btc, eth])):
    print(nm)
    for lab, kw in [("base", {}), ("delay1", dict(delay=1)), ("delay2", dict(delay=2)), ("cost x2", dict(cost=.0024))] + [(f"weekday{k}", dict(wd=k)) for k in range(6)] + [("ALWAYS LONG", dict(always=True))]:
        a, b, r = run(coins, **kw)
        out[f"{nm} {lab}"] = dict(all=a, since2024=b)
        if lab == "base":
            base = r
        if lab == "ALWAYS LONG":      # alpha of the timing over the control
            X = np.c_[np.ones(len(r)), r]
            beta, *_ = np.linalg.lstsq(X, base, rcond=None)
            e = base - X @ beta
            se = (e.var() * np.linalg.inv(X.T @ X)[0, 0]) ** .5
            out[f"{nm} alpha"] = dict(ann=beta[0] * 36500, beta=beta[1], t=beta[0] / se)
        print(f"  {lab:12s} all {a['ann']:5.1f}%/y Sh {a['sharpe']:.2f} dd {a['dd']:.0f}%   2024+ {b['ann']:5.1f}%/y Sh {b['sharpe']:.2f} dd {b['dd']:.0f}%")
    q = out[f"{nm} alpha"]
    print(f"  timing alpha over ALWAYS LONG: {q['ann']:.1f}%/y, beta {q['beta']:.2f}, t {q['t']:.2f}")
json.dump(out, open("research_logs/research24_stress.json", "w"), indent=1)
