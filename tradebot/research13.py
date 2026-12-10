"""Round 13: DAILY-rebalanced rules on hourly data (slow scale: costs are paid once per day, not per minute).
PRE-REGISTERED before running (4 variants, nothing tuned afterwards; Bonferroni => t > 2.5 for a variant to count):
  signal at 00:00 UTC from OPEN prices only (open[t]/open[t-L]-1, no look-ahead); trade at that same open; held 24 h.
  S1  time-series momentum, long/short : w_i = sign(7d return)/N                      (gross 1)
  S1L time-series momentum, long/flat  : w_i = 1/N if 7d return > 0 else 0
  S2  cross-sectional momentum         : long top third / short bottom third by 7d return, gross 1, market neutral
  S3  cross-sectional reversal         : long bottom third / short top third by 1d return, gross 1, market neutral
  costs : 0.09% per side on traded notional (fee 0.04% + slippage 0.05%); funding assumed 0.01%/8h (longs pay, shorts receive).
  universes / samples (independent):
     U2-dev  : 'fresh' coins (data_cache/fresh), 2021-01-01 .. 2024-06-30
     U2-hold : same coins, 2024-07-01 .. 2026-11-30 (looked at once, after dev)
     U1      : the 15 main coins (data_cache), 2024-09-01 .. 2026-11-30 (different coins, same period as U2-hold)
  verdict: a variant has an edge only if net mean daily return > 0 with t > 2.5 in ALL THREE samples. Otherwise it is closed.
usage: python research13.py   (writes research_logs/research13.json)"""
import glob
import json
import os

import numpy as np
import pandas as pd

COST, FUND = 0.0009, 0.0001 * 3   # per side; funding per day on a long (negative for a short)
DAY = 86_400_000


def panel(folder, exclude=()):
    cols = {}
    for f in sorted(glob.glob(f"{folder}/*_1h.csv")):
        sym = os.path.basename(f).replace("_USDT_1h.csv", "")
        if sym in exclude:
            continue
        d = pd.read_csv(f, index_col=0)
        d = d[d.index % DAY == 0]["open"]
        cols[sym] = d[~d.index.duplicated()]
    p = pd.DataFrame(cols).sort_index()
    p.index = pd.to_datetime(p.index, unit="ms")
    return p


def weights(p, name):
    r7, r1 = p / p.shift(7) - 1, p / p.shift(1) - 1
    ok = r7.notna() & p.notna() & p.shift(-1).notna()
    n = ok.sum(axis=1).clip(lower=1)
    if name == "S1":
        w = np.sign(r7).where(ok, 0).div(n, axis=0)
    elif name == "S1L":
        w = (r7 > 0).where(ok, False).astype(float).div(n, axis=0)
    else:
        sig = r7 if name == "S2" else -r1
        rk = sig.where(ok).rank(axis=1, pct=True)
        w = pd.DataFrame(0.0, index=p.index, columns=p.columns)
        w[rk >= 2 / 3] = 1.0
        w[rk <= 1 / 3] = -1.0
        w = w.where(ok, 0)
        w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return w


def run(p, name):
    w = weights(p, name)
    ret = (p.shift(-1) / p - 1).fillna(0)
    gross = (w * ret).sum(axis=1)
    cost = COST * w.diff().abs().sum(axis=1).fillna(0)
    fund = -FUND * w.sum(axis=1)
    return (gross - cost + fund).iloc[:-1], gross.iloc[:-1]


def stat(x):
    x = x.dropna()
    if len(x) < 30:
        return {"days": len(x)}
    sd = x.std(ddof=1)
    eq = (1 + x).cumprod()
    return {"days": int(len(x)), "net_bp_day": round(x.mean() * 1e4, 2), "t": round(x.mean() / (sd / np.sqrt(len(x))), 2),
            "sharpe": round(x.mean() / sd * np.sqrt(365), 2), "total_pct": round((eq.iloc[-1] - 1) * 100, 1),
            "maxdd_pct": round(((eq / eq.cummax() - 1).min()) * 100, 1)}


def main():
    u2 = panel("data_cache/fresh", exclude=("BTC",))
    u2 = u2[u2.index >= "2021-01-01"]
    u1 = panel("data_cache")
    samples = {"U2-dev": u2[u2.index < "2024-07-01"], "U2-hold": u2[u2.index >= "2024-07-01"], "U1": u1[u1.index >= "2024-09-01"]}
    res = {"coins_U2": list(u2.columns), "coins_U1": list(u1.columns), "variants": 4, "results": {}}
    for name in ("S1", "S1L", "S2", "S3"):
        res["results"][name] = {}
        for sname, base in (("U2-dev", u2), ("U2-hold", u2), ("U1", u1)):
            net, gross = run(base, name)
            lo = {"U2-dev": (None, "2024-07-01"), "U2-hold": ("2024-07-01", None), "U1": ("2024-09-01", None)}[sname]
            sl = net[(net.index >= (lo[0] or "1970")) & (net.index < (lo[1] or "2100"))]
            sg = gross[sl.index]
            res["results"][name][sname] = {**stat(sl), "gross_bp_day": round(sg.mean() * 1e4, 2)}
        r = res["results"][name]
        print(name, " | ".join(f"{k}: net {v.get('net_bp_day')}bp/d t={v.get('t')} sharpe={v.get('sharpe')} total={v.get('total_pct')}% dd={v.get('maxdd_pct')}% gross {v.get('gross_bp_day')}" for k, v in r.items()), flush=True)
    for sname, base in samples.items():   # context: equal-weight buy&hold of the same coins
        ew = (base.shift(-1) / base - 1).mean(axis=1).iloc[:-1]
        res.setdefault("buy_hold", {})[sname] = stat(ew)
        print("buy&hold", sname, res["buy_hold"][sname], flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research13.json", "w"), indent=1)


if __name__ == "__main__":
    main()
