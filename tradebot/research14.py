"""Round 14: DELTA-NEUTRAL FUNDING CARRY (long spot + short perpetual of the same notional). It does not predict price:
the income is the perpetual's funding rate paid to the short while funding is positive. Real, public Binance funding history.
PRE-REGISTERED before running (3 variants, nothing tuned afterwards):
  income per UTC day = sum of the funding rates (3 per day) of the held coins, equal weight; negative funding is a COST.
  costs   : entering or leaving a coin = spot 0.09% + perp 0.09% (fee+slippage per side) = 0.18% of its notional each way.
  capital : notional / (1 + 1/L) with short-leg leverage L = 2 (margin for the perp), return is on TOTAL capital.
  C1 monthly top-5 : on the 1st of each month hold the 5 coins with the highest trailing-30-day mean funding (weight 1/5 each).
  C2 BTC+ETH       : hold BTC and ETH 50/50 all the time (the 'boring' version).
  C3 filtered      : every day hold (weight 1/5 each, max 5) the coins whose trailing-7-day mean funding annualised > 10%; the rest is cash.
  samples : 'fresh' coins (data_cache/fresh): DEV 2021-2023, HOLD 2024-01..2026-11; and U1 = 15 main coins 2024-04..2026-11 (other coins).
  verdict : a variant counts only if the net return is POSITIVE in every calendar year of every sample AND the annualised net return
            on capital is > 5% in HOLD and U1. NOT modelled (so real results are WORSE): spot/perp basis moves, exchange/counterparty
            risk, margin top-ups, borrow limits, taxes. Funding is not guaranteed: it can turn negative for long periods.
usage: python research14.py   (writes research_logs/research14.json)"""
import glob
import json
import os

import numpy as np
import pandas as pd

SIDE, LEV, TOP = 0.0018, 2.0, 5


def funding_panel(folder, exclude=()):
    cols = {}
    for f in sorted(glob.glob(f"{folder}/*_funding.csv")):
        sym = os.path.basename(f).replace("_USDT_funding.csv", "")
        if sym in exclude:
            continue
        d = pd.read_csv(f)
        d["day"] = pd.to_datetime(d.ts, unit="ms").dt.floor("D")
        cols[sym] = d.groupby("day").rate.sum()
    return pd.DataFrame(cols).sort_index()


def simulate(F, name):
    """Returns daily net return on total capital."""
    days = F.index
    w = pd.DataFrame(0.0, index=days, columns=F.columns)
    if name == "C1":
        tr = F.rolling(30, min_periods=20).mean()
        cur = None
        for i, d in enumerate(days):
            if d.day == 1 or cur is None:
                row = tr.loc[d].dropna()
                if len(row) >= TOP:
                    cur = list(row.sort_values(ascending=False).index[:TOP])
            if cur:
                w.loc[d, cur] = 1 / TOP
    elif name == "C2":
        for c in ("BTC", "ETH"):
            if c in w:
                w[c] = 0.5
    else:
        tr = F.rolling(7, min_periods=5).mean() * 365
        for d in days:
            ok = tr.loc[d][tr.loc[d] > 0.10].sort_values(ascending=False).index[:TOP]
            w.loc[d, list(ok)] = 1 / TOP
        w = w.where(F.notna(), 0)
    inc = (w.shift(1).fillna(0) * F.fillna(0)).sum(axis=1)   # position decided yesterday earns today's funding (no look-ahead)
    cost = SIDE * w.diff().abs().fillna(w.abs()).sum(axis=1)
    return ((inc - cost) / (1 + 1 / LEV))


def stat(x):
    x = x.dropna()
    if len(x) < 60:
        return {"days": len(x)}
    eq = (1 + x).cumprod()
    yrs = {str(y): round(float((1 + g).prod() - 1) * 100, 1) for y, g in x.groupby(x.index.year)}
    sd = x.std(ddof=1)
    return {"days": int(len(x)), "ann_pct": round(((eq.iloc[-1]) ** (365 / len(x)) - 1) * 100, 1),
            "sharpe": round(x.mean() / sd * np.sqrt(365), 2) if sd > 0 else 0.0,
            "maxdd_pct": round(float((eq / eq.cummax() - 1).min()) * 100, 2), "by_year_pct": yrs,
            "neg_months": f"{int((x.groupby(x.index.to_period('M')).apply(lambda g: (1+g).prod()-1) < 0).sum())}/{x.index.to_period('M').nunique()}"}


def main():
    f2 = funding_panel("data_cache/fresh", exclude=("BTC",))
    f2["BTC"] = funding_panel("data_cache/fresh")["BTC"] if os.path.exists("data_cache/fresh/BTC_USDT_funding.csv") else np.nan
    f1 = funding_panel("data_cache")
    res = {"coins_fresh": list(f2.columns), "coins_main": list(f1.columns), "variants": 3, "results": {}}
    for name in ("C1", "C2", "C3"):
        s = {}
        for sname, F, lo, hi in (("DEV", f2, "2021-01-01", "2023-12-31"), ("HOLD", f2, "2024-01-01", "2026-11-30"), ("U1", f1, "2024-04-01", "2026-11-30")):
            r = simulate(F, name)
            s[sname] = stat(r[(r.index >= lo) & (r.index <= hi)])
        res["results"][name] = s
        print(name, flush=True)
        for k, v in s.items():
            print(f"  {k:5s} ann {v.get('ann_pct')}%  sharpe {v.get('sharpe')}  maxDD {v.get('maxdd_pct')}%  neg months {v.get('neg_months')}  by year {v.get('by_year_pct')}", flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research14.json", "w"), indent=1)


if __name__ == "__main__":
    main()
