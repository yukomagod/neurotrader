"""Round 23: COIN-COLLATERALISED quarterly carry. Buy the coin, post the SAME coin as margin, short the same USD notional of the COIN-M quarterly
future (inverse, 1x), hold to delivery, then short the next quarterly against the same coin. Value at delivery = q*F_entry whatever the price does:
the return of a quarter is F/S-1 on the WHOLE capital (round 20 needed 1.5x capital), and a rally cannot liquidate a 1x inverse short.
PRE-REGISTERED before running (nothing tuned afterwards). Data: data.binance.vision, COIN-M quarterlies and spot, 1h candles.
  entry  : F and S = OPEN of the 08:00 UTC hour of the day the previous quarterly is delivered (same hour for both legs).
  costs  : first purchase or a change of coin: spot 0.12% (+0.12% for the sale of the old coin); every quarter: short 0.08% + delivery 0.015%;
           leaving at the end of each sample: spot 0.12%.
  K1 BTC ; K2 ETH ; K3 50/50 ; K4 whichever of the two has the higher premium at each roll (pays both spot legs when it changes).
  samples: FRESH = deliveries 2020-12..2022-12, never looked at before (the clean test); 2023-24 and 2025-26 = the quarters already seen in round 20.
  verdict: works only if the annualised net return is > 5% in ALL THREE samples AND every calendar year is positive.
NOT modelled (real result worse): exchange default, basis mark-to-market if you must leave early, contract size (BTC 100$, ETH 10$), taxes.
Benchmark to beat: simply holding interest-bearing dollars also earns a few % a year.
usage: python research23.py   (writes research_logs/research23.json)"""
import datetime as dt
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from research20 import last_friday

CACHE = "data_cache/cm1h"
SPOT, SHORT, DELIV = 0.0012, 0.0008, 0.00015


def month(path):
    os.makedirs(CACHE, exist_ok=True)
    f = f"{CACHE}/{path.split('/')[-1]}.csv"
    if not os.path.exists(f):
        r = requests.get(f"https://data.binance.vision/data/{path}.zip", timeout=60)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1], names=["t", "o"])
        d = d[pd.to_numeric(d.t, errors="coerce").notna()].astype({"t": "int64", "o": float})
        d["t"] = d.t.where(d.t < 10**14, d.t // 1000)
        d.to_csv(f, index=False)
    return pd.read_csv(f).set_index("t")["o"]


def premium(a):
    coin, prev, e = a
    ym, t = f"{prev:%Y-%m}", int(dt.datetime(prev.year, prev.month, prev.day, 8, tzinfo=dt.timezone.utc).timestamp() * 1000)
    sym = f"{coin}USD_{e:%y%m%d}"
    fu, sp = month(f"futures/cm/monthly/klines/{sym}/1h/{sym}-1h-{ym}"), month(f"spot/monthly/klines/{coin}USDT/1h/{coin}USDT-1h-{ym}")
    if fu is None or sp is None or t not in fu.index or t not in sp.index:
        return coin, e, None
    return coin, e, float(fu[t] / sp[t] - 1)


def chain(P, days, pick):
    """Compounded result of one sample; pick(row) -> {coin: weight}. Returns (total, annualised, list of quarterly net)."""
    q, held = [], {}
    for e, row in P.iterrows():
        w = pick(row)
        turn = sum(abs(w.get(c, 0) - held.get(c, 0)) for c in set(w) | set(held))   # spot traded, share of capital
        q.append(sum(v * row[c] for c, v in w.items()) - SHORT - DELIV - SPOT * turn)
        held = w
    q[-1] -= SPOT
    tot = float(np.prod([1 + x for x in q]) - 1)
    return tot, (1 + tot) ** (365 / days.loc[P.index].sum()) - 1, q


def main():
    ex = [last_friday(y, m) for y in range(2020, 2027) for m in (3, 6, 9, 12)]
    ex = [e for e in ex if dt.date(2020, 9, 1) < e < dt.date(2026, 12, 1)]
    jobs = [(c, a, b) for c in ("BTC", "ETH") for a, b in zip(ex[:-1], ex[1:])]
    with ThreadPoolExecutor(10) as p:
        res = list(p.map(premium, jobs))
    P = pd.DataFrame([{"coin": c, "exp": e, "p": v} for c, e, v in res]).pivot(index="exp", columns="coin", values="p")
    miss = [str(i) for i in P.index[P.isna().any(axis=1)]]
    P = P.dropna()
    days = pd.Series({b: (b - a).days for a, b in zip(ex[:-1], ex[1:])})
    picks = {"K1": lambda r: {"BTC": 1.0}, "K2": lambda r: {"ETH": 1.0}, "K3": lambda r: {"BTC": .5, "ETH": .5}, "K4": lambda r: {r.idxmax(): 1.0}}
    out = {"missing": miss, "premium_pct": {str(k): {c: round(v * 100, 3) for c, v in r.items()} for k, r in P.iterrows()}, "variants": {}}
    for k, f in picks.items():
        d = {}
        for name, lo, hi in (("FRESH_2020_22", 2020, 2022), ("2023_24", 2023, 2024), ("2025_26", 2025, 2026)):
            S = P[[lo <= e.year <= hi for e in P.index]]
            tot, ann, q = chain(S, days, f)
            yr = pd.Series(q, index=[e.year for e in S.index]).groupby(level=0).sum()
            d[name] = {"n": len(S), "ann_pct": round(ann * 100, 2), "worst_quarter_pct": round(min(q) * 100, 2),
                       "by_year_pct": {str(y): round(v * 100, 2) for y, v in yr.items()}}
        d["pass"] = all(v["ann_pct"] > 5 and min(v["by_year_pct"].values()) > 0 for v in d.values())
        out["variants"][k] = d
    json.dump(out, open("research_logs/research23.json", "w"), indent=1)
    print(P.mul(100).round(2).to_string(), "\nmissing", miss)
    for k, d in out["variants"].items():
        print(k, json.dumps(d))


if __name__ == "__main__":
    main()
