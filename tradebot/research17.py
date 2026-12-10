"""Round 17: positioning / order-flow data of the futures market (NEW information, not price): Binance 'metrics' (5-minute: open interest,
global long/short ACCOUNT ratio, taker buy/sell volume ratio) from data.binance.vision (keyless). Daily, market-neutral, cross-sectional.
PRE-REGISTERED before running (2 variants, nothing tuned afterwards; Bonferroni => t > 2.5):
  universe : 11 coins with long history (BTC AAVE ALGO BCH EGLD ETC FIL MANA SAND XLM INJ).
  features : at the end of UTC day d: crowd = mean of the day's global long/short ACCOUNT ratio; flow = mean of the day's taker buy/sell volume ratio;
             each as a z-score against the coin's own previous 30 days (known at the end of day d).
  trade    : at the OPEN of day d+1 (00:00 UTC) rank the coins; hold 24 h; equal weight, gross 1, market neutral (long top third, short bottom third).
    V1 crowd fade : LONG the least crowded-long (lowest crowd z), SHORT the most crowded-long (highest crowd z).
    V2 flow follow: LONG the strongest aggressive buying (highest flow z), SHORT the weakest.
  costs    : 0.09% per side on traded notional; funding ignored (long/short book, roughly neutral).
  samples  : DEV 2022-01-01..2023-12-31, HOLD 2024-01-01..2026-11-30 (looked at once, after dev).
  verdict  : a variant has an edge only if net mean per day > 0 with t > 2.5 in BOTH samples. Otherwise closed.
usage: python research17.py   (downloads ~18k small files into data_cache/metrics/, writes research_logs/research17.json)"""
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

COINS = ["BTC", "AAVE", "ALGO", "BCH", "EGLD", "ETC", "FIL", "MANA", "SAND", "XLM", "INJ"]
COST = 0.0009
START, END = date(2021, 12, 1), date(2026, 11, 30)
os.makedirs("data_cache/metrics", exist_ok=True)


def day_file(sym, d):
    url = f"https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d.isoformat()}.zip"
    for _ in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
            return {"day": d.isoformat(), "crowd": df["count_long_short_ratio"].mean(), "flow": df["sum_taker_long_short_vol_ratio"].mean(),
                    "oi": df["sum_open_interest_value"].iloc[-1]}
        except requests.RequestException:
            pass
    raise RuntimeError(f"download failed {sym} {d}")


def metrics(coin):
    p = f"data_cache/metrics/{coin}.csv"
    if os.path.exists(p):
        return pd.read_csv(p, parse_dates=["day"], index_col="day")
    sym = coin + "USDT"
    days = [START + timedelta(n) for n in range((END - START).days + 1)]
    with ThreadPoolExecutor(12) as ex:
        rows = [r for r in ex.map(lambda d: day_file(sym, d), days) if r]
    df = pd.DataFrame(rows)
    df.to_csv(p, index=False)
    return pd.read_csv(p, parse_dates=["day"], index_col="day")


def opens(coin):
    d = pd.read_csv(f"data_cache/fresh/{coin}_USDT_1h.csv", index_col=0)
    d = d[d.index % 86_400_000 == 0]["open"]
    d = d[~d.index.duplicated()]
    d.index = pd.to_datetime(d.index, unit="ms")
    return d


def zs(x):
    return (x - x.rolling(30).mean().shift(1)) / x.rolling(30).std().shift(1)


def main():
    M = {c: metrics(c) for c in COINS}
    P = pd.DataFrame({c: opens(c) for c in COINS}).sort_index()
    crowd = pd.DataFrame({c: zs(M[c].crowd) for c in COINS}).reindex(P.index)
    flow = pd.DataFrame({c: zs(M[c].flow) for c in COINS}).reindex(P.index)
    ret = (P.shift(-1) / P - 1)      # open d+1 -> open d+2
    res = {"coins": COINS, "variants": 2, "results": {}}
    for name, sig in (("V1_crowd_fade", -crowd.shift(1)), ("V2_flow_follow", flow.shift(1))):
        # signal known at the end of day d-1 (shift(1) aligns it to the open of day d)
        ok = sig.notna() & ret.notna()
        rk = sig.where(ok).rank(axis=1, pct=True)
        w = pd.DataFrame(0.0, index=P.index, columns=P.columns)
        w[rk >= 2 / 3] = 1.0
        w[rk <= 1 / 3] = -1.0
        w = w.where(ok, 0)
        w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        net = (w * ret.fillna(0)).sum(axis=1) - COST * w.diff().abs().sum(axis=1).fillna(0)
        gross = (w * ret.fillna(0)).sum(axis=1)
        res["results"][name] = {}
        for sname, lo, hi in (("DEV", "2022-01-01", "2023-12-31"), ("HOLD", "2024-01-01", "2026-11-29")):
            x = net[(net.index >= lo) & (net.index <= hi) & (w.abs().sum(axis=1) > 0)]
            sd = x.std(ddof=1)
            eq = (1 + x).cumprod()
            res["results"][name][sname] = {"days": int(len(x)), "net_bp_day": round(x.mean() * 1e4, 2), "gross_bp_day": round(gross[x.index].mean() * 1e4, 2),
                                           "t": round(x.mean() / (sd / np.sqrt(len(x))), 2), "total_pct": round((eq.iloc[-1] - 1) * 100, 1),
                                           "maxdd_pct": round(float((eq / eq.cummax() - 1).min()) * 100, 1)}
        print(name, res["results"][name], flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research17.json", "w"), indent=1)


if __name__ == "__main__":
    main()
