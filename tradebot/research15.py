"""Round 15: SHORT NEW PERPETUAL LISTINGS, hedged with a BTC long (a market-neutral 'new-coin fade'). USDT-M futures daily candles + funding
from data.binance.vision. PRE-REGISTERED before running (ONE rule, no parameters tuned):
  universe : every USDT-M perpetual that is TRADING now (list from the futures testnet exchangeInfo) with onboard date >= 2021-01-01 and ASCII name.
             CAVEAT: only SURVIVORS (delisted contracts are not in the list). Survivors did better than the delisted ones, so this bias works
             AGAINST a short: a positive result is conservative evidence, a negative one is inconclusive for the delisted ones.
  trade    : SHORT the coin at the OPEN of its 8th daily bar (day index 7 from its first candle) and cover at the open of day index 67 (60 days);
             simultaneously LONG BTC for the same notional over the same days. Hard stop: if the coin's high reaches entry*1.5, exit that day at 1.5*entry.
  costs    : 0.09% per side on each leg (4 sides = 0.36% of notional); FUNDING from the archive: short receives the coin's funding, BTC long pays BTC's.
  per trade: net = -(coin return) + BTC return - costs + coin funding - BTC funding (all per 1 unit of notional).
  inference: trades clustered by listing MONTH (mean per month, t over months).
  verdict  : an edge only if (a) mean net > 0 with t > 3 (clustered by month), (b) positive in EACH listing period 2021-23, 2024, 2025-26,
             (c) still positive after removing the best 5% of trades. Otherwise closed. Also reported: the unhedged short.
usage: python research15.py   (cache: data_cache/f1d/, writes research_logs/research15.json)"""
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um/monthly"
SIDE, ENTRY, EXIT, STOP = 0.0009, 7, 67, 1.5
os.makedirs("data_cache/f1d", exist_ok=True)


def months_between(a, b):
    out, y, m = [], a.year, a.month
    while (y, m) <= (b.year, b.month):
        out.append(f"{y}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def get(url):
    for _ in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            return z.read(z.namelist()[0])
        except requests.RequestException:
            pass
    raise RuntimeError(f"download failed: {url}")


def daily(sym, start, span=True):
    p = f"data_cache/f1d/{sym}.csv"
    if os.path.exists(p):
        return pd.read_csv(p)
    end = min(date.today(), date(start.year + 1, start.month, 1)) if span else date.today()
    rows = []
    for ym in months_between(start, end):
        raw = get(f"{BASE}/klines/{sym}/1d/{sym}-1d-{ym}.zip")
        if raw:
            d = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(5), names=["ts", "open", "high", "low", "close"])
            rows.append(d[pd.to_numeric(d.ts, errors="coerce").notna()].astype(float))
    d = pd.concat(rows).drop_duplicates("ts").sort_values("ts") if rows else pd.DataFrame(columns=["ts", "open", "high", "low", "close"])
    d.to_csv(p, index=False)
    return d


def fund(sym, start, span=True):
    p = f"data_cache/f1d/{sym}_fund.csv"
    if os.path.exists(p):
        return pd.read_csv(p)
    end = min(date.today(), date(start.year + 1, start.month, 1)) if span else date.today()
    rows = []
    for ym in months_between(start, end):
        raw = get(f"{BASE}/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip")
        if raw:
            d = pd.read_csv(io.BytesIO(raw))
            rows.append(d[["calc_time", "last_funding_rate"]].rename(columns={"calc_time": "ts", "last_funding_rate": "rate"}))
    d = pd.concat(rows) if rows else pd.DataFrame(columns=["ts", "rate"])
    d.to_csv(p, index=False)
    return d


def fsum(f, t0, t1):
    return float(f[(f.ts >= t0) & (f.ts < t1)].rate.sum()) if len(f) else 0.0


def one(item, btc, btcf):
    onboard, sym = item
    start = pd.Timestamp(onboard, unit="ms").date()
    d = daily(sym, start)
    if len(d) < EXIT + 1:
        return None
    d = d.reset_index(drop=True)
    e, x = d.iloc[ENTRY], d.iloc[EXIT]
    entry = e.open
    ret_coin, why = x.open / entry - 1, "time"
    w = d.iloc[ENTRY:EXIT + 1]
    hit = w[w.high >= entry * STOP]
    if len(hit):
        ret_coin, why = STOP - 1, "stop"
        x = hit.iloc[0]
    b0, b1 = btc[btc.ts == e.ts], btc[btc.ts == x.ts]
    if b0.empty or b1.empty:
        return None
    ret_btc = b1.open.iloc[0] / b0.open.iloc[0] - 1
    f = fund(sym, start)
    fc, fb = fsum(f, e.ts, x.ts), fsum(btcf, e.ts, x.ts)
    return {"sym": sym, "list": pd.Timestamp(d.ts.iloc[0], unit="ms"), "why": why, "coin": ret_coin, "btc": ret_btc,
            "net": -ret_coin + ret_btc - 4 * SIDE + fc - fb, "unhedged": -ret_coin - 2 * SIDE + fc}


def t_month(df, col):
    g = df.groupby(df.list.dt.to_period("M"))[col].mean()
    sd = g.std(ddof=1)
    return round(float(g.mean() / (sd / np.sqrt(len(g)))), 2) if len(g) > 2 and sd > 0 else 0.0


def main():
    ob = json.load(open("/tmp/onboard.json"))
    items = [(a, b) for a, b in ob if a >= 1609459200000 and b.isascii() and b.endswith("USDT") and not b[0].isdigit() and b != "BTCUSDT"]
    items = [x for x in items if pd.Timestamp(x[0], unit="ms") < pd.Timestamp.today() - pd.Timedelta(days=EXIT + 5)]
    btc = daily("BTCUSDT", date(2020, 12, 1), span=False)
    btcf = fund("BTCUSDT", date(2020, 12, 1), span=False)
    with ThreadPoolExecutor(8) as ex:
        out = [r for r in ex.map(lambda it: one(it, btc, btcf), items) if r]
    df = pd.DataFrame(out)
    df["period"] = np.where(df.list < "2024-01-01", "2021-23", np.where(df.list < "2025-01-01", "2024", "2025-26"))
    res = {"symbols": len(items), "trades": len(df), "stops": int((df.why == "stop").sum())}
    for col in ("net", "unhedged"):
        top = df[col].quantile(0.95)
        res[col] = {"mean_pct": round(df[col].mean() * 100, 2), "median_pct": round(df[col].median() * 100, 2), "t_month": t_month(df, col),
                    "ex_top5pct_mean_pct": round(df[df[col] <= top][col].mean() * 100, 2),
                    "by_period": {p: {"n": int(len(g)), "mean_pct": round(g[col].mean() * 100, 2), "t_month": t_month(g, col)} for p, g in df.groupby("period")},
                    "worst_pct": round(df[col].min() * 100, 1)}
    print(json.dumps(res, indent=1), flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research15.json", "w"), indent=1)


if __name__ == "__main__":
    main()
