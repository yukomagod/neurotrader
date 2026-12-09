"""Keyless data download from data.binance.vision (monthly zips) -> data_cache/ in the same CSV format as data.py
(index ts in ms, columns open,high,low,close,volume). Also funding rates (futures/um) -> data_cache/<SYM>_funding.csv.
usage: python fetch_vision.py [bars=20000] [outdir=data_cache]"""
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests

from config import Config

BASE = "https://data.binance.vision/data"
MAIN = list(Config().symbols)
EXTRA = ["AVAX/USDT", "DOT/USDT", "LTC/USDT", "TRX/USDT", "ATOM/USDT", "NEAR/USDT", "UNI/USDT"]


def months(back):
    t = date.today()
    y, m = t.year, t.month - 1  # last full month
    if m == 0:
        y, m = y - 1, 12
    out = []
    for _ in range(back):
        out.append(f"{y}-{m:02d}")
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return out[::-1]


def _get(url):
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    return z.read(z.namelist()[0])


def klines(sym, tf, ym):
    raw = _get(f"{BASE}/spot/monthly/klines/{sym}/{tf}/{sym}-{tf}-{ym}.zip")
    if raw is None:
        return None
    df = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(6),
                     names=["ts", "open", "high", "low", "close", "volume"])
    if df["ts"].iloc[0] > 1e14:  # spot archives switched to microseconds in 2025
        df["ts"] //= 1000
    return df


def funding(sym, ym):
    raw = _get(f"{BASE}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip")
    if raw is None:
        return None
    df = pd.read_csv(io.BytesIO(raw))
    return df[["calc_time", "last_funding_rate"]].rename(columns={"calc_time": "ts", "last_funding_rate": "rate"})


def grab(fn, *a):
    """fn returns None for a genuine 404 (month not published). Any other failure is retried and then RAISED:
    silently dropping a month would leave a hole in the hourly series."""
    for k in range(4):
        try:
            return fn(*a)
        except Exception as e:  # network hiccup
            err = e
    raise RuntimeError(f"download failed after retries: {a}: {err}")


def fetch(sym, tf="1h", bars=20000, out="data_cache"):
    s = sym.replace("/", "")
    need = int(bars / (24 if tf == "1h" else 1)) // 28 + 3
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda ym: grab(klines, s, tf, ym), months(need)))
        fparts = list(ex.map(lambda ym: grab(funding, s, ym), months(need)))
    parts = [p for p in parts if p is not None]
    if not parts:
        raise RuntimeError(f"no kline data found for {sym}")
    df = pd.concat(parts).drop_duplicates("ts").set_index("ts").sort_index().tail(bars)
    df.to_csv(f"{out}/{sym.replace('/', '_')}_{tf}.csv")
    fp = [p for p in fparts if p is not None]
    if fp:
        f = pd.concat(fp).drop_duplicates("ts").set_index("ts").sort_index()
        f.to_csv(f"{out}/{sym.replace('/', '_')}_funding.csv")
    return len(df), len(fp)


if __name__ == "__main__":
    bars = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "data_cache"   # e.g. data_cache/long for a longer history
    os.makedirs(out, exist_ok=True)
    for sym in MAIN + EXTRA:
        print(sym, fetch(sym, "1h", bars, out), flush=True)
