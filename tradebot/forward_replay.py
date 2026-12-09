"""Genuine forward check: train the production model on data up to the end of data_cache (never touched afterwards),
fetch the newer DAILY archives from data.binance.vision, and replay the production rule on those bars only.
usage: python forward_replay.py            (needs data_cache/ from fetch_vision.py)"""
import sysutil  # noqa: F401
import io
import zipfile
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import research as R
from backtest import simulate
from config import Config
from features import make_features_ext, make_labels
from model import pooled_model

cfg = replace(Config(), leverage=2.0, market="futures", fee=Config().futures_fee)


def daily(sym, d):
    for k in range(4):
        r = requests.get(f"https://data.binance.vision/data/spot/daily/klines/{sym}/1h/{sym}-1h-{d}.zip", timeout=60)
        if r.status_code in (200, 404):
            break
    r.raise_for_status() if r.status_code != 404 else None
    if r.status_code == 404:
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, usecols=range(6),
                     names=["ts", "open", "high", "low", "close", "volume"])
    if df["ts"].iloc[0] > 1e14:
        df["ts"] //= 1000
    return df


def main():
    dfs = R.load("1h")
    n0 = len(dfs["BTC/USDT"])
    last = pd.to_datetime(dfs["BTC/USDT"].index[-1], unit="ms")
    days = [(last.date() + timedelta(days=k)) for k in range(1, 40)
            if last.date() + timedelta(days=k) < datetime.now(timezone.utc).date()]
    ext = {}
    for s in dfs:
        parts = [dfs[s].reset_index()]
        for d in days:
            x = daily(s.replace("/", ""), d)
            if x is not None:
                parts.append(x)
        ext[s] = pd.concat(parts).drop_duplicates("ts").set_index("ts").sort_index()
    idx = None
    for d in ext.values():
        idx = d.index if idx is None else idx.intersection(d.index)
    ext = {s: d.loc[idx] for s, d in ext.items()}
    n = len(idx)
    if n - n0 < 24:
        print(f"known bars {n0}, new forward bars {n - n0}: not enough new data"); return
    print(f"known bars {n0}, new forward bars {n - n0} (from {pd.to_datetime(idx[n0], unit='ms')} to {pd.to_datetime(idx[-1], unit='ms')})")
    F = {s: make_features_ext(d, ext["BTC/USDT"]) for s, d in ext.items()}
    Xs, ys = [], []
    for s, d in ext.items():
        y = make_labels(d, cfg.horizon, cfg.label_margin)
        lo, hi = n0 - 6000, n0 - cfg.horizon - 1          # train strictly on the old data, purged
        m = F[s].iloc[lo:hi].notna().all(axis=1) & (y.iloc[lo:hi] >= 0)
        Xs.append(F[s].iloc[lo:hi][m]); ys.append(y.iloc[lo:hi][m])
    mdl = pooled_model().fit(pd.concat(Xs).values, pd.concat(ys).values)
    for thr in (0.55, 0.60, 0.65, 0.70):
        c = replace(cfg, threshold=thr)
        rets, tr = [], []
        for s, d in ext.items():
            Xt = F[s].iloc[n0:]
            ok = Xt.notna().all(axis=1)
            p = pd.Series(0.0, index=Xt.index)
            p[ok] = mdl.predict_proba(Xt[ok].values)[:, 1]
            curve, t = simulate(d.iloc[n0:], p, c)
            rets.append(curve.iloc[-1] - 1); tr.append(t)
        allt = np.concatenate(tr)
        print(f"thr {thr:.2f}: mean return/pair {np.mean(rets)*100:6.2f}%  trades {len(allt):3d}  "
              f"avg trade {allt.mean()*100 if len(allt) else 0:6.3f}%  win {np.mean(allt>0)*100 if len(allt) else 0:4.1f}%")
    print("buy&hold universe %.2f%%" % (np.mean([d["close"].iloc[-1] / d["close"].iloc[n0] - 1 for d in ext.values()]) * 100))


if __name__ == "__main__":
    main()
