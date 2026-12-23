"""Round 20: CASH-AND-CARRY on QUARTERLY futures (long spot + short the dated USDT-margined quarterly future, held to expiry).
Unlike perp funding, the income is the premium of the future over spot at entry; it converges to zero at expiry by construction.
Real data: data.binance.vision daily klines of BTCUSDT/ETHUSDT quarterlies (um) and spot.
PRE-REGISTERED before running (nothing tuned afterwards):
  contracts : quarterly expiries (last Friday of Mar/Jun/Sep/Dec) 2023-03 .. 2026-09 (those with data).
  entry     : close of the day the previous quarterly expired (the NEXT quarterly, ~90 days out); hold to expiry.
  locked    : premium = F_entry/S_entry - 1 ; realised = premium + (S_exp - F_exp)/S_entry (convergence error, tiny).
  costs     : spot 0.09% + future 0.09% per side at entry, spot 0.09% at exit (future settles for free) = 0.27% of notional.
  capital   : notional * (1 + 1/L), short-leg margin L = 2  ->  return on capital = net / 1.5.
  B1 BTC ; B2 ETH ; B3 50/50 ; B4 = B3 but only if annualised premium > 8% at entry, else cash.
  verdict   : variant works only if EVERY contract is net positive AND annualised net return on capital > 5% in BOTH halves
              (DEV = expiries 2023-2024, HOLD = expiries 2025-2026). NOT modelled (real result worse): margin calls on a rally,
              exchange risk, basis mark-to-market, taxes. Capital is locked for the whole quarter.
CORRECTION (2026-12-23, after the first run; criteria unchanged): the first version used the 23:59 UTC spot close against the future's 08:00 UTC
  settlement, which added ~16 h of market moves (up to +-4%) to every contract. Delivery settles at the average spot index before 08:00 UTC and the spot
  is sold in the same window, so realised = premium (the small tracking error of that sale is not modelled).
usage: python research20.py (writes research_logs/research20.json)"""
import datetime as dt
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import requests

os.environ.setdefault("REQUESTS_CA_BUNDLE", "/root/.ccr/ca-bundle.crt")
CACHE = "data_cache/q1d"
os.makedirs(CACHE, exist_ok=True)
BASE = "https://data.binance.vision/data"
COST, LEV = 0.0027, 2.0


def last_friday(y, m):
    d = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)
    while d.weekday() != 4:
        d -= dt.timedelta(days=1)
    return d


def fetch_month(kind, sym, y, m):
    ym = f"{y}-{m:02d}"
    f = f"{CACHE}/{kind}_{sym}_{ym}.csv"
    if os.path.exists(f):
        return pd.read_csv(f) if os.path.getsize(f) > 0 else None
    base = "futures/um" if kind == "fut" else "spot"
    url = f"{BASE}/{base}/monthly/klines/{sym}/1d/{sym}-1d-{ym}.zip"
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        open(f, "w").close()
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 4], names=["t", "c"])
    df = df[pd.to_numeric(df["t"], errors="coerce").notna()].astype({"t": "int64"})
    df["t"] = df["t"].where(df["t"] < 10**14, df["t"] // 1000)   # newer spot files use microseconds
    df["d"] = pd.to_datetime(df["t"], unit="ms").dt.date
    df[["d", "c"]].to_csv(f, index=False)
    return pd.read_csv(f)


def series(kind, sym, months):
    parts = [fetch_month(kind, sym, y, m) for y, m in months]
    parts = [p for p in parts if p is not None]
    if not parts:
        return pd.Series(dtype=float)
    s = pd.concat(parts)
    s["d"] = pd.to_datetime(s["d"]).dt.date
    return s.drop_duplicates("d").set_index("d")["c"]


def run():
    exp = [last_friday(y, m) for y in range(2023, 2027) for m in (3, 6, 9, 12)]
    exp = [e for e in exp if e < dt.date(2026, 12, 1)]
    rows = []
    for coin in ("BTC", "ETH"):
        spot_months = sorted({(e.year, e.month) for e in exp} | {((e - dt.timedelta(days=100)).year, (e - dt.timedelta(days=100)).month) for e in exp})
        spot = series("spot", f"{coin}USDT", spot_months)
        for prev, e in zip(exp[:-1], exp[1:]):
            sym = f"{coin}USDT_{e:%y%m%d}"
            months = sorted({((prev + dt.timedelta(days=30 * k)).year, (prev + dt.timedelta(days=30 * k)).month) for k in range(0, 5)} | {(e.year, e.month)})
            fut = series("fut", sym, months)
            if prev not in fut.index or e not in fut.index or prev not in spot.index or e not in spot.index:
                rows.append({"coin": coin, "exp": str(e), "skip": "no data"})
                continue
            days = (e - prev).days
            prem = fut[prev] / spot[prev] - 1
            real = prem      # CORRECTED, see the docstring: delivery settles at the spot index, so the premium at entry is what is locked in
            rows.append({"coin": coin, "exp": str(e), "days": days, "prem": prem, "ann": prem * 365 / days,
                         "net": real - COST, "net_cap": (real - COST) / (1 + 1 / LEV)})
    df = pd.DataFrame([r for r in rows if "skip" not in r])
    skipped = [r for r in rows if "skip" in r]
    out = {"skipped": skipped, "contracts": df.to_dict("records"), "variants": {}}
    piv = df.pivot(index="exp", columns="coin", values="net_cap")
    days = df.groupby("exp")["days"].first()
    ann = df.pivot(index="exp", columns="coin", values="ann")
    var = {"B1": piv["BTC"], "B2": piv["ETH"], "B3": piv.mean(axis=1),
           "B4": pd.Series({k: (piv.loc[k].mean() if ann.loc[k].mean() > 0.08 else 0.0) for k in piv.index})}
    for name, r in var.items():
        r = r.dropna()
        res = {}
        for half, sel in (("DEV", [k for k in r.index if k[:4] in ("2023", "2024")]), ("HOLD", [k for k in r.index if k[:4] in ("2025", "2026")])):
            if not sel:
                continue
            tot = float(np.prod([1 + r[k] for k in sel]) - 1)
            yrs = days[sel].sum() / 365
            res[half] = {"n": len(sel), "total": tot, "ann": (1 + tot) ** (1 / yrs) - 1, "min_contract": float(r[sel].min())}
        res["pass"] = all(v["ann"] > 0.05 and v["min_contract"] > 0 for v in res.values()) and len(res) == 2
        out["variants"][name] = res
    os.makedirs("research_logs", exist_ok=True)
    json.dump(out, open("research_logs/research20.json", "w"), indent=1, default=str)
    print(df.round(4).to_string())
    print("skipped:", [(s["coin"], s["exp"]) for s in skipped])
    print(json.dumps(out["variants"], indent=1))


if __name__ == "__main__":
    run()
