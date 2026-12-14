"""Round 21: two classic effects not yet tested - (L) BTC->alt LEAD-LAG on 1m data and (S) HOUR-OF-DAY seasonality.
PRE-REGISTERED before running (nothing tuned afterwards). Data: 8 coins x 24 months of 1m candles (m1v_*). A = first 12 months, B = last 12 months.
Costs: REALISTIC 0.11% per round trip is the verdict; a maker-optimistic 0.04% is only reported (fills of limit orders cannot be tested on candles).
(L) lead-lag: at minute t, BTC m5 = c[t]/c[t-5]-1. If |BTC m5| >= 0.5% and the alt moved LESS than 40% of that in the same direction
    (alt m5*sign < 0.4*BTC m5*sign) -> trade the alt in BTC's direction (long after a BTC rise, short after a fall). Entry next open, exit at close t+15,
    one event per alt per 15 min. Alts: ETH BNB SOL XRP ADA DOGE LINK (BTC excluded). Primary and only variant.
(S) seasonality: per UTC hour of day, mean 1h return pooled over the 8 coins in A. Take the 3 best hours (LONG) and 3 worst (SHORT) from A ONLY,
    trade them in B (each coin, 1 h hold, entry at the hour open, exit at the hour close).
Inference: mean net return per calendar day (events averaged within a day), t over days.
Verdict: (L) works only if net at 0.11% > 0 with t > 2 in BOTH A and B. (S) works only if net at 0.11% > 0 with t > 2 in B (hours chosen in A).
usage: python research21.py (writes research_logs/research21.json)"""
import json

import numpy as np
import pandas as pd

COINS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LINKUSDT"]
C_R, C_M = 0.0011, 0.0004


def load(s):
    z = np.load(f"data_cache/m1v_{s}.npz")
    return z["ts"], z["open"], z["close"]


def stat(day_ret):
    s = pd.Series(day_ret)
    if len(s) < 20:
        return {"days": len(s)}
    return {"days": len(s), "mean_bp": float(s.mean() * 1e4), "t": float(s.mean() / (s.std() / np.sqrt(len(s))))}


def lead_lag(data):
    ts, _, cb = data["BTCUSDT"]
    n = len(ts)
    mb = np.full(n, np.nan)
    mb[5:] = cb[5:] / cb[:-5] - 1
    half = n // 2
    res = {"A": [], "B": []}
    for s in COINS[1:]:
        _, o, c = data[s]
        ma = np.full(n, np.nan)
        ma[5:] = c[5:] / c[:-5] - 1
        sign = np.sign(mb)
        ev = np.where((np.abs(mb) >= 0.005) & (ma * sign < 0.4 * mb * sign))[0]
        last = -10**9
        for t in ev:
            if t + 16 >= n or t - last < 15:
                continue
            last = t
            r = sign[t] * (c[t + 15] / o[t + 1] - 1)
            res["A" if t < half else "B"].append((ts[t] // 86400000, r))
    out = {}
    for k, v in res.items():
        df = pd.DataFrame(v, columns=["day", "r"])
        out[k] = {"events": len(df), "gross_bp": float(df["r"].mean() * 1e4) if len(df) else None}
        for name, cst in (("net_0.11", C_R), ("net_0.04", C_M)):
            out[k][name] = stat((df["r"] - cst).groupby(df["day"]).mean().values) if len(df) else {}
    return out


def seasonality(data):
    rows = []
    for s in COINS:
        ts, o, c = data[s]
        idx = np.where(ts % 3600000 == 0)[0]
        idx = idx[idx + 59 < len(ts)]
        r = c[idx + 59] / o[idx] - 1
        rows.append(pd.DataFrame({"s": s, "day": ts[idx] // 86400000, "h": (ts[idx] // 3600000) % 24, "r": r, "i": idx}))
    df = pd.concat(rows)
    cut = len(data["BTCUSDT"][0]) // 2
    A, B = df[df.i < cut], df[df.i >= cut]
    m = A.groupby("h")["r"].mean().sort_values()
    short_h, long_h = list(m.index[:3]), list(m.index[-3:])
    out = {"long_hours": [int(x) for x in long_h], "short_hours": [int(x) for x in short_h]}
    for name, d in (("A_insample", A), ("B", B)):
        tr = pd.concat([d[d.h.isin(long_h)].assign(r2=lambda x: x.r), d[d.h.isin(short_h)].assign(r2=lambda x: -x.r)])
        res = {"trades": len(tr), "gross_bp": float(tr.r2.mean() * 1e4)}
        for nm, cst in (("net_0.11", C_R), ("net_0.04", C_M)):
            res[nm] = stat((tr.r2 - cst).groupby(tr.day).mean().values)
        out[name] = res
    return out


def main():
    data = {s: load(s) for s in COINS}
    out = {"L": lead_lag(data), "S": seasonality(data)}
    json.dump(out, open("research_logs/research21.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
