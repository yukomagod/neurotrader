"""Round 11: event study of the real-time follower rule on 1-minute spot candles (data.binance.vision, keyless).
PRE-REGISTERED before looking at any result (follower.py: UP=0.25%, TRAIL=0.12%, SL=0.6%, costs 0.18% per round trip):
  data    : 8 symbols, last 12 full months of 1m candles. DEV = first 8 months, HOLDOUT = last 4 (looked at once, after dev).
  event   : at a 1m close c: LONG if c >= min(last 5 closes)*(1+UP) and c > previous close; SHORT mirror. UP in {0.25%, 0.5%, 1.0%}
            (3 variants, primary = 0.25%). One event per symbol per 15 min. Entry = NEXT bar open (no look-ahead).
  outcome : (a) fixed horizon H in {1,5,15,30,60} min, gross signed return of close[t+H] vs entry;
            (b) follower exit: trailing TRAIL from the best price + hard SL, pessimistic intrabar order (stop checked before the new extreme),
                max hold 30 min; NET = gross - 0.18%.
  controls: MIRROR (same events, opposite direction) and RANDOM (same count of events per symbol, random minutes, random direction).
  inference : returns averaged per calendar day, then t-statistic over days (events inside a day / across coins are correlated).
  verdict   : the rule has an edge only if primary NET mean > 0 with t > 2 on BOTH dev and holdout AND it beats RANDOM on both.
              Otherwise the 'follower' idea at this scale is closed. Nothing is tuned after seeing the numbers.
usage: python research11.py [months=12]   (writes research_logs/research11.json)"""
import json
import os
import sys

import numpy as np
import pandas as pd

import fetch_vision as fv

UPS = (0.0025, 0.005, 0.01)
TRAIL, SL, HOLD, COST, COOL = 0.0012, 0.006, 30, 0.0018, 15
HORIZONS = (1, 5, 15, 30, 60)
rng = np.random.default_rng(11)


def load(sym, nm):
    parts = [fv.grab(fv.klines, sym.replace("/", ""), "1m", ym) for ym in fv.months(nm)]
    parts = [p for p in parts if p is not None]
    df = pd.concat(parts).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df["day"] = pd.to_datetime(df.ts, unit="ms").dt.strftime("%Y-%m-%d")
    return df


def events(c, up):
    n = len(c)
    lo = pd.Series(c).rolling(5).min().shift(1).values   # last 5 closes BEFORE t
    hi = pd.Series(c).rolling(5).max().shift(1).values
    prev = np.r_[np.nan, c[:-1]]
    side = np.zeros(n, dtype=int)
    side[(c >= lo * (1 + up)) & (c > prev)] = 1
    side[(c <= hi * (1 - up)) & (c < prev)] = -1
    out, last = [], -10**9
    for t in np.nonzero(side)[0]:
        if t - last >= COOL and t + 1 + max(HORIZONS) < n:
            out.append((t, side[t]))
            last = t
    return out


def follower_exit(o, h, l, c, t, side):
    """Entry at open[t+1]; returns gross return. Pessimistic: stop level from the PREVIOUS best is checked before the bar's own extreme."""
    e = o[t + 1]
    best = e
    for k in range(t + 1, min(t + 1 + HOLD, len(c))):
        if side > 0:
            stop = max(best * (1 - TRAIL), e * (1 - SL))
            if l[k] <= stop:
                return (min(stop, o[k]) / e - 1)
            best = max(best, h[k])
        else:
            stop = min(best * (1 + TRAIL), e * (1 + SL))
            if h[k] >= stop:
                return -(max(stop, o[k]) / e - 1)
            best = min(best, l[k])
    return side * (c[min(t + HOLD, len(c) - 1)] / e - 1)


def collect(df, evs, mirror=False):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    rows = []
    for t, s in evs:
        s2 = -s if mirror else s
        e = o[t + 1]
        r = {"day": df.day.iat[t], "ts": int(df.ts.iat[t]), "net": follower_exit(o, h, l, c, t, s2) - COST}
        for H in HORIZONS:
            r[f"h{H}"] = s2 * (c[t + 1 + H] / e - 1)
        rows.append(r)
    return rows


def stat(rows, cols):
    d = pd.DataFrame(rows)
    if d.empty:
        return {"n": 0}
    g = d.groupby("day")[cols].mean()
    out = {"n": int(len(d)), "days": int(len(g))}
    for k in cols:
        m, sd = g[k].mean(), g[k].std(ddof=1)
        out[k] = {"mean_bp": round(m * 1e4, 2), "t": round(m / (sd / np.sqrt(len(g))), 2) if sd > 0 else 0.0}
    return out


def main():
    nm = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    data = {s: load(s, nm) for s in fv.MAIN}
    cut = int(data["BTC/USDT"].ts.iloc[int(len(data["BTC/USDT"]) * 8 / 12)])
    cols = ["net"] + [f"h{H}" for H in HORIZONS]
    res = {"cut_ts": cut, "variants": len(UPS), "up": {}}
    for up in UPS:
        per = {"real": [], "mirror": [], "random": []}
        for s, df in data.items():
            ev = events(df.close.values, up)
            per["real"] += collect(df, ev)
            per["mirror"] += collect(df, ev, mirror=True)
            n = len(df)
            rnd = [(int(t), int(rng.choice((-1, 1)))) for t in rng.integers(10, n - 100, len(ev))]
            per["random"] += collect(df, sorted(rnd))
        res["up"][str(up)] = {}
        for name, rows in per.items():
            dev = [r for r in rows if r["ts"] < cut]
            hold = [r for r in rows if r["ts"] >= cut]
            res["up"][str(up)][name] = {"dev": stat(dev, cols), "holdout": stat(hold, cols)}
        print(f"UP={up}", flush=True)
        for name in per:
            for part in ("dev", "holdout"):
                st = res["up"][str(up)][name][part]
                print(f"  {name:7s} {part:7s} n={st['n']:6d} net {st.get('net',{}).get('mean_bp')}bp t={st.get('net',{}).get('t')}  "
                      + " ".join(f"h{H}={st.get(f'h{H}',{}).get('mean_bp')}" for H in HORIZONS), flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research11.json", "w"), indent=1)


if __name__ == "__main__":
    main()
