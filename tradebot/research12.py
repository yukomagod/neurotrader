"""Round 12: FADE sharp moves (mean reversion) on 1-minute spot candles. Hypothesis from round 11 (research11: after a sharp
move the price on average reverts; gross mirror edge was +10..+17 bp at 60 min for >=1% moves, costs 18 bp) - NEW rule, new test.
PRE-REGISTERED before running (9 variants, nothing tuned afterwards):
  data     : 8 symbols, 1m. SAMPLE A (never used for this idea) = months 24..13 back (2024-12..2025-11);
             SAMPLE B = months 12..1 back (2025-12..2026-11; seen in round 11, so it is weaker evidence).
  event    : at a 1m close c: m = c/close[t-30]-1. m >= +M -> SHORT (fade), m <= -M -> LONG (fade). M in {1.0%, 1.5%, 2.0%}.
             Entry at the NEXT bar's open. One event per symbol per 60 min.
  exit     : after H minutes at the close (H in {30, 60, 120}) or a hard stop 1.5% (pessimistic: stop checked on each bar's high/low).
  costs    : 0.18% per round trip (taker fees + slippage, the same as everywhere). Sensitivity only: 0.10% (not used for the verdict).
  inference: mean per calendar day -> t-statistic over days. 9 variants => a non-primary variant needs t > 2.8 (Bonferroni), the primary
             (M=1.5%, H=60) needs t > 2. Control: random entry times with random direction, same count.
  verdict  : an edge exists only if the primary has NET mean > 0 with t > 2 in BOTH samples and beats the random control in both, and
             >= 60% of calendar months are positive in each sample. Otherwise: no edge, the idea is closed.
usage: python research12.py   (data cache: data_cache/m1_<SYM>.npz, writes research_logs/research12.json)"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import fetch_vision as fv

MS = (0.01, 0.015, 0.02)
HS = (30, 60, 120)
SL, COST, COST_LOW, COOL, LOOK = 0.015, 0.0018, 0.0010, 60, 30
rng = np.random.default_rng(12)


def load(sym):
    p = f"data_cache/m1_{sym.replace('/', '')}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    s = sym.replace("/", "")
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda ym: fv.grab(fv.klines, s, "1m", ym), fv.months(24)))
    df = pd.concat([x for x in parts if x is not None]).drop_duplicates("ts").sort_values("ts")
    d = {k: df[k].values for k in ("ts", "open", "high", "low", "close")}
    os.makedirs("data_cache", exist_ok=True)
    np.savez_compressed(p, **d)
    return d


def events(c, M):
    n = len(c)
    m = np.full(n, np.nan)
    m[LOOK:] = c[LOOK:] / c[:-LOOK] - 1
    out, last = [], -10**9
    for t in np.nonzero(np.abs(np.nan_to_num(m)) >= M)[0]:
        if t - last >= COOL and t + 2 < n:
            out.append((int(t), -1 if m[t] > 0 else 1))
            last = t
    return out


def trade(d, t, side, H):
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    e = o[t + 1]
    end = min(t + 1 + H, len(c) - 1)
    for k in range(t + 1, end + 1):
        if side > 0 and l[k] <= e * (1 - SL):
            return -SL
        if side < 0 and h[k] >= e * (1 + SL):
            return -SL
    return side * (c[end] / e - 1)


def stat(rows, cost):
    if not rows:
        return {"n": 0}
    df = pd.DataFrame(rows, columns=["ts", "g"])
    df["net"] = df.g - cost
    df["day"] = pd.to_datetime(df.ts, unit="ms").dt.strftime("%Y-%m-%d")
    df["month"] = df.day.str[:7]
    g = df.groupby("day").net.mean()
    mo = df.groupby("month").net.mean()
    sd = g.std(ddof=1)
    return {"n": int(len(df)), "net_bp": round(g.mean() * 1e4, 2), "gross_bp": round(df.g.mean() * 1e4, 2),
            "t": round(g.mean() / (sd / np.sqrt(len(g))), 2) if sd > 0 else 0.0,
            "months_pos": f"{int((mo > 0).sum())}/{len(mo)}"}


def main():
    data = {s: load(s) for s in fv.MAIN}
    cut = int(data["BTC/USDT"]["ts"][0] + (data["BTC/USDT"]["ts"][-1] - data["BTC/USDT"]["ts"][0]) / 2)
    res = {"cut_ts": cut, "variants": len(MS) * len(HS), "results": {}}
    for M in MS:
        for H in HS:
            rows = {"real": [], "random": []}
            for s, d in data.items():
                ev = events(d["close"], M)
                rows["real"] += [(int(d["ts"][t]), trade(d, t, sd, H)) for t, sd in ev]
                n = len(d["close"])
                rows["random"] += [(int(d["ts"][t]), trade(d, int(t), int(rng.choice((-1, 1))), H))
                                   for t in rng.integers(LOOK + 5, n - H - 5, len(ev))]
            key = f"M={M} H={H}"
            res["results"][key] = {}
            for name, r in rows.items():
                for smp, part in (("A", [x for x in r if x[0] < cut]), ("B", [x for x in r if x[0] >= cut])):
                    res["results"][key][f"{name}_{smp}"] = stat(part, COST)
                    if name == "real":
                        res["results"][key][f"real_{smp}_lowcost"] = stat(part, COST_LOW)
            r = res["results"][key]
            print(f"{key:14s} A: n={r['real_A']['n']:5d} net {r['real_A'].get('net_bp')}bp t={r['real_A'].get('t')} mo {r['real_A'].get('months_pos')}"
                  f" | B: n={r['real_B']['n']:5d} net {r['real_B'].get('net_bp')}bp t={r['real_B'].get('t')} mo {r['real_B'].get('months_pos')}"
                  f" | rand A/B {r['random_A'].get('net_bp')}/{r['random_B'].get('net_bp')} | gross A/B {r['real_A'].get('gross_bp')}/{r['real_B'].get('gross_bp')}", flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research12.json", "w"), indent=1)


if __name__ == "__main__":
    main()
