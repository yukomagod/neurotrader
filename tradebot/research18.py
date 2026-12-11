"""Round 18: FADE a sharp FIVE-MINUTE move (the exact hypothesis seen in round 11 at UP=1%: gross +10..+17 bp at 60 min; round 12 tested a different
event - a 30-minute move). Costs are the whole game here, so two cost levels are PRE-REGISTERED:
   CONSERVATIVE 0.18% per round trip (used in every earlier round) and REALISTIC 0.11% (taker fee ~0.045% x2 with the BNB discount + ~1 bp spread each side).
PRE-REGISTERED before running (2 variants, nothing tuned afterwards):
  data     : 8 coins, 24 months of 1m candles (data_cache/m1v_*.npz). SAMPLE A = first 12 months (2024-12..2025-11), SAMPLE B = last 12 months.
             NOTE: B was seen in round 11 (the idea came from there); A is the cleaner test.
  event    : m5 = close[t]/close[t-5]-1. m5 >= +M -> SHORT (fade), m5 <= -M -> LONG. Entry at the NEXT open; exit after 60 min at the close or a hard
             stop 1.5% (checked on each bar's high/low, pessimistic). One event per symbol per 60 min. Primary M = 1.0%, second variant M = 1.5%.
  inference: mean net per calendar day, t over days.
  verdict  : PRIMARY has an edge only if net at the REALISTIC cost is > 0 with t > 2 in BOTH samples (A and B) and >= 60% of months positive in A.
             The variant M=1.5% needs t > 2.5. At the CONSERVATIVE cost the result is only reported. Otherwise the idea is closed.
usage: python research18.py   (writes research_logs/research18.json)"""
import json
import os

import numpy as np
import pandas as pd

import fetch_vision as fv

MS, H, SL, LOOK, COOL = (0.01, 0.015), 60, 0.015, 5, 60
COST_C, COST_R = 0.0018, 0.0011


def load(sym):
    z = np.load(f"data_cache/m1v_{sym.replace('/', '')}.npz")
    return {k: z[k] for k in ("ts", "open", "high", "low", "close")}


def run(d, M):
    c, o, h, l = d["close"], d["open"], d["high"], d["low"]
    n = len(c)
    m = np.full(n, np.nan)
    m[LOOK:] = c[LOOK:] / c[:-LOOK] - 1
    rows, last = [], -10**9
    for t in np.nonzero(np.abs(np.nan_to_num(m)) >= M)[0]:
        if t - last < COOL or t + H + 2 >= n:
            continue
        last = t
        side = -1 if m[t] > 0 else 1
        e = o[t + 1]
        g = None
        for k in range(t + 1, t + 1 + H + 1):
            if (side > 0 and l[k] <= e * (1 - SL)) or (side < 0 and h[k] >= e * (1 + SL)):
                g = -SL
                break
        if g is None:
            g = side * (c[t + 1 + H] / e - 1)
        rows.append((int(d["ts"][t]), g))
    return rows


def stat(rows, cost):
    if len(rows) < 30:
        return {"n": len(rows)}
    df = pd.DataFrame(rows, columns=["ts", "g"])
    df["net"] = df.g - cost
    df["day"] = pd.to_datetime(df.ts, unit="ms").dt.strftime("%Y-%m-%d")
    df["month"] = df.day.str[:7]
    g = df.groupby("day").net.mean()
    mo = df.groupby("month").net.mean()
    sd = g.std(ddof=1)
    return {"n": int(len(df)), "gross_bp": round(df.g.mean() * 1e4, 2), "net_bp": round(g.mean() * 1e4, 2),
            "t": round(g.mean() / (sd / np.sqrt(len(g))), 2) if sd > 0 else 0.0, "months_pos": f"{int((mo > 0).sum())}/{len(mo)}"}


def main():
    data = {s: load(s) for s in fv.MAIN}
    t0, t1 = data["BTC/USDT"]["ts"][0], data["BTC/USDT"]["ts"][-1]
    cut = int(t0 + (t1 - t0) / 2)
    res = {"cut_ts": cut, "results": {}}
    for M in MS:
        rows = []
        for d in data.values():
            rows += run(d, M)
        res["results"][f"M={M}"] = {}
        for smp, part in (("A", [r for r in rows if r[0] < cut]), ("B", [r for r in rows if r[0] >= cut])):
            res["results"][f"M={M}"][smp] = {"conservative": stat(part, COST_C), "realistic": stat(part, COST_R)}
            r = res["results"][f"M={M}"][smp]
            print(f"M={M} {smp}: n={r['realistic'].get('n')} gross {r['realistic'].get('gross_bp')}bp | realistic net {r['realistic'].get('net_bp')}bp t={r['realistic'].get('t')} mo {r['realistic'].get('months_pos')} | conservative net {r['conservative'].get('net_bp')}bp t={r['conservative'].get('t')}", flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research18.json", "w"), indent=1)


if __name__ == "__main__":
    main()
