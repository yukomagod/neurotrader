"""Round 22: CONTRARIAN FUNDING EXTREMES. When a perpetual's funding is extreme the crowd is one-sided; hypothesis: the crowded side loses over the next 24 h.
Not tested before (round 14 only HARVESTED funding, round 17 used open interest/long-short ratio/taker flow, not the funding level as a direction signal).
PRE-REGISTERED before running (nothing tuned afterwards). Data: 15 coins, hourly candles (data_cache/*_1h.csv, ~2.3 y) and funding (every 8 h).
  signal : at each funding settlement t (00/08/16 UTC) for each coin: rank of the current rate within that coin's TRAILING 90 days (no look-ahead).
           rank >= 0.90 AND rate > 0.0001  -> SHORT ; rank <= 0.10 AND rate < 0.00005 -> LONG (tiny/negative funding = crowded shorts).
  trade  : entry at the open of the hour after t, exit 24 h later at the close; one trade per coin per 24 h. Funding is a real cash flow:
           a SHORT receives the rate at each of the 3 settlements it holds, a LONG pays it (included in the net).
  costs  : 0.11% per round trip (realistic) is the verdict; 0.18% only reported.
  samples: A = first half of the trade dates, B = second half. Mean net per calendar day (trades averaged within a day), t over days.
  verdict: an edge only if net at 0.11% > 0 with t > 2 in BOTH A and B (short side and long side also reported separately).
usage: python research22.py (writes research_logs/research22.json)"""
import glob
import json
import os

import numpy as np
import pandas as pd

C_R, C_C, H = 0.0011, 0.0018, 24


def main():
    trades = []
    for f in sorted(glob.glob("data_cache/*_USDT_1h.csv")):
        s = os.path.basename(f).replace("_USDT_1h.csv", "")
        fp = f.replace("_1h.csv", "_funding.csv")
        if not os.path.exists(fp):
            continue
        k = pd.read_csv(f).set_index("ts")
        fd = pd.read_csv(fp).set_index("ts")["rate"]
        rank = fd.rolling(270, min_periods=180).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)   # 90 days = 270 settlements
        ts = k.index.values
        pos = {t: i for i, t in enumerate(ts)}
        last_exit = -1
        for t, r in fd.items():
            rk = rank.loc[t]
            if np.isnan(rk):
                continue
            side = -1 if (rk >= 0.90 and r > 0.0001) else (1 if (rk <= 0.10 and r < 0.00005) else 0)
            i = pos.get(t + 3600000)
            if side == 0 or i is None or i + H - 1 >= len(ts) or t < last_exit:
                continue
            ret = side * (k.close.values[i + H - 1] / k.open.values[i] - 1)
            rates = fd[(fd.index > t) & (fd.index <= t + H * 3600000)]       # settlements inside the hold
            fund = -side * rates.sum()                                    # short (side=-1) receives positive funding
            trades.append((s, t, side, ret + fund, ret))
            last_exit = t + H * 3600000
    df = pd.DataFrame(trades, columns=["s", "t", "side", "net_gross", "price"])
    df["day"] = df.t // 86400000
    cut = df.day.median()
    out = {"trades": len(df), "coins": int(df.s.nunique())}
    for name, d in (("A", df[df.day <= cut]), ("B", df[df.day > cut])):
        res = {}
        for lab, sel in (("all", d), ("short", d[d.side == -1]), ("long", d[d.side == 1])):
            row = {"n": len(sel)}
            if len(sel):
                row["price_bp"] = float(sel.price.mean() * 1e4)
                row["with_funding_bp"] = float(sel.net_gross.mean() * 1e4)
                for nm, c in (("net_0.11", C_R), ("net_0.18", C_C)):
                    dd = (sel.net_gross - c).groupby(sel.day).mean()
                    row[nm] = {"days": len(dd), "mean_bp": float(dd.mean() * 1e4),
                               "t": float(dd.mean() / (dd.std() / np.sqrt(len(dd)))) if len(dd) > 5 else None}
            res[lab] = row
        out[name] = res
    os.makedirs("research_logs", exist_ok=True)
    json.dump(out, open("research_logs/research22.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
