"""Round 19: the SAME fade rule as research18 (M=1.5%, 5-minute move, hold 60 min, stop 1.5%) on 7 coins it was never tested on
(AVAX DOT LTC TRX ATOM NEAR UNI) - an independent-coins check, and the basis for adding them to the demo to get trades faster.
PRE-REGISTERED before running: pooled over the 7 new coins, 24 months of 1m candles, halves A/B as in round 18, REALISTIC cost 0.11% per round trip.
  inclusion criterion for the demo: pooled net mean > 0 in BOTH halves (point estimate only - 7 coins x 2 halves is still too little for t > 2).
  Reported as well: conservative cost 0.18%, n, t, positive months.  If the criterion fails, the coins are NOT added.
usage: python research19.py   (writes research_logs/research19.json)"""
import json
import os

import numpy as np

import research16 as r16
import fetch_vision as fv
import research18 as r18

EXTRA = ["AVAX/USDT", "DOT/USDT", "LTC/USDT", "TRX/USDT", "ATOM/USDT", "NEAR/USDT", "UNI/USDT"]


def load(sym):
    p = f"data_cache/m1x_{sym.replace('/', '')}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    s = sym.replace("/", "")
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda ym: r16.klines_v(s, ym), fv.months(24)))
    df = pd.concat([x for x in parts if x is not None]).drop_duplicates("ts").sort_values("ts")
    d = {k: df[k].values for k in ("ts", "open", "high", "low", "close")}
    np.savez_compressed(p, **d)
    return d


def main():
    data = {s: load(s) for s in EXTRA}
    t0 = min(d["ts"][0] for d in data.values())
    t1 = max(d["ts"][-1] for d in data.values())
    cut = int(t0 + (t1 - t0) / 2)
    rows = []
    for d in data.values():
        rows += r18.run(d, 0.015)
    res = {"coins": EXTRA, "cut_ts": cut, "events": len(rows)}
    ok = True
    for smp, part in (("A", [r for r in rows if r[0] < cut]), ("B", [r for r in rows if r[0] >= cut])):
        r = {"realistic": r18.stat(part, r18.COST_R), "conservative": r18.stat(part, r18.COST_C)}
        res[smp] = r
        print(smp, r, flush=True)
        ok = ok and (r["realistic"].get("net_bp") or -1) > 0
    res["inclusion_criterion_passed"] = bool(ok)
    print("criterion (net>0 at realistic cost in both halves):", ok, flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research19.json", "w"), indent=1)


if __name__ == "__main__":
    main()
