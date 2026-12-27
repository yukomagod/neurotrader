"""Round 26: LEVERAGE DONE DIFFERENTLY. In round 25 scaling to a fixed risk level failed: it borrowed most exactly when the signal was weak.
Here the round-25 portfolio E1 is multiplied by a CONSTANT, so exposure stays proportional to the strength of the trend (E1 is on average only 26% invested).
PRE-REGISTERED before running (3 variants, project hard cap: gross exposure <= 3):
  L2 : 2 x E1 ;  L3 : 3 x E1 ;  L3B : 3 x E1 with a brake: the multiplier falls linearly from 3 at the equity peak to 1 at a 30% drawdown (set weekly)
  costs   : 0.12% of the traded value; 11% a year on the exposure above 100%. STRESS (reported): 30% a year on it and 0.24% trading cost.
  margin  : every day the equity is recomputed at the simultaneous daily LOWS of all held coins (pessimistic); if it is below 2.5% of the exposure
            = liquidated, the variant fails.
  verdict : annual return above E1 in ALL THREE samples (A 2019-20, B 2021-23, C 2024-now) AND t > 2.6 AND max drawdown (closes) better than -50% AND
            never liquidated AND the same multiplier on the coins ranked 11-30 gives a positive return in all three samples.
CAVEAT: these years were already seen in rounds 24-25; leverage multiplies luck as well as edge. Bootstrap of one year as in round 25, plus the same with the
average daily return cut by HALF (a realistic guess of how much of a backtest survives).   usage: python research26.py (writes research_logs/research26.json)"""
import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

import research24 as R
import research25 as Q

warnings.simplefilter("ignore")


def lows(b, cols):
    """Daily lows of the coins that were ever held, aligned with the close matrix."""
    t0 = b["day"][0].astype("M8[ms]").astype(int)

    def one(j):
        out, t = {}, 0
        while True:
            r = requests.get(R.API + "klines", params=dict(symbol=b["names"][j].split("#")[0], interval="1d", limit=1000, startTime=t), timeout=60)
            r.raise_for_status()
            k = r.json()
            out.update({(x[0] - t0) // R.DAY: float(x[3]) for x in k})
            if len(k) < 1000:
                return j, out
            t = k[-1][0] + 1
    low = b["c"].copy()
    with ThreadPoolExecutor(8) as ex:
        for j, d in ex.map(one, cols):
            for i, x in d.items():
                if i < len(low) and not np.isnan(low[i, j]):
                    low[i, j] = min(x, low[i, j])
    return low


def run(b, w, mult, low=None, brake=False, cost=R.COST, fin=Q.FIN):
    c, i0, i1 = b["c"], b["i0"], b["i1"]
    pos, cash, eq, peak, out, worst, gmax = np.zeros(c.shape[1]), 1.0, 1.0, 1.0, [], 9.0, 0.0
    for i in range(i0, i1):
        if i in w:
            m = mult if not brake else max(1, mult - (mult - 1) * min((1 - eq / peak) / 0.30, 1))
            x = w[i] * min(m, 3 / max(w[i].sum(), 1e-9)) * eq
            cash = eq - x.sum() - np.abs(x - pos).sum() * cost
            pos = x
        g = pos.sum()
        gmax = max(gmax, g / eq)
        cash -= max(g - eq, 0) * fin / 365
        nxt = np.where(np.isnan(c[i + 1]), c[i], c[i + 1])
        h = pos != 0
        if low is not None and h.any():
            lo = np.where(np.isnan(low[i + 1]), nxt, low[i + 1])
            pl = (pos[h] * lo[h] / c[i][h]).sum()
            worst = min(worst, (cash + pl) / max(pl, 1e-9))
        pos[h] *= nxt[h] / c[i][h]
        gone = h & np.isnan(c[i + 1])
        cash += pos[gone].sum() * (1 - cost)
        pos[gone] = 0
        e = cash + pos.sum()
        if e <= 0:
            return np.r_[out, -1, np.zeros(i1 - i - 1)], -1.0, gmax
        out.append(e / eq - 1)
        eq, peak = e, max(peak, e)
    return np.array(out), worst, gmax


def boot(r):
    rng = np.random.default_rng(0)
    st = rng.integers(0, len(r) - 20, (5000, 19))
    p = np.cumprod(1 + r[(st[..., None] + np.arange(20)).reshape(5000, -1)[:, :365]], 1)
    dd = (p / np.maximum.accumulate(np.c_[np.ones(5000), p], 1)[:, 1:]).min(1) - 1
    y = p[:, -1] - 1
    return dict(median=100 * float(np.median(y)), loss=float((y < 0).mean()), double=float((y > 1).mean()), dd40=float((dd < -.4).mean()))


def main():
    b = Q.build()
    i0, S, d = b["i0"], b["S"], b["year"][b["i0"] + 1:b["i1"] + 1]
    held = sorted({j for w in (b["E"], b["F"]) for i, x in w.items() if i >= i0 - 7 for j in np.flatnonzero(x)})
    low = lows(b, held)
    split = lambda r: {k: R.stats(r[x - i0:y - i0]) for k, (x, y) in S.items()}
    res, base = {}, None
    for n, m, br in (("E1", 1, False), ("L2", 2, False), ("L3", 3, False), ("L3B", 3, True)):
        r, worst, gmax = run(b, b["E"], m, low, br)
        a, s = R.stats(r), split(r)
        base = base or s
        fr, fw, _ = run(b, b["F"], m, low, br)
        fs, st = split(fr), R.stats(run(b, b["E"], m, None, br, .0024, .30)[0])
        by = {int(y): round(float(100 * (np.prod(1 + r[d == y]) - 1)), 1) for y in np.unique(d)}
        bo, bh = boot(r), boot(r - r.mean() / 2)
        crit = dict(above_E1=all(s[k]["ann"] > base[k]["ann"] for k in s), t=a["t"] > 2.6, dd=a["dd"] > -50, margin=worst > .025 and fw > .025, fresh=all(x["ann"] > 0 for x in fs.values()))
        crit = {k: bool(x) for k, x in crit.items()}
        res[n] = dict(total=a, samples=s, by_year=by, gross_max=float(gmax), worst_margin=float(worst), fresh=fs, fresh_total=R.stats(fr), stress=st, boot=bo, boot_half=bh, criteria=crit, worst_day=float(r.min()))
        print(f"\n{n}: all {a['ann']:.1f}%/y Sh {a['sharpe']:.2f} t {a['t']:.2f} dd {a['dd']:.0f}% max gross {gmax:.2f} worst day {100*r.min():.0f}% worst margin ratio {worst:.2f} | stress {st['ann']:.1f}%/y dd {st['dd']:.0f}%")
        print("   ", "  ".join(f"{k} {x['ann']:.1f}% dd {x['dd']:.0f}%" for k, x in s.items()), by)
        for lab, q in (("as backtest", bo), ("half the edge", bh)):
            print(f"    one year, {lab}: median {q['median']:.0f}%, loss {q['loss']:.0%}, x2 {q['double']:.1%}, -40% on the way {q['dd40']:.1%}")
        print("    FRESH 11-30:", "  ".join(f"{k} {x['ann']:.1f}%" for k, x in fs.items()), f"dd {R.stats(fr)['dd']:.0f}%", "" if n == "E1" else "-> " + ("PASS" if all(crit.values()) else "FAIL"), [k for k, x in crit.items() if not x and n != "E1"])
    json.dump(res, open("research_logs/research26.json", "w"), indent=1)


if __name__ == "__main__":
    main()
