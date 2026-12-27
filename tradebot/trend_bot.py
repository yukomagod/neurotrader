"""Demo (PAPER, no orders, no keys used): SLOW TREND FOLLOWING + NEURAL NETWORK, rounds 24-26 (research24.py ... research26.py), on live Binance spot prices.
Every Monday 00:00 UTC: score = mean sign of the 28/91/182-day return; weight = max(score, 0) * min(1, 40% / volatility) / number of coins; the rest is
cash. No shorts. Paper accounts: L2 (MAIN) = 2 x E1 (leverage 2, round 26); E1 = one third each of T1 (trend, the 10 most traded coins),
T2 (trend, BTC only) and N1 (the network decides in/out for the same 10 coins); T1, T2 and N1 also run separately for comparison.
Kill switch: an account that falls 40% below its peak goes to cash and stays there. Backtest 2019..2026-12, net: E1 23%/year, worst drawdown -20%,
L2 45%/year, worst drawdown -37%, 2022 -16%, 2025 -3%, 2026 +3%; coins ranked 11-30 (the fresh check) made much less. Losing years are normal for this rule. It is an edge in a backtest, not a guarantee.
usage: python trend_bot.py [--once]"""
import sysutil  # noqa: F401
import argparse
import datetime as dt
import json
import os
import time
import warnings

import numpy as np
import requests

import bot
import carry_bot as cb
import research24 as R

ACCOUNTS = ("L2", "E1", "T1", "T2", "N1")
MAIN = "L2"
LEVERAGE = 2            # L2 = 2 x E1; E1 never exceeds 1, so the exposure stays <= 2 (project hard cap 3)
FIN = 0.11              # yearly cost of the exposure above 100% (futures funding), as in the backtest
KILL_DD = 0.40


def week_key(now):
    return "%d-W%02d" % tuple(now.isocalendar())[:2]


def target(closes):
    """Weight of one coin before dividing by the number of coins. closes = at least 183 finished daily closes, oldest first. Pure (tested)."""
    c = np.asarray(closes, float)
    score = np.mean([np.sign(c[-1] / c[-1 - k] - 1) for k in R.LB])
    vol = max(np.log(c[-60:] / c[-61:-1]).std() * 365 ** .5, 0.05)
    return max(float(score), 0.0) * min(1.0, R.VOL_T / vol)


def equity(a, px):
    return a["cash"] + sum(q * px[s] for s, q in a["qty"].items())


def rebalance(a, weights, px):
    """Trade the account to the target weights at prices px; cost as in the backtest. Pure (tested)."""
    eq = equity(a, px)
    new = {s: w * eq / px[s] for s, w in weights.items() if w > 0}
    traded = sum(abs(new.get(s, 0) - a["qty"].get(s, 0)) * px[s] for s in set(new) | set(a["qty"]))
    a["cash"] = eq - sum(q * px[s] for s, q in new.items()) - traded * R.COST
    a["qty"] = new


def get(path, **params):
    r = requests.get(R.API + path, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def universe(c, v, i):
    """Coins by median 90-day volume, the backtest rule: traded now and at least 200 days of history."""
    ok = np.flatnonzero(~np.isnan(c[i]) & ~np.isnan(c[i - 199]))
    return ok[np.argsort(-np.median(v[i - 89:i + 1, ok], 0))][:50]


def panel_weights(c, v, names, day):
    """Target weights of every account from the daily panel (last row = last finished day). The network is trained as in the backtest:
    on weeks that ended before the current calendar year."""
    o = [names.index("BTCUSDT")] + [j for j in range(len(names)) if names[j] != "BTCUSDT"]
    c, v, names = c[:, o], v[:, o], [names[j].split("#")[0] for j in o]
    last, year = len(day) - 1, day.astype("M8[Y]").astype(int) + 1970
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        win = np.lib.stride_tricks.sliding_window_view(np.vstack([np.full((59, c.shape[1]), np.nan), np.log(c / R.lag(c, 1))]), 60, axis=0)
        vol = np.maximum(win.std(-1) * 365 ** .5, 0.05)
        weeks = [i for i in range(200, last) if (day[i].astype(int) + 3) % 7 == 6] + [last]
        pred = R.nn_predictions(c, v, vol, weeks, {i: universe(c, v, i) for i in weeks}, year, [int(year[last])])[0]
    top = universe(c, v, last)[:R.TOP]
    t1 = {names[j]: target(c[-200:, j]) / len(top) for j in top}
    t2 = {"BTCUSDT": target(c[-200:, 0])}
    n1 = {names[j]: float(pred[last, j] > 0) * min(1.0, R.VOL_T / vol[last, j]) / len(top) for j in top}
    e1 = {s: (t1.get(s, 0) + t2.get(s, 0) + n1.get(s, 0)) / 3 for s in {*t1, *t2}}
    return {"T1": t1, "T2": t2, "N1": n1, "E1": e1, "L2": {s: LEVERAGE * w for s, w in e1.items()}}


def signals(now):
    if os.path.exists(R.CACHE):
        os.remove(R.CACHE)              # always fresh candles (about 3 minutes once a week)
    c, v, names, day = R.data()
    if (now.date() - day[-1].astype(object)).days != 1:
        raise KeyError(f"last finished candle is {day[-1]}")
    return panel_weights(c, v, names, day)


def prices(syms):
    p = {x["symbol"]: float(x["price"]) for x in get("ticker/price")}
    return {s: p[s] for s in syms if s in p}


def step(s, now, sig, px):
    """One tick: weekly rebalance if a new ISO week started (sig() is called only then), then mark to market and the kill switch."""
    wk = week_key(now)
    if s.get("week") != wk:
        w = sig(now)
        p = px({x for a in s["acc"].values() for x in a["qty"]} | {x for d in w.values() for x in d})
        for n, a in s["acc"].items():
            eq = equity(a, p)
            if n == MAIN and s.get("week"):
                cb.log("exit", symbol=MAIN, side=1, why="week", price=None, ret=eq / a["week_eq"] - 1, equity=eq)
            a["week_eq"] = eq
            if not a.get("killed"):
                rebalance(a, w[n], p)
        s["week"] = wk
        cb.log("enter", symbol=MAIN, side=1, weights=w)
    p = px({x for a in s["acc"].values() for x in a["qty"]})
    years = (now.timestamp() - s.get("t", now.timestamp())) / (365 * 86400)
    s["t"] = now.timestamp()
    for n, a in s["acc"].items():
        a["cash"] += min(a["cash"], 0) * FIN * years          # negative cash = the borrowed part
        eq = equity(a, p)
        a["peak"] = max(a["peak"], eq)
        if eq < a["peak"] * (1 - KILL_DD) and not a.get("killed"):
            rebalance(a, {}, p)
            a["killed"] = True
            cb.log("kill", account=n, equity=equity(a, p) if n == MAIN else None)
        a["eq"] = equity(a, p)
        a["weights"] = {x: round(q * p[x] / a["eq"], 4) for x, q in a["qty"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="paper")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.mode == "live":
        raise SystemExit("trend_bot: live is refused (paper-only demo)")
    cb.STATE, cb.LOG = "trend_state.json", "trend_events.jsonl"
    e0 = bot.runtime_cfg().start_equity
    s = json.load(open(cb.STATE)) if os.path.exists(cb.STATE) else {"acc": {}}
    for n in ACCOUNTS:
        if n not in s["acc"]:           # first start, or an account added later: trade at once, do not wait for Monday
            s["acc"][n] = {"cash": e0, "qty": {}, "peak": e0, "eq": e0, "week_eq": e0, "weights": {}}
            s["week"] = None
    cb.save(s)
    while True:
        try:
            step(s, dt.datetime.now(dt.timezone.utc), signals, prices)
            cb.save(s)
        except (requests.RequestException, KeyError) as e:      # a price is missing or the network failed: keep the last saved state, retry
            print("data error, retry:", repr(e)[:120], flush=True)
            s = json.load(open(cb.STATE)) if os.path.exists(cb.STATE) else s
        acc = {n: {"equity": x["eq"], "weights": x["weights"], "killed": bool(x.get("killed"))} for n, x in s["acc"].items()}
        if os.path.exists("quarterly_state.json"):
            acc["carry"] = {"equity": json.load(open("quarterly_state.json"))["equity"]}
        cb.log("tick", equity=s["acc"][MAIN]["eq"], accounts=acc)
        print(dt.datetime.now(dt.timezone.utc).strftime("%F %T"), s.get("week"), json.dumps(acc), flush=True)
        if a.once:
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
