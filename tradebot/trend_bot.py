"""Demo (PAPER, no orders, no keys used): SLOW TREND FOLLOWING of round 24 (research24.py) on live Binance spot prices.
Every Monday 00:00 UTC: score = mean sign of the 28/91/182-day return; weight = max(score, 0) * min(1, 40% / volatility) / number of coins; the rest is
cash. No leverage, no shorts. Two paper accounts: T1 = the 10 most traded coins (the registered PRIMARY rule), T2 = BTC only.
Kill switch: an account that falls 40% below its peak goes to cash and stays there. Backtest 2018-07..2026-12, net: T1 13%/year, worst drawdown -24%,
2024-26 8%/year, 2025 and 2026 slightly NEGATIVE. Losing years are normal for this rule. It is an edge in a backtest, not a guarantee.
usage: python trend_bot.py [--once]"""
import sysutil  # noqa: F401
import argparse
import datetime as dt
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

import bot
import carry_bot as cb
import research24 as R

ACCOUNTS = ("T1", "T2")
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


def signals(now):
    """Target weights per account from finished daily candles, the same universe rule as the backtest."""
    today = int(dt.datetime(now.year, now.month, now.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    syms = [s["symbol"] for s in get("exchangeInfo")["symbols"] if s["quoteAsset"] == "USDT" and s["status"] == "TRADING" and s["baseAsset"] not in R.SKIP
            and (s["baseAsset"] in R.KEEP or not R.LEV.match(s["baseAsset"]))]

    def one(s):
        k = [x for x in get("klines", symbol=s, interval="1d", limit=201) if x[0] < today]
        return s, [float(x[4]) for x in k], [float(x[7]) for x in k]
    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, syms) if len(r[1]) >= 200]
    c = {s: k for s, k, _ in rows}
    top = sorted(rows, key=lambda r: -np.median(r[2][-90:]))[:R.TOP]
    return {"T1": {s: target(k) / len(top) for s, k, _ in top}, "T2": {"BTCUSDT": target(c["BTCUSDT"])}}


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
            if n == "T1" and s.get("week"):
                cb.log("exit", symbol="T1", side=1, why="week", price=None, ret=eq / a["week_eq"] - 1, equity=eq)
            a["week_eq"] = eq
            if not a.get("killed"):
                rebalance(a, w[n], p)
        s["week"] = wk
        cb.log("enter", symbol="T1", side=1, weights=w)
    p = px({x for a in s["acc"].values() for x in a["qty"]})
    for n, a in s["acc"].items():
        eq = equity(a, p)
        a["peak"] = max(a["peak"], eq)
        if eq < a["peak"] * (1 - KILL_DD) and not a.get("killed"):
            rebalance(a, {}, p)
            a["killed"] = True
            cb.log("kill", account=n, equity=equity(a, p) if n == "T1" else None)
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
    s = json.load(open(cb.STATE)) if os.path.exists(cb.STATE) else {
        "acc": {n: {"cash": e0, "qty": {}, "peak": e0, "eq": e0, "week_eq": e0, "weights": {}} for n in ACCOUNTS}}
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
        cb.log("tick", equity=s["acc"]["T1"]["eq"], accounts=acc)
        print(dt.datetime.now(dt.timezone.utc).strftime("%F %T"), s.get("week"), json.dumps(acc), flush=True)
        if a.once:
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
