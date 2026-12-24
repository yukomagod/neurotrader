"""Demo (PAPER, no orders, no keys used): coin-collateralised quarterly carry on BTC, variant K1 of round 23 (research23.py), on REAL Binance prices.
Hold BTC, post it as margin, short the same USD notional of the COIN-M quarterly future, keep to delivery, then roll. Price moves cancel out; the income
is the premium of the future over spot, known at entry. Backtest, net per year: 7.7% (2020-22), 8.8% (2023-24), 4.85% (2025-26): positive every year but
BELOW the pre-registered 5% bar in the last sample. The premium is much thinner now, so expect ~2%/year at today's level. NOT a way to multiply money.
Prices come from data.binance.vision daily files, so the demo is up to ~1 day behind. Fractional contracts are assumed (the real BTC contract is 100$).
usage: python quarterly_bot.py [--once]"""
import sysutil  # noqa: F401
import argparse
import copy
import datetime as dt
import io
import time
import zipfile

import requests

import bot
import carry_bot as cb

COIN = "BTC"
SPOT, SHORT, DELIV = 0.0012, 0.0008, 0.00015   # the costs of research23.py
WAIT_DAYS = 3                                  # how long to wait for a missing futures file before skipping that day
MIN_DAYS = 14                                  # do not open a contract this close to delivery


class NotReady(Exception):
    """The futures file of the day is not published yet (it appears ~4 h after the spot file)."""


def last_friday(y, m):
    d = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - 4) % 7)


def next_expiry(day, min_days):
    ex = [last_friday(y, m) for y in (day.year, day.year + 1) for m in (3, 6, 9, 12)]
    return next(e for e in ex if (e - day).days >= min_days)


def value(p, spot, fut):
    """Mark to market of the hedged position (inverse 1x short + coin). At delivery fut == spot, so it is eq * F0 / S0 at ANY price."""
    return p["eq"] * p["f0"] / p["s0"] * spot / fut


def step(s, day, px):
    """One day of the strategy. px(expiry) -> (spot, future) at the same moment of `day` or None. Returns the events to log. Pure (tested)."""
    ev, p = [], s.get("pos")
    if p and day >= dt.date.fromisoformat(p["exp"]):
        before = p["eq"]
        s["equity"], s["pos"], s["coin"] = value(p, 1, 1) * (1 - DELIV), None, True      # delivered; the coin itself is still held
        ev.append(("exit", {"symbol": p["symbol"], "side": -1, "why": "delivery", "price": None, "ret": s["equity"] / before - 1, "equity": s["equity"]}))
        p = None
    if p:
        q = px(dt.date.fromisoformat(p["exp"]))
        if q:
            s["equity"] = value(p, *q)
        return ev
    exp = next_expiry(day, MIN_DAYS)
    q = px(exp)
    if not q:
        return ev
    prem = q[1] / q[0] - 1
    if prem > SHORT + DELIV + (0 if s.get("coin") else 2 * SPOT):      # the locked premium must pay for its own costs
        eq = s["equity"] * (1 - SHORT - (0 if s.get("coin") else SPOT))
        s.update(equity=eq, coin=True, pos={"symbol": f"{COIN}USD_{exp:%y%m%d}", "exp": str(exp), "eq": eq, "s0": q[0], "f0": q[1], "opened": str(day)})
        ev.append(("enter", {"symbol": s["pos"]["symbol"], "side": -1, "price": q[1], "spot": q[0], "premium": prem, "equity": eq}))
    elif s.get("coin"):                                                # nothing to earn: back to dollars instead of holding naked BTC
        s.update(equity=s["equity"] * (1 - SPOT), coin=False)
        ev.append(("sell_coin", {"premium": prem, "equity": s["equity"]}))
    return ev


def bars(path):
    r = requests.get(f"https://data.binance.vision/data/{path}.zip", timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    out = {}
    for line in z.read(z.namelist()[0]).decode().split():
        c = line.split(",")
        if c[0].isdigit():
            t = int(c[0])
            out[t if t < 10**14 else t // 1000] = float(c[4])
    return out


def quotes(day, wait=False):
    """px() for step(): the last hour of `day` that both markets have (on a delivery day too: the next contract keeps trading)."""
    spot = bars(f"spot/daily/klines/{COIN}USDT/1h/{COIN}USDT-1h-{day}")
    if not spot:
        return None

    def px(exp):
        sym = f"{COIN}USD_{exp:%y%m%d}"
        fut = bars(f"futures/cm/daily/klines/{sym}/1h/{sym}-1h-{day}")
        if fut is None and wait:
            raise NotReady(sym)
        both = sorted(set(spot) & set(fut or {}))
        return (spot[both[-1]], fut[both[-1]]) if both else None
    return px


def advance(s, today):
    """Process every finished day that has data and was not processed yet (catches up after an outage)."""
    d = dt.date.fromisoformat(s["day"]) + dt.timedelta(days=1) if s.get("day") else today - dt.timedelta(days=2)
    while d < today:
        px = quotes(d, wait=(today - d).days <= WAIT_DAYS)
        if px is None:
            return                      # the daily file is not published yet
        new = copy.deepcopy(s)          # step() may stop half-way (delivered, next contract not published): keep the old state then
        try:
            events = step(new, d, px)
        except NotReady:
            return
        s.clear()
        s.update(new)
        for kind, kw in events:
            cb.log(kind, **kw)
            print(d, kind, kw, flush=True)
        s["day"] = str(d)
        cb.save(s)
        d += dt.timedelta(days=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="paper")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.mode == "live":
        raise SystemExit("quarterly_bot: live is refused (paper-only demo)")
    cb.STATE, cb.LOG = "quarterly_state.json", "quarterly_events.jsonl"
    s = cb.load(bot.runtime_cfg())
    while True:
        try:
            advance(s, dt.datetime.now(dt.timezone.utc).date())
        except requests.RequestException as e:
            print("data error, retry next hour:", str(e)[:120], flush=True)
        cb.log("tick", equity=s["equity"], pos=s.get("pos"), day=s.get("day"))
        print("day", s.get("day"), "equity", round(s["equity"], 4), "pos", s.get("pos"), flush=True)
        if a.once:
            return
        time.sleep(3600)


if __name__ == "__main__":
    main()
