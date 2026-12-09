"""Real-time price follower (demo/testnet or paper ONLY; live is refused).
The idea the user asked for: LONG - buy when the price is rising, sell right away when it starts to fall;
SHORT - mirror image (sell when it is falling, buy back right away when it bounces). The bot sizes the position itself.

  python follower.py --mode testnet     # Binance futures testnet, fake money (keys as for bot.py)
  python follower.py --mode paper       # no orders at all, only the simulation

Mechanics (every POLL seconds, prices from the ticker):
  entry LONG  : price is >= UP above the lowest price of the last WINDOW seconds AND above the price MOM seconds ago
  entry SHORT : price is >= UP below the highest price of the last WINDOW seconds AND below the price MOM seconds ago
  exit        : trailing - price gave back TRAIL from the best price since entry (long: falls, short: bounces);
                plus an exchange-side hard stop SL (works if the bot dies) and a time limit HOLD.
  size        : risk based - lose at most RISK of equity at the hard stop, never above position_frac*leverage of equity.
Costs (fee+slippage per side) are charged in the accounting. IMPORTANT: round trip costs ~0.18%, while the entry/exit
distances are of the same order, so after costs this has NO proven edge - the demo exists to measure it honestly.
Risk limits of bot.py stay in force: daily loss limit, kill switch (max drawdown), max positions, leverage <= MAX_LEVERAGE."""
import sysutil  # noqa: F401
import argparse
import json
import os
import signal
import threading
import time
from collections import deque

import bot
from bot import MAX_LEVERAGE, cancel_orders, exchange_position_size, make_exchange, runtime_cfg, tsym
from config import Config

STATE = "follow_state.json"
LOG = "follow_events.jsonl"
POLL = 10          # seconds between price checks
WINDOW = 300       # seconds of history for the swing low/high
MOM = 30           # seconds: price must already be moving in the trade direction
UP = 0.0025        # entry: this far off the window extreme (0.25%)
TRAIL = 0.0012     # exit: this much given back from the best price (0.12%)
SL = 0.006         # hard stop on the exchange (0.6%)
HOLD = 1800        # max seconds in a trade
COOLDOWN = 60      # seconds after an exit before the same symbol may enter again
RISK = 0.0025      # max equity loss at the hard stop (0.25%)


def log(kind, **kw):
    with open(LOG, "a") as f:
        f.write(json.dumps({"t": int(time.time() * 1000), "kind": kind, **kw}) + "\n")


def load_state(cfg):
    if not os.path.exists(STATE):
        return {"equity": cfg.start_equity, "peak": cfg.start_equity, "day": 0, "day_start": cfg.start_equity,
                "halted": False, "positions": {}, "cool": {}, "skip": {}}
    try:
        return json.load(open(STATE))
    except Exception as e:   # a corrupt file must NOT silently reset equity/peak/kill switch
        raise SystemExit(f"{STATE} is unreadable ({e}); refusing to start with a fresh state")


def save_state(s):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f)
    os.replace(tmp, STATE)   # atomic: a kill during the write cannot leave a half-written file


def entry_side(hist, now, price):
    """hist: iterable of (t, price). +1 buy / -1 sell-short / 0 nothing. Pure function (tested)."""
    h = [(t, p) for t, p in hist if now - t <= WINDOW]
    if len(h) < 5 or now - h[0][0] < WINDOW * 0.5:
        return 0   # not enough history yet
    lo, hi = min(p for _, p in h), max(p for _, p in h)
    ref = next((p for t, p in reversed(h) if now - t >= MOM), None)
    if ref is None:
        return 0
    if price >= lo * (1 + UP) and price > ref:
        return 1
    if price <= hi * (1 - UP) and price < ref:
        return -1
    return 0


def exit_reason(p, price, now):
    """p: position dict with side, entry, best, ts. Updates p['best']. Pure apart from that."""
    side = p["side"]
    p["best"] = max(p["best"], price) if side > 0 else min(p["best"], price)
    giveback = (p["best"] - price) / p["best"] if side > 0 else (price - p["best"]) / p["best"]
    if (price - p["entry"]) * side <= -SL * p["entry"]:
        return "SL"
    if giveback >= TRAIL:
        return "trail"
    if now - p["ts"] >= HOLD:
        return "timeout"
    return None


def size_frac(cfg):
    """Notional as a share of equity: risk-based, capped by position_frac*leverage."""
    return min(RISK / SL, cfg.position_frac * cfg.leverage)


def fill_price(order, default):
    try:
        return float(order.get("average") or default)
    except (TypeError, ValueError):
        return default


def open_pos(cfg, ex, sym, side, price, s, now):
    frac = size_frac(cfg)
    qty = s["equity"] * frac / price
    entry = price
    if ex is not None:
        f = tsym(cfg, sym)
        qty = float(ex.amount_to_precision(f, qty))
        mn = (ex.markets.get(f, {}).get("limits", {}).get("cost", {}) or {}).get("min") or 0
        if qty <= 0 or qty * price < mn:
            s.setdefault("skip", {})[sym] = f"below min notional {mn}: need {mn:.0f}, have {qty * price:.1f}"
            raise ValueError(s["skip"][sym])
        try:
            ex.set_margin_mode("isolated", f)
        except Exception:
            pass
        ex.set_leverage(int(max(1, cfg.leverage)), f)
        o = ex.create_market_order(f, "buy" if side > 0 else "sell", qty)
        entry = fill_price(o, price)
        # record the position IMMEDIATELY: if the stop below fails we must still know about it
        s["positions"][sym] = {"side": side, "entry": entry, "best": entry, "qty": qty, "frac": frac, "ts": now}
        try:
            ex.create_order(f, "stop_market", "sell" if side > 0 else "buy", qty, None,
                            {"stopPrice": float(ex.price_to_precision(f, entry * (1 - SL * side))), "reduceOnly": True})
        except Exception:
            ex.create_market_order(f, "sell" if side > 0 else "buy", qty, params={"reduceOnly": True})  # no stop -> no position
            s["positions"].pop(sym, None)
            s["cool"][sym] = now
            raise
    else:
        s["positions"][sym] = {"side": side, "entry": entry, "best": entry, "qty": qty, "frac": frac, "ts": now}
    print(f"ENTER {'LONG' if side > 0 else 'SHORT'} {sym} qty={qty:.6f} @ {entry} frac={frac:.2f}", flush=True)
    log("enter", symbol=sym, side=side, price=entry, qty=qty, frac=frac, equity=s["equity"])


def close_pos(cfg, ex, sym, p, price, why, s, now):
    if ex is not None and why != "SL-ex":
        f = tsym(cfg, sym)
        try:
            o = ex.create_market_order(f, "sell" if p["side"] > 0 else "buy", p["qty"], params={"reduceOnly": True})
            price = fill_price(o, price)
        except Exception:
            if exchange_position_size(ex, cfg, sym) != 0:   # really still open: keep it (and its stop), retry next cycle
                raise
            why, price = "SL-ex", p["entry"] * (1 - SL * p["side"])   # already gone: the exchange stop fired first
        try:
            cancel_orders(ex, f)   # only AFTER the position is closed
        except Exception:
            pass
    cost = cfg.futures_fee + cfg.slippage
    r = p["side"] * (price / p["entry"] - 1) - 2 * cost
    r = max(r, -1.0 / max(cfg.leverage, 1.0))
    s["equity"] *= 1 + p["frac"] * r
    s["peak"] = max(s["peak"], s["equity"])
    s["positions"].pop(sym, None)
    s["cool"][sym] = now
    print(f"EXIT {sym} {why} ret={r*100:.3f}% equity={s['equity']:.2f}", flush=True)
    log("exit", symbol=sym, side=p["side"], why=why.replace("-ex", ""), ret=r, price=price, equity=s["equity"])


def reconcile(cfg, ex, syms, s):
    """At start: the exchange is the truth. Unknown open positions are flattened, vanished ones are dropped."""
    if ex is None:
        return
    for sym in syms:
        f = tsym(cfg, sym)
        size = exchange_position_size(ex, cfg, sym)
        if size is None:
            continue
        if size > 0 and sym not in s["positions"]:
            try:
                pos = ex.fetch_positions([f])
                side = next(p.get("side") for p in pos if abs(float(p.get("contracts") or 0)) > 0)
                ex.create_market_order(f, "sell" if side == "long" else "buy", size, params={"reduceOnly": True})
                cancel_orders(ex, f)
                print("RECONCILE: flattened orphan", sym, size, flush=True)
                log("orphan", symbol=sym, size=size)
            except Exception as e:
                print("RECONCILE failed", sym, e, flush=True)
        elif size == 0 and sym in s["positions"]:
            s["positions"].pop(sym)
            print("RECONCILE: dropped vanished", sym, flush=True)
            log("vanished", symbol=sym)


def prices(feed, syms):
    t = feed.fetch_tickers([tsym_feed(feed, x) for x in syms])
    return {x: float(t[tsym_feed(feed, x)]["last"]) for x in syms if tsym_feed(feed, x) in t and t[tsym_feed(feed, x)].get("last")}


def tsym_feed(feed, sym):
    return sym + ":USDT" if getattr(feed, "id", "") == "binanceusdm" else sym


def run(mode="paper", stop=None):
    if mode == "live":
        raise SystemExit("follower.py: live is not allowed (no proven edge, see header)")
    cfg = runtime_cfg()
    ex = make_exchange(cfg, mode)
    feed = bot.data_exchange()   # signals on REAL mainnet prices (testnet books are thin/odd); testnet only fills orders
    syms = list(cfg.symbols)
    hist = {x: deque(maxlen=WINDOW // POLL * 3) for x in syms}
    s = load_state(cfg)
    if ex is not None:
        try:
            ex.set_position_mode(False)   # one-way mode: reduceOnly stops need it
        except Exception:
            pass
        reconcile(cfg, ex, syms, s)
    print("follower:", mode, "symbols:", syms, "leverage:", cfg.leverage, flush=True)
    while not (stop and stop.is_set()):
        t0 = time.time()
        try:
            now = time.time()
            day = int(now // 86400)
            if s["day"] != day:
                s["day"], s["day_start"] = day, s["equity"]
            if s["equity"] < s["peak"] * (1 - cfg.max_drawdown) and not s["halted"]:
                s["halted"] = True
                print("KILL SWITCH: max drawdown hit, trading halted", flush=True)
            day_ok = s["equity"] > s["day_start"] * (1 - cfg.daily_loss_limit)
            px = prices(feed, syms)
            for sym, price in px.items():
                try:
                    hist[sym].append((now, price))
                    p = s["positions"].get(sym)
                    if p:
                        if ex is not None and exchange_position_size(ex, cfg, sym) == 0:   # exchange-side stop fired
                            close_pos(cfg, ex, sym, p, p["entry"] * (1 - SL * p["side"]), "SL-ex", s, now)
                            continue
                        why = exit_reason(p, price, now)
                        if why:
                            close_pos(cfg, ex, sym, p, price, why, s, now)
                        continue
                    if s["halted"] or not day_ok or len(s["positions"]) >= cfg.max_positions:
                        continue
                    if sym in s.get("skip", {}) or now - s["cool"].get(sym, 0) < COOLDOWN:
                        continue
                    side = entry_side(list(hist[sym])[:-1], now, price)
                    if side:
                        try:
                            open_pos(cfg, ex, sym, side, price, s, now)
                        except Exception as e:
                            s["cool"][sym] = now   # do not hammer the exchange every 10 s
                            print(sym, "order error:", e, flush=True)
                            log("order_error", symbol=sym, side=side, err=str(e)[:200])
                except Exception as e:   # one symbol must not stop the others
                    print(sym, "error:", e, flush=True)
            if int(now // 60) != s.get("tick_min"):   # one tick row per minute
                s["tick_min"] = int(now // 60)
                log("tick", equity=s["equity"], open=len(s["positions"]))
            save_state(s)
        except Exception as e:
            print("error:", e, flush=True)
        while time.time() - t0 < POLL and not (stop and stop.is_set()):
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "testnet", "live"], default="paper")
    a = ap.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())   # the workflow's `timeout` sends SIGTERM: finish the write, then leave
    run(a.mode, stop)


if __name__ == "__main__":
    main()
