"""Demo trader (testnet/paper ONLY): FADE a sharp 5-minute move (round 18, research18.py) on a real-time websocket quote stream.
Price jumped >= +1.5% in 5 minutes -> SHORT; dropped >= -1.5% -> LONG; hold 60 minutes then close; exchange-side hard stop 1.5%.
Same risk limits/safety as follower.py (daily loss limit, kill switch, leverage cap, max positions; live refused).
HONEST STATUS: on 24 months of data the rule is +4 bp per trade after REALISTIC costs but t < 1 (not significant) and slightly negative after the
conservative 0.18% cost. The demo is the forward test: pre-registered verdict after >= 100 closed trades: edge only if net at 0.11% costs > 0, t > 2."""
import sysutil  # noqa: F401
import argparse
import signal
import threading
import time

import follower as fo
from bot import exchange_position_size

M, LOOKBACK, HOLD, SLF, COOLDOWN = 0.015, 300, 3600, 0.015, 3600
STATE, LOG = "fade_state.json", "fade_events.jsonl"


def decide(hist, now, mid):
    """+1 buy / -1 sell. hist: (t, price) samples. Pure function (tested)."""
    ref = next((p for t, p in reversed(hist) if now - t >= LOOKBACK), None)
    if ref is None or now - hist[0][0] < LOOKBACK:
        return 0
    m = mid / ref - 1
    return -1 if m >= M else (1 if m <= -M else 0)


def on_quote(cfg, ex, sym, bid, ask, now, s, hist, ctl):
    try:
        day_ok = fo.house(cfg, s, ctl, now)
        mid = (bid + ask) / 2
        h = hist[sym]
        if not h or now - h[-1][0] >= 1.0:
            h.append((now, mid))
        p = s["positions"].get(sym)
        if p:
            if ex is not None and now - ctl["chk"].get(sym, 0) >= 5:
                ctl["chk"][sym] = now
                if exchange_position_size(ex, cfg, sym) == 0:
                    fo.close_pos(cfg, ex, sym, p, p["entry"] * (1 - SLF * p["side"]), "SL-ex", s, now)
                    return
            px = bid if p["side"] > 0 else ask
            why = "SL" if (px - p["entry"]) * p["side"] <= -SLF * p["entry"] else ("timeout" if now - p["ts"] >= HOLD else None)
            if why:
                fo.close_pos(cfg, ex, sym, p, px, why, s, now)
            return
        if s["halted"] or not day_ok or len(s["positions"]) >= cfg.max_positions:
            return
        if sym in s.get("skip", {}) or now - s["cool"].get(sym, 0) < COOLDOWN:
            return
        side = decide(list(h)[:-1], now, mid)
        if side:
            try:
                fo.open_pos(cfg, ex, sym, side, ask if side > 0 else bid, s, now)
            except Exception as e:
                s["cool"][sym] = now
                print(sym, "order error:", e, flush=True)
                fo.log("order_error", symbol=sym, side=side, err=str(e)[:200])
    except Exception as e:
        print(sym, "error:", e, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "testnet", "live"], default="paper")
    ap.add_argument("--poll", action="store_true")
    a = ap.parse_args()
    fo.STATE, fo.LOG, fo.SL = STATE, LOG, SLF   # follower's open/close use these module settings
    fo.on_quote = on_quote                       # reuse follower's websocket/polling/reconcile machinery with this decision rule
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    fo.run(a.mode, stop, use_ws=not a.poll)


if __name__ == "__main__":
    main()
