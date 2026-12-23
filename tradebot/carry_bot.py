"""Demo (PAPER ONLY, no orders): delta-neutral funding carry = long spot + short perpetual on ONE coin, income = funding paid every 8h.
Round 14 (research14.py) is the only structurally positive result: ~2-5 %/yr on BTC/ETH, up to ~12 %/yr on alts, BELOW the pre-registered 5 % bar,
real results worse (basis, exchange risk, margin). It is NOT growth: on 100 $ that is a few dollars per YEAR. Funding rates come from the futures
testnet (the only live futures endpoint reachable here), so they are only indicative. Live is refused. Risk: capital split 50/50 (1x short leg),
position never opened if the rate is not above the round-trip cost recovered within ~10 days."""
import sysutil  # noqa: F401
import argparse
import json
import os
import time

import bot

STATE, LOG = "carry_state.json", "carry_events.jsonl"
MIN_RATE = 0.00008      # per 8h (~8.8 %/yr): below this we stay in cash
SWITCH_GAP = 0.00040    # switch only if another coin pays this much more per 8h: a switch costs ~0.14% of capital, the extra income is gap/2 per 8h -> payback at the threshold = 7 settlements (~2.3 days) IF the gap persists
RT_COST = 0.0014        # round trip on the invested capital: spot 0.1%x2 + perp 0.04%x2 on half each ~ 0.14% of capital
SETTLE_HOURS = (0, 8, 16)


def log(kind, **kw):
    with open(LOG, "a") as f:
        f.write(json.dumps({"t": int(time.time() * 1000), "kind": kind, **kw}) + "\n")


def choose(rates, cur):
    """rates: {symbol: rate per 8h}. Returns the coin to hold (None = cash). Pure function (tested)."""
    if not rates:
        return cur
    best = max(rates, key=rates.get)
    if cur is None or cur not in rates:
        return best if rates[best] >= MIN_RATE else None
    if rates[cur] < 0 and rates[best] < MIN_RATE:      # leave to cash only when funding is NEGATIVE (leaving costs ~0.07%)
        return None
    return best if rates[best] - rates[cur] >= SWITCH_GAP and rates[best] >= MIN_RATE else cur


def settle(equity, rate):
    """One 8h funding settlement for capital split 50/50: the short leg notional is equity/2."""
    return equity + equity * 0.5 * rate


def load(cfg):
    if not os.path.exists(STATE):
        return {"equity": cfg.start_equity, "hold": None, "last_settle": -1}
    try:
        return json.load(open(STATE))
    except Exception as e:
        raise SystemExit(f"{STATE} is unreadable ({e})")


def save(s):
    json.dump(s, open(STATE + ".tmp", "w"))
    os.replace(STATE + ".tmp", STATE)


def get_rates(ex, cfg):
    out = {}
    for sym in cfg.symbols:
        try:
            out[sym] = float(ex.fetch_funding_rate(bot.tsym(cfg, sym)).get("fundingRate") or 0)
        except Exception:
            pass
    return out


def run(stop_after=None):
    cfg = bot.runtime_cfg()
    ex = bot.make_exchange(cfg, "testnet")
    s = load(cfg)
    t0 = time.time()
    print(f"carry demo (paper) start equity {s['equity']:.4f} hold={s['hold']}", flush=True)
    while stop_after is None or time.time() - t0 < stop_after:
        now = time.gmtime()
        slot = int(time.time() // 28800)          # 8h slot index
        first = s["last_settle"] == -1       # first start: pick a coin at once, no funding accrued yet
        if (now.tm_hour in SETTLE_HOURS or first) and slot != s["last_settle"]:
            rates = get_rates(ex, cfg)
            if s["hold"] and s["hold"] in rates and not first:
                before = s["equity"]
                s["equity"] = settle(s["equity"], rates[s["hold"]])
                log("exit", symbol=s["hold"], side=-1, why="funding", ret=s["equity"] / before - 1, equity=s["equity"])
            new = choose(rates, s["hold"])
            if new != s["hold"]:
                cost = RT_COST / 2 * (1 if s["hold"] else 0) + RT_COST / 2 * (1 if new else 0)
                s["equity"] *= 1 - cost
                log("switch", old=s["hold"], new=new, rates=rates, equity=s["equity"])
                s["hold"] = new
            s["last_settle"] = slot
            save(s)
            print(f"settle hold={s['hold']} equity={s['equity']:.4f}", flush=True)
        log("tick", equity=s["equity"], hold=s["hold"])
        save(s)
        time.sleep(600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="testnet")
    ap.add_argument("--seconds", type=int, default=None)
    a = ap.parse_args()
    if a.mode == "live":
        raise SystemExit("carry_bot: live is refused (paper-only demo)")
    run(a.seconds)


if __name__ == "__main__":
    main()
