"""Multi-symbol trading loop (long-only). Modes: paper (default, no keys), testnet, live.
Markets: futures (USDT-M perpetual, isolated margin, auto leverage from backtest, exchange-side SL/TP) or spot.
Trades only symbols that passed the walk-forward backtest (unless --all in paper/testnet).
Live needs: --mode live, BOT_CONFIRM_LIVE=YES (or LIVE confirmed in dashboard), passed symbols in backtest_result.json."""
import sysutil  # noqa: F401
import argparse
import json
import os
import time
from dataclasses import replace

import ccxt

from config import Config
from data import fetch_ohlcv
from model import fit_pooled, predict_pooled

STATE = "bot_state.json"
LOG = "events.jsonl"
MAX_LEVERAGE = 3.0   # hard cap in code, whatever the backtest says


def log(kind, **kw):
    with open(LOG, "a") as f:
        f.write(json.dumps({"t": int(time.time() * 1000), "kind": kind, **kw}) + "\n")


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    e = Config().start_equity
    return {"equity": e, "peak": e, "positions": {}, "day": None, "day_start": e, "halted": False}


def save_state(s):
    json.dump(s, open(STATE, "w"))


def load_keys():
    """Env vars win; else keys.json saved from the dashboard (kept next to the app, never printed)."""
    k, sec = os.getenv("BINANCE_API_KEY"), os.getenv("BINANCE_API_SECRET")
    if not (k and sec) and os.path.exists("keys.json"):
        d = json.load(open("keys.json"))
        k, sec = d.get("apiKey"), d.get("secret")
    return k, sec


def runtime_cfg():
    """Config + leverage chosen by the backtest (capped) + futures costs."""
    cfg = Config()
    lev = 1.0
    try:
        lev = float(json.load(open("backtest_result.json")).get("leverage", 1.0))
    except Exception:
        pass
    if cfg.market == "futures":
        cfg = replace(cfg, leverage=max(1.0, min(lev, MAX_LEVERAGE)), fee=cfg.futures_fee)
    else:
        cfg = replace(cfg, leverage=1.0)
    return cfg


def data_exchange():
    """Public spot candles. NT_DATA_HOST=data-api.binance.vision switches to Binance's public market-data mirror
    (api.binance.com is geo-blocked in some regions, e.g. cloud servers: HTTP 451)."""
    opts = {"enableRateLimit": True}
    host = os.getenv("NT_DATA_HOST")
    px = (os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")) if os.getenv("NT_USE_PROXY") else None
    if host:
        opts["options"] = {"fetchCurrencies": False, "defaultType": "spot", "fetchMarkets": ["spot"]}
        if px:
            opts["httpsProxy"] = px
            if os.path.exists("/root/.ccr/ca-bundle.crt"):
                opts["verify"] = "/root/.ccr/ca-bundle.crt"
    ex = ccxt.binance(opts)
    if host:
        for k, v in list(ex.urls["api"].items()):
            if isinstance(v, str) and v.startswith("https://api.binance.com"):
                ex.urls["api"][k] = v.replace("https://api.binance.com", "https://" + host, 1)
    return ex


def make_exchange(cfg, mode):
    """Trading exchange (None for paper). Market data always comes from public spot (see data_exchange)."""
    if mode == "paper":
        return None
    k, sec = load_keys()
    if not (k and sec):
        raise SystemExit("no API keys: save them in the dashboard or set BINANCE_API_KEY/SECRET")
    cls = ccxt.binanceusdm if cfg.market == "futures" else getattr(ccxt, cfg.exchange)
    opts = {"enableRateLimit": True, "apiKey": k, "secret": sec, "options": {"fetchCurrencies": False}}
    px = (os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")) if os.getenv("NT_USE_PROXY") else None
    if px:  # only inside the cloud sandbox: NT_USE_PROXY=1
        opts["httpsProxy"] = px
        if os.path.exists("/root/.ccr/ca-bundle.crt"):
            opts["verify"] = "/root/.ccr/ca-bundle.crt"
    ex = cls(opts)
    if mode == "testnet":
        if cfg.market == "futures":
            # new ccxt versions refuse set_sandbox_mode() for futures (Binance retired it) -> point the fapi endpoints at the old testnet by hand
            for name, url in list(ex.urls["api"].items()):
                if name.startswith("fapi") and "binance.com/" in url:
                    ex.urls["api"][name] = "https://testnet.binancefuture.com/" + url.split("binance.com/", 1)[1]
        else:
            ex.set_sandbox_mode(True)
    ex.load_markets()
    return ex


def tsym(cfg, sym):
    return sym + ":USDT" if cfg.market == "futures" else sym


def passed_symbols():
    try:
        return list(json.load(open("backtest_result.json")).get("passed_symbols", []))
    except FileNotFoundError:
        return []


def gate_live():
    if os.getenv("BOT_CONFIRM_LIVE") != "YES" and not os.path.exists("live_confirmed.flag"):
        raise SystemExit("live: set BOT_CONFIRM_LIVE=YES (or confirm LIVE in the dashboard)")
    if not passed_symbols():
        raise SystemExit("live blocked: no symbol passed backtest (run backtest.py)")


def cancel_orders(ex, f):
    """Cancel plain AND conditional (stop/take-profit) orders: cancel_all_orders alone leaves the conditional ones on Binance futures."""
    for params in ({}, {"trigger": True}):
        try:
            ex.cancel_all_orders(f, params=params)
        except Exception:
            pass


def exchange_position_size(ex, cfg, sym):
    try:
        pos = ex.fetch_positions([tsym(cfg, sym)])
        return sum(abs(float(p.get("contracts") or 0)) for p in pos)
    except Exception:
        return None  # unknown -> do not assume closed


def close_position(cfg, ex, mode, sym, p, price, why, s):
    cost = cfg.fee + cfg.slippage
    lev = p.get("lev", 1.0)
    virt = p.get("virt", False)
    if ex is not None and not virt and why not in ("SL-ex", "TP-ex"):
        try:
            cancel_orders(ex, tsym(cfg, sym))
        except Exception:
            pass
        params = {"reduceOnly": True} if cfg.market == "futures" else {}
        ex.create_market_sell_order(tsym(cfg, sym), p["qty"], params)
    r = price * (1 - cost) / (p["entry"] * (1 + cost)) - 1
    held_h = (time.time() * 1000 - p["ts"]) / 3_600_000
    r -= cfg.funding_8h * held_h / 8 if cfg.market == "futures" else 0.0
    r = max(r, -1.0 / lev)  # isolated margin: loss capped at the margin
    k = cfg.selfpause_k
    if k:  # self-monitor journal: real AND virtual trades
        s["recent"] = (s.get("recent", []) + [r])[-k:]
    if virt:
        s["positions"].pop(sym, None)
        log("vexit", symbol=sym, why=why, ret=r)
        return
    s["equity"] *= 1 + cfg.position_frac * lev * r
    s["peak"] = max(s["peak"], s["equity"])
    s["positions"].pop(sym, None)
    print(f"EXIT {sym} {why} ret={r*100:.2f}% (x{lev:g}) equity={s['equity']:.2f}", flush=True)
    log("exit", symbol=sym, why=why.replace("-ex", ""), ret=r * lev, price=price, equity=s["equity"])


def mark_bar(s, key, sym, bar):
    """True the first time `bar` is seen for (key, sym); the memory lives in the saved state, so restarts do not repeat it."""
    d = s.setdefault(key, {})
    if d.get(sym, 0) >= bar:
        return False
    d[sym] = bar
    return True


def is_paused(cfg, s):
    k, r = cfg.selfpause_k, s.get("recent", [])
    return bool(k and len(r) >= k and sum(r) / len(r) < 0)


def open_position(cfg, ex, mode, sym, price, pr, last_ts, s):
    lev = cfg.leverage
    virt = is_paused(cfg, s)
    if virt:
        ex = None  # self-monitor pause: track the signal virtually, no orders
    margin = s["equity"] * cfg.position_frac
    qty = margin * lev / price
    sl = price * (1 - min(cfg.stop_loss, 1 / lev - 0.005 if lev > 1 else 9))
    tp = price * (1 + cfg.take_profit)
    if ex is not None:
        f = tsym(cfg, sym)
        qty = float(ex.amount_to_precision(f, qty))
        if cfg.market == "futures":
            try:
                ex.set_margin_mode("isolated", f)
            except Exception:
                pass  # already isolated
            ex.set_leverage(int(lev), f)
        ex.create_market_buy_order(f, qty)
        if cfg.market == "futures":  # protection lives on the exchange, works if the bot dies
            for typ, px in (("stop_market", sl), ("take_profit_market", tp)):
                ex.create_order(f, typ, "sell", qty, None,
                                {"stopPrice": float(ex.price_to_precision(f, px)), "reduceOnly": True})
    s.setdefault("entered", {})[sym] = int(last_ts)   # no re-entry on the same signal bar after an intra-bar stop-out
    s["positions"][sym] = {"entry": price, "qty": qty, "ts": int(last_ts), "lev": lev, "sl": sl, "tp": tp, "virt": virt}
    print(f"ENTER {sym} x{lev:g} qty={qty:.6f} @ {price} p={pr:.3f}", flush=True)
    log("enter", symbol=sym, price=price, qty=qty, p=pr, lev=lev, equity=s["equity"])


def manage_symbol(cfg, dex, ex, mode, sym, mdl, btc, s, allow_entry):
    df = fetch_ohlcv(cfg, bars=300, ex=dex, symbol=sym).iloc[:-1]  # drop unfinished candle
    btc = btc.reindex(df.index).ffill()
    last = df.iloc[-1]
    price = float(last["close"])
    if mode == "testnet" and ex is not None:  # testnet prices differ from the real market: trade/stop on the exchange's own price
        price = float(ex.fetch_ticker(tsym(cfg, sym))["last"])
    p = s["positions"].get(sym)
    if p:
        if ex is not None and cfg.market == "futures" and not p.get("virt"):
            size = exchange_position_size(ex, cfg, sym)
            if size == 0:  # closed by exchange-side SL/TP
                try:
                    cancel_orders(ex, tsym(cfg, sym))
                except Exception:
                    pass
                hit_tp = price >= p["entry"]
                close_position(cfg, ex, mode, sym, p, p["tp"] if hit_tp else p["sl"],
                               "TP-ex" if hit_tp else "SL-ex", s)
                return price
        held = int((last.name - p["ts"]) // (dex.parse_timeframe(cfg.timeframe) * 1000))
        why = None
        if price <= p["sl"]:
            why = "SL"
        elif price >= p["tp"]:
            why = "TP"
        elif held >= cfg.horizon:
            why = "timeout"
        if why:
            close_position(cfg, ex, mode, sym, p, price, why, s)
        return price
    if mdl is None:
        return price
    pr = float(predict_pooled(mdl, df, btc).iloc[-1])
    if mark_bar(s, "logged", sym, int(last.name)):  # forward-test journal: one row per symbol per closed bar (survives restarts)
        log("signal", symbol=sym, bar=int(last.name), p=pr, close=price, allowed=bool(allow_entry))
    if not allow_entry:
        return price
    if pr >= cfg.threshold and int(last.name) > s.get("entered", {}).get(sym, 0):  # one trade per signal bar, as in the backtest
        open_position(cfg, ex, mode, sym, price, pr, last.name, s)
    return price


def step(cfg, dex, ex, mode, mdl, syms, s):
    now_day = int(time.time() // 86400)
    if s["day"] != now_day:
        s["day"], s["day_start"] = now_day, s["equity"]
    if s["equity"] < s["peak"] * (1 - cfg.max_drawdown) and not s["halted"]:
        s["halted"] = True
        print("KILL SWITCH: max drawdown hit, trading halted", flush=True)
    day_ok = s["equity"] > s["day_start"] * (1 - cfg.daily_loss_limit)
    btc = fetch_ohlcv(cfg, bars=300, ex=dex, symbol="BTC/USDT").iloc[:-1]
    for sym in list(set(syms) | set(s["positions"])):
        allow = (not s["halted"]) and day_ok and len(s["positions"]) < cfg.max_positions
        try:
            manage_symbol(cfg, dex, ex, mode, sym, mdl, btc, s, allow)
        except Exception as e:  # one bad symbol (e.g. min notional) must not stop the rest
            print(sym, "error:", e, flush=True)
    log("tick", equity=s["equity"], open=len(s["positions"]))


def run_bot(mode="paper", use_all=False, stop=None):
    """stop: optional threading.Event to end the loop (used by the exe launcher)."""
    cfg = runtime_cfg()
    if mode == "live":
        gate_live()
    syms = list(cfg.symbols) if (use_all and mode != "live") else passed_symbols()
    if not syms:
        raise SystemExit("no symbols passed backtest; run backtest.py or use --all (paper/testnet only)")
    print("market:", cfg.market, "leverage:", cfg.leverage, "symbols:", syms, flush=True)
    ex = make_exchange(cfg, mode)
    dex = data_exchange()  # public market data, no keys
    s = load_state()
    mdl, trained = None, 0
    while not (stop and stop.is_set()):
        try:
            if mdl is None or time.time() - trained > 86400:
                dfs = {x: fetch_ohlcv(cfg, bars=cfg.pooled_window, ex=dex, symbol=x)
                       for x in set(syms) | {"BTC/USDT"}}
                idx = None
                for d in dfs.values():
                    idx = d.index if idx is None else idx.intersection(d.index)
                mdl = fit_pooled({x: d.loc[idx] for x, d in dfs.items()}, cfg)
                trained = time.time()
            s["halted"] = s["halted"] or load_state()["halted"]  # UI kill button
            if mdl is not None:
                step(cfg, dex, ex, mode, mdl, syms, s)
                save_state(s)
        except Exception as e:
            print("error:", e, flush=True)
        for _ in range(60):
            if stop and stop.is_set():
                break
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "testnet", "live"], default="paper")
    ap.add_argument("--all", action="store_true", help="paper/testnet: trade all symbols, ignore backtest whitelist")
    a = ap.parse_args()
    run_bot(a.mode, a.all)


if __name__ == "__main__":
    main()
