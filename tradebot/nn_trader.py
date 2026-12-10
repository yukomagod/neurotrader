"""Neural-network demo trader (testnet / paper ONLY; live is refused).
Every start it TRAINS two small neural networks (MLP 64-32: P(long pays) and P(short pays)) on the last ~6 months of real 1-minute Binance candles
(same features/labels as research16.py), then every 30 minutes per coin it reads the latest 1-minute candles, asks the networks, and trades:
  LONG if P(long) >= THR (and larger than P(short)), SHORT if P(short) >= THR; hold 30 minutes, then close; exchange-side hard stop; risk limits of
  follower.py/bot.py (daily loss limit, kill switch, leverage cap, max positions) stay in force.
HONEST STATUS: in the walk-forward test (research16, RESEARCH.md section 25) this network lost after costs in both periods (about -11..-17 bp per
trade). It is a working demo of a neural trader, not a proven profitable one."""
import sysutil  # noqa: F401
import argparse
import signal
import threading
import time

import numpy as np
import pandas as pd
import requests
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import bot
import follower as fo
import fetch_vision as fv
import research16 as r16
from bot import make_exchange, runtime_cfg, tsym

THR = float(__import__("os").getenv("NT_THR", "0.55"))   # 0.55 was one of the 3 pre-registered thresholds of research16; at 0.60 the network almost never trades in calm markets
TRAIN_MONTHS = 6
STATE, LOG = "nn_state.json", "nn_events.jsonl"
HOST = __import__("os").getenv("NT_DATA_HOST", "data-api.binance.vision")


def train(syms):
    """Download ~7 months of 1m candles and fit the two networks on rows sampled every 10 min."""
    raw = {}
    for s in syms:
        parts = [r16.klines_v(s.replace("/", ""), ym) for ym in fv.months(TRAIN_MONTHS + 1)]
        raw[s] = pd.concat([p for p in parts if p is not None]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    common = raw["BTC/USDT"].ts
    for s in syms:
        common = common[common.isin(raw[s].ts)]
    raw = {s: d[d.ts.isin(common)].reset_index(drop=True) for s, d in raw.items()}
    F = {s: r16.features(d, raw["BTC/USDT"].close) for s, d in raw.items()}
    cols = [c for c in F["BTC/USDT"].columns if c not in ("ret_fwd", "ts")]
    X, yl, ys = [], [], []
    for f in F.values():
        m = (np.arange(len(f)) % r16.TRAIN_STEP == 0) & f.ret_fwd.notna() & f[cols].notna().all(axis=1)
        g = f[m]
        X.append(g[cols]); yl.append(g.ret_fwd > r16.COST); ys.append(g.ret_fwd < -r16.COST)
    X, yl, ys = pd.concat(X), pd.concat(yl), pd.concat(ys)
    mk = lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-3, early_stopping=True, validation_fraction=0.15,
                                                                 n_iter_no_change=5, max_iter=60, random_state=1))
    print(f"trained on {len(X)} rows, {len(syms)} coins", flush=True)
    return mk().fit(X, yl), mk().fit(X, ys), cols


def klines(sym, n=1500):
    r = requests.get(f"https://{HOST}/api/v3/klines", params={"symbol": sym.replace("/", ""), "interval": "1m", "limit": n}, timeout=20)
    r.raise_for_status()
    d = pd.DataFrame(r.json()).iloc[:, [0, 1, 2, 3, 4, 5, 9]].astype(float)
    d.columns = ["ts", "open", "high", "low", "close", "vol", "tb"]
    return d.iloc[:-1].reset_index(drop=True)   # drop the still-open candle


def predict(models, syms):
    ml, ms, cols = models
    raw = {s: klines(s) for s in syms}
    btc = raw["BTC/USDT"].set_index("ts").close
    out = {}
    for s, d in raw.items():
        b = btc.reindex(d.ts).ffill().values
        f = r16.features(d, pd.Series(b, index=d.index))
        row = f[cols].iloc[[-1]]
        if row.isna().any(axis=1).iloc[0]:
            continue
        out[s] = (float(ml.predict_proba(row)[0, 1]), float(ms.predict_proba(row)[0, 1]), float(d.close.iloc[-1]))
    return out


def run(mode="paper", stop=None):
    if mode == "live":
        raise SystemExit("nn_trader.py: live is not allowed (no proven edge, see header)")
    fo.STATE, fo.LOG = STATE, LOG
    cfg = runtime_cfg()
    ex = make_exchange(cfg, mode)
    feed = bot.data_exchange()
    syms = list(cfg.symbols)
    stop = stop or threading.Event()
    s = fo.load_state(cfg)
    ctl = {"chk": {}, "day_ok": True}
    if ex is not None:
        try:
            ex.set_position_mode(False)
        except Exception:
            pass
        fo.reconcile(cfg, ex, syms, s)
    models = train(syms)
    fo.log("trained", coins=len(syms))
    last_dec, last_train = 0, time.time()
    print("nn_trader:", mode, "symbols:", syms, flush=True)
    while not stop.is_set():
        t0 = time.time()
        try:
            now = time.time()
            day_ok = fo.house(cfg, s, ctl, now)
            px = fo.prices(feed, syms)
            for sym, p in list(s["positions"].items()):   # manage open trades: exchange stop / 30 min time exit
                price = px.get(sym)
                if price is None:
                    continue
                try:
                    if ex is not None and now - ctl["chk"].get(sym, 0) >= 5:
                        ctl["chk"][sym] = now
                        if fo.exchange_position_size(ex, cfg, sym) == 0:
                            fo.close_pos(cfg, ex, sym, p, p["entry"] * (1 - fo.SL * p["side"]), "SL-ex", s, now)
                            continue
                    why = "SL" if (price - p["entry"]) * p["side"] <= -fo.SL * p["entry"] else ("timeout" if now - p["ts"] >= r16.H * 60 else None)
                    if why:
                        fo.close_pos(cfg, ex, sym, p, price, why, s, now)
                except Exception as e:
                    print(sym, "error:", e, flush=True)
            minute = int(now // 60)
            if minute % r16.H == 0 and minute != last_dec and now - minute * 60 >= 3:   # decision time: right after a 30-minute boundary
                last_dec = minute
                if now - last_train > 7 * 86400:
                    models, last_train = train(syms), now
                pr = predict(models, syms)
                print("decision", time.strftime("%H:%M", time.gmtime(now)), "max P:", {k: round(max(v[0], v[1]), 3) for k, v in pr.items()}, "thr", THR, flush=True)
                for sym, (pl, ps, close) in pr.items():
                    side = 1 if (pl >= THR and pl >= ps) else (-1 if ps >= THR else 0)
                    fo.log("signal", symbol=sym, pl=pl, ps=ps, close=close, side=side)
                    if (not side or sym in s["positions"] or s["halted"] or not day_ok or len(s["positions"]) >= cfg.max_positions
                            or sym in s.get("skip", {})):
                        continue
                    try:
                        px_now = fo.prices(feed, [sym])[sym]
                        fo.open_pos(cfg, ex, sym, side, px_now, s, now)
                    except Exception as e:
                        s["cool"][sym] = now
                        print(sym, "order error:", e, flush=True)
                        fo.log("order_error", symbol=sym, side=side, err=str(e)[:200])
            fo.save_state(s)
        except Exception as e:
            print("error:", e, flush=True)
        while time.time() - t0 < 5 and not stop.is_set():
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "testnet", "live"], default="paper")
    a = ap.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    run(a.mode, stop)


if __name__ == "__main__":
    main()
