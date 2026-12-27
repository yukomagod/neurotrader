"""Forward (paper) test report from events.jsonl. No keys, no network.
  python paper_report.py                  # paper trades actually taken by the bot
  python paper_report.py --data DIR       # also re-score every logged signal at several thresholds with the
                                          # production rule (SL/TP/timeout, costs) on candles in DIR (<SYM>_1h.csv)
Judge only after >=2-3 months and >=100 trades; a handful of trades proves nothing."""
import argparse
import json
import os

import numpy as np
import pandas as pd

from config import Config
from features import make_labels_rule


def load(path="events.jsonl"):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def trades_report(ev):
    ex = [e for e in ev if e["kind"] == "exit"]
    if not ex:
        print("paper trades: none yet")
        return
    r = np.array([e["ret"] for e in ex])
    eq = [e["equity"] for e in ex]
    peak = np.maximum.accumulate(eq)
    sd = r.std(ddof=1) if len(r) > 1 else 0
    t = r.mean() / (sd / np.sqrt(len(r))) if sd > 0 else 0
    print(f"paper trades {len(r)}  avg {r.mean()*100:.3f}%  win {np.mean(r>0)*100:.1f}%  t {t:.2f}  "
          f"equity {eq[-1]:.2f}  maxDD {((np.array(eq)/peak-1).min())*100:.2f}%")


def summary_dict(ev):
    """Machine-readable summary for the dashboard card (published by the cloud demo-bot)."""
    ex = [e for e in ev if e["kind"] == "exit"]
    tk = [e for e in ev if e.get("equity") is not None]
    sig = [e for e in ev if e["kind"] == "signal"]
    d = {"updated": int(__import__("time").time() * 1000), "trades": len(ex), "signals": len(sig),
         "equity": tk[-1]["equity"] if tk else None, "last_tick": tk[-1]["t"] if tk else None,
         "pos": tk[-1].get("pos") if tk else None,
         "accounts": tk[-1].get("accounts") if tk else None,
         "entries": sum(1 for e in ev if e["kind"] == "enter"),
         "max_p": max([max(e.get("pl", 0), e.get("ps", 0)) for e in sig] or [None]) if sig and any("pl" in e for e in sig) else None,
         "signals_ge_055": sum(1 for e in sig if max(e.get("pl", 0), e.get("ps", 0)) >= 0.55),
         "last_exits": [{k: e.get(k) for k in ("t", "symbol", "why", "price", "ret")} for e in ex[-10:]]}
    if ex:
        r = np.array([e["ret"] for e in ex])
        eq = np.array([e["equity"] for e in ex])
        sd = r.std(ddof=1) if len(r) > 1 else 0
        d.update(avg_ret=float(r.mean()), win=float(np.mean(r > 0)), max_dd=float((eq / np.maximum.accumulate(eq) - 1).min()),
                 t_stat=float(r.mean() / (sd / np.sqrt(len(r)))) if sd > 0 else 0.0)
    return d


def signals_report(ev, data):
    cfg = Config()
    cost = cfg.futures_fee + cfg.slippage
    sig = pd.DataFrame([e for e in ev if e["kind"] == "signal"])
    if sig.empty:
        print("no signals logged")
        return
    for thr in (0.55, 0.60, 0.65, 0.70):
        out = []
        for sym, g in sig[sig.p >= thr].groupby("symbol"):
            p = f"{data}/{sym.replace('/', '_')}_1h.csv"
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p, index_col=0)
            y = make_labels_rule(d, cfg.horizon, cfg.stop_loss, cfg.take_profit, cost, 1, cfg.funding_8h)
            out += [int(y.get(b, -1)) for b in g.bar]
        out = [v for v in out if v >= 0]
        print(f"thr {thr:.2f}: scored {len(out)} signals, profitable {np.mean(out)*100 if out else 0:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--events", default="events.jsonl")
    ap.add_argument("--json", action="store_true", help="print a JSON summary (for the dashboard) and exit")
    a = ap.parse_args()
    ev = load(a.events)
    if a.json:
        print(json.dumps(summary_dict(ev)))
        raise SystemExit
    trades_report(ev)
    if a.data:
        signals_report(ev, a.data)
