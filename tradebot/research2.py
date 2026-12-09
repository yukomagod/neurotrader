"""Second research round: short side, extra features, outcome labels, ensemble.  usage:
  python research2.py search      # walk-forward every variant, select thresholds on DEV only, print DEV and HOLDOUT
  python research2.py validate    # re-run the dev-selected variants on coins never used (AVAX..UNI)
Selection uses DEV (first 70% of out-of-sample) only. HOLDOUT (last 30%) is printed, never selected on.
Every (variant, threshold) evaluated is counted and written to research_logs/ (multiple-comparisons bookkeeping)."""
import sysutil  # noqa: F401
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

import research as R
from backtest import simulate
from config import Config
from features import (breadth_features, load_funding, make_features_v2, make_labels, make_labels_down,
                      make_labels_rule)
from model import ensemble_model, pooled_model

CFG = replace(Config(), timeframe="1h", horizon=6, label_margin=0.01, stop_loss=0.02, take_profit=0.04,
              leverage=2.0, market="futures", fee=Config().futures_fee)
TW, STEP = 6000, 500
TAG = os.environ.get("NT_TAG", "")
THRS = (0.55, 0.60, 0.65, 0.70)
MIN_DEV_TRADES = 100

# name: (side, feature groups, label, model)
VARIANTS = {
    "L0_base":        ("long", (), "fixed", "hgb"),
    "L1_fund":        ("long", ("fund",), "fixed", "hgb"),
    "L2_vimb":        ("long", ("vimb",), "fixed", "hgb"),
    "L3_cross":       ("long", ("cross",), "fixed", "hgb"),
    "L4_allfeat":     ("long", ("fund", "vimb", "cross"), "fixed", "hgb"),
    "L5_rulelabel":   ("long", (), "rule", "hgb"),
    "L6_allrule":     ("long", ("fund", "vimb", "cross"), "rule", "hgb"),
    "L7_ens":         ("long", (), "fixed", "ens"),
    "L8_allens":      ("long", ("fund", "vimb", "cross"), "fixed", "ens"),
    "S0_base":        ("short", (), "fixed", "hgb"),
    "S1_allfeat":     ("short", ("fund", "vimb", "cross"), "fixed", "hgb"),
    "S2_rulelabel":   ("short", (), "rule", "hgb"),
    "S3_ens":         ("short", (), "fixed", "ens"),
    "S4_allens":      ("short", ("fund", "vimb", "cross"), "fixed", "ens"),
}


def load_all(syms, tf="1h"):
    R.SYMS = list(syms)
    dfs = R.load(tf)
    fund = {s: load_funding(f"{R.DATA}/{s.replace('/', '_')}_funding.csv") for s in syms}
    return dfs, fund


def build(dfs, fund, side, groups, label):
    btc = dfs["BTC/USDT"]
    br = breadth_features(dfs) if "cross" in groups else None
    F = {s: make_features_v2(d, btc, groups, fund[s], br) for s, d in dfs.items()}
    cost = CFG.fee + CFG.slippage
    Y = {}
    for s, d in dfs.items():
        if label == "fixed":
            Y[s] = make_labels(d, CFG.horizon, CFG.label_margin) if side == "long" else make_labels_down(d, CFG.horizon, CFG.label_margin)
        else:
            Y[s] = make_labels_rule(d, CFG.horizon, CFG.stop_loss, CFG.take_profit, cost,
                                    1 if side == "long" else -1, CFG.funding_8h)
    return F, Y


def _fit_block(dfs_syms, F, Y, mdl_name, s0, n, stride, fast_bins):
    """Train on the purged window ending at s0 and predict the next STEP bars. Independent of every other block."""
    Xs, ys = [], []
    for s in dfs_syms:
        # label at bar i needs bars up to i+horizon+1: drop the last horizon+1 rows of the window (no leakage)
        lo, hi = s0 - TW, s0 - CFG.horizon - 1
        X, y = F[s].iloc[lo:hi], Y[s].iloc[lo:hi]
        m = X.notna().all(axis=1) & (y >= 0)
        Xs.append(X[m]); ys.append(y[m])
    X, y = pd.concat(Xs), pd.concat(ys)
    if y.nunique() < 2:
        return s0, None
    if stride > 1:  # screening mode: neighbouring hourly rows are near-duplicates
        X, y = X.iloc[::stride], y.iloc[::stride]
    mdl = ensemble_model() if mdl_name == "ens" else pooled_model()
    if fast_bins and mdl_name != "ens":
        mdl.set_params(max_bins=63)
    mdl.fit(X.values, y.values)
    e = min(s0 + STEP, n)
    out = {}
    for s in dfs_syms:
        Xt = F[s].iloc[s0:e]
        ok = Xt.notna().all(axis=1)
        arr = np.zeros(e - s0)
        if ok.any():
            arr[ok.values] = mdl.predict_proba(Xt[ok].values)[:, 1]
        out[s] = arr
    return s0, out


def walk(dfs, F, Y, mdl_name, n_jobs=None, stride=1, fast_bins=False):
    """Walk-forward probabilities. n_jobs>1 runs the (independent) blocks in parallel processes: identical results.
    stride>1 / fast_bins=True is an APPROXIMATE screening mode (different numbers; confirm finalists with defaults)."""
    from joblib import Parallel, delayed
    n_jobs = n_jobs or int(os.environ.get("NT_JOBS", os.cpu_count() or 1))
    n = len(next(iter(dfs.values())))
    syms = list(dfs)
    os.environ["OMP_NUM_THREADS"] = "1"   # one math thread per worker; the cores are used by the workers instead
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_block)(syms, F, Y, mdl_name, s0, n, stride, fast_bins)
                                  for s0 in range(TW, n, STEP))
    P = {s: pd.Series(0.0, index=d.index) for s, d in dfs.items()}
    for s0, out in res:
        if out is None:
            continue
        for s, arr in out.items():
            P[s].iloc[s0:s0 + len(arr)] = arr
    return P


def evaluate(dfs, Pl, Ps, cfg, a, b, thr_s=None):
    rets, dds, trs = [], [], []
    for s in dfs:
        d = dfs[s].iloc[a:b]
        pl = Pl[s].iloc[a:b] if Pl is not None else pd.Series(0.0, index=d.index)
        ps = Ps[s].iloc[a:b] if Ps is not None else None
        curve, t = simulate(d, pl, cfg, proba_short=ps, thr_short=thr_s)
        rets.append(curve.iloc[-1] - 1)
        dds.append((curve / curve.cummax() - 1).min())
        trs.append(t)
    allt = np.concatenate(trs)
    sd = allt.std(ddof=1) if len(allt) > 1 else 0.0
    return {"ret": float(np.mean(rets)) * 100, "pos_syms": int(sum(r > 0 for r in rets)), "dd": float(min(dds)) * 100,
            "n": int(len(allt)), "avg": float(allt.mean()) * 100 if len(allt) else 0.0,
            "win": float((allt > 0).mean()) * 100 if len(allt) else 0.0,
            "t": float(allt.mean() / (sd / np.sqrt(len(allt)))) if sd > 0 else 0.0}


def splits(n):
    dev_end = TW + int((n - TW) * 0.7)
    return TW, dev_end, n


def pick_thr(dfs, P, side, n):
    """Choose threshold on DEV only. Returns (thr or None, rows)."""
    a, de, b = splits(n)
    rows, best = [], None
    for thr in THRS:
        cfg = replace(CFG, threshold=thr)
        kw = dict(Pl=P, Ps=None) if side == "long" else dict(Pl=None, Ps=P)
        dv = evaluate(dfs, cfg=cfg, a=a, b=de, thr_s=thr, **kw)
        ho = evaluate(dfs, cfg=cfg, a=de, b=b, thr_s=thr, **kw)
        rows.append({"thr": thr, "dev": dv, "hold": ho})
        ok = dv["n"] >= MIN_DEV_TRADES and dv["avg"] > 0
        if ok and (best is None or dv["ret"] > best[1]):
            best = (thr, dv["ret"])
    return (best[0] if best else None), rows


def fmt(m):
    return f"ret {m['ret']:6.2f}% dd {m['dd']:6.2f}% n {m['n']:4d} avg {m['avg']:6.3f}% win {m['win']:4.1f}% pos {m['pos_syms']} t {m['t']:5.2f}"


def search():
    dfs, fund = load_all(CFG.symbols)
    n = len(dfs["BTC/USDT"])
    a, de, b = splits(n)
    print(f"bars {n}, dev {a}:{de} ({de-a}), holdout {de}:{b} ({b-de})", flush=True)
    out, Pall, chosen = {}, {}, {}
    for name, (side, groups, label, mdl) in VARIANTS.items():
        F, Y = build(dfs, fund, side, groups, label)
        P = walk(dfs, F, Y, mdl)
        Pall[name] = P
        thr, rows = pick_thr(dfs, P, side, n)
        out[name] = {"side": side, "groups": groups, "label": label, "model": mdl, "chosen_thr": thr, "rows": rows}
        chosen[name] = thr
        print(f"\n== {name} ({side}, {groups}, {label}, {mdl}) chosen thr on DEV: {thr}", flush=True)
        for r in rows:
            mark = "*" if r["thr"] == thr else " "
            print(f" {mark}thr {r['thr']:.2f} DEV  {fmt(r['dev'])}\n         HOLD {fmt(r['hold'])}", flush=True)
    # long+short combination of the DEV-best long and DEV-best short (selection on dev only)
    def dev_score(nm):
        t = chosen[nm]
        if t is None:
            return -1e9
        r = [x for x in out[nm]["rows"] if x["thr"] == t][0]
        return r["dev"]["ret"]
    bl = max([k for k in VARIANTS if k.startswith("L")], key=dev_score)
    bs = max([k for k in VARIANTS if k.startswith("S")], key=dev_score)
    combo = {"long": bl, "short": bs}
    if chosen[bl] and chosen[bs]:
        cfg = replace(CFG, threshold=chosen[bl])
        dv = evaluate(dfs, Pall[bl], Pall[bs], cfg, a, de, thr_s=chosen[bs])
        ho = evaluate(dfs, Pall[bl], Pall[bs], cfg, de, b, thr_s=chosen[bs])
        combo.update({"thr_l": chosen[bl], "thr_s": chosen[bs], "dev": dv, "hold": ho})
        print(f"\n== COMBO long {bl}@{chosen[bl]} + short {bs}@{chosen[bs]}\n  DEV  {fmt(dv)}\n  HOLD {fmt(ho)}")
    n_var = len(VARIANTS)
    print(f"\nvariants tried: {n_var} model configs x {len(THRS)} thresholds = {n_var*len(THRS)} (+1 combo)")
    json.dump({"variants": out, "combo": combo, "n_model_variants": n_var, "n_evals": n_var * len(THRS) + 1},
              open(f"research_logs/research2_search{TAG}.json", "w"), indent=1, default=float)
    pd.to_pickle(Pall, f"{R.DATA}/research2_P.pkl")


def regime():
    """Per-quarter (2190 bars) out-of-sample result of the production baseline (L0 @ 0.65) and buy&hold of the universe.
    Diagnostic of regime dependence only; nothing is selected from it."""
    dfs, _ = load_all(CFG.symbols)
    P = pd.read_pickle(f"{R.DATA}/research2_P.pkl")["L0_base"]
    n = len(dfs["BTC/USDT"])
    cfg = replace(CFG, threshold=0.65)
    rows = []
    for a in range(TW, n - 1000, 2190):
        b = min(a + 2190, n)
        m = evaluate(dfs, P, None, cfg, a, b)
        bh = float(np.mean([d["close"].iloc[b - 1] / d["close"].iloc[a] - 1 for d in dfs.values()])) * 100
        rows.append({"from": str(pd.to_datetime(dfs["BTC/USDT"].index[a], unit="ms").date()), "ret": m["ret"], "n": m["n"],
                     "avg": m["avg"], "buy_hold": bh})
        print(f"{rows[-1]['from']}  strat {m['ret']:6.2f}%  trades {m['n']:4d}  avg/trade {m['avg']:6.3f}%  buy&hold {bh:7.2f}%")
    json.dump(rows, open(f"research_logs/regime{TAG}.json", "w"), indent=1)


NEW = ["AVAX/USDT", "DOT/USDT", "LTC/USDT", "TRX/USDT", "ATOM/USDT", "NEAR/USDT", "UNI/USDT"]


def validate():
    """Re-run the variants whose thresholds were chosen on DEV on a universe of coins never used for selection
    (BTC kept as market context). Thresholds are NOT re-tuned. Reports full out-of-sample and both halves."""
    sel = json.load(open(f"research_logs/research2_search{TAG}.json"))
    syms = ["BTC/USDT"] + NEW
    dfs, fund = load_all(syms)
    n = len(dfs["BTC/USDT"])
    mid = TW + (n - TW) // 2
    res, Pu = {}, {}
    for name, v in sel["variants"].items():
        thr, diag = v["chosen_thr"], ""
        if thr is None:  # nothing passed the dev criteria: still show the dev-best threshold, flagged as NOT selected
            cand = [r for r in v["rows"] if r["dev"]["n"] >= 30]
            if not cand:
                continue
            thr, diag = max(cand, key=lambda r: r["dev"]["ret"])["thr"], " (diag, not selected)"
        F, Y = build(dfs, fund, v["side"], tuple(v["groups"]), v["label"])
        P = walk(dfs, F, Y, v["model"])
        Pu[name] = P
        cfg = replace(CFG, threshold=thr)
        kw = dict(Pl=P, Ps=None) if v["side"] == "long" else dict(Pl=None, Ps=P)
        r = {k: evaluate(dfs, cfg=cfg, a=a, b=b, thr_s=thr, **kw) for k, (a, b) in
             {"all": (TW, n), "h1": (TW, mid), "h2": (mid, n)}.items()}
        res[name] = {"thr": thr, "selected": not diag, **r}
        print(f"{name:14s}{diag} thr {thr:.2f} ALL {fmt(r['all'])} | H1 {r['h1']['ret']:6.2f} H2 {r['h2']['ret']:6.2f}", flush=True)
    c = sel["combo"]
    if "thr_l" in c and c["long"] in Pu and c["short"] in Pu:  # only when the combo was formed from dev-selected legs
        cfg = replace(CFG, threshold=c["thr_l"])
        r = {k: evaluate(dfs, Pu[c["long"]], Pu[c["short"]], cfg, a, b, thr_s=c["thr_s"]) for k, (a, b) in
             {"all": (TW, n), "h1": (TW, mid), "h2": (mid, n)}.items()}
        res["COMBO"] = r
        print(f"COMBO {c['long']}+{c['short']} ALL {fmt(r['all'])} | H1 {r['h1']['ret']:6.2f} H2 {r['h2']['ret']:6.2f}")
    json.dump({"symbols": syms, "results": res}, open(f"research_logs/research2_validate{TAG}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    {"search": search, "validate": validate, "regime": regime}[sys.argv[1] if len(sys.argv) > 1 else "search"]()
