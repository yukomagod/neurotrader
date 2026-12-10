"""Round 16: MODELS that actually learn to trade on 1-minute data, pooled over 8 coins, validated walk-forward:
  (1) a NEURAL NETWORK (MLP 64-32, standardised inputs, early stopping) - PRIMARY, because the user asked for a neural network trader;
  (2) HistGradientBoosting as a second opinion. 2 models x 3 thresholds = 6 variants (non-primary variants need t > 2.8).
PRE-REGISTERED before running (nothing tuned afterwards):
  data     : 8 coins, 24 months of 1m spot candles incl. volume and taker-buy volume (data.binance.vision), cached in data_cache/m1v_*.npz.
  features : returns over 1/5/15/30/60/240 min, realised vol (30, 240 min), bar range, volume vs its 1-day median (5, 30 min),
             taker-buy share (5, 30 min), BTC returns (5/30/60 min), hour of day (sin, cos). All known at the close of minute t.
  labels   : entry at the NEXT open, exit 30 min later at the close. y_long = ret30 > 0.18% (costs), y_short = ret30 < -0.18%. Two classifiers.
  training : walk-forward, expanding no more than 6 months back, retrained every month, 60-min purge gap before the test month;
             rows sampled every 10 min for training. Out-of-sample months 7..24 (18 months): DEV = first 12 OOS months, HOLDOUT = last 6.
  trading  : every 30 minutes per coin (so trades never overlap): take LONG if p_long >= THR (or SHORT if p_short >= THR; the higher wins), hold 30 min.
             THR in {0.55, 0.60, 0.65}; primary = NEURAL NETWORK with THR 0.60. Costs 0.18% per round trip.
  inference: net trade return averaged per calendar day, t over days.
  verdict  : an edge exists only if the PRIMARY has net mean > 0 with t > 2 in BOTH DEV and HOLDOUT and beats random trades in both.
             Otherwise: the model learned nothing that survives costs.
usage: python research16.py   (writes research_logs/research16.json)"""
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fetch_vision as fv

COST, H, THRS, TRAIN_M, TRAIN_STEP, PURGE = 0.0018, 30, (0.55, 0.60, 0.65), 6, 10, 60
MIN = 60_000
rng = np.random.default_rng(16)


def klines_v(s, ym):
    for _ in range(4):
        try:
            r = requests.get(f"{fv.BASE}/spot/monthly/klines/{s}/1m/{s}-1m-{ym}.zip", timeout=90)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            raw = zipfile.ZipFile(io.BytesIO(r.content)).read(zipfile.ZipFile(io.BytesIO(r.content)).namelist()[0])
            d = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 1, 2, 3, 4, 5, 9], names=["ts", "open", "high", "low", "close", "vol", "tb"])
            if d.ts.iloc[0] > 1e14:
                d["ts"] //= 1000
            return d
        except requests.RequestException:
            pass
    raise RuntimeError(f"download failed {s} {ym}")


def load(sym):
    p = f"data_cache/m1v_{sym.replace('/', '')}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return pd.DataFrame({k: z[k] for k in z.files})
    s = sym.replace("/", "")
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda ym: klines_v(s, ym), fv.months(24)))
    df = pd.concat([x for x in parts if x is not None]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    np.savez_compressed(p, **{k: df[k].values for k in df.columns})
    return df


def features(df, btc):
    c = df.close
    f = pd.DataFrame(index=df.index)
    for k in (1, 5, 15, 30, 60, 240):
        f[f"r{k}"] = c / c.shift(k) - 1
    r1 = c.pct_change()
    f["vol30"], f["vol240"] = r1.rolling(30).std(), r1.rolling(240).std()
    f["range"] = (df.high - df.low) / c
    vmed = df.vol.rolling(1440, min_periods=300).median()
    for k in (5, 30):
        f[f"vr{k}"] = df.vol.rolling(k).sum() / (vmed * k + 1e-9)
        f[f"tb{k}"] = df.tb.rolling(k).sum() / (df.vol.rolling(k).sum() + 1e-9)
    for k in (5, 30, 60):
        f[f"btc{k}"] = btc / btc.shift(k) - 1
    hr = pd.to_datetime(df.ts, unit="ms").dt.hour + pd.to_datetime(df.ts, unit="ms").dt.minute / 60
    f["hs"], f["hc"] = np.sin(hr / 24 * 2 * np.pi), np.cos(hr / 24 * 2 * np.pi)
    f["ret_fwd"] = df.close.shift(-1 - H) / df.open.shift(-1) - 1   # entry next open, exit H minutes later
    f["ts"] = df.ts.values
    return f


def stat(x):
    d = pd.DataFrame({"day": x["day"], "net": x["net"]})
    g = d.groupby("day").net.mean()
    sd = g.std(ddof=1)
    return {"n": int(len(d)), "net_bp": round(g.mean() * 1e4, 2), "t": round(g.mean() / (sd / np.sqrt(len(g))), 2) if sd > 0 else 0.0,
            "win": round(float((d.net > 0).mean()), 3)}


def main():
    syms = fv.MAIN
    raw = {s: load(s) for s in syms}
    common = raw["BTC/USDT"].ts
    for s in syms:
        common = common[common.isin(raw[s].ts)]
    raw = {s: d[d.ts.isin(common)].reset_index(drop=True) for s, d in raw.items()}
    btc = raw["BTC/USDT"].close
    F = {s: features(d, btc) for s, d in raw.items()}
    ts0, ts1 = int(common.iloc[0]), int(common.iloc[-1])
    month = 30.44 * 86400_000
    folds = [(ts0 + k * month) for k in range(TRAIN_M, int((ts1 - ts0) // month))]
    cols = [c for c in F["BTC/USDT"].columns if c not in ("ret_fwd", "ts")]
    oos = []
    for i, t_start in enumerate(folds):
        t_end = t_start + month
        tr_lo = t_start - TRAIN_M * month
        Xtr, yl, ys = [], [], []
        for s, f in F.items():
            m = (f.ts >= tr_lo) & (f.ts < t_start - PURGE * MIN) & (np.arange(len(f)) % TRAIN_STEP == 0) & f.ret_fwd.notna() & f[cols].notna().all(axis=1)
            g = f[m]
            Xtr.append(g[cols]); yl.append(g.ret_fwd > COST); ys.append(g.ret_fwd < -COST)
        Xtr = pd.concat(Xtr)
        yl, ys = pd.concat(yl), pd.concat(ys)
        mk = {"hgb": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=1),
              "nn": lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-3, early_stopping=True, validation_fraction=0.15,
                                                                         n_iter_no_change=5, max_iter=60, random_state=1))}
        mods = {k: (f().fit(Xtr, yl), f().fit(Xtr, ys)) for k, f in mk.items()}
        for s, f in F.items():
            m = (f.ts >= t_start) & (f.ts < t_end) & (np.arange(len(f)) % H == 0) & f.ret_fwd.notna() & f[cols].notna().all(axis=1)
            g = f[m]
            if g.empty:
                continue
            row = {"ts": g.ts.values, "ret": g.ret_fwd.values, "fold": i}
            for k, (ml, ms) in mods.items():
                row[f"pl_{k}"], row[f"ps_{k}"] = ml.predict_proba(g[cols])[:, 1], ms.predict_proba(g[cols])[:, 1]
            oos.append(pd.DataFrame(row))
        print(f"fold {i+1}/{len(folds)} done", flush=True)
    o = pd.concat(oos).reset_index(drop=True)
    o["day"] = pd.to_datetime(o.ts, unit="ms").dt.strftime("%Y-%m-%d")
    cut = folds[12]
    res = {"folds": len(folds), "oos_rows": int(len(o)), "cut_ts": int(cut), "thr": {}}
    for k in ("nn", "hgb"):
        for thr in THRS:
            pl, ps = o[f"pl_{k}"], o[f"ps_{k}"]
            o["side"] = np.where((pl >= thr) & (pl >= ps), 1, np.where(ps >= thr, -1, 0))
            t = o[o.side != 0].copy()
            t["net"] = t.side * t.ret - COST
            rnd = o.sample(len(t), random_state=3).copy() if len(t) else t.copy()
            rnd["net"] = rng.choice((-1, 1), len(rnd)) * rnd.ret - COST
            r = {}
            for name, part in (("dev", lambda d: d[d.ts < cut]), ("holdout", lambda d: d[d.ts >= cut])):
                r[name] = {"model": stat(part(t)) if len(part(t)) > 5 else {"n": len(part(t)), "net_bp": None}, "random": stat(part(rnd)) if len(part(rnd)) > 5 else {"n": 0, "net_bp": None}}
            res["thr"][f"{k}_{thr}"] = r
            print(f"{k} THR {thr}: dev {r['dev']['model']} | rand {r['dev']['random']['net_bp']}bp ;; holdout {r['holdout']['model']} | rand {r['holdout']['random']['net_bp']}bp", flush=True)
    os.makedirs("research_logs", exist_ok=True)
    json.dump(res, open("research_logs/research16.json", "w"), indent=1)


if __name__ == "__main__":
    main()
