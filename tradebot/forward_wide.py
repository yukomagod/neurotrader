"""Forward check of round 9 (criterion set before running): train on data up to the archive cutoff, replay the newest DAILY bars on the 8 majors.
CONFIRM wide pool only if its return > 0 AND >= the 8-symbol pool's, at thr 0.65, x2. (Only a few days: weak evidence, a sanity check.)"""
import sysutil  # noqa: F401
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd
import forward_replay as FR
from backtest import simulate
from features import make_features_ext, make_labels
from model import pooled_model
import research9_data as D

cfg = FR.cfg
raw = D.load_raw()
last = pd.to_datetime(raw["BTC/USDT"].index[-1], unit="ms").date()
days = [last + timedelta(days=k) for k in range(1, 40) if last + timedelta(days=k) < datetime.now(timezone.utc).date()]
ext = {}
for s, d in raw.items():
    parts = [d.reset_index()] + [x for x in (FR.daily(s.replace("/", ""), dd) for dd in days) if x is not None]
    ext[s] = pd.concat(parts).drop_duplicates("ts").set_index("ts").sort_index()
idx = None
for d in ext.values():
    idx = d.index if idx is None else idx.intersection(d.index)
ext = {s: d.loc[idx] for s, d in ext.items()}
n0 = int((idx <= raw["BTC/USDT"].index[-1]).sum()); n = len(idx)
print("symbols", len(ext), "new bars", n - n0, flush=True)
F = {s: make_features_ext(d, ext["BTC/USDT"]) for s, d in ext.items()}
Y = {s: make_labels(d, cfg.horizon, cfg.label_margin) for s, d in ext.items()}
MAJ = list(FR.Config().symbols)
c = replace(cfg, threshold=0.65)
for name, pool in (("8 majors", MAJ), ("wide", list(ext))):
    Xs, ys = [], []
    for s in pool:
        lo, hi = n0 - 6000, n0 - cfg.horizon - 1
        m = F[s].iloc[lo:hi].notna().all(axis=1) & (Y[s].iloc[lo:hi] >= 0)
        Xs.append(F[s].iloc[lo:hi][m]); ys.append(Y[s].iloc[lo:hi][m])
    mdl = pooled_model().fit(pd.concat(Xs).values, pd.concat(ys).values)
    rets, tr = [], []
    for s in MAJ:
        Xt = F[s].iloc[n0:]; ok = Xt.notna().all(axis=1)
        p = pd.Series(0.0, index=Xt.index); p[ok] = mdl.predict_proba(Xt[ok].values)[:, 1]
        curve, t = simulate(ext[s].iloc[n0:], p, c); rets.append(curve.iloc[-1] - 1); tr.append(t)
    allt = np.concatenate(tr)
    print(f"{name:9s} ret/pair {np.mean(rets)*100:6.2f}%  trades {len(allt):3d}  avg {allt.mean()*100 if len(allt) else 0:6.3f}%  win {np.mean(allt>0)*100 if len(allt) else 0:4.1f}%")
