"""PRE-REGISTERED round 9: train on a WIDE pool, trade only the 8 production symbols. One comparison.
Pool A (control) = 8 majors. Pool B = 8 majors + AVAX DOT LTC TRX ATOM NEAR UNI (data_cache/old) + ETC XLM FIL AAVE ALGO SAND MANA APT ARB OP INJ SUI BCH EGLD
(data_cache/fresh), common index (~2023-05..2026-11). Both: HGB production params (no recency, no self-pause), thr 0.65, x2, TW 6000, OOS from bar 6000.
Evaluation ONLY on the 8 majors. dev = first 70% of OOS, holdout = last 30%.
ACCEPT B only if: dev ret >= A dev ret AND holdout ret >= A holdout ret AND holdout ret > 0 AND >= 4 of 6 equal OOS slices positive.
usage: python research9.py"""
import sysutil  # noqa: F401
import json, os
import numpy as np, pandas as pd
from dataclasses import replace
import research2 as X, research4 as Z, research as R
from features import make_labels

os.environ["OMP_NUM_THREADS"] = "1"
MAJ = list(X.CFG.symbols)
OLD = ["AVAX", "DOT", "LTC", "TRX", "ATOM", "NEAR", "UNI"]
FRESH = ["ETC", "XLM", "FIL", "AAVE", "ALGO", "SAND", "MANA", "APT", "ARB", "OP", "INJ", "SUI", "BCH", "EGLD"]
def rd(d, s): return pd.read_csv(f"data_cache/{d}/{s.replace('/', '_')}_1h.csv", index_col=0)
raw = {s: rd("old", s) for s in MAJ}
raw.update({f"{c}/USDT": rd("old", f"{c}/USDT") for c in OLD})
raw.update({f"{c}/USDT": rd("fresh", f"{c}/USDT") for c in FRESH})
idx = None
for d in raw.values():
    idx = d.index if idx is None else idx.intersection(d.index)
dfs = {s: d.loc[idx] for s, d in raw.items()}
n = len(idx); a, b = 6000, n; de = a + int((b - a) * 0.7)
print("symbols", len(dfs), "bars", n, "from", pd.to_datetime(idx[0], unit="ms").date(), flush=True)
F = {s: R.make_features_ext(d, dfs["BTC/USDT"]) for s, d in dfs.items()}
Y = {s: make_labels(d, X.CFG.horizon, X.CFG.label_margin) for s, d in dfs.items()}
c = replace(X.CFG, threshold=0.65)
edges = np.linspace(a, b, 7).astype(int)
out = {}
for name, pool in (("A_8majors", MAJ), ("B_wide", list(dfs))):
    sub = {s: dfs[s] for s in pool}
    P = Z.walk(sub, {s: F[s] for s in pool}, {s: Y[s] for s in pool}, "hgb", 6000, 0, a)
    maj = {s: sub[s] for s in MAJ}; Pm = {s: P[s] for s in MAJ}
    out[name] = {"dev": X.evaluate(maj, Pm, None, c, a, de), "hold": X.evaluate(maj, Pm, None, c, de, b),
                 "slices": [X.evaluate(maj, Pm, None, c, edges[i], edges[i + 1])["ret"] for i in range(6)]}
    print(f"{name:10s} DEV {X.fmt(out[name]['dev'])}\n{'':10s} HOLD {X.fmt(out[name]['hold'])}\n{'':10s} slices {[round(x, 2) for x in out[name]['slices']]}", flush=True)
A, B = out["A_8majors"], out["B_wide"]
ok = B["dev"]["ret"] >= A["dev"]["ret"] and B["hold"]["ret"] >= A["hold"]["ret"] and B["hold"]["ret"] > 0 and sum(r > 0 for r in B["slices"]) >= 4
out["accept_B"] = bool(ok); print("ACCEPT B" if ok else "reject B")
json.dump(out, open("research_logs/research9.json", "w"), indent=1, default=float)
