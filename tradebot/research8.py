"""PRE-REGISTERED round 8: NEW coins never used anywhere (data_cache/fresh: BTC + ETC XLM FIL AAVE ALGO SAND MANA APT ARB OP INJ SUI SHIB BCH EGLD,
whichever have data). Pooled walk-forward, thr 0.65, x2, OOS from bar 12000 of the common index. Compare:
 control  = original production (no recency weighting, no self-pause)
 accepted = recency half-life 2000 + self-pause K=20 (what the bot runs now)
ACCEPT the accepted config as confirmed only if: whole-OOS return > 0 AND avg trade > 0 AND return >= control's AND maxDD not deeper than control's by >1pp.
No tuning. usage: NT_DATA=data_cache/fresh python research8.py"""
import sysutil  # noqa: F401
import glob, json, os
from dataclasses import replace
import research as R, research2 as X, research4 as Z
from features import make_labels

os.environ["OMP_NUM_THREADS"] = "1"
syms = ["BTC/USDT"] + [f.split("/")[-1].replace("_USDT_1h.csv", "") + "/USDT" for f in sorted(glob.glob("data_cache/fresh/*_1h.csv"))
                       if "BTC_" not in f]
R.SYMS = syms
dfs = R.load("1h")
n = len(dfs["BTC/USDT"]); F = R.feats(dfs)
Y = {s: make_labels(d, X.CFG.horizon, X.CFG.label_margin) for s, d in dfs.items()}
a, b = 12000, n; mid = a + (b - a) // 2
print("symbols", len(dfs), "bars", n, flush=True)
out = {}
for name, half, k in (("control", 0, 0), ("accepted", 2000, 20)):
    P = Z.walk(dfs, F, Y, "hgb", 6000, half, a)
    c = replace(X.CFG, threshold=0.65, selfpause_k=k)
    out[name] = {"all": X.evaluate(dfs, P, None, c, a, b), "h1": X.evaluate(dfs, P, None, c, a, mid), "h2": X.evaluate(dfs, P, None, c, mid, b)}
    print(f"{name:9s} ALL {X.fmt(out[name]['all'])}\n{'':9s} H1 {out[name]['h1']['ret']:.2f}  H2 {out[name]['h2']['ret']:.2f}", flush=True)
A, C = out["accepted"]["all"], out["control"]["all"]
ok = A["ret"] > 0 and A["avg"] > 0 and A["ret"] >= C["ret"] and A["dd"] >= C["dd"] - 1.0
out["confirmed"] = bool(ok); print("CONFIRMED" if ok else "NOT CONFIRMED")
json.dump(out, open("research_logs/research8.json", "w"), indent=1, default=float)
