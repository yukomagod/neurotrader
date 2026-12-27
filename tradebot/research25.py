"""Round 25: RAISING THE RETURN of round 24 without touching its parameters: (1) combine T1 + T2 + N1, (2) scale the whole portfolio to a risk target.
PRE-REGISTERED before running (3 variants). Prices, universe, signals, neural network and costs exactly as in research24.py. Period 2019-01..now (N1 starts there).
CAVEAT: these years were already seen in round 24, so samples A/B/C are NOT untouched; the fresh check is the coins ranked 11-30 (never traded before).
  E1 : weights = (T1 + T2 + N1) / 3, no leverage
  E2 : E1 scaled every week to 25% expected yearly volatility (last 60 days of the CURRENT weights), gross exposure <= 2
  E3 : the same with 40% and gross exposure <= 3 (the hard cap of the project)
  costs   : 0.12% of the traded value; exposure above 100% needs futures: 11% a year on the part above 1 (typical funding 0.01% per 8 h).
  verdict : accepted only if the annual return is above T1's in ALL THREE samples (A 2019-20, B 2021-23, C 2024-now) AND > 5% in each AND Sharpe of the
            whole period >= T1's AND t > 2.6 AND max drawdown better than -40% AND the FRESH version (T1 and N1 on ranks 11-30, no BTC part, same scaling)
            has a positive return in all three samples.
  Also reported, no verdict: block bootstrap (20-day blocks, 5000 years) of one year of each variant: median, chance of a loss, chance to double, chance of -40% on the way.
NOT modelled: liquidation inside a day, exchange risk, taxes.   usage: python research25.py   (writes research_logs/research25.json)"""
import json
import warnings

import numpy as np

import research24 as R

FIN = 0.11
warnings.simplefilter("ignore")


def build():
    """Prices and the weekly weights of every part (also used by research26.py)."""
    c, v, names, day = R.data()
    o = [names.index("BTCUSDT")] + [j for j in range(len(names)) if names[j] != "BTCUSDT"]
    names = [names[j] for j in o]
    c, v, year = c[:, o], v[:, o], day.astype("M8[Y]").astype(int) + 1970
    with np.errstate(all="ignore"):
        lr = np.log(c / R.lag(c, 1))
        win = np.lib.stride_tricks.sliding_window_view(np.vstack([np.full((59, c.shape[1]), np.nan), lr]), 60, axis=0)
        vol = np.maximum(win.std(-1) * 365 ** .5, 0.05)
        score = sum(np.sign(c / R.lag(c, k) - 1) for k in R.LB) / len(R.LB)
    sundays = [i for i in range(200, len(day)) if (day[i].astype(int) + 3) % 7 == 6]
    rk = {}
    for i in sundays:
        ok = np.flatnonzero(~np.isnan(c[i]) & ~np.isnan(c[i - 199]) & ~np.isnan(vol[i]))
        rk[i] = ok[np.argsort(-np.median(v[i - 89:i + 1, ok], 0))][:50]
    pred, ic, _ = R.nn_predictions(c, v, vol, sundays, rk, year)
    ix = lambda s: int(np.searchsorted(day, np.datetime64(s)))
    i0, i1 = ix("2018-12-31"), len(day) - 1
    S = {"A": (i0, ix("2020-12-31")), "B": (ix("2020-12-31"), ix("2023-12-31")), "C": (ix("2023-12-31"), i1)}

    def part(sel, sig):
        w = {}
        for i in sundays:
            js = sel(i)
            w[i] = np.zeros(c.shape[1])
            for j in js:
                w[i][j] = np.nan_to_num(sig(i, j)) * min(1, R.VOL_T / vol[i, j]) / len(js)
        return w
    tr, nn = (lambda i, j: max(score[i, j], 0)), (lambda i, j: float(pred[i, j] > 0))
    T1, N1 = part(lambda i: rk[i][:10], tr), part(lambda i: rk[i][:10], nn)
    T2 = part(lambda i: [0], tr)
    F1, F2 = part(lambda i: rk[i][10:30], tr), part(lambda i: rk[i][10:30], nn)
    mix = lambda *p: {i: sum(q[i] for q in p) / len(p) for i in sundays}
    return dict(c=c, lr=lr, names=names, day=day, year=year, i0=i0, i1=i1, S=S, T1=T1, T2=T2, N1=N1, E=mix(T1, T2, N1), F=mix(F1, F2))


def main():
    b = build()
    c, lr, year, i0, i1, S, T1, T2, N1, E, F = (b[k] for k in ("c", "lr", "year", "i0", "i1", "S", "T1", "T2", "N1", "E", "F"))

    def scaled(w, target, cap):
        out = {}
        for i, x in w.items():
            js = np.flatnonzero(x)
            if len(js) == 0:
                out[i] = x
                continue
            pv = (np.nan_to_num(lr[i - 59:i + 1, js]) @ x[js]).std() * 365 ** .5
            out[i] = x * min(target / max(pv, 1e-6), cap / x.sum())
        return out

    def run(w):
        r, turn = R.simulate(c, w, i0, i1)
        g = np.zeros(i1 - i0)
        cur = 0.0
        for i in range(i0, i1):
            cur = w[i].sum() if i in w else cur
            g[i - i0] = cur
        return r - np.maximum(g - 1, 0) * FIN / 365, turn, g
    P = {"T1": (T1, None), "T2": (T2, None), "N1": (N1, None), "E1": (E, F), "E2": (scaled(E, .25, 2), scaled(F, .25, 2)), "E3": (scaled(E, .40, 3), scaled(F, .40, 3))}
    rng, res, base = np.random.default_rng(0), {}, None
    corr = np.corrcoef([run(x)[0] for x in (T1, T2, N1)])
    print("daily correlation T1-T2 %.2f, T1-N1 %.2f, T2-N1 %.2f" % (corr[0, 1], corr[0, 2], corr[1, 2]))
    d = year[i0 + 1:i1 + 1]
    for n, (w, f) in P.items():
        r, turn, g = run(w)
        a, s = R.stats(r), {k: R.stats(r[x - i0:y - i0]) for k, (x, y) in S.items()}
        by = {int(y): round(float(100 * (np.prod(1 + r[d == y]) - 1)), 1) for y in np.unique(d)}
        st = rng.integers(0, len(r) - 20, (5000, 19))
        paths = np.cumprod(1 + r[(st[..., None] + np.arange(20)).reshape(5000, -1)[:, :365]], 1)
        dd = (paths / np.maximum.accumulate(np.c_[np.ones(5000), paths], 1)[:, 1:]).min(1) - 1
        y1 = paths[:, -1] - 1
        boot = dict(median=100 * float(np.median(y1)), loss=float((y1 < 0).mean()), double=float((y1 > 1).mean()), dd40=float((dd < -.4).mean()))
        q = dict(total=a, samples=s, by_year=by, turnover=turn, mean_gross=float(g.mean()), boot=boot)
        base = base or q
        print(f"\n{n}: all {a['ann']:.1f}%/y Sh {a['sharpe']:.2f} t {a['t']:.2f} dd {a['dd']:.0f}% gross avg {g.mean():.2f} max {g.max():.2f} turnover {turn:.0f}x")
        print("   ", "  ".join(f"{k} {x['ann']:.1f}% dd {x['dd']:.0f}%" for k, x in s.items()), by)
        print(f"    one year: median {boot['median']:.0f}%, loss {boot['loss']:.0%}, x2 {boot['double']:.1%}, -40% on the way {boot['dd40']:.1%}")
        if f:
            fr = run(f)[0]
            fs = {k: R.stats(fr[x - i0:y - i0]) for k, (x, y) in S.items()}
            crit = dict(above_T1=all(s[k]["ann"] > base["samples"][k]["ann"] for k in s), over5=all(x["ann"] > 5 for x in s.values()), sharpe=a["sharpe"] >= base["total"]["sharpe"],
                        t=a["t"] > 2.6, dd=a["dd"] > -40, fresh=all(x["ann"] > 0 for x in fs.values()))
            q.update(fresh=fs, fresh_total=R.stats(fr), criteria={k: bool(x) for k, x in crit.items()}, verdict=bool(all(crit.values())))
            print("    FRESH ranks 11-30:", "  ".join(f"{k} {x['ann']:.1f}%" for k, x in fs.items()), f"dd {R.stats(fr)['dd']:.0f}%  ->", "PASS" if all(crit.values()) else "FAIL", [k for k, x in crit.items() if not x])
        res[n] = q
    json.dump(res, open("research_logs/research25.json", "w"), indent=1)


if __name__ == "__main__":
    main()
