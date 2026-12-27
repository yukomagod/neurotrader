"""Round 24: SLOW TREND FOLLOWING on spot (hold for weeks, sit in cash when there is no trend) and a NEURAL NETWORK trained on every coin.
Different from round 13 (one 7-day look-back, daily rebalancing, fixed coin list): long look-backs, weekly trades, position size from volatility,
and a POINT-IN-TIME universe that INCLUDES DELISTED coins (old LUNA, FTT, ...), so there is no survivorship bias.
PRE-REGISTERED before running (5 variants, textbook parameters, nothing tuned afterwards). Data: Binance spot daily candles, all */USDT pairs, 2017-08..now.
  universe : every Monday 00:00 UTC the 10 coins with the highest median daily volume of the last 90 days, >= 200 days of history; no stablecoins,
             fiat, gold, wrapped or leveraged tokens. A break in trading (delisting) = the position is closed at the last price.
  trend    : score = mean over look-backs 28, 91, 182 days of sign(return), known at the close.
  size     : weight = score * min(1, 0.40 / annualised 60-day volatility) / number of coins. No leverage (gross <= 1). The rest is cash at 0%.
  trading  : once a week at the close the signal was computed on; cost 0.12% of the traded value (fee + slippage).
  T1 top-10 long/cash (PRIMARY) ; T2 BTC only long/cash ; T3 BTC+ETH long/cash ; T4 top-10 long/short (no funding modelled, information only)
  N1 neural network (MLP 32-16, average of 5 seeds): inputs = returns 1/7/28/91/182 d over volatility, volatility, volume trend, distance to the
     182-d high, BTC 28/91/182-d returns; target = next 7-day return / volatility (clipped). Trained on the 50 most traded coins of each week, WALK-FORWARD:
     for each calendar year from 2019 only on weeks that ended before it. Trades the top-10: long when the prediction is > 0, same size rule, else cash.
  samples  : A 2018-07..2020-12 (N1: 2019-20), B 2021-2023, C 2024-now. Benchmark: buy and hold BTC.
  verdict  : works only if net annual return > 5% in ALL THREE samples AND t of the daily net return > 2 over the whole period AND max drawdown better than
             -40% AND the Sharpe ratio is above BTC buy and hold in at least 2 of 3 samples. (5 variants: a non-primary one needs t > 2.6.)
usage: python research24.py   (cache data_cache/d1_all.npz, writes research_logs/research24.json)"""
import json
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

API = "https://data-api.binance.vision/api/v3/"
CACHE = "data_cache/d1_all.npz"
DAY = 86400000
COST, VOL_T, TOP, LB = 0.0012, 0.40, 10, (28, 91, 182)
SKIP = set("USDC BUSD TUSD USDP PAX USDS USDSB DAI FDUSD UST USTC SUSD AEUR EUR EURI GBP AUD TRY BRL RUB UAH NGN ZAR IDRT BIDR BKRW XUSD USD1 USDE BFUSD "
           "PAXG XAUT WBTC WBETH BETH BNSOL VAI USDD PYUSD RLUSD U USD0 USDQ".split())
LEV = re.compile(r".+(UP|DOWN|BULL|BEAR)$")
KEEP = {"JUP", "SYRUP"}


def fetch(sym):
    out, t = [], 0
    while True:
        r = requests.get(API + "klines", params=dict(symbol=sym, interval="1d", limit=1000, startTime=t), timeout=60)
        r.raise_for_status()
        k = r.json()
        out += [(x[0], float(x[4]), float(x[7])) for x in k]
        if len(k) < 1000:
            return out
        t = k[-1][0] + 1


def data():
    if not os.path.exists(CACHE):
        r = requests.get(API + "exchangeInfo", timeout=60)
        r.raise_for_status()
        syms = [s["symbol"] for s in r.json()["symbols"] if s["quoteAsset"] == "USDT" and s["baseAsset"] not in SKIP
                and (s["baseAsset"] in KEEP or not LEV.match(s["baseAsset"]))]
        with ThreadPoolExecutor(8) as ex:
            rows = list(ex.map(fetch, syms))
        cols = []                                   # a gap > 3 days starts a new instrument (LUNA was relaunched under the same name)
        for s, k in zip(syms, rows):
            a = 0
            for i in range(1, len(k) + 1):
                if i == len(k) or k[i][0] - k[i - 1][0] > 3 * DAY:
                    cols.append((s if a == 0 else f"{s}#{a}", k[a:i]))
                    a = i
        t0, t1 = min(k[0][0] for _, k in cols), max(k[-1][0] for _, k in cols)
        n = (t1 - t0) // DAY + 1
        c, v = np.full((n, len(cols)), np.nan), np.full((n, len(cols)), np.nan)
        for j, (_, k) in enumerate(cols):
            i = [(x[0] - t0) // DAY for x in k]
            c[i, j], v[i, j] = [x[1] for x in k], [x[2] for x in k]
            for q in range(i[0] + 1, i[-1]):        # holes of up to 3 days inside a series
                if np.isnan(c[q, j]):
                    c[q, j], v[q, j] = c[q - 1, j], 0
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.savez_compressed(CACHE, c=c[:-1], v=v[:-1], names=[s for s, _ in cols], day=np.datetime64(t0, "ms").astype("M8[D]") + np.arange(n - 1))
    z = np.load(CACHE)
    return z["c"], z["v"], [str(x) for x in z["names"]], z["day"]


def lag(c, k):
    return np.vstack([np.full((k, c.shape[1]), np.nan), c[:-k]])


def simulate(c, w_at, i0, i1):
    """w_at[i] = target weights decided and traded at close i. Returns daily net returns for days i0+1..i1 and yearly turnover."""
    pos, cash, eq, out, turn = np.zeros(c.shape[1]), 1.0, 1.0, [], 0.0
    for i in range(i0, i1):
        if i in w_at:
            new = w_at[i] * eq
            tr = np.abs(new - pos).sum()
            cash = eq - new.sum() - tr * COST
            pos, turn = new, turn + tr / eq
        nxt = np.where(np.isnan(c[i + 1]), c[i], c[i + 1])
        with np.errstate(invalid="ignore"):
            pos = np.where(pos != 0, pos * nxt / c[i], 0.0)
        gone = (pos != 0) & np.isnan(c[i + 1])      # delisted: out at the last price, normal cost
        cash += pos[gone].sum() - np.abs(pos[gone]).sum() * COST
        pos[gone] = 0
        e = cash + pos.sum()
        out.append(e / eq - 1)
        eq = e
    return np.array(out), turn / ((i1 - i0) / 365)


def stats(r):
    if len(r) < 30 or r.std() == 0:
        return dict(ann=0.0, sharpe=0.0, t=0.0, dd=0.0)
    e = np.cumprod(1 + r)
    return dict(ann=100 * (e[-1] ** (365 / len(r)) - 1), sharpe=r.mean() / r.std() * 365 ** .5, t=r.mean() / r.std() * len(r) ** .5,
                dd=100 * (e / np.maximum.accumulate(np.r_[1, e])[1:] - 1).min())


def nn_predictions(c, v, vol, mondays, top50, year, years=None):
    from sklearn.neural_network import MLPRegressor
    btc = 0
    sd = vol / 365 ** .5
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = [np.log(c / lag(c, k)) / (sd * k ** .5) for k in (1, 7, 28, 91, 182)]
        roll = np.lib.stride_tricks.sliding_window_view(np.vstack([np.full((181, c.shape[1]), np.nan), c]), 182, axis=0)
        vs = np.lib.stride_tricks.sliding_window_view(np.vstack([np.full((90, c.shape[1]), np.nan), v]), 91, axis=0)
        f += [np.log(vol), np.log((vs[..., -7:].mean(-1) + 1) / (vs.mean(-1) + 1)), np.log(c / roll.max(-1))]
        f += [np.repeat(f[k][:, [btc]], c.shape[1], 1) for k in (2, 3, 4)]
        x = np.stack(f, -1)
        y = np.clip(np.log(np.vstack([c[7:], np.full((7, c.shape[1]), np.nan)]) / c) / (sd * 7 ** .5), -3, 3)
    pred = np.full(c.shape, np.nan)
    idx = [(i, j) for i in mondays for j in top50[i]]
    I, J = np.array([a for a, _ in idx]), np.array([b for _, b in idx])
    X, Y = np.clip(np.nan_to_num(x[I, J]), -10, 10), y[I, J]
    for yr in years or range(2019, year.max() + 1):
        first = np.argmax(year == yr)
        tr, te = (I + 7 < first) & ~np.isnan(Y), year[I] == yr
        m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
        ps = [MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True, max_iter=200, random_state=k).fit((X[tr] - m) / s, Y[tr]).predict((X[te] - m) / s) for k in range(5)]
        pred[I[te], J[te]] = np.mean(ps, 0)
    ok = ~np.isnan(pred[I, J]) & ~np.isnan(Y)
    if years:
        return pred, None, None                      # production (trend_bot.py): only the forecast is needed
    return pred, float(np.corrcoef(pred[I, J][ok], Y[ok])[0, 1]), int(ok.sum())


def main():
    c, v, names, day = data()
    o = [names.index("BTCUSDT")] + [j for j in range(len(names)) if names[j] != "BTCUSDT"]
    c, v, names = c[:, o], v[:, o], [names[j] for j in o]
    eth, year = names.index("ETHUSDT"), day.astype("M8[Y]").astype(int) + 1970
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = np.log(c / lag(c, 1))
        win = np.lib.stride_tricks.sliding_window_view(np.vstack([np.full((59, c.shape[1]), np.nan), lr]), 60, axis=0)
        vol = np.maximum(win.std(-1) * 365 ** .5, 0.05)
        score = sum(np.sign(c / lag(c, k) - 1) for k in LB) / len(LB)
    # the close of day i is 00:00 UTC of day i+1; a Monday 00:00 decision uses Sunday's close
    sundays = [i for i in range(200, len(day)) if (day[i].astype(int) + 3) % 7 == 6]
    top10, top50 = {}, {}
    for i in sundays:
        ok = np.flatnonzero(~np.isnan(c[i]) & ~np.isnan(c[i - 199]) & ~np.isnan(vol[i]))
        rk = ok[np.argsort(-np.median(v[i - 89:i + 1, ok], 0))]
        top10[i], top50[i] = rk[:TOP], rk[:50]
    pred, ic, n = nn_predictions(c, v, vol, sundays, top50, year)

    def weights(coins, sig):
        w = {}
        for i in sundays:
            js = top10[i] if coins is None else [j for j in coins if not np.isnan(vol[i, j]) and not np.isnan(score[i, j])]
            w[i] = np.zeros(c.shape[1])
            for j in js:
                w[i][j] = np.nan_to_num(sig(i, j)) * min(1, VOL_T / vol[i, j]) / len(js)
        return w
    V = {"T1 top10 long/cash": weights(None, lambda i, j: max(score[i, j], 0)), "T2 BTC": weights([0], lambda i, j: max(score[i, j], 0)),
         "T3 BTC+ETH": weights([0, eth], lambda i, j: max(score[i, j], 0)), "T4 top10 long/short": weights(None, lambda i, j: score[i, j]),
         "N1 neural net": weights(None, lambda i, j: float(pred[i, j] > 0))}
    ix = lambda s: int(np.searchsorted(day, np.datetime64(s)))
    S = {"A": (ix("2018-07-01"), ix("2020-12-31")), "B": (ix("2020-12-31"), ix("2023-12-31")), "C": (ix("2023-12-31"), len(day) - 1)}
    bh = {k: stats(c[a + 1:b + 1, 0] / c[a:b, 0] - 1) for k, (a, b) in S.items()}
    res = {"last_day": str(day[-1]), "instruments": len(names), "nn_corr": ic, "nn_n": n, "BTC buy&hold": bh}
    print(f"{len(names)} instruments to {day[-1]}; NN out-of-sample corr {ic:+.4f} on {n} coin-weeks")
    print("BTC hold ", "  ".join(f"{k} {s['ann']:6.1f}%/y Sh {s['sharpe']:.2f} dd {s['dd']:.0f}%" for k, s in bh.items()))
    for name, w in V.items():
        a0 = ix("2018-12-31") if name[0] == "N" else S["A"][0]
        r, turn = simulate(c, w, a0, S["C"][1])
        p = {k: stats(r[max(a, a0) - a0:b - a0]) for k, (a, b) in S.items()}
        tot = stats(r)
        d = year[a0 + 1:S["C"][1] + 1]
        by = {int(y): round(100 * (np.prod(1 + r[d == y]) - 1), 1) for y in np.unique(d)}
        ok = all(p[k]["ann"] > 5 for k in p) and tot["t"] > (2 if name[:2] == "T1" else 2.6) and tot["dd"] > -40 and sum(p[k]["sharpe"] > bh[k]["sharpe"] for k in p) >= 2
        res[name] = dict(samples=p, total=tot, by_year=by, turnover=turn, verdict=bool(ok))
        print(f"\n{name}: all {tot['ann']:.1f}%/y Sh {tot['sharpe']:.2f} t {tot['t']:.2f} dd {tot['dd']:.0f}% turnover {turn:.0f}x/y -> {'PASS' if ok else 'FAIL'}")
        print("   ", "  ".join(f"{k} {s['ann']:6.1f}%/y Sh {s['sharpe']:.2f} dd {s['dd']:.0f}%" for k, s in p.items()), "\n   ", by)
    print("\nuniverse now:", [names[j] for j in top10[sundays[-1]]])
    json.dump(res, open("research_logs/research24.json", "w"), indent=1)


if __name__ == "__main__":
    main()
