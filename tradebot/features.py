import numpy as np
import pandas as pd


def make_features(df):
    c, v = df["close"], df["volume"]
    f = pd.DataFrame(index=df.index)
    r1 = np.log(c).diff()
    for n in (1, 3, 6, 12, 24, 48):
        f[f"ret{n}"] = np.log(c).diff(n)
    for n in (12, 48):
        f[f"vol{n}"] = r1.rolling(n).std()
    d = c.diff()
    up = d.clip(lower=0).rolling(14).mean()
    dn = (-d.clip(upper=0)).rolling(14).mean()
    f["rsi"] = (100 - 100 / (1 + up / (dn + 1e-12))) / 100
    f["ema_ratio"] = c.ewm(span=12).mean() / c.ewm(span=48).mean() - 1
    f["range"] = (df["high"] - df["low"]) / c
    f["vz"] = (v - v.rolling(48).mean()) / (v.rolling(48).std() + 1e-12)
    return f.replace([np.inf, -np.inf], np.nan)


def make_labels(df, horizon, margin):
    fwd = df["close"].shift(-horizon) / df["close"] - 1
    y = (fwd > margin).astype(int)
    y[fwd.isna()] = -1
    return y


def make_features_ext(df, btc):
    """Per-symbol features + BTC context (btc = BTC dataframe on the same index)."""
    b = make_features(btc)[["ret1", "ret6", "ret24", "vol12"]].add_prefix("btc_")
    f = make_features(df)
    c = df["close"]
    f["ret96"] = np.log(c).diff(96)
    f["dist_hi"] = c / c.rolling(100).max() - 1
    f["dist_lo"] = c / c.rolling(100).min() - 1
    f["rel_btc6"] = f["ret6"] - b["btc_ret6"]
    return pd.concat([f, b], axis=1)


# ----------------------------------------------------------------------------------------------
# Research additions (research2.py). make_features_ext / make_labels above are the PRODUCTION ones
# and are left untouched; nothing below is used by bot.py unless explicitly adopted.
# ----------------------------------------------------------------------------------------------
def make_labels_down(df, horizon, margin):
    """Short-side label: price falls by more than margin within `horizon` bars (close-to-close)."""
    fwd = df["close"].shift(-horizon) / df["close"] - 1
    y = (fwd < -margin).astype(int)
    y[fwd.isna()] = -1
    return y


def make_labels_rule(df, horizon, sl, tp, cost, side=1, funding=0.0, bar_hours=1.0):
    """Label = 'would the actual trading rule have made money?'. Mirrors backtest.simulate: enter at next open,
    SL checked before TP inside a bar, timeout exit at close of bar ei+horizon, costs paid both sides.
    y=1 if the net trade return > 0, else 0; -1 where the future is not fully known."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    n = len(df)
    y = np.full(n, -1, dtype=int)
    for i in range(n - horizon - 1):
        ep = o[i + 1]
        if side > 0:
            slp, tpp = ep * (1 - sl), ep * (1 + tp)
        else:
            slp, tpp = ep * (1 + sl), ep * (1 - tp)
        xp, held = c[i + 1 + horizon], horizon
        for k in range(1, horizon + 1):
            j = i + 1 + k
            if side > 0:
                if l[j] <= slp:
                    xp, held = slp, k; break
                if h[j] >= tpp:
                    xp, held = tpp, k; break
            else:
                if h[j] >= slp:
                    xp, held = slp, k; break
                if l[j] <= tpp:
                    xp, held = tpp, k; break
        if side > 0:
            r = xp * (1 - cost) / (ep * (1 + cost)) - 1 - funding * held * bar_hours / 8
        else:
            r = ep * (1 - cost) / (xp * (1 + cost)) - 1
        y[i] = int(r > 0)
    return pd.Series(y, index=df.index)


def load_funding(path):
    """Funding settlements (ts ms, rate) from data_cache/<SYM>_funding.csv (see fetch_vision.py)."""
    f = pd.read_csv(path, index_col=0)["rate"]
    f.index = f.index // 1000 * 1000  # settlement ts has ms jitter
    return f[~f.index.duplicated()].sort_index()


def funding_features(index, fund):
    """Only settlements that happened at or before the bar OPEN are used (no look-ahead)."""
    s = pd.DataFrame({"fund": fund, "fund3": fund.rolling(3).mean(), "fund_d": fund.diff(3)})
    s = s.reset_index(drop=True).assign(ts=fund.index.values)
    left = pd.DataFrame({"ts": index.values})
    out = pd.merge_asof(left, s.sort_values("ts"), on="ts", direction="backward")
    out.index = index
    return out[["fund", "fund3", "fund_d"]]


def volume_imbalance(df):
    """OHLCV-only proxy of order-flow imbalance: close-location-value weighted by volume."""
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]
    clv = ((c - l) - (h - c)) / (h - l + 1e-12)
    f = pd.DataFrame(index=df.index)
    f["clv"] = clv
    for n in (6, 24):
        f[f"imb{n}"] = (clv * v).rolling(n).sum() / (v.rolling(n).sum() + 1e-12)
    return f


def breadth_features(dfs):
    """Cross-asset context computed from the whole universe passed in (same index for all)."""
    r6 = pd.DataFrame({s: np.log(d["close"]).diff(6) for s, d in dfs.items()})
    r24 = pd.DataFrame({s: np.log(d["close"]).diff(24) for s, d in dfs.items()})
    b = pd.DataFrame(index=r6.index)
    b["mkt_ret6"] = r6.mean(axis=1)
    b["mkt_ret24"] = r24.mean(axis=1)
    b["mkt_up6"] = (r6 > 0).mean(axis=1)
    b["mkt_disp6"] = r6.std(axis=1)
    return b


def make_features_v2(df, btc, groups=(), funding=None, breadth=None):
    """Production features + optional groups: 'fund' (funding), 'vimb' (volume imbalance), 'cross' (breadth)."""
    f = make_features_ext(df, btc)
    if "fund" in groups:
        f = pd.concat([f, funding_features(df.index, funding)], axis=1)
    if "vimb" in groups:
        f = pd.concat([f, volume_imbalance(df)], axis=1)
    if "cross" in groups:
        f = pd.concat([f, breadth], axis=1)
        f["rel_mkt6"] = f["ret6"] - f["mkt_ret6"]
    return f.replace([np.inf, -np.inf], np.nan)
