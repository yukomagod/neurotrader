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
