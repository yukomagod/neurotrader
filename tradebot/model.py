import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import make_features, make_labels


def new_model():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True,
                      max_iter=300, random_state=0),
    )


def fit(df, cfg):
    """Train on df; rows whose label needs the future are dropped (label=-1)."""
    X = make_features(df)
    y = make_labels(df, cfg.horizon, cfg.label_margin)
    m = X.notna().all(axis=1) & (y >= 0)
    X, y = X[m], y[m]
    if y.nunique() < 2 or len(y) < 200:
        return None
    mdl = new_model()
    mdl.fit(X.values, y.values)
    return mdl


def predict_proba(mdl, df):
    X = make_features(df)
    out = pd.Series(0.0, index=X.index)
    ok = X.notna().all(axis=1)
    if ok.any():
        out[ok] = mdl.predict_proba(X[ok].values)[:, 1]
    return out


def pooled_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                          l2_regularization=5.0, min_samples_leaf=200, random_state=0)


def fit_pooled(dfs, cfg):
    """One model for all symbols. dfs: {symbol: ohlcv df on a common index}, must include BTC/USDT.
    Newer samples weigh more (half-life cfg.recency_half bars): adapts faster to regime change."""
    import numpy as np
    from features import make_features_ext
    Xs, ys, ws = [], [], []
    half = getattr(cfg, "recency_half", 0)
    for s, d in dfs.items():
        X = make_features_ext(d, dfs["BTC/USDT"])
        y = make_labels(d, cfg.horizon, cfg.label_margin)
        m = X.notna().all(axis=1) & (y >= 0)
        age = np.arange(len(X))[::-1][m.values]
        Xs.append(X[m]); ys.append(y[m]); ws.append(0.5 ** (age / half) if half else np.ones(len(age)))
    X, y, w = pd.concat(Xs), pd.concat(ys), np.concatenate(ws)
    if y.nunique() < 2 or len(y) < 500:
        return None
    mdl = pooled_model()
    return mdl.fit(X.values, y.values, sample_weight=w) if half else mdl.fit(X.values, y.values)


def predict_pooled(mdl, df, btc):
    from features import make_features_ext
    X = make_features_ext(df, btc)
    out = pd.Series(0.0, index=X.index)
    ok = X.notna().all(axis=1)
    if ok.any():
        out[ok] = mdl.predict_proba(X[ok].values)[:, 1]
    return out


class Ensemble:
    """Mean of predict_proba over several models (research: variance reduction). Same .predict_proba interface."""

    def __init__(self, models):
        self.models = models

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        return sum(m.predict_proba(X) for m in self.models) / len(self.models)


def ensemble_model():
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression
    return Ensemble([
        pooled_model(),
        H(max_depth=2, learning_rate=0.05, max_iter=200, l2_regularization=5.0, min_samples_leaf=300, random_state=1),
        H(max_depth=4, learning_rate=0.03, max_iter=150, l2_regularization=10.0, min_samples_leaf=400, random_state=2),
        make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=300)),
    ])
