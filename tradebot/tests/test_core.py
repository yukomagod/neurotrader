import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pandas as pd
from config import Config
from backtest import simulate, run


def synth(n=3000, seed=1, drift=0.0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(drift, 0.004, n)))
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999,
                       "close": c, "volume": rng.uniform(1, 2, n)})
    df.index = 1_700_000_000_000 + np.arange(n) * 3_600_000
    return df


def test_kill_switch_limits_loss():
    cfg = Config(max_drawdown=0.01)
    df = synth(1500, drift=-0.001)
    curve, _ = simulate(df, pd.Series(1.0, index=df.index), cfg)
    assert curve.min() > 0.97


def test_no_signal_no_trades():
    df = synth(500)
    _, trades = simulate(df, pd.Series(0.0, index=df.index), Config())
    assert len(trades) == 0


def test_stop_loss_caps_trade_loss():
    cfg = Config()
    df = synth(300)
    df.iloc[20:, :4] = df.iloc[20, 3] * 0.5  # crash
    _, trades = simulate(df, pd.Series(1.0, index=df.index), cfg)
    assert len(trades) and trades.min() > -(cfg.stop_loss + 2 * (cfg.fee + cfg.slippage) + 0.001)


def test_walk_forward_runs():
    cfg = Config(train_window=1500, retrain_every=300, min_backtest_trades=1)
    res = run(synth(3000), cfg)
    assert "return_pct" in res and res["max_drawdown_pct"] > -50


def test_leverage_loss_capped_and_stop_before_liquidation():
    cfg = Config(leverage=3.0, market="futures", fee=0.0004)
    df = synth(300)
    df.iloc[20:, :4] = df.iloc[20, 3] * 0.5  # crash 50%
    curve, trades = simulate(df, pd.Series(1.0, index=df.index), cfg)
    assert len(trades) and trades.min() >= -1 / 3 - 1e-9          # never lose more than the margin
    assert curve.min() > 1 - cfg.max_drawdown - 0.05              # kill switch still bounds equity


def test_leverage_scales_pnl():
    df = synth(400, drift=0.002)
    p = pd.Series(1.0, index=df.index)
    c1, _ = simulate(df, p, Config(leverage=1.0, max_drawdown=0.9, daily_loss_limit=0.9))
    c3, _ = simulate(df, p, Config(leverage=3.0, max_drawdown=0.9, daily_loss_limit=0.9))
    assert abs(c3.iloc[-1] - 1) > abs(c1.iloc[-1] - 1)
