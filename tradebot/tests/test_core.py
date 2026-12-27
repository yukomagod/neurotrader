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


# ---- research additions: short side, outcome labels, funding alignment -------------------------------------------
def test_short_profits_in_downtrend_and_loss_is_capped():
    cfg = Config(leverage=2.0, market="futures", fee=0.0004, max_drawdown=0.9, daily_loss_limit=0.9)
    df = synth(400, drift=-0.003)
    z = pd.Series(0.0, index=df.index)
    curve, trades = simulate(df, z, cfg, proba_short=pd.Series(1.0, index=df.index))
    assert len(trades) and curve.iloc[-1] > 1.0
    df2 = synth(300)
    df2.iloc[20:, :4] = df2.iloc[20, 3] * 2.0      # +100% squeeze against a short
    _, t2 = simulate(df2, pd.Series(0.0, index=df2.index), cfg, proba_short=pd.Series(1.0, index=df2.index))
    assert len(t2) and t2.min() >= -1 / 2 - 1e-9   # never lose more than the margin


def test_long_only_unchanged_by_short_arg_none():
    df = synth(500, drift=0.001)
    p = pd.Series(1.0, index=df.index)
    c1, t1 = simulate(df, p, Config())
    c2, t2 = simulate(df, p, Config(), proba_short=pd.Series(0.0, index=df.index))
    assert np.allclose(c1.values, c2.values) and np.allclose(t1, t2)


def test_rule_label_matches_simulator():
    from features import make_labels_rule
    cfg = Config()
    df = synth(400, seed=3)
    cost = cfg.fee + cfg.slippage
    y = make_labels_rule(df, cfg.horizon, cfg.stop_loss, cfg.take_profit, cost, 1, 0.0)
    # trade taken at bar i -> must agree with simulator result for that single trade
    for i in (10, 50, 120, 200):
        p = pd.Series(0.0, index=df.index)
        p.iloc[i] = 1.0
        _, tr = simulate(df, p, Config(max_drawdown=0.9, daily_loss_limit=0.9, funding_8h=0.0))
        assert len(tr) == 1 and int(tr[0] > 0) == y.iloc[i]
    assert (y.iloc[-cfg.horizon - 1:] == -1).all()


def test_funding_features_use_only_past_settlements():
    from features import funding_features
    idx = pd.Index([1000, 2000, 3000, 4000])
    fund = pd.Series([0.1, 0.2, 0.3], index=[1500, 2500, 3500])
    f = funding_features(idx, fund)
    assert np.isnan(f["fund"].iloc[0])                   # nothing settled before bar 1000
    assert f["fund"].iloc[1] == 0.1 and f["fund"].iloc[2] == 0.2 and f["fund"].iloc[3] == 0.3


def test_selfpause_virtual_trades_do_not_touch_equity(tmp_path, monkeypatch):
    import bot
    monkeypatch.setattr(bot, "LOG", str(tmp_path / "events.jsonl"))
    cfg = Config(selfpause_k=3, market="spot")
    s = {"equity": 100.0, "peak": 100.0, "positions": {}, "recent": [-0.01, -0.02, 0.005]}
    assert bot.is_paused(cfg, s)
    bot.open_position(cfg, None, "paper", "BTC/USDT", 100.0, 0.9, 0, s)
    assert s["positions"]["BTC/USDT"]["virt"] is True
    bot.close_position(cfg, None, "paper", "BTC/USDT", s["positions"]["BTC/USDT"], 105.0, "TP", s)
    assert s["equity"] == 100.0 and "BTC/USDT" not in s["positions"] and s["recent"][-1] > 0
    s["recent"] = [0.01, 0.01, -0.001]
    assert not bot.is_paused(cfg, s)


def test_numba_kernel_matches_python_reference():
    import backtest
    import fastsim
    if fastsim.kernel is None:
        return
    for seed, drift, lev in ((1, 0.0, 1.0), (2, 0.001, 2.0), (3, -0.001, 3.0)):
        df = synth(2500, seed=seed, drift=drift)
        p = pd.Series(np.random.default_rng(seed).uniform(0, 1, len(df)), index=df.index)
        cfg = Config(threshold=0.7, leverage=lev, market="futures", fee=0.0004)
        backtest.FAST = False
        c1, t1 = backtest.simulate(df, p, cfg)
        backtest.FAST = True
        c2, t2 = backtest.simulate(df, p, cfg)
        assert len(t1) == len(t2) and np.allclose(t1, t2) and np.allclose(c1.values, c2.values)


def test_signal_journal_and_entry_memory_survive_restart():
    import bot
    s = {}
    assert bot.mark_bar(s, "logged", "BTC/USDT", 100)          # first time -> log
    assert not bot.mark_bar(s, "logged", "BTC/USDT", 100)      # same bar again (e.g. after restart with saved state) -> skip
    assert bot.mark_bar(s, "logged", "BTC/USDT", 200) and bot.mark_bar(s, "logged", "ETH/USDT", 100)
    s2 = __import__("json").loads(__import__("json").dumps(s))  # state round-trips through bot_state.json
    assert not bot.mark_bar(s2, "logged", "BTC/USDT", 200)


def test_no_reentry_on_same_signal_bar(tmp_path, monkeypatch):
    import bot
    monkeypatch.setattr(bot, "LOG", str(tmp_path / "events.jsonl"))
    cfg = Config(market="spot")
    s = {"equity": 100.0, "peak": 100.0, "positions": {}, "recent": []}
    bot.open_position(cfg, None, "paper", "BTC/USDT", 100.0, 0.9, 1000, s)
    bot.close_position(cfg, None, "paper", "BTC/USDT", s["positions"]["BTC/USDT"], 98.0, "SL", s)
    assert not (1000 > s["entered"]["BTC/USDT"])   # same bar: entry blocked
    assert 2000 > s["entered"]["BTC/USDT"]         # newer bar: allowed


def test_paper_report_json_summary():
    import paper_report
    ev = [{"kind": "tick", "t": 1, "equity": 100.0}, {"kind": "enter", "t": 2},
          {"kind": "exit", "t": 3, "symbol": "BTC/USDT", "why": "TP", "price": 1.0, "ret": 0.02, "equity": 102.0},
          {"kind": "exit", "t": 4, "symbol": "ETH/USDT", "why": "SL", "price": 1.0, "ret": -0.01, "equity": 101.0}]
    d = paper_report.summary_dict(ev)
    assert d["trades"] == 2 and d["entries"] == 1 and abs(d["win"] - 0.5) < 1e-9 and len(d["last_exits"]) == 2
    assert paper_report.summary_dict([])["trades"] == 0


def test_follower_long_short_rules(tmp_path, monkeypatch):
    import follower as fo
    now = 10_000.0
    flat = [(now - 300 + i * 10, 100.0) for i in range(30)]
    assert fo.entry_side(flat, now, 100.0) == 0                       # nothing moves
    assert fo.entry_side(flat, now, 100.0 * (1 + fo.UP + 0.001)) == 1   # rising -> buy
    assert fo.entry_side(flat, now, 100.0 * (1 - fo.UP - 0.001)) == -1  # falling -> sell short
    assert fo.entry_side(flat[:3], now, 101.0) == 0                   # too little history
    pl = {"side": 1, "entry": 100.0, "best": 100.0, "ts": now}
    assert fo.exit_reason(pl, 101.0, now + 5) is None and pl["best"] == 101.0   # still rising: keep
    assert fo.exit_reason(pl, 101.0 * (1 - fo.TRAIL) - 0.001, now + 6) == "trail"   # starts to fall -> sell at once
    ps = {"side": -1, "entry": 100.0, "best": 100.0, "ts": now}
    assert fo.exit_reason(ps, 99.0, now + 5) is None and ps["best"] == 99.0
    assert fo.exit_reason(ps, 99.0 * (1 + fo.TRAIL) + 0.001, now + 6) == "trail"    # bounce -> buy back at once
    assert fo.exit_reason({"side": 1, "entry": 100.0, "best": 100.0, "ts": now}, 100.0 * (1 - fo.SL) - 0.01, now + 1) == "SL"
    assert fo.exit_reason({"side": 1, "entry": 100.0, "best": 100.0, "ts": now}, 100.0, now + fo.HOLD + 1) == "timeout"
    assert fo.size_frac(Config()) <= Config().position_frac * Config().leverage


def test_follower_accounting_and_live_refused(tmp_path, monkeypatch):
    import follower as fo
    monkeypatch.setattr(fo, "LOG", str(tmp_path / "f.jsonl"))
    cfg = Config()
    s = {"equity": 100.0, "peak": 100.0, "positions": {}, "cool": {}}
    fo.open_pos(cfg, None, "BTC/USDT", 1, 100.0, s, 1.0)
    p = s["positions"]["BTC/USDT"]
    fo.close_pos(cfg, None, "BTC/USDT", p, 100.0, "trail", s, 2.0)     # flat price -> only costs are lost
    assert s["equity"] < 100.0 and "BTC/USDT" not in s["positions"] and s["cool"]["BTC/USDT"] == 2.0
    import pytest
    with pytest.raises(SystemExit):
        fo.run("live")


def test_follower_state_safety(tmp_path, monkeypatch):
    import follower as fo
    import pytest
    monkeypatch.setattr(fo, "STATE", str(tmp_path / "st.json"))
    cfg = Config()
    assert fo.load_state(cfg)["equity"] == cfg.start_equity          # no file -> fresh state
    s = fo.load_state(cfg)
    s["equity"] = 77.0
    fo.save_state(s)
    assert fo.load_state(cfg)["equity"] == 77.0 and not (tmp_path / "st.json.tmp").exists()
    (tmp_path / "st.json").write_text('{"equity": 7')                  # truncated file
    with pytest.raises(SystemExit):
        fo.load_state(cfg)                                              # must not silently reset equity / kill switch


class _FakeEx:
    markets = {"XRP/USDT:USDT": {"limits": {"cost": {"min": 5.0}}}, "BTC/USDT:USDT": {"limits": {"cost": {"min": 100.0}}}}

    def __init__(self, fail_stop=False):
        self.orders, self.fail_stop = [], fail_stop

    def amount_to_precision(self, f, q): return q
    def price_to_precision(self, f, p): return p
    def set_margin_mode(self, *a): pass
    def set_leverage(self, *a): pass

    def create_market_order(self, f, side, qty, params=None):
        self.orders.append(("market", side, bool(params)))
        return {"average": 100.0}

    def create_order(self, *a, **k):
        if self.fail_stop:
            raise RuntimeError("stop rejected")
        self.orders.append(("stop",))


def test_follower_open_position_failsafe(tmp_path, monkeypatch):
    import follower as fo
    import pytest
    monkeypatch.setattr(fo, "LOG", str(tmp_path / "f.jsonl"))
    cfg = Config()
    s = {"equity": 100.0, "peak": 100.0, "positions": {}, "cool": {}, "skip": {}}
    ex = _FakeEx(fail_stop=True)
    with pytest.raises(RuntimeError):                                   # stop rejected -> position is flattened at once
        fo.open_pos(cfg, ex, "XRP/USDT", 1, 100.0, s, 1.0)
    assert ex.orders[-1] == ("market", "sell", True) and "XRP/USDT" not in s["positions"] and "XRP/USDT" in s["cool"]
    with pytest.raises(ValueError):                                     # $20 notional < BTC min notional -> skipped, never retried
        fo.open_pos(cfg, _FakeEx(), "BTC/USDT", 1, 100000.0, s, 2.0)
    assert "BTC/USDT" in s["skip"]
    ex2 = _FakeEx()
    fo.open_pos(cfg, ex2, "XRP/USDT", -1, 100.0, s, 3.0)                # healthy short: entry + stop, recorded
    assert ex2.orders[0][:2] == ("market", "sell") and s["positions"]["XRP/USDT"]["side"] == -1


def test_follower_reacts_to_each_quote(tmp_path, monkeypatch):
    import follower as fo
    monkeypatch.setattr(fo, "LOG", str(tmp_path / "f.jsonl"))
    monkeypatch.setattr(fo, "STATE", str(tmp_path / "st.json"))
    cfg = Config()
    s = fo.load_state(cfg)
    hist = {"XRP/USDT": fo.deque(maxlen=900)}
    ctl = {"chk": {}, "day_ok": True}
    t = 1_000_000.0
    for i in range(300):                                   # 5 flat minutes of quotes, 1 per second
        fo.on_quote(cfg, None, "XRP/USDT", 100.0, 100.02, t + i, s, hist, ctl)
    assert not s["positions"]
    fo.on_quote(cfg, None, "XRP/USDT", 100.4, 100.42, t + 300, s, hist, ctl)     # price jumps up -> buys at the ASK at once
    p = s["positions"]["XRP/USDT"]
    assert p["side"] == 1 and p["entry"] == 100.42
    fo.on_quote(cfg, None, "XRP/USDT", 100.6, 100.62, t + 301, s, hist, ctl)     # keeps rising: holds
    assert "XRP/USDT" in s["positions"]
    fo.on_quote(cfg, None, "XRP/USDT", 100.45, 100.47, t + 302, s, hist, ctl)    # first real drop (bid < best*(1-TRAIL)) -> sells at the BID at once
    assert "XRP/USDT" not in s["positions"]
    import json
    ev = [json.loads(l) for l in open(tmp_path / "f.jsonl")]
    assert [e["kind"] for e in ev if e["kind"] != "tick"] == ["enter", "exit"] and ev[-1]["price"] == 100.45


def test_nn_trader_refuses_live():
    import pytest
    import nn_trader
    with pytest.raises(SystemExit):
        nn_trader.run("live")


def test_fader_rule(tmp_path, monkeypatch):
    import fader
    import follower as fo
    now = 1_000_000.0
    flat = [(now - 300 + i * 10, 100.0) for i in range(31)]
    assert fader.decide(flat, now, 100.0) == 0
    assert fader.decide(flat, now, 102.0) == -1      # jumped +2% in 5 min -> fade = SHORT
    assert fader.decide(flat, now, 98.0) == 1        # dropped -2% -> LONG
    assert fader.decide(flat, now, 101.0) == 0       # +1% is below 1.5%
    monkeypatch.setattr(fo, "LOG", str(tmp_path / "f.jsonl"))
    monkeypatch.setattr(fo, "STATE", str(tmp_path / "s.json"))
    cfg = Config()
    s = fo.load_state(cfg)
    hist = {"X/USDT": fo.deque(maxlen=900)}
    ctl = {"chk": {}, "day_ok": True}
    for i in range(300):
        fader.on_quote(cfg, None, "X/USDT", 100.0, 100.02, now + i, s, hist, ctl)
    fader.on_quote(cfg, None, "X/USDT", 102.0, 102.02, now + 301, s, hist, ctl)
    assert s["positions"]["X/USDT"]["side"] == -1
    fader.on_quote(cfg, None, "X/USDT", 101.0, 101.02, now + 301 + fader.HOLD + 1, s, hist, ctl)   # time exit after an hour
    assert "X/USDT" not in s["positions"]


def test_carry_rules():
    import carry_bot as c
    assert c.choose({"A": 0.0001, "B": 0.0004}, None) == "B"
    assert c.choose({"A": 0.00002}, None) is None            # below the minimum rate: stay in cash
    assert c.choose({"A": 0.00020, "B": 0.00022}, "A") == "A"  # small gap: no costly switch
    assert c.choose({"A": 0.0001, "B": 0.0003}, "A") == "A"   # gap below the payback threshold
    assert c.choose({"A": 0.00005, "B": 0.00005}, "A") == "A" # low but positive funding: stay, leaving costs more
    assert c.choose({"A": -0.0001, "B": 0.00002}, "A") is None
    assert abs(c.settle(100, 0.0001) - 100.005) < 1e-9
    import pytest
    with pytest.raises(SystemExit):
        import sys
        sys.argv = ["carry_bot", "--mode", "live"]
        c.main()


def test_quarterly_carry():
    import datetime as dt
    import pytest
    import sys
    import quarterly_bot as q
    assert q.last_friday(2026, 12) == dt.date(2026, 12, 25) and q.next_expiry(dt.date(2026, 12, 22), 14) == dt.date(2027, 3, 26)
    for end in (50.0, 200.0):                       # the result must not depend on where the price goes
        s = {"equity": 100.0}
        ev = q.step(s, dt.date(2026, 12, 22), lambda e: (100.0, 102.0))
        assert ev[0][0] == "enter" and abs(s["equity"] - 100 * (1 - q.SPOT - q.SHORT)) < 1e-9
        q.step(s, dt.date(2027, 1, 5), lambda e: (end, end * 1.01))
        ev = q.step(s, dt.date(2027, 3, 26), lambda e: (end, end * 0.99))      # delivery, next premium negative -> dollars
        assert [k for k, _ in ev] == ["exit", "sell_coin"] and s["pos"] is None and s["coin"] is False
        assert abs(s["equity"] - 100 * (1 - q.SPOT - q.SHORT) * 1.02 * (1 - q.DELIV) * (1 - q.SPOT)) < 1e-9
    s = {"equity": 100.0}
    assert q.step(s, dt.date(2026, 12, 22), lambda e: (100.0, 100.1)) == [] and s["equity"] == 100.0   # premium below costs: no trade
    sys.argv = ["quarterly_bot", "--mode", "live"]
    with pytest.raises(SystemExit):
        q.main()


def test_quarterly_waits_for_futures_file(monkeypatch, tmp_path):
    import datetime as dt
    import quarterly_bot as q
    monkeypatch.setattr(q.cb, "STATE", str(tmp_path / "s.json"))
    monkeypatch.setattr(q.cb, "LOG", str(tmp_path / "e.jsonl"))
    files = {"spot": {1: 100.0}, "futures": None}
    monkeypatch.setattr(q, "bars", lambda path: files[path.split("/")[0]])
    pos = {"symbol": "BTCUSD_261225", "exp": "2026-12-25", "eq": 100.0, "s0": 100.0, "f0": 101.0, "opened": "x"}
    s = {"equity": 100.0, "coin": True, "day": "2026-12-24", "pos": dict(pos)}
    q.advance(s, dt.date(2026, 12, 26))                       # delivery day: spot file is there, futures file is not
    assert s["day"] == "2026-12-24" and s["pos"] == pos       # nothing half-done
    files["futures"] = {1: 102.0}
    q.advance(s, dt.date(2026, 12, 26))
    assert s["day"] == "2026-12-25" and s["pos"]["symbol"] == "BTCUSD_270326"


def test_trend_bot(monkeypatch, tmp_path):
    import datetime as dt
    import numpy as np
    import pytest
    import sys
    import trend_bot as t
    monkeypatch.setattr(t.cb, "LOG", str(tmp_path / "e.jsonl"))
    monkeypatch.setattr(t, "MAIN", "T1")
    up, down = np.exp(np.arange(200) * .01), np.exp(-np.arange(200) * .01)
    assert t.target(up) == 1.0 and t.target(down) == 0.0                     # calm uptrend: fully in, never above 1; downtrend: cash
    noisy = up * np.exp(np.where(np.arange(200) % 2, .05, -.05))
    assert 0 < t.target(noisy) < 0.5                                         # volatile: smaller position
    acc = lambda: {"cash": 100.0, "qty": {}, "peak": 100.0, "eq": 100.0, "week_eq": 100.0, "weights": {}}
    s, P = {"acc": {"T1": acc(), "T2": acc()}}, {"BTCUSDT": 100.0}
    calls = []
    sig = lambda now: calls.append(now) or {"T1": {"BTCUSDT": .5}, "T2": {"BTCUSDT": 1.0}}
    px = lambda syms: {x: P[x] for x in syms}
    mon = dt.datetime(2026, 12, 28, 0, 5)
    t.step(s, mon, sig, px)
    t.step(s, mon + dt.timedelta(days=6), sig, px)
    assert len(calls) == 1 and abs(s["acc"]["T1"]["eq"] - (100 - 50 * t.R.COST)) < 1e-9
    P["BTCUSDT"] = 55.0                                                      # -45%: T2 hits the kill switch, T1 (half in cash) does not
    t.step(s, mon + dt.timedelta(days=6, hours=1), sig, px)
    assert s["acc"]["T2"]["killed"] and not s["acc"]["T2"]["qty"] and not s["acc"]["T1"].get("killed")
    t.step(s, mon + dt.timedelta(days=7), sig, px)
    assert len(calls) == 2 and not s["acc"]["T2"]["qty"]                     # stays in cash
    sys.argv = ["trend_bot", "--mode", "live"]
    with pytest.raises(SystemExit):
        t.main()


def test_trend_bot_matches_backtest_rule():
    import numpy as np
    import research24 as R
    import trend_bot as t
    c = np.exp(np.cumsum(np.random.default_rng(3).normal(.002, .03, 260)))[:, None]
    vol = np.log(c[-60:, 0] / c[-61:-1, 0]).std() * 365 ** .5
    score = sum(np.sign(c / R.lag(c, k) - 1)[-1, 0] for k in R.LB) / 3
    assert abs(t.target(c[-200:, 0]) - max(score, 0) * min(1, R.VOL_T / vol)) < 1e-12


def test_trend_bot_panel():
    import numpy as np
    import trend_bot as t
    rng = np.random.default_rng(1)
    n, day = 760, np.datetime64("2025-01-01") + np.arange(760)
    c = np.exp(np.cumsum(rng.normal(.001, .03, (n, 14)), 0))
    c[-1, 5] = np.nan                                                        # delisted coin must not be traded
    names = [f"C{i}USDT" for i in range(13)] + ["BTCUSDT"]
    w = t.panel_weights(c, np.ones((n, 14)) * np.arange(1, 15), names, day)
    assert set(w) == set(t.ACCOUNTS) and "C5USDT" not in w["T1"] and len(w["T1"]) == 10
    assert all(x >= 0 for d in w.values() for x in d.values()) and all(sum(d.values()) <= (t.LEVERAGE if k == "L2" else 1) + 1e-9 for k, d in w.items())
    assert t.LEVERAGE <= 3 and all(abs(w["L2"][k] - 2 * w["E1"][k]) < 1e-12 for k in w["E1"])
    assert abs(sum(w["E1"].values()) - sum(sum(w[k].values()) for k in ("T1", "T2", "N1")) / 3) < 1e-12


def test_trend_bot_leverage(monkeypatch, tmp_path):
    import datetime as dt
    import trend_bot as t
    monkeypatch.setattr(t.cb, "LOG", str(tmp_path / "e.jsonl"))
    s = {"acc": {"L2": {"cash": 100.0, "qty": {}, "peak": 100.0, "eq": 100.0, "week_eq": 100.0, "weights": {}}}}
    P, now = {"BTCUSDT": 100.0}, dt.datetime(2026, 12, 28, 0, 5)
    sig, px = (lambda n: {"L2": {"BTCUSDT": 2.0}}), (lambda syms: {x: P[x] for x in syms})
    t.step(s, now, sig, px)
    e0 = s["acc"]["L2"]["eq"]
    assert abs(e0 - (100 - 200 * t.R.COST)) < 1e-9 and s["acc"]["L2"]["cash"] < 0
    t.step(s, now + dt.timedelta(days=1), sig, px)                           # one day of financing on ~100 borrowed
    assert abs(e0 - s["acc"]["L2"]["eq"] - 100.24 * t.FIN / 365) < 1e-6
    P["BTCUSDT"] = 90.0
    t.step(s, now + dt.timedelta(days=1), sig, px)
    assert 79.6 < s["acc"]["L2"]["eq"] < 79.8                                # -10% price = -20% equity
    P["BTCUSDT"] = 79.0
    t.step(s, now + dt.timedelta(days=1), sig, px)                           # -42%: kill switch, everything sold, no debt left
    a = s["acc"]["L2"]
    assert a["killed"] and not a["qty"] and a["cash"] > 50
