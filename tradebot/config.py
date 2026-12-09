from dataclasses import dataclass


@dataclass
class Config:
    exchange: str = "binance"
    market: str = "futures"      # "futures" (USDT-M perpetual, long-only) or "spot"
    leverage: float = 1.0        # set at runtime from backtest_result.json (hard cap in bot.py)
    futures_fee: float = 0.0004  # taker, per side
    funding_8h: float = 0.0001   # long pays ~0.01% per 8h (conservative average)
    bar_hours: float = 1.0
    start_equity: float = 100.0
    goal_equity: float = 10000.0
    symbols: tuple = ("BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT", "ADA/USDT", "DOGE/USDT", "LINK/USDT")
    symbol: str = "BTC/USDT"     # default for single-symbol helpers/tests
    max_positions: int = 4       # concurrent open positions across all symbols
    timeframe: str = "1h"
    history_bars: int = 8000
    horizon: int = 6             # bars ahead for label / max hold
    fee: float = 0.001           # per side
    slippage: float = 0.0005     # per side
    label_margin: float = 0.01   # move must beat costs by this to be "up"
    threshold: float = 0.65      # min model probability to enter (higher = rarer, safer)
    stop_loss: float = 0.02 
    take_profit: float = 0.04
    position_frac: float = 0.20  # share of equity per trade
    daily_loss_limit: float = 0.02   # stop trading for the day at -2% equity
    max_drawdown: float = 0.10       # kill switch: halt forever at -10% from peak
    retrain_every: int = 24 * 7      # bars (backtest walk-forward)
    train_window: int = 6000
    pooled_window: int = 6000    # bars per symbol for the pooled production model
    recency_half: int = 0        # training-sample weight half-life in bars (0 = off); research4 variant D
    min_backtest_trades: int = 30
    trail: float = 0.0           # trailing stop (fraction below the highest high since entry; 0 = off). Research only.
    size_mode: str = ""          # position sizing: "" fixed position_frac | "vol" | "volconf" (never above position_frac)
    selfpause_k: int = 0         # self-monitor (research5 K=20 passed dev but NOT confirmed on new coins, research8) -> off: pause when mean of last K (real or virtual) trades < 0; 0 = off
