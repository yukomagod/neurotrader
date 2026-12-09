import pandas as pd
import ccxt


def fetch_ohlcv(cfg, bars=None, ex=None, symbol=None):
    """Public data, no API keys needed."""
    ex = ex or getattr(ccxt, cfg.exchange)({"enableRateLimit": True})
    bars = bars or cfg.history_bars
    ms = ex.parse_timeframe(cfg.timeframe) * 1000
    since = ex.milliseconds() - bars * ms
    rows = []
    while len(rows) < bars:
        chunk = ex.fetch_ohlcv(symbol or cfg.symbol, cfg.timeframe, since=since, limit=1000)
        if not chunk:
            break
        rows += chunk
        since = chunk[-1][0] + ms
        if len(chunk) < 2:
            break
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    return df.drop_duplicates("ts").set_index("ts").sort_index()
