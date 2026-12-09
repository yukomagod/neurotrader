import os
import sys
from config import Config
from data import fetch_ohlcv

cfg = Config()
for tf, bars in (("1h", 20000), ("4h", 9000), ("15m", 30000)):
    cfg.timeframe = tf
    for sym in cfg.symbols:
        p = f"data_cache/{sym.replace('/', '_')}_{tf}.csv"
        if os.path.exists(p):
            continue
        try:
            df = fetch_ohlcv(cfg, bars=bars, symbol=sym)
            df.to_csv(p)
            print(p, len(df), flush=True)
        except Exception as e:
            print(p, "error", e, flush=True)
