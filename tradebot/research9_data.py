"""Raw 29-symbol hourly data loader shared with research9 (old + fresh caches)."""
import pandas as pd
MAJ = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT", "ADA/USDT", "DOGE/USDT", "LINK/USDT"]
OLD = ["AVAX", "DOT", "LTC", "TRX", "ATOM", "NEAR", "UNI"]
FRESH = ["ETC", "XLM", "FIL", "AAVE", "ALGO", "SAND", "MANA", "APT", "ARB", "OP", "INJ", "SUI", "BCH", "EGLD"]


def load_raw(root="data_cache"):
    rd = lambda d, s: pd.read_csv(f"{root}/{d}/{s.replace('/', '_')}_1h.csv", index_col=0)
    raw = {s: rd("old", s) for s in MAJ}
    raw.update({f"{c}/USDT": rd("old", f"{c}/USDT") for c in OLD})
    raw.update({f"{c}/USDT": rd("fresh", f"{c}/USDT") for c in FRESH})
    return raw
