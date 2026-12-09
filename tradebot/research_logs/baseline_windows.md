# Baseline (production config) at x2 leverage on 20000-bar windows ending at different dates
`NT_DATA=<dir> python backtest.py --cache`, 8 symbols, return = mean per pair, futures costs, kill switch/daily limit active.
Windows cut from the 40000-bar cache (data_cache/long). "no purge" = original research.walk_pooled, "purge" = fixed (label leakage removed).

| window end | no purge: ret / maxDD | purge: ret / maxDD / half1 / half2 |
|---|---|---|
| 2025-06-01 | +4.18% / -6.56% | +8.29% / -4.87% / -0.24% / +8.50% |
| 2025-09-01 | +8.60% / -5.14% | +7.70% / -6.94% / +0.11% / +7.59% |
| 2025-12-01 | +8.50% / -5.70% | +5.88% / -6.52% / +1.97% / +3.84% |
| 2026-03-01 | +5.29% / -6.78% | +3.51% / -5.67% / +4.07% / -0.49% |
| 2026-06-01 | +7.26% / -4.96% | +5.34% / -5.79% / +6.36% / -0.95% |
| 2026-11-30 (latest, data_cache) | -1.81% / -6.17% | -0.86% / -5.55% / -0.82% / -0.04% |

Per-quarter out-of-sample (L0 @ thr 0.65, 40000-bar run): see regime_long.json. One quarter (2025-01-13..2025-04-13, 129 trades, +7.0%)
carries almost all of the profit; the 4.5-year total outside it is about zero.
