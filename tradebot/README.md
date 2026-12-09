# NeuroTrader

pip install -r requirements.txt

1. python backtest.py   (walk-forward; live заблокирован, пока бэктест не passed)
2. python bot.py --all  (paper, все 8 пар, без ключей) | без --all торгует только пары, прошедшие бэктест | --mode testnet
3. python dashboard.py  -> http://127.0.0.1:8791 (кнопка СТОП)

Live: --mode live + BOT_CONFIRM_LIVE=YES + passed backtest. Ключи только с правами Trade, БЕЗ Withdraw.
Защита: стоп-лосс, тейк, лимит дня -2%, kill switch -10% от пика, 25% капитала на сделку.

## Forward (paper) test
`python bot.py --mode paper --all` — виртуальные сделки без ключей и ордеров; каждую закрытую свечу в `events.jsonl`
пишется строка `signal` (symbol, bar, p). Отчёт: `python paper_report.py` (сделки) и
`python paper_report.py --data data_cache` (пересчёт всех сигналов по правилу SL/TP при порогах 0.55–0.70; свечи
скачать `python fetch_vision.py`). Выводы делать не раньше 2–3 месяцев и ≥100 сделок. См. RESEARCH.md.

## Демо-счёт
Тестовая биржа Binance Futures: см. [DEMO.md](DEMO.md) (`python bot.py --mode testnet --all`).
