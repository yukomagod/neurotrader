# NeuroTrader

pip install -r requirements.txt

1. python backtest.py   (walk-forward; live заблокирован, пока бэктест не passed)
2. python bot.py --all  (paper, все 8 пар, без ключей) | без --all торгует только пары, прошедшие бэктест | --mode testnet
3. python dashboard.py  -> http://127.0.0.1:8791 (кнопка СТОП)

Live: --mode live + BOT_CONFIRM_LIVE=YES + passed backtest. Ключи только с правами Trade, БЕЗ Withdraw.
Защита: стоп-лосс, тейк, лимит дня -2%, kill switch -10% от пика, 25% капитала на сделку.
