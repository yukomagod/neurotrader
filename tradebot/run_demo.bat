@echo off
REM Demo bot on Binance futures TESTNET (virtual money). Restarts itself after a crash. Close the window to stop.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
if not exist backtest_result.json python backtest.py
:loop
python bot.py --mode testnet --all
echo [%date% %time%] bot stopped, restarting in 30 s... (close this window to stop)
timeout /t 30 /nobreak >nul
goto loop
