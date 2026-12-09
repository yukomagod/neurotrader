@echo off
REM Demo bot on Binance futures TESTNET (virtual money). Restarts itself after a crash. Close the window to stop.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
if "%BINANCE_API_KEY%"=="" if not exist keys.json (
  echo No testnet keys: run setx BINANCE_API_KEY / BINANCE_API_SECRET in a NEW terminal, or save keys in the dashboard. See DEMO.md
  pause
  exit /b 1
)
if not exist backtest_result.json python backtest.py
:loop
python bot.py --mode testnet --all
echo [%date% %time%] bot stopped, restarting in 30 s... (close this window to stop)
timeout /t 30 /nobreak >nul
goto loop
