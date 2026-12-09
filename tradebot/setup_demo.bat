@echo off
REM One-time setup for the demo (testnet) bot. Run from the tradebot folder.
cd /d "%~dp0"
python -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt || goto :err
echo.
echo Keys: create a TESTNET key at https://testnet.binancefuture.com (API Key tab), then either
echo   setx BINANCE_API_KEY "your_testnet_key"
echo   setx BINANCE_API_SECRET "your_testnet_secret"
echo (open a NEW terminal afterwards) or save them in the dashboard: python dashboard.py
echo Then run run_demo.bat
pause
exit /b 0
:err
echo Setup failed. Is Python 3.10+ installed and in PATH?
pause
exit /b 1
