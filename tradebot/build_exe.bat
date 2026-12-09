@echo off
rem Builds dist\NeuroTrader.exe (one file). Run from this folder.
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --noconfirm --onefile --name NeuroTrader --add-data "dashboard.html;." --hidden-import ccxt.binance --hidden-import sklearn.ensemble._hist_gradient_boosting --collect-data ccxt --exclude-module matplotlib --exclude-module torch --exclude-module tkinter app.py
echo.
echo Done: dist\NeuroTrader.exe  (run it next to a data_cache-free folder; it creates state files beside itself)
pause
