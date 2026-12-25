@echo off
rem Creates the Python environment, installs the engine and copies the .mq5 files into MetaTrader 5.
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" goto install
py -3 -m venv .venv 2>nul || python -m venv .venv
if not exist ".venv\Scripts\python.exe" (
  echo Python 3.11 or newer was not found. Install it from python.org and run this file again.
  pause
  exit /b 1
)
:install
".venv\Scripts\python.exe" -m pip install -e . || goto failed
".venv\Scripts\python.exe" -m qts.cli mt5-install || goto failed
echo.
echo DONE. Next, in MetaTrader 5 press F4 and compile with F7:
echo   Scripts\QTS_ExportBars.mq5 and Experts\QTS_Replay.mq5
echo Then drag QTS_ExportBars onto the XAUUSD chart and run 2_make_signals.bat
pause
exit /b 0
:failed
echo.
echo FAILED. Send a screenshot of this window.
pause
exit /b 1
