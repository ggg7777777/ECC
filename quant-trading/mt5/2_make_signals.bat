@echo off
rem Reads qts_bars.csv from the MT5 common folder and writes qts_signals.csv next to it.
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Run 1_install.bat first.
  pause
  exit /b 1
)
set "EXTRA="
set "FULL="
if "%~1"=="" set /p "FULL=Test the whole history, ignoring the 10%% drawdown stop? [y/n]: "
if /i "%FULL%"=="y" set "EXTRA=--no-drawdown-stop"
".venv\Scripts\python.exe" -m qts.cli mt5-signals %EXTRA% %*
pause
