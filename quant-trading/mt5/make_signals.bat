@echo off
rem Reads qts_bars.csv from the MT5 common folder and writes qts_signals.csv next to it.
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run: py -m venv .venv
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m qts.cli mt5-signals %*
pause
