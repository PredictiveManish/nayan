@echo off
REM Double-click launcher for Windows. Sets everything up once, then opens Nayan.
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
  echo Python 3 is not installed.
  echo Install it from https://www.python.org/downloads/ and run this again.
  echo IMPORTANT: tick "Add Python to PATH" in the installer.
  pause
  exit /b 1
)

if not exist .venv (
  echo First run: setting up, about a minute...
  py -3 -m venv .venv
)

set PIP_USER=
set PIP_TARGET=
call .venv\Scripts\activate.bat
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -e .

echo.
echo Starting Nayan. Your browser should open at http://127.0.0.1:8765
echo Leave this window open. Press Ctrl+C to stop.
echo.
nayan serve
pause
