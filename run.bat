@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Creating the local Python environment...
  py -3 -m venv .venv
  if errorlevel 1 goto failed
)

echo Checking Python dependencies...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed

if not exist ".env" (
  echo Missing .env. Copy .env.example to .env and add your provider API key.
  goto failed
)

echo Starting Keshav Buddy...
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Startup failed. Check the message above and your .env configuration.
pause
exit /b 1
