@echo off
REM ===========================================================================
REM  Start the brightness controller now, hidden in the background, without
REM  waiting for the next login. It runs with no window (pythonw.exe).
REM  Use Stop.bat to stop it. Avoid starting it twice -- two instances would
REM  fight over the single camera.
REM ===========================================================================
setlocal
cd /d "%~dp0"
set "PYW=%~dp0.venv\Scripts\pythonw.exe"

if not exist "%PYW%" (
    echo .venv not found. Run setup.bat first.
    pause
    exit /b 1
)

start "" "%PYW%" "%~dp0main.py" --background
echo Started hidden in the background. Use Stop.bat to stop it.
endlocal
