@echo off
REM ===========================================================================
REM  Run the controller in the foreground with the preview window.
REM  Use this to try it out or to calibrate. Close the window (or press q,
REM  or Ctrl+C) to stop.
REM
REM  You can pass extra flags, e.g.:   run.bat --debug
REM                                    run.bat --list-displays
REM ===========================================================================
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo .venv not found. Run setup.bat first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" main.py %*
endlocal
