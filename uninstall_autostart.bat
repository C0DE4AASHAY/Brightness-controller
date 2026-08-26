@echo off
REM ===========================================================================
REM  Remove auto-start and stop any running background instance.
REM ===========================================================================
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"

echo Stopping any running instance...
if exist "%PY%" "%PY%" main.py --stop

REM Give the clean shutdown a moment, then, as a fallback, end only the
REM pythonw running THIS project's main.py --background.
ping -n 3 127.0.0.1 >nul
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe'\" | Where-Object { $_.CommandLine -like '*main.py*--background*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1

echo Removing auto-start shortcut...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0autostart_shortcut.ps1" -Remove

echo.
echo Auto-start removed. It will no longer launch at login.
echo.
pause
endlocal
