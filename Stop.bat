@echo off
REM ===========================================================================
REM  Stop the running background brightness controller cleanly and release the
REM  camera. This does NOT remove auto-start; it will return at your next
REM  login. Use uninstall_autostart.bat to remove it permanently.
REM ===========================================================================
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"

if exist "%PY%" (
    REM Ask the running instance to shut down cleanly (releases the camera and
    REM joins the brightness thread).
    "%PY%" main.py --stop
) else (
    echo .venv not found next to this script.
)

REM Give the clean shutdown a moment, then, as a fallback, end only the
REM pythonw process that is running THIS project's main.py --background,
REM so other Python programs are left untouched.
ping -n 3 127.0.0.1 >nul
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe'\" | Where-Object { $_.CommandLine -like '*main.py*--background*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1

echo Stopped.
endlocal
