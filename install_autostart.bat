@echo off
REM ===========================================================================
REM  Install the Finger-Gesture Brightness Controller to start automatically,
REM  hidden, at every login. Double-click this file.
REM
REM  It places a shortcut in your personal Startup folder that launches
REM    pythonw.exe main.py --background
REM  with no window. This needs NO administrator rights and is not affected by
REM  Smart App Control (it runs signed Python, not an unsigned .exe).
REM
REM  To undo:      uninstall_autostart.bat
REM  To stop now:  Stop.bat
REM ===========================================================================
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo.
    echo ERROR: .venv not found. Run setup.bat first.
    echo.
    pause
    exit /b 1
)

echo Installing auto-start (personal Startup folder, no admin needed)...
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0autostart_shortcut.ps1"
if errorlevel 1 (
    echo.
    echo ERROR: failed to install the auto-start shortcut.
    pause
    exit /b 1
)

echo.
echo Done. It will start hidden at your NEXT login.
echo.
echo NOTE: while it is running your webcam is in use, so other apps
echo   (Zoom, Teams, Camera) cannot use it at the same time. Run Stop.bat to
echo   release the camera, or uninstall_autostart.bat to remove auto-start.
echo.
choice /C YN /M "Start it now as well"
if errorlevel 2 goto :end
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py" --background
echo Started. The camera is now active in the background.

:end
echo.
pause
endlocal
