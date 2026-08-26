@echo off
REM ===========================================================================
REM  One-time setup for the Finger-Gesture Brightness Controller.
REM
REM  Double-click this file. It will:
REM    1. create a private virtual environment (.venv) next to these files,
REM    2. install the Python dependencies from requirements.txt,
REM    3. run a camera-free self-check (this also downloads the ~7.5 MB
REM       hand-tracking model the first time).
REM
REM  You only need to run this once. After it succeeds:
REM    - run.bat                 -> try it now, with the preview window
REM    - install_autostart.bat   -> start it hidden at every login
REM ===========================================================================
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo.
    echo ERROR: Python was not found on your PATH.
    echo Install 64-bit Python 3.10-3.14 from python.org or the Microsoft Store,
    echo make sure "Add to PATH" is ticked, then run this again.
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment ^(.venv^)...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: could not create the virtual environment.
        pause
        exit /b 1
    )
)

echo Upgrading pip...
call ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul

echo.
echo Installing dependencies. The first time this can take several minutes
echo (MediaPipe and OpenCV are large). Please wait...
echo.
call ".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: dependency installation failed. Scroll up for the reason.
    pause
    exit /b 1
)

echo.
echo Running self-check (no camera is opened)...
call ".venv\Scripts\python.exe" main.py --check
if errorlevel 1 (
    echo.
    echo ERROR: the self-check failed. Scroll up for the reason.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Setup complete.
echo    run.bat                 - try it now with the preview window
echo    install_autostart.bat   - start it hidden at every login
echo ============================================================
echo.
pause
endlocal
