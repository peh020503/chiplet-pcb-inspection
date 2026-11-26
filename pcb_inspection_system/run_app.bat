@echo off
chcp 65001 > nul
cd /d "%~dp0"

echo ==========================================
echo Chiplet Alignment Inspection System
echo ==========================================
echo Current folder: %cd%
echo.

if not exist "app.py" (
    echo [ERROR] app.py not found.
    echo run_app.bat must be inside the project folder.
    pause
    exit /b
)

if not exist ".venv\Scripts\python.exe" (
    echo [SETUP] Creating virtual environment...
    py -3.11 -m venv .venv

    if errorlevel 1 (
        echo [WARN] Python 3.11 failed. Trying default Python...
        py -m venv .venv
    )

    if not exist ".venv\Scripts\python.exe" (
        echo [ERROR] Failed to create .venv
        echo Install Python 3.10 or 3.11 and check "Add Python to PATH".
        pause
        exit /b
    )
)

echo [SETUP] Installing requirements...
".venv\Scripts\python.exe" -m pip install --upgrade pip

if exist "requirements.txt" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
) else if exist "requirements" (
    ".venv\Scripts\python.exe" -m pip install -r requirements
) else (
    ".venv\Scripts\python.exe" -m pip install opencv-python numpy pillow pyserial ultralytics pandas openpyxl matplotlib
)

echo.
echo [RUN] Starting app...
".venv\Scripts\python.exe" app.py

echo.
echo [END] Program closed or crashed.
pause