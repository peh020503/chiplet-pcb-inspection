@echo off
cd /d "%~dp0\.."

if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe tools\find_camera_id.py
) else (
    python tools\find_camera_id.py
)

pause
