@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set YOLO_CONFIG_DIR=%~dp0.yolo
set YOLO_OFFLINE=true
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
    echo Python environment missing. Please restore .venv first.
    pause
    exit /b 1
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py"
