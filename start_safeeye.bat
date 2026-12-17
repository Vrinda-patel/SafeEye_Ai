@echo off
rem Starts SafeEye: camera workers + API + dashboard. Close this window (or Ctrl+C) to stop.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Follow "Quick Start" in README.md first.
    pause
    exit /b 1
)
if not exist "config\cameras.yaml" (
    echo [INFO] config\cameras.yaml not found - creating it from the example. Edit it to add your cameras.
    copy "config\cameras.example.yaml" "config\cameras.yaml" >nul
)
echo Starting SafeEye...  Dashboard: http://localhost:8501   API: http://localhost:8000/docs
echo.
".venv\Scripts\python.exe" -m safeeye run --ui
pause
