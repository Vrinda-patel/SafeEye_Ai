@echo off
cd /d "%~dp0"
echo Starting SafetyEye Streamlit Application on http://localhost:8501 ...
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
) else (
    echo [WARN] .venv not found - using global Python. See README "Quick Start".
    python -m streamlit run app.py --server.port 8501
)
pause
