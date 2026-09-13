@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ====================================================================
echo         ENTERPRISE MULTI-TENANT RAG WEB DASHBOARD LAUNCHER
echo ====================================================================
echo.

:: 1. Verify Python availability
where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not found in PATH!
    echo Please install Python or add it to your system environment variables.
    pause
    exit /b 1
)

:: 2. Launch FastAPI Server via Uvicorn
echo [STARTING] Starting Real-Time RAG Dashboard on http://127.0.0.1:8000 ...
echo [INFO] Press Ctrl+C in this terminal window to stop the server.
echo.

start "" "http://127.0.0.1:8000"

python -m uvicorn web.app:app --host 127.0.0.1 --port 8000
pause
