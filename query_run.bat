@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ====================================================================
echo      PHASE 10 ASYNC STREAMING GENERATION API LAUNCHER
echo ====================================================================
echo.

where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not found in PATH!
    pause
    exit /b 1
)

echo [STARTING] Starting Phase 10 API on http://127.0.0.1:8001 ...
echo [INFO] Press Ctrl+C in this terminal window to stop the server.
echo.

start "" "http://127.0.0.1:8001"

python -m uvicorn online.phase10.api:app --host 127.0.0.1 --port 8001
pause
