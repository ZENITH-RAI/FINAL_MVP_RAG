@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
title Enterprise RAG Platform -- Launcher

cls
echo.
echo  ================================================================
echo        ENTERPRISE MULTI-TENANT RAG PLATFORM -- LAUNCHER
echo        Phases 1-10  *  pgvector  *  Gemini  *  FastAPI
echo  ================================================================
echo.

:: ================================================================
:: STEP 1 -- DETECT PYTHON
:: ================================================================
echo  [1/5] Detecting Python interpreter...

set "PYTHON_EXEC="

if defined VIRTUAL_ENV (
    if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
        set "PYTHON_EXEC=%VIRTUAL_ENV%\Scripts\python.exe"
        echo        OK  Using active venv: %VIRTUAL_ENV%
        goto :PYTHON_FOUND
    )
)

if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXEC=%~dp0.venv\Scripts\python.exe"
    echo        OK  Found .venv at project root
    goto :PYTHON_FOUND
)

if exist "%~dp0venv\Scripts\python.exe" (
    set "PYTHON_EXEC=%~dp0venv\Scripts\python.exe"
    echo        OK  Found venv at project root
    goto :PYTHON_FOUND
)

where python >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set "PYTHON_EXEC=python"
    echo        WARN  No venv found -- using system Python
    goto :PYTHON_FOUND
)

echo        ERROR  Python not found in .venv, venv, or system PATH!
echo               Run setup_env.ps1 to create the virtual environment.
goto :FAIL

:PYTHON_FOUND
for /f "tokens=*" %%V in ('"%PYTHON_EXEC%" --version 2^>^&1') do echo              %%V

:: ================================================================
:: STEP 2 -- CHECK .env
:: ================================================================
echo.
echo  [2/5] Checking environment configuration...

if not exist "%~dp0.env" (
    echo        ERROR  .env file not found.
    echo               Copy .env.example to .env and fill in your credentials.
    goto :FAIL
)
echo        OK  .env file found

:: Warn if GEMINI_API_KEY is obviously unset
set "GEM_KEY_FOUND=0"
for /f "usebackq tokens=1,* delims==" %%A in ("%~dp0.env") do (
    if "%%A"=="GEMINI_API_KEY" (
        if not "%%B"=="" (
            if not "%%B"=="your_gemini_api_key_here" (
                set "GEM_KEY_FOUND=1"
            )
        )
    )
)
if "%GEM_KEY_FOUND%"=="1" (
    echo        OK  GEMINI_API_KEY detected
) else (
    echo        WARN  GEMINI_API_KEY is missing or placeholder -- Gemini calls will fail
)

:: Read DB connection from .env
set "PG_HOST=localhost"
set "PG_PORT=5432"
set "PG_DB=Ragstore"
set "PG_USER=postgres"

for /f "usebackq tokens=1,* delims==" %%A in ("%~dp0.env") do (
    if "%%A"=="POSTGRES_HOST"  set "PG_HOST=%%B"
    if "%%A"=="POSTGRES_PORT"  set "PG_PORT=%%B"
    if "%%A"=="POSTGRES_DB"    set "PG_DB=%%B"
    if "%%A"=="POSTGRES_USER"  set "PG_USER=%%B"
)

:: ================================================================
:: STEP 3 -- CHECK / START POSTGRESQL
:: ================================================================
echo.
echo  [3/5] Checking PostgreSQL ^(%PG_HOST%:%PG_PORT%^)...

powershell -Command "$t = try { New-Object Net.Sockets.TcpClient('%PG_HOST%', %PG_PORT%) } catch { $null }; if ($t) { $t.Close(); exit 0 } else { exit 1 }" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo        OK  PostgreSQL is reachable  [DB: %PG_DB%  User: %PG_USER%]
    goto :PG_READY
)

echo        WARN  PostgreSQL not reachable -- trying to start Windows service...

set "PG_SERVICE_STARTED=0"
for %%S in (postgresql-x64-17 postgresql-x64-16 postgresql-x64-15 postgresql-x64-14 postgresql-x64-13 postgresql postgresql-16 postgresql-17) do (
    if "!PG_SERVICE_STARTED!"=="0" (
        sc query "%%S" >nul 2>&1
        if !ERRORLEVEL! EQU 0 (
            echo              Trying service: %%S
            net start "%%S" >nul 2>&1
            if !ERRORLEVEL! EQU 0 (
                set "PG_SERVICE_STARTED=1"
                echo        OK  Started PostgreSQL service: %%S
            )
        )
    )
)

if "%PG_SERVICE_STARTED%"=="0" (
    echo.
    echo        ERROR  Could not auto-start PostgreSQL.
    echo               Please start it manually, then re-run runner.bat
    echo.
    echo               Common start commands:
    echo                 net start postgresql-x64-17
    echo                 pg_ctl start -D "C:\Program Files\PostgreSQL\17\data"
    echo.
    goto :FAIL
)

:: Wait up to 15s for Postgres to be ready
echo              Waiting for PostgreSQL to become ready...
set "PG_WAIT_OK=0"
for /l %%i in (1,1,15) do (
    if "!PG_WAIT_OK!"=="0" (
        powershell -Command "$t = try { New-Object Net.Sockets.TcpClient('%PG_HOST%', %PG_PORT%) } catch { $null }; if ($t) { $t.Close(); exit 0 } else { exit 1 }" >nul 2>&1
        if !ERRORLEVEL! EQU 0 (
            set "PG_WAIT_OK=1"
            echo        OK  PostgreSQL ready after %%i second(s^)
        ) else (
            timeout /t 1 /nobreak >nul
        )
    )
)
if "%PG_WAIT_OK%"=="0" (
    echo        ERROR  PostgreSQL still not reachable after 15 seconds. Aborting.
    goto :FAIL
)

:PG_READY

:: ================================================================
:: STEP 4 -- RUN DATABASE MIGRATIONS
:: ================================================================
echo.
echo  [4/5] Running database migrations...

"%PYTHON_EXEC%" -m migrations.runner apply 2>&1
set "MIGRATION_RC=%ERRORLEVEL%"

if %MIGRATION_RC% EQU 0 (
    echo        OK  All migrations applied successfully
) else (
    echo        WARN  Migration runner returned exit code %MIGRATION_RC%
    echo              This is normal if the schema is already up to date.
    echo              Check output above for any real errors.
)

:: ================================================================
:: STEP 5 -- START WEB SERVER
:: ================================================================
echo.
echo  [5/5] Starting RAG web server on http://127.0.0.1:8000 ...

:: Launch the server in a separate named terminal window
start "RAG Platform -- Server [Ctrl+C to stop]" cmd /k ^
    ""%PYTHON_EXEC%" -m uvicorn web.app:app --host 127.0.0.1 --port 8000 --reload && pause"

echo        Waiting for server to become ready...
set "SRV_WAIT_OK=0"
for /l %%i in (1,1,25) do (
    if "!SRV_WAIT_OK!"=="0" (
        powershell -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health/live' -UseBasicParsing -TimeoutSec 1 -ErrorAction Stop; exit 0 } catch { exit 1 }" >nul 2>&1
        if !ERRORLEVEL! EQU 0 (
            set "SRV_WAIT_OK=1"
            echo        OK  Server is ready ^(%%i second(s^))
        ) else (
            timeout /t 1 /nobreak >nul
        )
    )
)

if "%SRV_WAIT_OK%"=="0" (
    echo        WARN  Health check timed out -- opening browsers anyway
    echo              The server may still be loading models.
)

:: ================================================================
:: OPEN BROWSER TABS
:: ================================================================
echo.
echo  Opening active portals in your default browser...

start "" "http://127.0.0.1:8000/client"
timeout /t 1 /nobreak >nul
start "" "http://127.0.0.1:8000/admin"

echo        OK  Opened /client and /admin

:: ================================================================
:: DONE
:: ================================================================
echo.
echo  ================================================================
echo        PLATFORM IS RUNNING
echo  ================================================================
echo.
echo    Chat Client   --  http://127.0.0.1:8000/client
echo    Admin Panel   --  http://127.0.0.1:8000/admin
echo    Health Probe  --  http://127.0.0.1:8000/health/ready
echo    API Docs      --  http://127.0.0.1:8000/docs
echo.
echo    Server logs are in the "RAG Platform -- Server" window.
echo    Close that window (or press Ctrl+C in it) to stop the server.
echo.
echo  ================================================================
echo.
pause
exit /b 0

:: ================================================================
:FAIL
echo.
echo  ================================================================
echo        LAUNCH FAILED -- Fix errors above and re-run runner.bat
echo  ================================================================
echo.
pause
exit /b 1
