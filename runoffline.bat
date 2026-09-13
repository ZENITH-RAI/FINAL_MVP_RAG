@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ====================================================================
echo             END-TO-END OFFLINE RAG PIPELINE RUNNER
echo ====================================================================
echo.

:: 1. Verify Python availability
where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not found in PATH!
    echo Please install Python or add it to your system environment variables.
    goto :FAIL
)

:: 2. Verify .env file
if not exist "%~dp0.env" (
    if not exist "%~dp0offline\.env" (
        echo [WARNING] No .env file found in %~dp0 or %~dp0offline\
        echo Ensure GEMINI_API_KEY and PostgreSQL credentials are set.
        echo.
    )
)

:: 3. Verify PDF store directory
set "PDF_DIR=%~dp0offline\stores\pdf_store"
if not exist "%PDF_DIR%" (
    mkdir "%PDF_DIR%"
)

:: 4. Check if any PDFs exist
set "PDF_COUNT=0"
for %%F in ("%PDF_DIR%\*.pdf") do (
    set /a PDF_COUNT+=1
)

echo [INFO] PDF Store Directory: %PDF_DIR%
echo [INFO] Detected PDF Document(s): %PDF_COUNT%
echo.

if %PDF_COUNT% EQU 0 (
    echo [NOTICE] No PDF files were found in offline\stores\pdf_store\
    echo Existing documents in chunks/embed store will be processed if available.
    echo To process new documents, place your PDF files into:
    echo   %PDF_DIR%
    echo.
)

:: 5. Execute Master Offline Pipeline
echo [STARTING] Executing all offline phases (1 -^> 2 -^> 2.5 -^> 3 -^> 5 -^> 6)...
echo.

python "%~dp0run_offline_pipeline.py" %*

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ====================================================================
    echo                         [COMPLETE]
    echo  All documents have been processed and stored in PostgreSQL!
    echo  Database: Ragstore  ^|  Table: document_chunks  ^|  Index: HNSW
    echo ====================================================================
    echo.
    pause
    exit /b 0
) else (
    echo.
    echo ====================================================================
    echo                    [PROBLEMS DETECTED]
    echo  The offline pipeline encountered an error during execution.
    echo  Please review the error trace above to resolve the problem.
    echo ====================================================================
    echo.
    pause
    exit /b 1
)

:FAIL
echo.
echo ====================================================================
echo                    [EXECUTION ABORTED]
echo ====================================================================
echo.
pause
exit /b 1
