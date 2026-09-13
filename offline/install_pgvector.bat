@echo off
cd /d "%~dp0"
echo ===================================================
echo Installing pgvector for PostgreSQL 18
echo ===================================================
copy /Y "pgvector_install_files\lib\vector.dll" "C:\Program Files\PostgreSQL\18\lib\"
copy /Y "pgvector_install_files\share\extension\*" "C:\Program Files\PostgreSQL\18\share\extension\"
echo.
echo Verification:
if exist "C:\Program Files\PostgreSQL\18\share\extension\vector.control" (
    echo [SUCCESS] pgvector extension files installed successfully into PostgreSQL 18!
) else (
    echo [ERROR] Failed to install. Please make sure to right-click and select "Run as administrator".
)
pause
