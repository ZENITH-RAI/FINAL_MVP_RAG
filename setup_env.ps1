# =============================================================================
# Automated Environment Setup Script for Windows PowerShell
# Usage: .\setup_env.ps1 [-Production]
# =============================================================================
[CmdletBinding()]
param (
    [switch]$Production
)

$ErrorActionPreference = "Stop"

Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host "  ENTERPRISE RAG PLATFORM: REPRODUCIBLE ENVIRONMENT SETUP (WINDOWS) " -ForegroundColor Cyan
Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Locate and Validate Python 3.10 / 3.11
$pythonCmd = $null
if (Get-Command "py" -ErrorAction SilentlyContinue) {
    $pyVersion = & py -3.10 --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        $pythonCmd = "py -3.10"
    } else {
        $pythonCmd = "python"
    }
} elseif (Get-Command "python" -ErrorAction SilentlyContinue) {
    $pythonCmd = "python"
} else {
    Write-Error "[ERROR] Python 3.10 or 3.11 not found in PATH. Please install Python from https://www.python.org/."
}

$rawVer = & $pythonCmd -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Write-Host "[INFO] Detected Python runtime version: $rawVer using '$pythonCmd'" -ForegroundColor Green
if ($rawVer -ne "3.10" -and $rawVer -ne "3.11") {
    Write-Warning "[WARN] Supported Python versions are 3.10.x and 3.11.x. Detected: $rawVer. Continuing..."
}

# 2. Virtual Environment Creation
$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "[SETUP] Creating isolated virtual environment at '$venvDir'..." -ForegroundColor Yellow
    & $pythonCmd -m venv $venvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[ERROR] Failed to create virtual environment."
    }
} else {
    Write-Host "[INFO] Existing virtual environment found at '$venvDir'." -ForegroundColor Green
}

# 3. Upgrade Core Pip Infrastructure
Write-Host "[SETUP] Upgrading pip, setuptools, and wheel inside virtual environment..." -ForegroundColor Yellow
& $venvPython -m pip install --upgrade pip setuptools wheel --quiet

# 4. Install Dependencies
$reqFile = if ($Production) { "requirements.txt" } else { "requirements-dev.txt" }
$reqPath = Join-Path $PSScriptRoot $reqFile

Write-Host "[SETUP] Installing dependencies from '$reqFile'..." -ForegroundColor Yellow
& $venvPython -m pip install -r $reqPath

if ($LASTEXITCODE -ne 0) {
    Write-Error "[ERROR] Dependency installation failed."
}

# 5. Verify Core Engine Imports
Write-Host "[VERIFY] Checking critical runtime modules..." -ForegroundColor Yellow
$verifyCmd = "import fastapi, uvicorn, asyncpg, psycopg2, pgvector, pydantic, numpy, torch, sentence_transformers; print('[OK] Core RAG dependencies verified successfully.')"
& $venvPython -c $verifyCmd

# 6. Check .env template
$envPath = Join-Path $PSScriptRoot ".env"
$envExample = Join-Path $PSScriptRoot ".env.example"
if (-not (Test-Path $envPath) -and (Test-Path $envExample)) {
    Write-Host "[NOTICE] No .env found. Copying .env.example to .env..." -ForegroundColor Magenta
    Copy-Item $envExample $envPath
    Write-Host "[ACTION REQUIRED] Review and update credentials in '$envPath'." -ForegroundColor Magenta
}

Write-Host ""
Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host " [SUCCESS] Environment setup is complete!                           " -ForegroundColor Green
Write-Host " To activate your environment in PowerShell:                        " -ForegroundColor White
Write-Host "   .\.venv\Scripts\Activate.ps1                                     " -ForegroundColor Yellow
Write-Host " To apply database migrations:                                      " -ForegroundColor White
Write-Host "   python -m migrations.runner apply                                " -ForegroundColor Yellow
Write-Host " To launch the Phase 10 Streaming API:                             " -ForegroundColor White
Write-Host "   .\query_run.bat                                                  " -ForegroundColor Yellow
Write-Host " To run deterministic test suite:                                   " -ForegroundColor White
Write-Host "   pytest online/test_feedback_and_promotion.py                     " -ForegroundColor Yellow
Write-Host "====================================================================" -ForegroundColor Cyan
