#Requires -Version 5.1
<#
.SYNOPSIS
    One-time setup for Stock Projector: creates the virtual environment,
    installs dependencies, and fills in any missing folders or files.

.DESCRIPTION
    Deliberately never calls Activate.ps1. Activation is what trips the
    PowerShell execution policy; calling the venv's python.exe directly does
    the same job with none of the friction.

.EXAMPLE
    .\setup.ps1

.EXAMPLE
    .\setup.ps1 -Recreate      # blow away .venv and start clean
#>
[CmdletBinding()]
param(
    [string] $Root = $PSScriptRoot,
    [switch] $Recreate
)

$ErrorActionPreference = 'Stop'

if (-not $Root) { $Root = (Get-Location).Path }
Write-Host "Project root: $Root" -ForegroundColor Cyan

# --- locate a Python interpreter -------------------------------------------
$pyExe  = $null
$pyArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    $pyExe = 'py'; $pyArgs = @('-3')
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pyExe = 'python'
} else {
    throw "No Python on PATH. Install from python.org and tick 'Add python.exe to PATH' during setup."
}

$version = (& $pyExe @pyArgs --version) 2>&1
Write-Host "Using $pyExe $($pyArgs -join ' ')  ->  $version" -ForegroundColor Cyan

# Windows Store stubs are a common trap: they resolve but cannot create venvs
if ($version -notmatch 'Python 3\.(9|1[0-9])') {
    Write-Warning "Python 3.9+ recommended. Found: $version"
}

# --- folders and package marker --------------------------------------------
foreach ($dir in @('src', 'data', '.streamlit')) {
    $p = Join-Path $Root $dir
    if (-not (Test-Path $p)) {
        New-Item -ItemType Directory -Path $p -Force | Out-Null
        Write-Host "created $dir\" -ForegroundColor DarkGray
    }
}

# src\__init__.py must exist and stay empty - it is what makes src importable
$initPy = Join-Path $Root 'src\__init__.py'
if (-not (Test-Path $initPy)) {
    New-Item -ItemType File -Path $initPy -Force | Out-Null
    Write-Host "created src\__init__.py" -ForegroundColor DarkGray
}

$watch = Join-Path $Root 'data\watchlist.json'
if (-not (Test-Path $watch)) {
    '["AAPL","MSFT","AMD","F","PFE","KO"]' | Set-Content -Path $watch -Encoding UTF8
    Write-Host "created data\watchlist.json" -ForegroundColor DarkGray
}

# --- virtual environment ----------------------------------------------------
$venv   = Join-Path $Root '.venv'
$venvPy = Join-Path $venv 'Scripts\python.exe'

if ($Recreate -and (Test-Path $venv)) {
    Write-Host "Removing existing .venv ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $venv
}

if (-not (Test-Path $venvPy)) {
    Write-Host "Creating virtual environment ..." -ForegroundColor Cyan
    & $pyExe @pyArgs -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed (exit $LASTEXITCODE)" }
} else {
    Write-Host "Virtual environment already present." -ForegroundColor DarkGray
}

if (-not (Test-Path $venvPy)) {
    throw "Expected $venvPy after venv creation but it is missing. If 'python' points at the Microsoft Store stub, install real Python from python.org."
}

# --- dependencies -----------------------------------------------------------
$req = Join-Path $Root 'requirements.txt'
if (-not (Test-Path $req)) { throw "requirements.txt not found in $Root" }

Write-Host "Upgrading pip ..." -ForegroundColor Cyan
& $venvPy -m pip install --upgrade pip --quiet
Write-Host "Installing dependencies (this takes a minute) ..." -ForegroundColor Cyan
& $venvPy -m pip install -r $req
if ($LASTEXITCODE -ne 0) { throw "pip install failed (exit $LASTEXITCODE)" }

# --- verify -----------------------------------------------------------------
Write-Host "`nVerifying imports ..." -ForegroundColor Cyan
& $venvPy -c "import streamlit, yfinance, pandas, numpy, sklearn, plotly; print('all packages import cleanly')"
if ($LASTEXITCODE -ne 0) { throw "import check failed" }

Write-Host "`nSetup complete. Start the app with:" -ForegroundColor Green
Write-Host "    .\run.ps1" -ForegroundColor Green
