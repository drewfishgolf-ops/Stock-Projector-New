#Requires -Version 5.1
<#
.SYNOPSIS
    Launch Stock Projector.

.DESCRIPTION
    Calls the virtual environment's python.exe directly, so no activation and
    no execution-policy prompt. Run .\setup.ps1 first if .venv does not exist.

.EXAMPLE
    .\run.ps1

.EXAMPLE
    .\run.ps1 -Port 8600 -NoBrowser
#>
[CmdletBinding()]
param(
    [int]    $Port = 8501,
    [switch] $NoBrowser
)

$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
if (-not $root) { $root = (Get-Location).Path }

$venvPy = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPy)) {
    Write-Error "No virtual environment found at $venvPy`nRun .\setup.ps1 first."
    exit 1
}

$appPy = Join-Path $root 'app.py'
if (-not (Test-Path $appPy)) {
    Write-Error "app.py not found in $root"
    exit 1
}

$streamlitArgs = @('-m', 'streamlit', 'run', $appPy, '--server.port', $Port)
if ($NoBrowser) { $streamlitArgs += @('--server.headless', 'true') }

Write-Host "Starting Stock Projector on http://localhost:$Port" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop.`n" -ForegroundColor DarkGray

& $venvPy @streamlitArgs
