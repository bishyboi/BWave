# Creates .venv and installs dependencies. Usage: .\scripts\setup_venv.ps1 [-Dev] [-Python 3.13]
param(
    [switch]$Dev,
    [string]$Python = "3.13"
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment with Python $Python..."
    py "-$Python" -m venv .venv
}

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip

$requirements = if ($Dev) { "requirements-dev.txt" } else { "requirements.txt" }
& $venvPython -m pip install -r $requirements

Write-Host ""
Write-Host "Done. Activate with:  .\.venv\Scripts\Activate.ps1"
Write-Host "Run the app with:     streamlit run app.py"
