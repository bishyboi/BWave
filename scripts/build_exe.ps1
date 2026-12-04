# Builds the standalone dist\BWave.exe with PyInstaller.
# Usage: .\scripts\build_exe.ps1 [-Python 3.13]
# Uses a dedicated .venv-build holding only the runtime requirements, so notebook and
# test tooling never ends up inside the executable.
param(
    [string]$Python = "3.13"
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path ".venv-build")) {
    Write-Host "Creating build environment with Python $Python..."
    py "-$Python" -m venv .venv-build
}

$venvPython = Join-Path $root ".venv-build\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt "pyinstaller>=6.10"
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

& $venvPython -m PyInstaller --noconfirm --clean bwave.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

Write-Host ""
Write-Host "Done. Executable: $(Join-Path $root 'dist\BWave.exe')"
