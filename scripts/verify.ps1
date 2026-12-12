# Runs the project's test suite with whatever Python is available.
# Installs nothing. Preference: project .venv, then python on PATH.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$venvPy = Join-Path (Join-Path (Join-Path $root '.venv') 'Scripts') 'python.exe'
if (Test-Path -LiteralPath $venvPy) {
    $py = $venvPy
} else {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { Write-Host 'ERROR: no Python found (no .venv and no python on PATH).'; exit 1 }
    $py = $cmd.Source
}
& $py -c "import pytest" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'ERROR: pytest is not installed for this Python. Dependencies are installed in Phase 2.'
    exit 1
}
Push-Location $root
try {
    & $py -m pytest -q
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
