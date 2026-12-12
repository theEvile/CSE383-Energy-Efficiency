# Project command runner. Usage: .\scripts\run.ps1 [info|test|train] [extra args]
# Installs nothing; sets PYTHONPATH for the child process only.
param(
    [ValidateSet('info', 'test', 'train')]
    [string]$Command = 'info',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

if ($Command -eq 'info') {
    Write-Host 'CSE383 energy-efficiency project (Phase 1 scaffold).'
    Write-Host 'Commands: test | train [--final-evaluation --confirm-frozen]. Blocked until decisions and data are in place.'
    exit 0
}
if ($Command -eq 'test') {
    & (Join-Path $PSScriptRoot 'verify.ps1')
    exit $LASTEXITCODE
}

$venvPy = Join-Path (Join-Path (Join-Path $root '.venv') 'Scripts') 'python.exe'
if (Test-Path -LiteralPath $venvPy) { $py = $venvPy }
else {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { Write-Host 'ERROR: no Python found.'; exit 1 }
    $py = $cmd.Source
}
$previous = $env:PYTHONPATH
$env:PYTHONPATH = Join-Path $root 'src'
try {
    & $py -m cse383_pipeline.train @Rest
    exit $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $previous
}
