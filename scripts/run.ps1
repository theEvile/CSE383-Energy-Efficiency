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
    Write-Host 'CSE383 energy-efficiency project.'
    Write-Host 'Commands: test | train [--final-evaluation --confirm-frozen].'
    Write-Host 'Data present and validated; training blocks until decision gates D1-D4 are resolved.'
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
