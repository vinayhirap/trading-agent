# Shared setup: finds the project folder and its Python. Dot-sourced by the other scripts.
$ErrorActionPreference = "Stop"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = $Project
$Python = "python"
foreach ($c in @("venv\Scripts\python.exe", ".venv\Scripts\python.exe")) {
    $full = Join-Path $Project $c
    if (Test-Path $full) { $Python = $full; break }
}
function Run-Python {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
}
