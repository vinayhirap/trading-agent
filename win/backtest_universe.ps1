Set-Location (Split-Path $PSScriptRoot)
& .\venv\Scripts\python.exe scripts\backtest_universe.py @args
