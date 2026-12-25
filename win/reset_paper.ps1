. "$PSScriptRoot\_common.ps1"
$log = "data/paper_trades.json"
if (Test-Path $log) { Copy-Item $log ("data/paper_trades.backup-{0}.json" -f (Get-Date -Format yyyyMMdd-HHmmss)); Remove-Item $log }
Write-Host "Paper account reset. It restarts from INITIAL_CAPITAL in .env"
