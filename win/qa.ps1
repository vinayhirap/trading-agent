# Full test of the dashboard. Your paper account, alerts and data are not changed.
#   .\win\qa.ps1              offline, deterministic, works any day
#   .\win\qa.ps1 --live        also check real feeds (run in market hours)
#   .\win\qa.ps1 --headed      watch the browser click through the pages
. "$PSScriptRoot\_common.ps1"

$extra = @($args)
if ($extra -contains "--headed") {
    $env:QA_HEADED = "1"
    $extra = @($extra | Where-Object { $_ -ne "--headed" })
}

& $Python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('playwright') else 1)"
if ($LASTEXITCODE -ne 0) { Run-Python -m pip install -r qa\requirements.txt }
Run-Python -m playwright install chromium

Write-Host "`n[1/2] Unit tests" -ForegroundColor Cyan
& $Python -m pytest -q tests
$unit = $LASTEXITCODE

Write-Host "`n[2/2] Full functional test (about 8 minutes)" -ForegroundColor Cyan
& $Python -m pytest qa -v --tb=short -p no:cacheprovider @extra
$full = $LASTEXITCODE

$unitText = if ($unit -eq 0) { "passed" } else { "FAILED" }
Write-Host "`nUnit tests: $unitText"
Write-Host "Report:     $Project\logs\qa\report.md"
if ($unit -ne 0 -or $full -ne 0) { exit 1 }
