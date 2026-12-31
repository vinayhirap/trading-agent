# Saves the option chain on weekdays at 09:30, 12:00 and 15:00 (run once).
# Test the connection first:  powershell -ExecutionPolicy Bypass -File .\win\oi_log.ps1 -Check
# Undo:                       powershell -ExecutionPolicy Bypass -File .\win\oi_log.ps1 -Remove
param([switch]$Check, [switch]$Remove)
. "$PSScriptRoot\_common.ps1"

$TaskName = "TradingAgent option chain log"
if ($Check) {
    Run-Python scripts/oi_log.py --check
    return
}
if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Automation removed."
    return
}

if (-not (Test-Path $Python)) { throw "No venv found. Run win\setup.ps1 first." }
$Full = (Resolve-Path $Python).Path
$Pythonw = Join-Path (Split-Path $Full) "pythonw.exe"      # no console window
if (-not (Test-Path $Pythonw)) { $Pythonw = $Full }

$action = New-ScheduledTaskAction -Execute $Pythonw -Argument "scripts\oi_log.py" -WorkingDirectory $Project
$days = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
$triggers = @("09:30", "12:00", "15:00" | ForEach-Object { New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $_ })
# No catch-up for a missed time: a late reading would not be the reading the rules are tested on
$settings = New-ScheduledTaskSettingsSet -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 5)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $settings -Force | Out-Null
Write-Host "Done. Snapshots go to data\options\"
