# Run once. Updates the astrology page's signals on weekdays at 16:00 and again at 08:00.
# Undo:  powershell -ExecutionPolicy Bypass -File .\win\astro_auto.ps1 -Remove
param([switch]$Remove)
. "$PSScriptRoot\_common.ps1"

$TaskName = "TradingAgent astro signals"
if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Automation removed."
    return
}

if (-not (Test-Path $Python)) { throw "No venv found. Run win\setup.ps1 first." }
$Full = (Resolve-Path $Python).Path
$Pythonw = Join-Path (Split-Path $Full) "pythonw.exe"      # no console window
if (-not (Test-Path $Pythonw)) { $Pythonw = $Full }

$action = New-ScheduledTaskAction -Execute $Pythonw -Argument "scripts\astro_backtest.py" -WorkingDirectory $Project
$days = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
$triggers = @("16:00", "08:00" | ForEach-Object { New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $_ })
# A missed run (laptop off or asleep) starts as soon as the laptop is available again
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $settings -Force | Out-Null

Start-ScheduledTask -TaskName $TaskName
Write-Host "Done. An update is running now. Log: logs\astro.log"
