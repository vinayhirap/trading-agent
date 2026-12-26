# Run once. Updates data and models on weekdays at 20:00 and starts the dashboard at sign-in.
# Undo:  powershell -ExecutionPolicy Bypass -File .\win\setup_auto.ps1 -Remove
param([switch]$Remove)
. "$PSScriptRoot\_common.ps1"

$TaskName = "TradingAgent ML update"
$Shortcut = Join-Path ([Environment]::GetFolderPath("Startup")) "TradingAgent dashboard.lnk"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Remove-Item $Shortcut -ErrorAction SilentlyContinue
    Write-Host "Automation removed."
    return
}

if (-not (Test-Path $Python)) { throw "No venv found. Run win\setup.ps1 first." }
$Full = (Resolve-Path $Python).Path
$Pythonw = Join-Path (Split-Path $Full) "pythonw.exe"      # no console window
if (-not (Test-Path $Pythonw)) { $Pythonw = $Full }

$action = New-ScheduledTaskAction -Execute $Pythonw -Argument "scripts\auto_ml.py" -WorkingDirectory $Project
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At "20:00"
# A missed run (laptop off or asleep) starts as soon as the laptop is available again
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 4)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null

$link = (New-Object -ComObject WScript.Shell).CreateShortcut($Shortcut)
$link.TargetPath = "powershell.exe"
$link.Arguments = "-WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSScriptRoot\run.ps1`""
$link.WorkingDirectory = $Project
$link.WindowStyle = 7
$link.Save()

Start-ScheduledTask -TaskName $TaskName
Write-Host "Done. An update is running now. The dashboard starts by itself from your next sign-in."
