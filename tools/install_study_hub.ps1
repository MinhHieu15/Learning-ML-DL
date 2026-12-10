# Install the Study Hub: Start Menu shortcuts and daily reminders (Task Scheduler).
# It replaces the two "LA Reminder" tasks: they are disabled, not deleted
# (turn them back on in Task Scheduler if you want the old app).
#
#   .\tools\install_study_hub.ps1
#   .\tools\install_study_hub.ps1 -Uninstall

param([switch]$Uninstall)
$ErrorActionPreference = "Stop"

$tools   = $PSScriptRoot
$app     = Join-Path $tools "study_hub.py"
$icon    = Join-Path $tools "study_hub.ico"
$pythonw = "D:\ml-env\Scripts\pythonw.exe"
$menu    = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$names   = @("Study Hub - morning plan", "Study Hub - evening check")

if ($Uninstall) {
    foreach ($n in $names) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue }
    Remove-Item (Join-Path $menu "Study Hub.lnk"), (Join-Path $menu "Study Hub - Week.lnk") -ErrorAction SilentlyContinue
    Get-ScheduledTask -TaskName "LA Reminder*" -ErrorAction SilentlyContinue | Enable-ScheduledTask | Out-Null
    Write-Host "Study Hub removed, LA Reminder tasks enabled again."
    exit 0
}

if (-not (Test-Path $pythonw)) { throw "Not found: $pythonw. Run setup_env.ps1 first." }

# Start Menu shortcuts
$shell = New-Object -ComObject WScript.Shell
foreach ($s in @(@("Study Hub", ""), @("Study Hub - Week", " --week"))) {
    $lnk = $shell.CreateShortcut((Join-Path $menu ($s[0] + ".lnk")))
    $lnk.TargetPath = $pythonw
    $lnk.Arguments = "`"$app`"" + $s[1]
    $lnk.WorkingDirectory = Split-Path $tools
    $lnk.IconLocation = "$icon,0"
    $lnk.Description = "Daily study plan: Linear Algebra + ML/DL"
    $lnk.Save()
}

# Daily reminders
$morning = New-ScheduledTaskAction -Execute $pythonw -Argument "`"$app`"" -WorkingDirectory (Split-Path $tools)
$evening = New-ScheduledTaskAction -Execute $pythonw -Argument "`"$app`" --check" -WorkingDirectory (Split-Path $tools)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
Register-ScheduledTask -TaskName $names[0] -Action $morning -Settings $settings -Force `
    -Trigger @((New-ScheduledTaskTrigger -Daily -At 9:00), (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME)) | Out-Null
Register-ScheduledTask -TaskName $names[1] -Action $evening -Settings $settings -Force `
    -Trigger @((New-ScheduledTaskTrigger -Daily -At 20:00), (New-ScheduledTaskTrigger -Daily -At 22:30)) | Out-Null

# The hub covers the LA repo too, so the old reminder would open a second window
Get-ScheduledTask -TaskName "LA Reminder*" -ErrorAction SilentlyContinue | Disable-ScheduledTask | Out-Null

Write-Host "Study Hub installed: Start Menu > Study Hub. Reminders at 9:00, at logon, 20:00 and 22:30."
