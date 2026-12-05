# Run this script in PowerShell after creating the .venv environment.
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$Script = Join-Path $ProjectDir "scripts\scheduled_update.py"
$TaskName = "VNI_Risk_Update"

if (-not (Test-Path $Python)) {
    throw "Không tìm thấy Python trong .venv. Hãy tạo môi trường và cài requirements trước."
}
if (-not (Test-Path $Script)) {
    throw "Không tìm thấy scripts\scheduled_update.py"
}

$Action = New-ScheduledTaskAction -Execute $Python -Argument "`"$Script`"" -WorkingDirectory $ProjectDir
$Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 4:45PM
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 20)
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
    -Description "Fetch completed VN-Index daily bars and update VN-Risk AI data." -Force | Out-Null
Write-Host "Đã tạo Scheduled Task '$TaskName' chạy 16:45 từ thứ Hai đến thứ Sáu."
