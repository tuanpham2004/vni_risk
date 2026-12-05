$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "Chưa tìm thấy môi trường .venv." -ForegroundColor Yellow
    Write-Host "Chạy các lệnh cài đặt trong README_INSTALL.txt trước."
    exit 1
}
Set-Location $ProjectDir
& $Python -m streamlit run app.py
