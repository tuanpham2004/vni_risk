$TaskName = "VNI_Risk_Update"
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
Write-Host "Đã xóa Scheduled Task '$TaskName' (nếu tồn tại)."
