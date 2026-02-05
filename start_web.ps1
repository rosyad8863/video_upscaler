# Video Upscaler - Web Interface Launcher (PowerShell)
# =====================================================

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   Video Upscaler - Web Interface" -ForegroundColor Cyan  
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Set Python path for dependencies
$env:PYTHONPATH = "D:\pylibs"

# Change to script directory
Set-Location $PSScriptRoot

Write-Host "Starting web server..." -ForegroundColor Green
Write-Host "Open browser at: http://localhost:7860" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Gray
Write-Host ""

python web_app.py
