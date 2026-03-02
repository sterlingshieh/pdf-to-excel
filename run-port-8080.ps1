# Same as run.ps1 but use port 8080 (if 8000 is blocked or in use).
Set-Location $PSScriptRoot
$port = 8080
Write-Host ""
Write-Host "Starting server on port $port..." -ForegroundColor Green
Write-Host "  Open in your browser: http://127.0.0.1:$port" -ForegroundColor Cyan
Write-Host "  Health check:         http://127.0.0.1:$port/health" -ForegroundColor Gray
Write-Host ""
Write-Host "Keep this window open. Press Ctrl+C to stop." -ForegroundColor Gray
Write-Host ""
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port $port
