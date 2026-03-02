# Start the PDF-to-Excel web app. Keep this window open while using the app.
Set-Location $PSScriptRoot
$port = 8000
Write-Host ""
Write-Host "Starting server..." -ForegroundColor Green
Write-Host "  Open in your browser: http://127.0.0.1:$port" -ForegroundColor Cyan
Write-Host "  Or:                  http://localhost:$port" -ForegroundColor Cyan
Write-Host "  Health check:         http://127.0.0.1:$port/health" -ForegroundColor Gray
Write-Host ""
Write-Host "Keep this window open. Press Ctrl+C to stop." -ForegroundColor Gray
Write-Host ""
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port $port
