@echo off
cd /d "%~dp0"
echo.
echo Starting server...
echo   Open in your browser: http://127.0.0.1:8000
echo   Or:                  http://localhost:8000
echo   Health check:        http://127.0.0.1:8000/health
echo.
echo Keep this window open. Press Ctrl+C to stop.
echo.
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
pause
