"""Run this before starting the app to catch import/syntax errors."""
import sys
sys.path.insert(0, ".")
try:
    from backend.main import app
    print("OK: Backend loads with no errors. You can run run.bat or run.ps1.")
except Exception as e:
    print(f"Error: {e}", file=sys.stderr)
    sys.exit(1)
