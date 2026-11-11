@echo off
setlocal
echo ========================================================
echo   Starting DataPilot AI - Full Dev Mode (API + Vite UI)
echo ========================================================
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
  echo Virtual environment not found. Please run setup first.
  pause
  exit /b 1
)

start "DataPilot AI API (Port 8787)" cmd /k "call .venv\Scripts\activate.bat && python -m uvicorn agent.api:app --host 127.0.0.1 --port 8787 --reload --reload-dir agent"
start "DataPilot UI Vite Dev Server (Port 5173)" cmd /k "cd frontend && npm run dev"
timeout /t 3 /nobreak >nul
start http://127.0.0.1:5173
