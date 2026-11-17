@echo off
setlocal
echo ========================================================
echo   Starting DataPilot AI - Full Dev Mode (API + Vite UI)
echo ========================================================
cd /d "%~dp0"

if not defined VITE_API_URL set "VITE_API_URL=http://127.0.0.1:8787"

if not exist .venv\Scripts\python.exe (
  echo Virtual environment not found. Please run setup first.
  pause
  exit /b 1
)

echo Stopping existing DataPilot API and Vite listeners...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$root = [IO.Path]::GetFullPath('%~dp0').TrimEnd('\'); $servers = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like ('*' + $root + '\.venv\Scripts\python.exe*uvicorn agent.api:app*--port 8787*') }); $ids = @($servers | Select-Object -ExpandProperty ProcessId -Unique); foreach ($server in @($servers | Where-Object { $ids -notcontains [int]$_.ParentProcessId })) { & taskkill.exe /F /T /PID $server.ProcessId 2>$null | Out-Null }"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ports = @(8787, 5173); $owners = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $ports -contains $_.LocalPort } | Select-Object -ExpandProperty OwningProcess -Unique); foreach ($ownerId in $owners) { if ($ownerId -gt 4 -and $ownerId -ne $PID) { $owner = Get-Process -Id $ownerId -ErrorAction SilentlyContinue; if ($owner -and $owner.ProcessName -match '^(python|uvicorn|node|npm)$') { Stop-Process -Id $ownerId -Force -ErrorAction SilentlyContinue } } }"

echo Starting background services...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~dp0.venv\Scripts\python.exe' -ArgumentList '-m uvicorn agent.api:app --host 127.0.0.1 --port 8787 --reload --reload-dir agent' -WorkingDirectory '%~dp0' -WindowStyle Hidden"
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath 'cmd.exe' -ArgumentList '/c npm run dev' -WorkingDirectory '%~dp0frontend' -WindowStyle Hidden"

echo Waiting for API and Vite to initialize...
powershell -NoProfile -Command "Start-Sleep -Seconds 3"
echo Opening DataPilot AI Dashboard in Chrome browser...
start "DataPilot AI" chrome http://127.0.0.1:5173
