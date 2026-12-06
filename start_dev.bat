@echo off
setlocal

cd /d "%~dp0"
if errorlevel 1 (
  echo ERROR: Could not change to the DataPilot project directory.
  exit /b 1
)

if not defined VITE_API_URL set "VITE_API_URL=http://127.0.0.1:8787"

if not exist ".env" if exist ".env.example" (
  copy /Y ".env.example" ".env" >nul
  if errorlevel 1 (
    echo ERROR: Could not create .env from .env.example.
    exit /b 1
  )
)

if not exist ".venv\Scripts\python.exe" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo ERROR: Python is required to create .venv. Install Python and add it to PATH.
    exit /b 1
  )
  python --version >nul 2>nul
  if errorlevel 1 (
    echo ERROR: The Python command could not start. Install Python and add it to PATH.
    exit /b 1
  )
  echo Creating the project virtual environment...
  python -m venv .venv
  if errorlevel 1 (
    echo ERROR: Could not create .venv with python -m venv.
    exit /b 1
  )
)

set "DATAPILOT_PYTHON=%CD%\.venv\Scripts\python.exe"
"%DATAPILOT_PYTHON%" -c "import fastapi, uvicorn, duckdb, pandas, openpyxl, python_calamine" >nul 2>nul
if errorlevel 1 (
  echo Installing required Python dependencies...
  "%DATAPILOT_PYTHON%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo ERROR: Could not install Python dependencies from requirements.txt.
    exit /b 1
  )
  "%DATAPILOT_PYTHON%" -m pip install python-calamine
  if errorlevel 1 (
    echo ERROR: Could not install python-calamine for Excel ingestion.
    exit /b 1
  )
  "%DATAPILOT_PYTHON%" -c "import fastapi, uvicorn, duckdb, pandas, openpyxl, python_calamine" >nul 2>nul
  if errorlevel 1 (
    echo ERROR: Required Python imports still fail after dependency installation.
    exit /b 1
  )
)

where npm >nul 2>nul
if errorlevel 1 (
  echo ERROR: npm is required to start the frontend. Install Node.js and add npm to PATH.
  exit /b 1
)

if not exist "frontend\node_modules" (
  echo Installing frontend dependencies...
  pushd frontend
  if errorlevel 1 (
    echo ERROR: Could not enter the frontend directory.
    exit /b 1
  )
  call npm install
  if errorlevel 1 (
    popd
    echo ERROR: npm install failed in the frontend directory.
    exit /b 1
  )
  popd
)

echo Stopping existing listeners on ports 8787 and 5173...
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference = 'Stop'; $ports = @(8787, 5173); $owners = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $ports -contains $_.LocalPort } | Select-Object -ExpandProperty OwningProcess -Unique); foreach ($ownerId in $owners) { if ([int]$ownerId -gt 4 -and [int]$ownerId -ne $PID) { Write-Host ('Stopping listener PID ' + $ownerId); & taskkill.exe /F /T /PID $ownerId | Out-Null } }; $deadline = [DateTime]::UtcNow.AddSeconds(5); do { $remaining = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $ports -contains $_.LocalPort }); if ($remaining.Count -eq 0) { break }; Start-Sleep -Milliseconds 200 } while ([DateTime]::UtcNow -lt $deadline); if ($remaining.Count -gt 0) { throw 'Could not free required ports 8787 and 5173.' }"
if errorlevel 1 (
  echo ERROR: Could not free ports 8787 and 5173.
  exit /b 1
)

echo Starting FastAPI and Vite...
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference = 'Stop'; $api = $null; $vite = $null; try { $api = Start-Process -FilePath '%~dp0.venv\Scripts\python.exe' -ArgumentList @('-m', 'uvicorn', 'agent.api:app', '--host', '127.0.0.1', '--port', '8787') -WorkingDirectory '%~dp0' -WindowStyle Hidden -PassThru; $vite = Start-Process -FilePath $env:ComSpec -ArgumentList @('/c', 'npm run dev -- --host 127.0.0.1 --port 5173 --strictPort') -WorkingDirectory '%~dp0frontend' -WindowStyle Hidden -PassThru } catch { Write-Host ('ERROR: Could not start the API and frontend: ' + $_.Exception.Message) -ForegroundColor Red; foreach ($child in @($api, $vite)) { if ($child) { & taskkill.exe /F /T /PID $child.Id | Out-Null } }; exit 1 }; $deadline = [DateTime]::UtcNow.AddSeconds(25); $apiReady = $false; $viteReady = $false; while (-not ($apiReady -and $viteReady) -and [DateTime]::UtcNow -lt $deadline) { if (-not $apiReady) { try { $response = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8787/api/health' -TimeoutSec 2; $apiReady = $response.StatusCode -eq 200 } catch { $apiReady = $false } }; if (-not $viteReady) { $client = New-Object System.Net.Sockets.TcpClient; try { $client.Connect('127.0.0.1', 5173); $viteReady = $true } catch { $viteReady = $false } finally { $client.Dispose() } }; if (-not ($apiReady -and $viteReady)) { Start-Sleep -Milliseconds 500 } }; if (-not ($apiReady -and $viteReady)) { Write-Host 'ERROR: API health or Vite port 5173 did not become ready within 25 seconds.' -ForegroundColor Red; foreach ($child in @($api, $vite)) { if ($child) { & taskkill.exe /F /T /PID $child.Id | Out-Null } }; exit 1 }; Write-Host 'API health and Vite are ready.'"
if errorlevel 1 (
  echo ERROR: DataPilot services did not start. Review the messages above.
  exit /b 1
)

echo Opening DataPilot AI in your default browser...
start "" "http://127.0.0.1:5173"
