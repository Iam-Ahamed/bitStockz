<#
.SYNOPSIS
    Starts both bitStockz Backend (FastAPI Uvicorn) and Frontend (Next.js) in one command.
.PARAMETER Dev
    Run in development mode (uvicorn --reload and next dev). Default runs production build (next start).
.PARAMETER Restart
    Stop any existing listeners on ports 8000 and 3000 before starting fresh instances.
.PARAMETER NoBrowser
    Do not automatically open http://localhost:3000 once servers are ready.
#>
param(
    [switch]$Dev,
    [switch]$Restart,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"
$UvicornExe = Join-Path $BackendDir ".venv\Scripts\uvicorn.exe"
$LogDir = Join-Path $RootDir "backend\data\logs"

if (-not (Test-Path $UvicornExe)) {
    throw "Backend virtualenv uvicorn not found at $UvicornExe. Create .venv and run pip install -r requirements.txt first."
}
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    throw "Frontend node_modules missing. Run 'npm install' inside $FrontendDir first."
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$BackendLog = Join-Path $LogDir "backend_server.log"
$BackendErrLog = Join-Path $LogDir "backend_server.err.log"
$FrontendLog = Join-Path $LogDir "frontend_server.log"
$FrontendErrLog = Join-Path $LogDir "frontend_server.err.log"

function Get-PortListeningPid([int]$Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $conn) { return [int]$conn.OwningProcess }
    return $null
}

if ($Restart) {
    foreach ($port in @(8000, 3000)) {
        $existingPid = Get-PortListeningPid $port
        if ($null -ne $existingPid) {
            Write-Host "[bitStockz] Stopping existing listener on port $port (PID $existingPid)..." -ForegroundColor Yellow
            & taskkill.exe /PID $existingPid /T /F 2>$null | Out-Null
        }
    }
    Start-Sleep -Seconds 1
}

$BackendArgs = @("app.main:app", "--host", "0.0.0.0", "--port", "8000")
if ($Dev) {
    $BackendArgs += "--reload"
}

$FrontendScript = if ($Dev) { "dev" } else { "start" }
if (-not $Dev -and -not (Test-Path (Join-Path $FrontendDir ".next"))) {
    Write-Host "[bitStockz] No .next production build found. Running 'npm run build'..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    try {
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed (exit code $LASTEXITCODE)." }
    } finally {
        Pop-Location
    }
}

$backendProc = $null
$frontendProc = $null

function Stop-BitStockzProcesses {
    if ($null -ne $frontendProc -or $null -ne $backendProc) {
        Write-Host "`n[bitStockz] Stopping launched frontend/backend servers..." -ForegroundColor Yellow
        foreach ($proc in @($frontendProc, $backendProc)) {
            if ($null -ne $proc -and -not $proc.HasExited) {
                try {
                    & taskkill.exe /PID $proc.Id /T /F 2>$null | Out-Null
                } catch {
                    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                }
            }
        }
    }
}

try {
    $existingBackend = Get-PortListeningPid 8000
    if ($null -ne $existingBackend) {
        Write-Host "[bitStockz] Backend already listening on port 8000 (PID $existingBackend). Reusing it (use -Restart to reload)." -ForegroundColor DarkCyan
    } else {
        Write-Host "[bitStockz] Starting Backend API on http://localhost:8000 ..." -ForegroundColor Cyan
        $backendProc = Start-Process -FilePath $UvicornExe `
            -ArgumentList $BackendArgs `
            -WorkingDirectory $BackendDir `
            -RedirectStandardOutput $BackendLog `
            -RedirectStandardError $BackendErrLog `
            -PassThru `
            -WindowStyle Hidden
    }

    $existingFrontend = Get-PortListeningPid 3000
    if ($null -ne $existingFrontend) {
        Write-Host "[bitStockz] Frontend already listening on port 3000 (PID $existingFrontend). Reusing it (use -Restart to reload)." -ForegroundColor DarkCyan
    } else {
        Write-Host "[bitStockz] Starting Frontend ($FrontendScript) on http://localhost:3000 ..." -ForegroundColor Cyan
        $frontendProc = Start-Process -FilePath "cmd.exe" `
            -ArgumentList @("/c", "npm.cmd", "run", $FrontendScript) `
            -WorkingDirectory $FrontendDir `
            -RedirectStandardOutput $FrontendLog `
            -RedirectStandardError $FrontendErrLog `
            -PassThru `
            -WindowStyle Hidden
    }

    # Wait up to 45s for both HTTP endpoints (/api/v1/monitoring/status returns 200 even without Postgres/Redis)
    $backendReady = $false
    $frontendReady = $false
    for ($i = 0; $i -lt 45; $i++) {
        if (-not $backendReady) {
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/v1/monitoring/status" -UseBasicParsing -TimeoutSec 2
                if ($r.StatusCode -eq 200) { $backendReady = $true }
            } catch { }
        }
        if (-not $frontendReady) {
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:3000" -UseBasicParsing -TimeoutSec 2
                if ($r.StatusCode -eq 200) { $frontendReady = $true }
            } catch { }
        }
        if ($backendReady -and $frontendReady) { break }
        if ($null -ne $backendProc -and $backendProc.HasExited) {
            throw "Backend exited early (code $($backendProc.ExitCode)). Check $BackendErrLog"
        }
        if ($null -ne $frontendProc -and $frontendProc.HasExited) {
            throw "Frontend exited early (code $($frontendProc.ExitCode)). Check $FrontendErrLog"
        }
        Start-Sleep -Seconds 1
    }

    if (-not $backendReady) {
        Write-Warning "Backend did not respond on /api/v1/monitoring/status within 45s (check $BackendErrLog)."
    } else {
        Write-Host "[bitStockz] Backend READY -> http://localhost:8000/docs" -ForegroundColor Green
    }
    if (-not $frontendReady) {
        Write-Warning "Frontend did not respond on http://127.0.0.1:3000 within 45s (check $FrontendErrLog)."
    } else {
        Write-Host "[bitStockz] Frontend READY -> http://localhost:3000" -ForegroundColor Green
    }

    if (-not $NoBrowser) {
        Start-Process "http://localhost:3000"
    }

    if ($null -ne $backendProc -or $null -ne $frontendProc) {
        Write-Host "[bitStockz] Managed server(s) running. Press Ctrl+C in this window to stop launched servers cleanly." -ForegroundColor White
        Write-Host "[bitStockz] Logs: $LogDir" -ForegroundColor DarkGray
        while (($null -eq $backendProc -or -not $backendProc.HasExited) -and ($null -eq $frontendProc -or -not $frontendProc.HasExited)) {
            Start-Sleep -Seconds 2
        }
    }
} finally {
    Stop-BitStockzProcesses
}
