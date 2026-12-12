<#
.SYNOPSIS
    SceneMindX Release — Windows Startup Script (Backend FastAPI + Frontend Vite).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/run_windows.ps1
#>
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Virtual environment not found at $VenvPy. Run scripts/setup_windows.ps1 first."
}

$ApiHost = if ($env:API_HOST) { $env:API_HOST } else { "127.0.0.1" }
$ApiPort = if ($env:API_PORT) { [int]$env:API_PORT } else { 8000 }
$FrontendPort = 5173

# Prevent duplicate servers
$backendBusy = Get-NetTCPConnection -LocalPort $ApiPort -State Listen -ErrorAction SilentlyContinue
$frontendBusy = Get-NetTCPConnection -LocalPort $FrontendPort -State Listen -ErrorAction SilentlyContinue

if ($backendBusy) {
    Write-Host "[INFO] Backend already listening on http://${ApiHost}:${ApiPort}" -ForegroundColor Yellow
} else {
    Write-Host "[START] Launching SceneMindX FastAPI backend on http://${ApiHost}:${ApiPort} (single worker for 8 GB VRAM safety)..." -ForegroundColor Cyan
    Start-Process -FilePath $VenvPy `
        -ArgumentList "-m", "uvicorn", "app.server:app", "--host", $ApiHost, "--port", "$ApiPort", "--workers", "1" `
        -WorkingDirectory (Join-Path $RepoRoot "backend") `
        -WindowStyle Normal
}

if ($frontendBusy) {
    Write-Host "[INFO] Frontend already listening on http://127.0.0.1:${FrontendPort}" -ForegroundColor Yellow
} else {
    Write-Host "[START] Launching SceneMindX Vite frontend on http://127.0.0.1:${FrontendPort}..." -ForegroundColor Cyan
    Start-Process -FilePath "npm.cmd" `
        -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "$FrontendPort" `
        -WorkingDirectory (Join-Path $RepoRoot "frontend") `
        -WindowStyle Normal
}

Start-Sleep -Seconds 3
Write-Host "`n=== SceneMindX Live URLs ===" -ForegroundColor Green
Write-Host "  Frontend Dashboard : http://127.0.0.1:${FrontendPort}"
Write-Host "  Backend API Docs   : http://${ApiHost}:${ApiPort}/docs"
Write-Host "  System Health      : http://${ApiHost}:${ApiPort}/api/v1/system/health"
Write-Host "  F13 RAG Health     : http://${ApiHost}:${ApiPort}/api/v1/rag/health"
