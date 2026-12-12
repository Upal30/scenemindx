<#
.SYNOPSIS
    SceneMindX Release — Windows Setup Script (Python 3.12 + CUDA 12.4 + Node.js).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
    powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1 -DownloadModels
#>
param(
    [switch]$DownloadModels,
    [switch]$IncludeLLM,
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== SceneMindX Windows Setup ===" -ForegroundColor Cyan
Write-Host "Repository root: $RepoRoot"

# 1. Check Python & Node.js
$pyCmd = Get-Command python -ErrorAction Stop
$nodeCmd = Get-Command node -ErrorAction Stop
$npmCmd = Get-Command npm -ErrorAction Stop
Write-Host "Python : $(& $pyCmd.Source --version)"
Write-Host "Node.js: $(& $nodeCmd.Source --version)"
Write-Host "npm    : $(& $npmCmd.Source --version)"

# 2. Create isolated virtual environment
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "`n[1/6] Creating isolated Python virtual environment (.venv)..." -ForegroundColor Yellow
    & $pyCmd.Source -m venv $VenvDir
}

# 3. Install PyTorch (CUDA 12.4 by default, or CPU-only) + Backend requirements
Write-Host "`n[2/6] Installing backend Python dependencies..." -ForegroundColor Yellow
& $VenvPy -m pip install --upgrade pip
if ($CpuOnly) {
    & $VenvPy -m pip install torch==2.6.0 torchvision==0.21.0
} else {
    & $VenvPy -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
}
& $VenvPy -m pip install -r (Join-Path $RepoRoot "backend\requirements.txt")

# 4. Install frontend dependencies using npm ci
Write-Host "`n[3/6] Installing frontend dependencies (npm ci)..." -ForegroundColor Yellow
Push-Location (Join-Path $RepoRoot "frontend")
npm ci
Pop-Location

# 5. Prepare runtime directories and .env
Write-Host "`n[4/6] Preparing runtime directories & .env..." -ForegroundColor Yellow
$dirs = @("data\uploads", "data\rag", "data\cache", "models\shared_pretrained\hf_cache", "models\shared_pretrained\torch_cache", "models\shared_pretrained\blip_image_captioning_base")
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot $d) | Out-Null
}
if (-not (Test-Path (Join-Path $RepoRoot ".env"))) {
    Copy-Item (Join-Path $RepoRoot ".env.example") (Join-Path $RepoRoot ".env")
    Write-Host "Created .env from .env.example"
}

# 6. Optional model downloads & model manifest verification
if ($DownloadModels) {
    Write-Host "`n[5/6] Downloading official pretrained backbones..." -ForegroundColor Yellow
    if ($IncludeLLM) {
        & $VenvPy (Join-Path $RepoRoot "scripts\download_models.py") --include-llm
    } else {
        & $VenvPy (Join-Path $RepoRoot "scripts\download_models.py")
    }
}

Write-Host "`n[6/6] Verifying model manifest & initializing RAG SQLite store..." -ForegroundColor Yellow
& $VenvPy (Join-Path $RepoRoot "scripts\verify_models.py") --bundled-only
& $VenvPy -c "import sys; sys.path.insert(0, r'$RepoRoot\backend'); from feature_13_rag.evidence_store import SQLiteEvidenceStore; s = SQLiteEvidenceStore(); print('RAG SQLite initialized:', s.db_path)"

Write-Host "`nSetup complete! Start SceneMindX with:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts/run_windows.ps1" -ForegroundColor White
