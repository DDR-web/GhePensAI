# ============================================================================
# GhePensAI — Script di Installazione AMD/CPU-Optimized
# Windows 11 + Python 3.10+ + GPU AMD RX 7800XT (DirectML)
# ============================================================================
# Uso:
#   .\install.ps1
#
# Prerequisiti:
#   - Python 3.10 o superiore installato e nel PATH
#   - FFmpeg installato (https://ffmpeg.org) e nel PATH
#   - Ollama installato (https://ollama.com) per la Fase 4
# ============================================================================

$ErrorActionPreference = "Stop"
$PSDefaultParameterValues['*:Encoding'] = 'utf8'

Write-Host ""
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  GhePensAI — Setup AMD/CPU-Optimized" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host ""

# ---------------------------------------------------------------------------
# 1. Verifica prerequisiti
# ---------------------------------------------------------------------------
Write-Host "[1/6] Verifica prerequisiti..." -ForegroundColor Yellow

# Python
try {
    $pyVersion = python --version 2>&1
    Write-Host "  ✓ $pyVersion" -ForegroundColor Green
} catch {
    Write-Host "  ✗ Python non trovato nel PATH." -ForegroundColor Red
    exit 1
}

# FFmpeg
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    $ffmpegVersion = (ffmpeg -version 2>&1 | Select-Object -First 1)
    Write-Host "  ✓ FFmpeg trovato: $ffmpegVersion" -ForegroundColor Green
} else {
    Write-Host "  ⚠ FFmpeg NON trovato. Scaricalo da https://ffmpeg.org e aggiungilo al PATH." -ForegroundColor Red
    Write-Host "    La conversione di file MP3/M4A non funzionerà senza FFmpeg." -ForegroundColor Red
}

# Ollama (opzionale per MVP)
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "  ✓ Ollama trovato." -ForegroundColor Green
} else {
    Write-Host "  ⚠ Ollama non trovato. Installalo da https://ollama.com per la Fase 4 (LLM)." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# 2. Crea e attiva Virtual Environment
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "[2/6] Creazione virtual environment (.venv)..." -ForegroundColor Yellow

if (-Not (Test-Path ".venv")) {
    python -m venv .venv
    Write-Host "  ✓ .venv creato" -ForegroundColor Green
} else {
    Write-Host "  ✓ .venv già esistente, riutilizzo" -ForegroundColor Green
}

# Attiva il venv per i comandi successivi
$venvPip = ".\.venv\Scripts\pip.exe"
$venvPython = ".\.venv\Scripts\python.exe"

# ---------------------------------------------------------------------------
# 3. Installa PyTorch CPU-only (base per DirectML)
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "[3/6] Installazione PyTorch 2.x (CPU) + torchaudio..." -ForegroundColor Yellow
Write-Host "  Nota: torch-directml si aggancia al torch CPU wheel." -ForegroundColor Gray

& $venvPip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "  ✓ PyTorch CPU installato" -ForegroundColor Green
} else {
    Write-Host "  ✗ Errore installazione PyTorch" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------------------
# 4. Installa torch-directml (accelerazione GPU AMD via DirectML)
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "[4/6] Installazione torch-directml (AMD RX 7800XT)..." -ForegroundColor Yellow

& $venvPip install torch-directml --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "  ✓ torch-directml installato" -ForegroundColor Green
} else {
    Write-Host "  ⚠ torch-directml non installato. Demucs girerà su CPU." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# 5. Installa tutte le dipendenze dal pyproject.toml
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "[5/6] Installazione dipendenze GhePensAI..." -ForegroundColor Yellow

# Installa il package in modalità editable (sviluppo)
& $venvPip install -e ".[dev]" --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "  ✓ Tutte le dipendenze installate" -ForegroundColor Green
} else {
    Write-Host "  ✗ Errore durante l'installazione delle dipendenze" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------------------
# 6. Download modello Ollama (opzionale)
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "[6/6] Download modello Ollama (llama3)..." -ForegroundColor Yellow

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "  Avvio download llama3 (~4GB, potrebbe richiedere alcuni minuti)..." -ForegroundColor Gray
    ollama pull llama3
    Write-Host "  ✓ Modello llama3 scaricato" -ForegroundColor Green
} else {
    Write-Host "  ⚠ Ollama non disponibile. Salta il download del modello." -ForegroundColor Yellow
    Write-Host "    Installa Ollama e poi esegui: ollama pull llama3" -ForegroundColor Gray
}

# ---------------------------------------------------------------------------
# Riepilogo finale
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  Setup completato!" -ForegroundColor Green
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Per attivare l'ambiente di sviluppo:" -ForegroundColor White
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "Per verificare il setup:" -ForegroundColor White
Write-Host "  python -c ""import torch_directml; print('DirectML device:', torch_directml.device())""" -ForegroundColor Yellow
Write-Host ""
Write-Host "Per eseguire i test:" -ForegroundColor White
Write-Host "  pytest tests/" -ForegroundColor Yellow
Write-Host ""
