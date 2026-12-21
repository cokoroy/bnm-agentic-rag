# One-command setup for Windows. Run: powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
foreach ($tool in "uv", "ollama") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Host "$tool is missing. Install it first: uv from https://docs.astral.sh/uv, Ollama from https://ollama.com"
        exit 1
    }
}
uv sync
if ($LASTEXITCODE) { exit 1 }
foreach ($model in "qwen3:4b-instruct", "bge-m3") {
    ollama pull $model
    if ($LASTEXITCODE) { exit 1 }
}
if (-not (Test-Path "data\index\chunks.json")) {
    uv run python scripts/build_index.py
    if ($LASTEXITCODE) { exit 1 }
}
uv run python -c "from bnm_rag.reranker import Reranker; Reranker()"
if ($LASTEXITCODE) { exit 1 }
Write-Host "Ready. Start the app with: powershell -ExecutionPolicy Bypass -File run.ps1"
