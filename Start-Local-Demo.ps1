param([switch]$Offline)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Create the Python environment using the README instructions first." }
$env:NLP_GATEWAY_MODEL_DIR = (Resolve-Path ".\models\qwen3-1.7b").Path
$env:NLP_GATEWAY_ADAPTER_DIR = (Resolve-Path ".\models\adapter").Path
if ($Offline) {
    $env:NLP_GATEWAY_DRAFT_MODE = "offline"
} else {
    $env:NLP_GATEWAY_DRAFT_MODE = "groq"
    if (-not $env:GROQ_API_KEY) {
        $secret = Read-Host "Enter your free Groq API key (hidden)" -AsSecureString
        $env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
    }
}
try {
    & $python -m streamlit run app.py --server.address 127.0.0.1
} finally {
    Remove-Item Env:GROQ_API_KEY -ErrorAction SilentlyContinue
}
