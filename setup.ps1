# One-time setup: Python env, ML deps, frontend deps, train the pipeline, build the UI.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\backend
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m omni_oral.train
Set-Location $PSScriptRoot\frontend
npm install
npm run build
Write-Host "Setup complete. Start with .\run.ps1 and open http://localhost:8010"
