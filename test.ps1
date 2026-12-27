# Runs the automated tests (loader, encoding, split leakage, calibration, API end to end).
Set-Location $PSScriptRoot\backend
.\.venv\Scripts\python -m pytest -q tests
