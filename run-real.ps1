# Serves the model trained on the real public datasets (OralTriD + CODE) on http://localhost:8010
$env:OMNI_ARTIFACTS = "artifacts_real"
Set-Location $PSScriptRoot\backend
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8010
