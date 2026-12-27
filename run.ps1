# Serves API + built UI on http://localhost:8010
Set-Location $PSScriptRoot\backend
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8010
