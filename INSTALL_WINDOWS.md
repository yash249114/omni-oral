# OMNI-Oral — Windows Setup Guide

> **Note:** Research prototype only, not a medical device. Predictions must be confirmed clinically and by biopsy.

## 1. Requirements

- **Windows 10 / 11**
- **Python 3.11+** (3.13 recommended) — [python.org/downloads](https://www.python.org/downloads/)
  - During install, check **"Add python.exe to PATH"**.
- **Node.js 20+** *(only needed if `frontend\dist` is missing or you want to rebuild the UI)* — [nodejs.org](https://nodejs.org/)
- **Internet connection** on first run (to install Python packages and download pretrained image encoder weights).

---

## 2. Extract the ZIP

1. Right-click the ZIP → **Extract All...** to a simple path (e.g., `C:\OMNI-Oral`).
2. Open **PowerShell** in that folder:
   ```powershell
   cd C:\OMNI-Oral
   ```

If Windows blocks `.ps1` scripts, run this once:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

---

## 3. Install

### Option A — Quick setup (if pre-trained models & `frontend\dist` are included)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
cd ..
```

*(Installs the CPU version of PyTorch — no GPU required.)*

If `frontend\dist` is missing, also build the UI:
```powershell
cd frontend
npm install
npm run build
cd ..
```

### Option B — Full setup from scratch (no pre-trained models included)

```powershell
.\setup.ps1
```

*(Creates the Python venv, installs backend & frontend dependencies, generates synthetic data, trains the model in ~10–15 min on CPU, and builds the UI.)*

---

## 4. Run the App

- **Real-data model:**
  ```powershell
  .\run-real.ps1
  ```
- **Synthetic-data model:**
  ```powershell
  .\run.ps1
  ```

Open **http://localhost:8010** in your browser.  
*(The first launch takes a minute while pretrained `timm` weights download and cache. Press `Ctrl+C` in PowerShell to stop.)*

---

## 5. Optional

- **Run tests:**
  ```powershell
  .\test.ps1
  ```
- **Frontend dev mode (hot reload):** keep `.\run-real.ps1` (or `.\run.ps1`) running, then in a second PowerShell window run:
  ```powershell
  cd frontend
  npm run dev
  ```
  Open **http://localhost:5173**.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not recognized / opens Microsoft Store | Reinstall Python with **Add python.exe to PATH** checked, then reopen PowerShell. |
| `running scripts is disabled on this system` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (and if needed, `Get-ChildItem -Recurse -Filter *.ps1 \| Unblock-File`). |
| `Model not trained yet` (HTTP 503) | Check that `backend\artifacts_real\fusion_head.pt` (for `run-real.ps1`) or `backend\artifacts\fusion_head.pt` (for `run.ps1`) exists, or run `.\setup.ps1`. |
| Port `8010` already in use | Run `cd backend; $env:OMNI_ARTIFACTS="artifacts_real"; .\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8020` and open port `8020`. |
| Blank page at `localhost:8010` | Run `cd frontend; npm install; npm run build`, then restart the server. |
