# Rebuilds the real-data model from the public datasets.
# Needs: backend\data\downloads\oraltrid.zip and code_v5.zip (see README "Real datasets"), optionally BMIOCD.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\backend
$py = ".\.venv\Scripts\python"
if (-not (Test-Path data\raw\OralTriD)) { & $py -c "import zipfile; zipfile.ZipFile('data/downloads/oraltrid.zip').extractall('data/raw')" }
if (-not (Test-Path data\raw\CODE)) {
  & $py -c "import zipfile; z=zipfile.ZipFile('data/downloads/code_v5.zip'); [z.extract(i,'data/raw/CODE') for i in z.infolist() if not i.is_dir() and ('/unannotated/' in i.filename.lower() or '/json/' in i.filename.lower() or i.filename.lower().endswith('.xlsx'))]"
}
& $py -m omni_oral.importers oraltrid
& $py -m omni_oral.importers code
& $py -m omni_oral.importers merge
& $py -m omni_oral.dataset data\real
# v3: duplicate-photo leakage audit, 3 frozen encoders (MobileNetV3, ConvNeXt-T, DINOv2), flip TTA,
# bagged + calibrated ensemble, conformal sets (~35 min on CPU). The v2 single-encoder model: omni_oral.train
& $py -m omni_oral.advanced --data data\real --out artifacts_real
& $py -m omni_oral.report --artifacts artifacts_real --data data\real
Write-Host "Done. Serve it with .\run-real.ps1; report: backend\artifacts_real\test_report.md"
