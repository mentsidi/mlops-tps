# pipeline.ps1 — TP 7 Pipeline complet
# Exécute TP 3, TP 4, TP 5, TP 6 dans l'ordre

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  TP 7 - PIPELINE MLOPS COMPLET" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# ---------- TP 3: CI/CD ----------
Write-Host "`n[TP 3] Training + Tests" -ForegroundColor Yellow
Set-Location "C:\Users\Dell\Desktop\ml-ci-project"
if (Test-Path ".\venv\Scripts\Activate.ps1") { . .\venv\Scripts\Activate.ps1 }
python -m src.train
python -m pytest -v

# ---------- TP 4: Registry ----------
Write-Host "`n[TP 4] MLflow Registry" -ForegroundColor Yellow
Set-Location "C:\Users\Dell\Desktop\mlflow-registry-project"
python train_register.py
python validate_model.py
python promote_model.py

# ---------- TP 4: MLflow server (background) ----------
Write-Host "`n[TP 4] MLflow Server (background)" -ForegroundColor Yellow
Start-Process -FilePath "mlflow" `
  -ArgumentList "server","--host","0.0.0.0","--port","5000","--backend-store-uri","sqlite:///mlflow.db" `
  -WindowStyle Hidden
Start-Sleep -Seconds 5
Write-Host "  MLflow started: http://localhost:5000" -ForegroundColor Cyan

# ---------- TP 5: FastAPI (background) ----------
Write-Host "`n[TP 5] FastAPI (background)" -ForegroundColor Yellow
Set-Location "C:\Users\Dell\Desktop\ml-inference-api"
if (Test-Path ".\venv\Scripts\Activate.ps1") { . .\venv\Scripts\Activate.ps1 }
Start-Process -FilePath "uvicorn" `
  -ArgumentList "app.main:app","--host","0.0.0.0","--port","8000" `
  -WindowStyle Hidden
Start-Sleep -Seconds 5
Write-Host "  FastAPI started: http://localhost:8000" -ForegroundColor Cyan

# ---------- TP 6: Monitoring ----------
Write-Host "`n[TP 6] Monitoring + Drift" -ForegroundColor Yellow
Set-Location "C:\Users\Dell\Desktop\monitoring-project"
if (Test-Path ".\venv\Scripts\Activate.ps1") { . .\venv\Scripts\Activate.ps1 }
python -m monitoring.simulate_drift
python -m monitoring.drift

# ---------- FIN ----------
Write-Host "`n========================================" -ForegroundColor Green
Write-Host "  PIPELINE TERMINE - SUCCES" -ForegroundColor Green
Write-Host "  MLflow:  http://localhost:5000" -ForegroundColor Green
Write-Host "  FastAPI: http://localhost:8000" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green