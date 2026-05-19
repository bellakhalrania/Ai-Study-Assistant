# AI Study Assistant — start backend + frontend
$root = $PSScriptRoot
$backend = Join-Path $root "backend"
$frontend = Join-Path $root "frontend"

if (-not (Test-Path (Join-Path $backend ".env"))) {
    Write-Host "ERREUR: creez backend\.env avec GROQ_API_KEY (voir backend\.env.example)" -ForegroundColor Red
    exit 1
}

Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue |
    ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }

Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "cd '$backend'; python -m uvicorn main:app --host 0.0.0.0 --port 8000"
) -WindowStyle Normal

Start-Sleep -Seconds 3

Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "cd '$frontend'; npm run dev"
) -WindowStyle Normal

Write-Host ""
Write-Host "Backend:  http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "App:      http://localhost:3000/ai-study-assistant.html" -ForegroundColor Green
Write-Host ""
