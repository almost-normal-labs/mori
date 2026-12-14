# Inicia Avescopio SOTA v9 (Google Perch 2.0 + BirdNET+ V3.0 Global 12K + Geomodel V3.0.5 en RTX GPU / CPU)
$ErrorActionPreference = 'Stop'
$py = "$env:LOCALAPPDATA\Avescopio\venv-v4\Scripts\python.exe"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONPATH = $root
Write-Host "Iniciando Avescopio SOTA v9 en http://127.0.0.1:8765/ (solo local)..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8765/"
& $py -m avescopio.sota_server --port 8765 --preload
