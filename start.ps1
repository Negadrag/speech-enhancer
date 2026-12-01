# Starts the Speech Enhancer UI at http://127.0.0.1:8765
Set-Location $PSScriptRoot
if (-not (Test-Path web\dist)) { Push-Location web; npm install; npm run build; Pop-Location }
Start-Process "http://127.0.0.1:8765"
.venv\Scripts\python.exe server.py
