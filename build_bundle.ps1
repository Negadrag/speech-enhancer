# Builds a self-contained, offline, GPU (CUDA 12.8) bundle of Speech Enhancer.
#   .\build_bundle.ps1                 -> dist\SpeechEnhancer\  (copy the folder to a USB stick)
#   .\build_bundle.ps1 -Zip            -> also dist\SpeechEnhancer.zip
# Needs internet on the BUILD machine only. Target PC needs Windows 10/11 x64 and an NVIDIA GPU
# with a driver >= 570 (CUDA 12.8). Falls back to CPU automatically if no GPU is found.
param([switch]$Zip)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$out = Join-Path $PSScriptRoot "dist\SpeechEnhancer"
$py  = Join-Path $out "python\python.exe"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force $out | Out-Null

Write-Host "1/6 Portable Python 3.11"
python -m uv python install 3.11 | Out-Null
$base = Split-Path (python -m uv python find --system 3.11 --no-project 2>$null | Select-Object -First 1)
if (-not $base -or -not (Test-Path (Join-Path $base "python.exe"))) {
    $base = (Get-ChildItem "$env:APPDATA\uv\python" -Directory -Filter "cpython-3.11*windows-x86_64*" | Select-Object -First 1).FullName
}
Copy-Item -Recurse $base (Join-Path $out "python")
Remove-Item -Force (Join-Path $out "python\Lib\EXTERNALLY-MANAGED") -ErrorAction SilentlyContinue

Write-Host "2/6 PyTorch (CUDA 12.8) - large download"
python -m uv pip install --python $py --link-mode copy torch torchaudio --index-url https://download.pytorch.org/whl/cu128
Write-Host "3/6 Other packages"
python -m uv pip install --python $py --link-mode copy deepfilternet numpy scipy soundfile fastapi uvicorn python-multipart

Write-Host "4/6 Web UI"
Push-Location web; if (-not (Test-Path node_modules)) { npm install }; npm run build; Pop-Location

Write-Host "5/6 App code and model weights"
$app = Join-Path $out "app"
New-Item -ItemType Directory -Force $app | Out-Null
Copy-Item -Recurse enhancer, tools, enhance.py, server.py, README.md $app
New-Item -ItemType Directory -Force (Join-Path $app "web") | Out-Null
Copy-Item -Recurse web\dist (Join-Path $app "web\dist")
Get-ChildItem $app -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
$model = Join-Path $out "models\DeepFilterNet3"
$cache = "$env:LOCALAPPDATA\DeepFilterNet\DeepFilterNet\Cache\DeepFilterNet3"
if (-not (Test-Path "$cache\config.ini")) {   # trigger the one-time download
    & $py -c "import sys; sys.path.insert(0, r'$app'); from enhancer import ai; import numpy as np; ai.deepfilternet(np.zeros(48000, 'float32'), 48000)"
}
New-Item -ItemType Directory -Force $model | Out-Null
Copy-Item "$cache\config.ini" $model
Copy-Item -Recurse "$cache\checkpoints" $model

Write-Host "6/6 Launchers"
@'
@echo off
rem Speech Enhancer - portable, offline. Double-click to start, close this window to stop.
cd /d "%~dp0"
set "DF_MODEL_DIR=%~dp0models\DeepFilterNet3"
set "PYTHONNOUSERSITE=1"
set "HF_HUB_OFFLINE=1"
start "" "http://127.0.0.1:8765"
"%~dp0python\python.exe" "%~dp0app\server.py"
pause
'@ | Set-Content -Encoding ascii (Join-Path $out "Start Speech Enhancer.bat")
@'
@echo off
rem Command-line cleaner. Example:  Enhance.bat recording.wav --compare
set "DF_MODEL_DIR=%~dp0models\DeepFilterNet3"
set "PYTHONNOUSERSITE=1"
"%~dp0python\python.exe" "%~dp0app\enhance.py" %*
'@ | Set-Content -Encoding ascii (Join-Path $out "Enhance.bat")
@'
@echo off
rem Shows whether the GPU is usable on this PC.
"%~dp0python\python.exe" -c "import torch; ok=torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'not available - will run on CPU (slower)'); print('torch', torch.__version__)"
pause
'@ | Set-Content -Encoding ascii (Join-Path $out "Check GPU.bat")
@'
Speech Enhancer - portable offline bundle
=========================================
1. Copy this whole folder anywhere (USB stick, C:\Tools, ...). No install, no internet needed.
2. Double-click "Start Speech Enhancer.bat". Your browser opens http://127.0.0.1:8765
   (the page is served by this PC only; nothing leaves the machine).
3. Close the black window to stop.

GPU: needs an NVIDIA card with driver 570 or newer. Run "Check GPU.bat" to confirm.
     Without a usable GPU everything still works on the CPU, just slower for the AI preset.
Command line: Enhance.bat "C:\path\recording.wav" --compare   (results go to .\out)
'@ | Set-Content -Encoding ascii (Join-Path $out "READ ME FIRST.txt")

$size = (Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
Write-Host ("Bundle ready: {0}  ({1:N2} GB)" -f $out, $size)
if ($Zip) {
    Write-Host "Zipping (this takes a while)..."
    tar.exe -a -c -f (Join-Path $PSScriptRoot "dist\SpeechEnhancer.zip") -C (Join-Path $PSScriptRoot "dist") SpeechEnhancer
}
