$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

$Python = Get-Command py -ErrorAction SilentlyContinue
if ($Python) {
    py -3 -m venv .venv
} else {
    python -m venv .venv
}

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r desktop\requirements-windows.txt
& $VenvPython -m pip install -e desktop
& $VenvPython desktop\scripts\download_desktop_models.py

Write-Host ""
Write-Host "Iris desktop is ready."
Write-Host "Offline local brain: ollama pull llama3.2:1b"
Write-Host "Offline AI vision: ollama pull moondream"
Write-Host "Ollama URL default: http://127.0.0.1:11434"
Write-Host "Microphone check: .\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --gain 2.0"
Write-Host "List microphones: .\.venv\Scripts\iris-desktop.exe --list-mics"
Write-Host "Offline test: .\.venv\Scripts\iris-desktop.exe --mode offline --vision-ai ollama"
Write-Host "Online test:  `$env:DEEPGRAM_API_KEY='your-key'; .\.venv\Scripts\iris-desktop.exe --mode auto"
Write-Host "Optional free AI vision: install Ollama, run 'ollama pull moondream', then start Iris with --vision-ai ollama --vision-ai-model moondream:latest"