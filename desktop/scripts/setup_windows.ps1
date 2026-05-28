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
Write-Host "Offline smooth local brain: ollama pull qwen2.5:3b"
Write-Host "Offline stronger local brain, slower: ollama pull qwen2.5:7b"
Write-Host "Offline AI vision: ollama pull moondream"
Write-Host "Ollama URL default: http://127.0.0.1:11434"
Write-Host "Microphone check: .\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --gain 2.0"
Write-Host "List microphones: .\.venv\Scripts\iris-desktop.exe --list-mics"
Write-Host "Offline realtime voice test, camera disabled: .\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0 --tts-backend pyttsx3 --offline-llm ollama --ollama-model qwen2.5:3b --ollama-timeout 90 --ollama-num-predict 64"
Write-Host "Offline natural voice test, camera disabled: .\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0 --tts-backend piper --offline-llm ollama --ollama-model qwen2.5:3b --ollama-timeout 90 --ollama-num-predict 64"
Write-Host "Online test when Deepgram is available:  `$env:DEEPGRAM_API_KEY='your-key'; .\.venv\Scripts\iris-desktop.exe --mode auto --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0"
Write-Host "Optional free AI vision: install Ollama, run 'ollama pull moondream', then start Iris with --vision-ai ollama --vision-ai-model moondream:latest"