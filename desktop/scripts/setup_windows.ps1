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
Write-Host "Offline Deepgram-like STT: `$env:IRIS_WHISPER_MODEL_ID='Systran/faster-whisper-large-v3'; .\.venv\Scripts\python.exe desktop\scripts\download_desktop_models.py"
Write-Host "Offline Qwen 3 brain: ollama pull qwen3:8b"
Write-Host "Offline Qwen max profile: use --ollama-model qwen3.7-max, or --ollama-model qwen3-7b-max for the faster 7B-class profile"
Write-Host "Offline lightweight fallback brain: ollama pull qwen2.5:3b"
Write-Host "Offline AI vision: ollama pull moondream"
Write-Host "Ollama URL default: http://127.0.0.1:11434"
Write-Host "Microphone check: .\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --gain 2.0"
Write-Host "List microphones: .\.venv\Scripts\iris-desktop.exe --list-mics"
Write-Host "List microphones and speakers: .\.venv\Scripts\iris-desktop.exe --list-audio-devices"
Write-Host "Inspect Iris initial prompt: .\.venv\Scripts\iris-desktop.exe --show-initial-prompt --camera --object-detection on --vision-ai ollama"
Write-Host "Offline accurate voice test: .\.venv\Scripts\iris-desktop.exe --mode offline --stt-backend whisper --tts-backend kokoro --offline-llm ollama --ollama-model qwen3.7-max"
Write-Host "Offline realtime voice test, camera disabled: .\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 1.0 --tts-backend pyttsx3 --offline-llm ollama --ollama-model qwen3.7-max --ollama-timeout 120 --ollama-num-predict 80"
Write-Host "Offline natural voice test, camera disabled: .\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 1.0 --tts-backend piper --offline-llm ollama --ollama-model qwen3.7-max --ollama-timeout 120 --ollama-num-predict 80"
Write-Host "Online test when Deepgram is available:  `$env:DEEPGRAM_API_KEY='your-key'; .\.venv\Scripts\iris-desktop.exe --mode auto --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 1.0"
Write-Host "Online with explicit speaker device: .\.venv\Scripts\iris-desktop.exe --mode online --deepgram-output-device 3"
Write-Host "Online camera + YOLO vision: .\.venv\Scripts\iris-desktop.exe --mode online --camera --show-camera-preview --object-detection on --vision-ai ollama"
Write-Host "Poppy REST body test: .\.venv\Scripts\iris-desktop.exe --mode auto --no-fullscreen --camera --object-detection on --vision-ai ollama --body-backend rest --poppy-rest-url http://poppy.local"
Write-Host "Poppy safety check: .\.venv\Scripts\python.exe desktop\scripts\check_motion_software.py"
Write-Host "Optional free AI vision: install Ollama, run 'ollama pull moondream', then start Iris with --vision-ai ollama --vision-ai-model moondream:latest"