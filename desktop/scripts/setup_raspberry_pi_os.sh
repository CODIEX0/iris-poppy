#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

sudo apt update
sudo apt install -y \
  alsa-utils \
  curl \
  espeak-ng \
  libasound2-dev \
  portaudio19-dev \
  python3-dev \
  python3-opencv \
  python3-pip \
  python3-pygame \
  python3-venv \
  unzip \
  v4l-utils

for optional_package in libcamera-apps libcamera-tools python3-picamera2; do
  sudo apt install -y "$optional_package" || true
done

python3 -m venv --system-site-packages .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r desktop/requirements-pi-os.txt
python -m pip install -e desktop
python desktop/scripts/download_desktop_models.py

echo
echo "Iris desktop is ready."
echo "Offline Qwen 3 brain: ollama pull qwen3:8b"
echo "Offline Qwen max profile: use --ollama-model qwen3.7-max, or --ollama-model qwen3-7b-max for the faster 7B-class profile"
echo "Offline lightweight fallback brain: ollama pull qwen2.5:3b"
echo "Offline AI vision: ollama pull moondream"
echo "Ollama URL default: http://127.0.0.1:11434"
echo "Microphone check: python desktop/scripts/check_microphone.py --seconds 5 --gain 2.0"
echo "List microphones: iris-desktop --list-mics"
echo "Offline realtime voice test, camera disabled: source .venv/bin/activate && iris-desktop --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 1.0 --tts-backend pyttsx3 --offline-llm ollama --ollama-model qwen3.7-max --ollama-timeout 120 --ollama-num-predict 80"
echo "Offline natural voice test, camera disabled: source .venv/bin/activate && iris-desktop --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 1.0 --tts-backend piper --offline-llm ollama --ollama-model qwen3.7-max --ollama-timeout 120 --ollama-num-predict 80"
echo "Online test when Deepgram is available: export DEEPGRAM_API_KEY=your-key && iris-desktop --mode auto --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 1.0"
echo "Optional free AI vision: install Ollama, run 'ollama pull moondream', then start Iris with --vision-ai ollama --vision-ai-model moondream:latest"