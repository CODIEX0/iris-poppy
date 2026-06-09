"""Small local benchmark for Ollama brain models and offline voice assets."""

import requests, time, json, os

url = "http://127.0.0.1:11434/api/chat"
models = ["qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b", "phi3:mini"]
prompt = "Reply in exactly one short sentence: I am Iris running fully offline."

for model in models:
    try:
        start = time.time()
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"num_predict": 32, "temperature": 0.2}
        }
        res = requests.post(url, json=payload, timeout=60)
        res.raise_for_status()
        data = res.json()
        elapsed = time.time() - start
        content = data.get("message", {}).get("content", "").strip()[:120]
        print(f"Model: {model} | OK | {elapsed:.2f}s | {content}")
    except Exception as e:
        print(f"Model: {model} | FAIL | {type(e).__name__}")

print("\n--- Offline Stack Check ---")
vosk_exists = any(d.startswith("vosk-model") for d in os.listdir(".") if os.path.isdir(d))
piper_exe = os.path.exists("piper.exe") or os.path.exists("piper/piper.exe")
piper_voice = os.path.exists("en_US-amy-medium.onnx") or any(f.endswith(".onnx") for f in os.listdir(".") if os.path.isfile(f))

print(f"Vosk Model Dir: {'Found' if vosk_exists else 'Not Found'}")
print(f"Piper Exe: {'Found' if piper_exe else 'Not Found'}")
print(f"Piper Voice: {'Found' if piper_voice else 'Not Found'}")

try:
    import pyttsx3
    print("SpeechOutput (pyttsx3): Available")
except ImportError:
    print("SpeechOutput (pyttsx3): Not Installed")

print(f"SpeechOutput (piper): {'Configurable' if piper_exe and piper_voice else 'Missing Assets'}")
