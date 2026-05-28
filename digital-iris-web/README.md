# Digital Iris Web

Digital Iris Web is a standalone web product inside this repository. It is not
the physical Iris robot runtime and does not depend on ROS, Pygame, Poppy, or
the desktop app. It ships as a separate React, Three.js, browser vision, voice,
and Node API application.

## Features

- Modern React UI with a full-screen 3D Iris face built with Three.js.
- Browser webcam object recognition with local YOLO11n ONNX and a COCO-SSD fallback.
- Deepgram speech-to-text listening and Deepgram speech output through the server.
- Server-side AI proxy so provider API keys are not bundled into client code.
- Runtime model provider switcher for Ollama, OpenAI, Anthropic, Google Gemini,
    Groq, DeepSeek, Kimi/Moonshot, GLM/Zhipu, and Mistral.
- Dockerfile and Compose setup for separate deployment.

## Local Setup

```bash
cd digital-iris-web
npm install
cp .env.example .env
npm run dev
```

Open `http://localhost:5173` for the web UI. The Vite dev server proxies API
requests to the Node server on `http://localhost:8787`.

## Model Providers

Digital Iris supports these providers:

| Provider | Default model | API key source |
|---|---|---|
| Ollama | `qwen2.5:7b` | No key required |
| OpenAI | `gpt-4o-mini` | UI, `OPENAI_API_KEY`, or Docker env |
| Anthropic | `claude-3-5-sonnet-latest` | UI, `ANTHROPIC_API_KEY`, or Docker env |
| Google Gemini | `gemini-2.0-flash` | UI, `GEMINI_API_KEY`, or Docker env |
| Groq | `llama-3.1-8b-instant` | UI, `GROQ_API_KEY`, or Docker env |
| DeepSeek | `deepseek-v4` | UI, `DEEPSEEK_API_KEY`, or Docker env |
| Kimi / Moonshot | `kimi-2.6` | UI, `MOONSHOT_API_KEY`, `KIMI_API_KEY`, or Docker env |
| GLM / Zhipu | `glm-4.7` | UI, `ZHIPU_API_KEY`, `GLM_API_KEY`, or Docker env |
| Mistral | `mistral-large-latest` | UI, `MISTRAL_API_KEY`, or Docker env |

Users can choose a provider in the Brain panel and paste their own API key.
Keys entered in the UI are sent only to the Digital Iris server for that chat
request. This server never writes those keys to disk, and "Remember provider"
stores only provider, model, and base URL in the browser, not the API key.

DeepSeek, Kimi/Moonshot, GLM/Zhipu, Groq, and Mistral use OpenAI-compatible
chat APIs in Digital Iris. The model field is editable because providers may
publish a slightly different exact API model ID than the display name.

### Recommended Local Ollama Models

The best practical Ollama set for Digital Iris is stored in
[models/ollama-core-models.txt](models/ollama-core-models.txt):

| Model | Vendor | Why use it |
|---|---|---|
| `qwen2.5:7b` | Alibaba | Strongest practical installed local default for Digital Iris |
| `qwen2.5:3b` | Alibaba | Faster fallback for smaller machines |
| `llama3.2:3b` | Meta | Fast fallback for smaller machines |
| `llama3.1:8b` | Meta | Stronger balanced local reasoning |
| `mistral-nemo:latest` | Mistral | Strong general assistant behavior |
| `gemma2:9b` | Google | Clear explanations and tutoring tone |
| `phi3:mini` | Microsoft | Small CPU-friendly fallback |

The four additional open-weight models from non-Meta vendors are Qwen 2.5,
Mistral Nemo, Gemma 2, and Phi-3 Mini. Optional larger/specialized models are in
[models/ollama-extra-models.txt](models/ollama-extra-models.txt).

For server-side defaults, edit `.env` before starting the app:

```bash
IRIS_AI_PROVIDER=ollama
IRIS_OLLAMA_URL=http://localhost:11434
IRIS_OLLAMA_MODEL=qwen2.5:7b
```

### Roboflow Universe Vision

Digital Iris loads local YOLO26-L first from
[models/vision/yolo26l.onnx](models/vision/yolo26l.onnx). You can add hosted
Roboflow Universe models for specialist labels such as traffic, safety gear,
fire/smoke, tools, or road signs without exposing the API key to the browser:

```bash
IRIS_ROBOFLOW_MODEL_ID=workspace-project/3
IRIS_ROBOFLOW_API_KEY=your-key
```

The Vision panel overlays live bounding boxes, labels, confidence scores,
detector status, lighting/motion metrics, and safety cues on top of the camera.
Starter dataset/model search targets are listed in
[models/roboflow-universe-models.txt](models/roboflow-universe-models.txt).

For Docker Desktop with Ollama running on the host, use:

```bash
IRIS_OLLAMA_URL=http://host.docker.internal:11434
```

## Voice

Add your Deepgram key to `.env.local` or `.env` to enable both listening and
speaking:

```bash
DEEPGRAM_API_KEY=your-key
DEEPGRAM_STT_MODEL=nova-3
DEEPGRAM_TTS_MODEL=aura-2-thalia-en
```

The browser microphone records short clips and sends them to
`/api/voice/transcribe`; Digital Iris replies through `/api/voice/speak`. The
Deepgram key stays on the server and is never sent to the browser.

## Vision

Digital Iris uses the local model at
[models/vision/yolo11n.onnx](models/vision/yolo11n.onnx) for YOLO11n object
detection in the browser. If that model cannot load, the app falls back to
TensorFlow.js COCO-SSD so camera perception still works.

The active model catalog is in [models/vision-models.txt](models/vision-models.txt).

## Docker

```bash
cd digital-iris-web
cp .env.example .env
docker compose up --build
```

Open `http://localhost:8088`.

To run an Ollama container and pull the recommended models into a Docker volume:

```bash
cd digital-iris-web
docker compose --profile ollama up ollama ollama-model-loader
```

Then set this in `.env` for the web app container:

```bash
IRIS_AI_PROVIDER=ollama
IRIS_OLLAMA_URL=http://ollama:11434
IRIS_OLLAMA_MODEL=qwen2.5:7b
```

Build and run without Compose:

```bash
docker build -t digital-iris-web:local .
docker run --rm -p 8088:8080 --env-file .env digital-iris-web:local
```

### Publish Ollama Models To Docker Hub

You can build a separate Ollama image containing the recommended local models
and push it to your Docker Hub account. This is useful when you want another
machine to pull Digital Iris's model server without re-downloading each model
from Ollama.

First log in and choose your Docker Hub namespace:

```bash
docker login
```

Windows PowerShell:

```powershell
cd digital-iris-web
.\scripts\publish_ollama_models.ps1 -DockerNamespace your-dockerhub-name
```

Linux/macOS:

```bash
cd digital-iris-web
scripts/publish-ollama-models.sh your-dockerhub-name
```

Add `-IncludeExtraModels` on PowerShell or `--include-extra` on bash to include
the optional models. Model images are large; the core image can take a long time
to build and push depending on your network and Docker Hub limits.

## Scripts

```bash
npm run dev        # Vite client plus Node API server
npm run build      # Production client and server bundle
npm run start      # Serve the production build
npm run lint       # TypeScript check
```

## Product Boundary

Digital Iris Web is intended to ship independently from the robot stack. Keep
web-only dependencies, Docker files, environment templates, and release notes in
this folder. The original physical Iris work can continue in `src/` and
`desktop/` without taking a dependency on this app.