# Iris Desktop

Iris is now focused on the desktop runtime for a Poppy Humanoid: voice, face,
camera vision, local/online brain models, Deepgram online conversation, offline
STT/TTS, and guarded Poppy REST body control.

Removed from this workspace: the separate web app, ROS 2 stack, generated build
artifacts, release packages, computer-use agent, kid activity skills, and old
educational demo files.

## Kept Capabilities

| Area | What remains |
|---|---|
| Brain | Offline Ollama plus cloud fallback support |
| Online voice | Deepgram Agent API |
| Offline STT | Vosk and faster-whisper options |
| Offline TTS | pyttsx3, Piper, and Kokoro options |
| Face | Pygame desktop face and optional face mirror |
| Vision | OpenCV camera, object detection, optional local vision AI |
| Body | Poppy REST API control with safety checks |
| Safety | Damaged spine lockout, thermal scan, motion checks |

## Setup On Windows

```powershell
powershell -ExecutionPolicy Bypass -File desktop\scripts\setup_windows.ps1
```

Useful checks:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --gain 2.0
.\.venv\Scripts\python.exe desktop\scripts\check_poppy_rest.py --url http://poppy.local:8080
.\.venv\Scripts\python.exe desktop\scripts\check_motion_software.py
```

## Setup On Raspberry Pi Desktop OS

```bash
bash desktop/scripts/setup_raspberry_pi_os.sh
```

Use Raspberry Pi Desktop OS or another normal Linux desktop session. ROS 2 is no
longer part of this workspace.

## Run Iris

Online Deepgram mode:

```powershell
$env:DEEPGRAM_API_KEY = "your-deepgram-key"
.\.venv\Scripts\iris-desktop.exe --mode online --camera --object-detection on --vision-ai ollama
```

Offline local mode:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --camera --object-detection on --offline-llm ollama --ollama-model qwen3:8b
```

Poppy REST body mode:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --no-fullscreen --camera --object-detection on --body-backend rest --poppy-rest-url http://poppy.local
```

If `http://poppy.local` does not resolve, use the robot controller IP address,
for example `http://192.168.1.50:8080`.

## Poppy Safety

Iris scans motor health before starting a commanded move. She reports damaged,
hot, warm, or unreachable motors and blocks motion when a motor is hot enough to
risk damage.

The damaged spine motors are disabled by default:

```text
abs_z, abs_y, abs_x, bust_y, bust_x
```

Those motors are kept compliant, removed from local capabilities, filtered out
of every low-level `/motors/goto.json` command, and included in spoken health
reports. Recorded moves that used those motors were removed. REST-recorded moves
from the robot are disabled while damaged motors are configured because their
targets cannot be checked locally before playback.

Ask Iris for a manual scan with phrases like:

```text
Iris, scan your motors.
Iris, run diagnostics.
Iris, are your motors okay?
```

Safe first movement tests:

```text
Iris, wave.
Iris, nod your head.
Iris, give me a thumbs up.
Iris, salute.
Iris, clap.
Iris, lift both hands.
Iris, point forward.
Iris, high five.
```

Walking, turning, balancing, spine-led dance moves, and autonomous motion are
blocked while the damaged-spine safety profile is active.

Only override the disabled motor list after the hardware has been repaired and
tested:

```powershell
$env:IRIS_DISABLED_MOTORS = ""
```

Run the safety check before moving the robot:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_motion_software.py
```

## Models

Download the default desktop models:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\download_desktop_models.py
```

Recommended local models:

```powershell
ollama pull qwen3:8b
ollama pull qwen2.5:3b
ollama pull moondream
```

On Windows, Iris defaults Ollama to `http://127.0.0.1:11434`.

## Build Packages

Windows package:

```powershell
powershell -ExecutionPolicy Bypass -File desktop\scripts\build_windows_exe.ps1
```

Raspberry Pi package:

```bash
bash desktop/scripts/build_raspberry_pi_app.sh
```

Build outputs are generated under `build/` and `release/`. These folders are not
kept in the trimmed source tree.

## Project Layout

```text
desktop/iris_desktop/app.py          Main desktop entrypoint
desktop/iris_desktop/body.py         Poppy REST body control and safety
desktop/iris_desktop/brain.py        Offline/cloud brain helpers
desktop/iris_desktop/deepgram_agent.py
desktop/iris_desktop/face.py         Desktop face UI
desktop/iris_desktop/vision.py       Camera and object detection
desktop/iris_desktop/voice.py        STT/TTS
desktop/iris_desktop/movement_code.py
desktop/iris_desktop/robot_config.py
desktop/iris_desktop/config/         Safe body capabilities
desktop/iris_desktop/moves/          Safe recorded moves
desktop/scripts/                     Setup, checks, build helpers
```

Root-level helper scripts such as `check_motors.py`, `diag_benchmark.py`,
`list_registers.py`, and `probe_poppy_v2.py` are kept because they inspect or
diagnose the Poppy hardware path.
