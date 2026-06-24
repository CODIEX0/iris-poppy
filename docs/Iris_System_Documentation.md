# Iris System Documentation
aff2ff01e89a3045cee52ce1377edcbb327306f7
Desktop/Poppy Runtime Documentation

Current scope: Iris is a desktop runtime for a Poppy Humanoid robot. The current repository focuses on voice, face, camera vision, local and online brain models, Deepgram online conversation, offline speech services, and guarded Poppy REST body control. The separate web app, ROS 2 stack, generated build artifacts, release packages, computer-use agent, kid activity skills, and older educational demos have been removed from the active source tree.

## Document Map

Part 1 is for operators, teachers, demonstrators, and anyone running Iris with or without the Poppy body.

Part 2 is for developers and collaborators who need to understand the codebase, architecture, services, AI models, APIs, safety systems, and how Iris connects technically to the Poppy robot body.

# Part 1 - Operator Guide: Using Iris

## 1. What Iris Can Do

Iris can run as a desktop robot assistant with these capabilities:

| Area | Capability |
|---|---|
| Online voice | Deepgram Agent API for live speech-to-speech conversation. |
| Offline speech input | faster-whisper, Vosk, or keyboard input. |
| Offline speech output | Kokoro, Piper, pyttsx3, or console output. |
| Brain | Local Ollama chat models with fallback model selection. |
| Face | Pygame face window with emotions, listening/thinking/speaking states, eye movement, and visemes. |
| Face mirror | Optional HTTP mirror to show the same face on the robot Raspberry Pi screen. |
| Vision | OpenCV camera tracking, face/body/hand cues, object detection, camera preview, and scene summaries. |
| AI vision | Optional local Ollama vision-language model, usually `moondream:latest`. |
| Body control | Poppy REST API body control with safe moves, safe generated movement, and direct joint/body-part commands. |
| Safety | Damaged motor lockout, scan-before-move, thermal checks, torque limits, movement validation, shutdown confirmation, and blocked autonomous motion. |

Iris is designed for safe demonstrations, STEM experiments, learning, practical conversation, and careful Poppy robot motion. Iris should not run autonomous walking, wandering, self-balancing, spine-led dances, or trunk-dependent moves while the damaged-spine safety profile is active.

## 2. Hardware And Service Requirements

Minimum desktop runtime:

- Windows or Raspberry Pi Desktop OS/Linux.
- Python 3.10 or newer.
- A virtual environment at `.venv`.
- Camera if vision is required.
- Microphone and speakers if voice is required.
- Ollama if local brain or local AI vision is required.
- Deepgram API key if online voice mode is required.
- Poppy/pypot REST API if body control is required.

Poppy body mode requires:

- The Poppy robot controller powered on.
- The robot and PC on the same reachable network.
- A REST API reachable at `http://poppy.local:8080` or a direct IP such as `http://192.168.1.50:8080`.
- The Poppy REST endpoints Iris uses must return motor lists and motor registers.
- The robot should be physically supported during tests, especially while diagnosing damaged motors.

Important current hardware safety profile:

- The spine/trunk motors are treated as damaged by default: `abs_z`, `abs_y`, `abs_x`, `bust_y`, `bust_x`.
- These motors are removed from local body capabilities.
- They are kept compliant when possible.
- They are filtered out before every low-level `/motors/goto.json` command.
- Recorded moves that used them were removed from the safe move set.
- REST-recorded robot moves are disabled while damaged motors are configured because their targets cannot be inspected locally before playback.

Only override the disabled motor list after the hardware has been repaired, inspected, and tested:

```powershell
$env:IRIS_DISABLED_MOTORS = ""
```

## 3. Windows Setup

Run the setup script from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File desktop\scripts\setup_windows.ps1
```

The script creates `.venv`, installs desktop requirements, installs the `iris-desktop` package in editable mode, and downloads desktop models.

After setup, useful checks are:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --gain 2.0
.\.venv\Scripts\python.exe desktop\scripts\check_poppy_rest.py --url http://poppy.local:8080
.\.venv\Scripts\python.exe desktop\scripts\check_motion_software.py
```

List microphone devices:

```powershell
.\.venv\Scripts\iris-desktop.exe --list-mics
```

List microphone and speaker devices:

```powershell
.\.venv\Scripts\iris-desktop.exe --list-audio-devices
```

## 4. Raspberry Pi Desktop OS Setup

Run:

```bash
bash desktop/scripts/setup_raspberry_pi_os.sh
```

Use Raspberry Pi Desktop OS or another regular Linux desktop session. ROS 2 is not part of the current workspace.

To run the robot-head face mirror server on a Raspberry Pi:

```bash
python -m iris_desktop.face_mirror --serve --fullscreen
```

The desktop app can mirror the face to the Pi at `http://<poppy-host>:8089/face`.

## 5. Model Setup

Download default desktop models:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\download_desktop_models.py
```

Recommended Ollama models:

```powershell
ollama pull qwen3:8b
ollama pull qwen2.5:3b
ollama pull qwen2.5-coder:latest
ollama pull qwen2.5-coder:1.5b
ollama pull moondream
```

On Windows, Iris defaults Ollama to:

```text
http://127.0.0.1:11434
```

Use `127.0.0.1` rather than `localhost` when verifying Ollama on Windows, because `localhost` may resolve differently on some machines.

Offline model assets downloaded by `download_desktop_models.py` include:

- faster-whisper model, default `Systran/faster-whisper-small.en` unless changed by `IRIS_WHISPER_MODEL_ID`.
- Vosk models: small, 0.22, 0.22-lgraph, and optional 0.42/gigaspeech depending on environment settings.
- Piper executable and voices, including `en_US-lessac-high.onnx` and `en_US-amy-medium.onnx`.
- Kokoro ONNX voice model and voices file, default voice `af_bella`.
- YOLO ONNX detector, default `yolo26l.onnx`.
- MobileNet SSD fallback detector files.

## 6. Environment Variables

Iris loads `.env.local` and `.env` from the working directory, source root, and `desktop/` before parsing CLI arguments. Environment variables can set defaults for most runtime options.

Common variables:

| Variable | Purpose |
|---|---|
| `DEEPGRAM_API_KEY` | Enables Deepgram online voice mode. |
| `DEEPGRAM_AGENT_URL` | Deepgram Agent WebSocket URL. Default `wss://agent.deepgram.com/v1/agent/converse`. |
| `DEEPGRAM_LISTEN_MODEL` | Deepgram STT model. Default `nova-3`. |
| `DEEPGRAM_SPEAK_MODEL` | Deepgram TTS model. Default `aura-2-thalia-en`. |
| `DEEPGRAM_THINK_PROVIDER` | Deepgram thinking provider. Default `open_ai`. |
| `DEEPGRAM_THINK_MODEL` | Deepgram thinking model. Default `gpt-4o-mini`. |
| `IRIS_OLLAMA_URL` or `OLLAMA_URL` | Ollama base URL. Default `http://127.0.0.1:11434`. |
| `IRIS_OFFLINE_OLLAMA_MODEL` or `IRIS_OLLAMA_MODEL` | Preferred offline brain model. |
| `IRIS_VISION_AI_MODEL` | Ollama vision model. Default `moondream:latest`. |
| `IRIS_POPPY_REST_URL` or `POPPY_REST_URL` | Poppy REST base URL. Default `http://poppy.local:8080`. |
| `IRIS_DISABLED_MOTORS` | Comma-separated disabled motors. Default is damaged spine/trunk motors. |
| `IRIS_BODY_BACKEND` | `none` or `rest`. |
| `IRIS_MIC_DEVICE` | Optional sounddevice microphone index/name. |
| `IRIS_SPEAKER_DEVICE` or `IRIS_DEEPGRAM_OUTPUT_DEVICE` | Optional Deepgram output device. |
| `IRIS_FACE_MIRROR` | `auto`, `on`, or `off`. |
| `IRIS_FACE_MIRROR_URL` | Explicit face mirror URL. |
| `IRIS_NO_CAMERA` | Disables camera when truthy. |
| `IRIS_OBJECT_DETECTION` | `auto`, `on`, or `off`. |
| `IRIS_STT_BACKEND` | `auto`, `whisper`, `vosk`, or `keyboard`. |
| `IRIS_TTS_BACKEND` | `auto`, `kokoro`, `piper`, `pyttsx3`, or `console`. |

## 7. Main Run Modes

All commands below assume the repository root is the current working directory.

### 7.1 Online Deepgram Mode

Use this when internet and `DEEPGRAM_API_KEY` are available:

```powershell
$env:DEEPGRAM_API_KEY = "your-deepgram-key"
.\.venv\Scripts\iris-desktop.exe --mode online --camera --object-detection on --vision-ai ollama
```

Full online mode with Poppy REST body bridge, movement code, dynamic prompts, and mic level reports:

```powershell
.\.venv\Scripts\python.exe -m iris_desktop.app --mode online --camera --object-detection on --hand-detection auto --vision-ai ollama --body-backend rest --movement-code --deepgram-dynamic-prompt --stt-levels 1
```

If the Poppy host is not `poppy.local`, use an explicit IP:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode online --camera --object-detection on --vision-ai ollama --body-backend rest --poppy-rest-url http://192.168.1.50:8080
```

### 7.2 Auto Mode

Auto mode uses Deepgram if `DEEPGRAM_API_KEY` is present and network transport to Deepgram is available. If Deepgram is unavailable, it falls back to offline local mode.

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --camera --object-detection on --vision-ai ollama
```

Auto mode with Poppy body:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --no-fullscreen --camera --object-detection on --vision-ai ollama --body-backend rest --poppy-rest-url http://poppy.local:8080
```

### 7.3 Offline Local Mode

Use this without Deepgram:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --camera --object-detection on --offline-llm ollama --ollama-model qwen3:8b
```

Offline accurate voice mode with faster-whisper and Kokoro:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode offline --stt-backend whisper --tts-backend kokoro --offline-llm ollama --ollama-model qwen3.7-max
```

Offline low-latency Windows voice test with pyttsx3 and camera disabled:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 1.0 --tts-backend pyttsx3 --offline-llm ollama --ollama-model qwen3.7-max --ollama-timeout 120 --ollama-num-predict 80
```

Offline typed/keyboard fallback:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode offline --stt-backend keyboard --tts-backend console --offline-llm ollama
```

### 7.4 Vision-Only Or Brain Testing

Print the startup greeting and full system prompt without opening face, camera, microphone, speaker, or robot:

```powershell
.\.venv\Scripts\iris-desktop.exe --show-initial-prompt --camera --object-detection on --vision-ai ollama
```

Check local Ollama brain:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_local_brain.py --model qwen3.7-max --ollama-url http://127.0.0.1:11434
```

Check local Ollama vision model:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_vision_ai.py --model moondream:latest --ollama-url http://127.0.0.1:11434
```

### 7.5 Poppy REST Body Mode

Check the robot REST API first:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_poppy_rest.py --url http://poppy.local:8080
```

If the hostname changed, discover likely addresses:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_poppy_rest.py --discover
```

Run Iris connected to Poppy:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --camera --object-detection on --vision-ai ollama --body-backend rest --poppy-rest-url http://poppy.local:8080
```

Use an IP when hostnames do not resolve:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --camera --object-detection on --vision-ai ollama --body-backend rest --poppy-rest-url http://192.168.1.50:8080
```

### 7.6 Face Mirror Mode

The desktop app derives the mirror endpoint from the Poppy REST base URL:

```text
http://poppy.local:8080 -> http://poppy.local:8089/face
```

Disable face mirroring:

```powershell
.\.venv\Scripts\iris-desktop.exe --face-mirror off
```

Force a custom mirror URL:

```powershell
.\.venv\Scripts\iris-desktop.exe --face-mirror on --face-mirror-url http://192.168.1.50:8089/face
```

Run the Pi mirror server:

```bash
iris-face-mirror --serve --fullscreen
```

## 8. Operator Command Examples

### 8.1 Conversation

You can talk naturally. Examples:

- "Iris, what can you do?"
- "Explain what you can and cannot do."
- "Help me plan a safe robot demonstration."
- "Tell me about the object on the table."

### 8.2 Vision Commands

Examples:

- "What can you see?"
- "What is in your camera?"
- "Describe the camera view."
- "Can you see a person?"
- "What object is closest?"
- "Is the lighting okay?"

Iris uses OpenCV scene information first and can enrich answers with the local Ollama vision model when `--vision-ai ollama` is enabled.

### 8.3 Motor Diagnostics

Examples:

- "Iris, scan your motors."
- "Run diagnostics."
- "Are your motors okay?"
- "Check your joints."
- "Any damaged or overheating motors?"

The spoken report includes damaged, unreachable, warm, hot, or critical motors when detected.

### 8.4 Safe Movement Commands

Safe first tests:

- "Iris, wave."
- "Iris, nod your head."
- "Iris, give me a thumbs up."
- "Iris, salute."
- "Iris, clap."
- "Iris, lift both hands."
- "Iris, point forward."
- "Iris, high five."

Other available safe recorded moves in the source tree include:

- arms cross
- big wave
- calm down
- clap
- come here
- dab
- double high five
- drum roll
- hands on hips
- heart pose
- high five left
- high five right
- hug
- lift both arms
- lift left arm
- lift right arm
- macarina / macarena style upper-body move
- nod
- peekaboo
- point forward
- point up
- push away
- salute
- shake head no
- thumbs up
- wake up
- wave

Some leg or hanging-mode moves exist for supported/suspended demonstrations, such as hanging bicycle, hanging flutter kick, hanging scissor legs, hanging knee tuck, hanging air run, and hanging frog kick. These should only be used when the robot is physically supported and hanging mode is deliberately enabled by the body controller.

### 8.5 Direct Body-Part And Joint Commands

Iris can parse safe direct pose requests from body capability data. Examples:

- "Move your head left."
- "Look up."
- "Raise your left arm."
- "Open both arms."
- "Bend your right elbow."
- "Set head_z to 20 degrees."

Supported safe body parts include head, left arm, right arm, both arms, left elbow, right elbow, left leg, right leg, left knee, and right knee. The torso body part has been removed because spine/trunk motors are damaged.

### 8.6 Commands Iris Must Block

Iris should block or refuse:

- autonomous motion
- wandering
- automatic walking
- self-balancing routines
- walking forward/backward
- turning left/right using trunk/spine-dependent moves
- bowing
- dancing that depends on trunk/spine motors
- spine, torso, bust, or abdomen motion while damaged motors remain disabled
- any motion using overheated or critical motors
- REST recorded moves while damaged motors are configured

### 8.7 Shutdown Commands

Shutdown is now confirmation-based.

First request examples:

- "Shut down."
- "Turn yourself off."
- "Will you turn off?"
- "Power down."
- "Quit Iris."
- "Exit the app."
- "Go offline."

Iris responds:

```text
Do you want me to shut down? Please say yes or no.
```

Confirm with:

- "Yes."
- "Confirm."
- "Go ahead."
- "Do it."
- "Shut down."

Cancel with:

- "No."
- "Cancel."
- "Never mind."
- "Stay online."
- "Keep running."

## 9. Poppy Safety Procedure Before A Live Demonstration

1. Place the robot in a supported, safe position.
2. Confirm the robot controller is powered and reachable.
3. Run the Poppy REST check:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_poppy_rest.py --discover
```

4. Run the software safety regression:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_motion_software.py
```

5. Start Iris with body control:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --camera --object-detection on --vision-ai ollama --body-backend rest --poppy-rest-url http://poppy.local:8080
```

6. Ask Iris to scan:

```text
Iris, scan your motors.
```

7. Start with head/arm moves only:

```text
Iris, nod your head.
Iris, wave.
```

8. Do not attempt walking, balancing, dancing, bowing, or trunk movement while spine motors remain disabled.

## 10. Troubleshooting Operator Issues

### Iris Does Not Hear Me

Run:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --list
.\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --gain 2.0
```

If needed, start Iris with a selected input:

```powershell
.\.venv\Scripts\iris-desktop.exe --mic-device 19 --stt-levels 1
```

In online mode, `--stt-levels 1` prints Deepgram microphone levels. If the level stays at silence or 0 percent peak, Windows is not routing the real microphone to the selected input.

### Iris Speaks But Does Not Move

Check the body status in the terminal. Common causes:

- Poppy REST API unreachable.
- Wrong hostname or IP.
- Robot power or Wi-Fi issue.
- Damaged motors are configured.
- Motor temperature is warm/hot/critical.
- Move is spine-dependent and blocked.
- REST record cannot be verified and is disabled.
- Previous movement is still finishing.

Run:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_poppy_rest.py --discover
```

### Poppy Hostname Does Not Resolve

Use the IP address directly:

```powershell
.\.venv\Scripts\iris-desktop.exe --body-backend rest --poppy-rest-url http://192.168.1.50:8080
```

### AI Vision Does Not Work

Run:

```powershell
ollama list
ollama pull moondream
.\.venv\Scripts\python.exe desktop\scripts\check_vision_ai.py
```

### Local Brain Does Not Work

Run:

```powershell
ollama list
ollama pull qwen3:8b
.\.venv\Scripts\python.exe desktop\scripts\check_local_brain.py
```

### The Robot Gets Warm

Stop non-essential movement and let motors cool. Iris locks critical motors until they cool below the recovery threshold. Do not bypass temperature checks.

# Part 2 - Developer Technical Guide

## 11. Repository Structure

Current important source tree:

```text
README.md
check_motors.py
diag_benchmark.py
list_registers.py
probe_poppy_v2.py
desktop/
  pyproject.toml
  requirements-desktop.txt
  requirements-windows.txt
  requirements-pi-os.txt
  iris_desktop/
    __init__.py
    __main__.py
    app.py
    body.py
    brain.py
    deepgram_agent.py
    face.py
    face_mirror.py
    movement_code.py
    prompts.py
    robot_config.py
    types.py
    vision.py
    vision_ai.py
    voice.py
    config/body_capabilities.json
    moves/*.json
  scripts/
    build_raspberry_pi_app.sh
    build_windows_exe.ps1
    check_local_brain.py
    check_microphone.py
    check_motion_software.py
    check_poppy_rest.py
    check_vision_ai.py
    download_desktop_models.py
    download_roboflow_dataset.py
    repair_moves.py
    setup_raspberry_pi_os.sh
    setup_windows.ps1
```

The package name is `iris-desktop`. Entry points are:

```text
iris-desktop = iris_desktop.app:main
iris-face-mirror = iris_desktop.face_mirror:main
```

Package data includes:

```text
iris_desktop/moves/*.json
iris_desktop/config/*.json
```

## 12. High-Level Architecture

Iris is a single desktop orchestration app with these runtime subsystems:

```text
User voice or keyboard
  -> app.py runtime loop
  -> DeepgramAgent or OfflineRecognizer
  -> local command routing
  -> movement planner / body controller / vision context / brain
  -> FaceWindow state and TTS/Deepgram speech
  -> optional FaceMirrorClient
  -> optional Poppy REST API
```

`app.py` is the main coordinator. It loads environment files, parses CLI options, creates the body controller, creates the face, creates the camera tracker, starts camera background processing, chooses online or offline mode, routes text events, and closes body/camera/face/mirror resources in `finally`.

Online mode:

```text
app.py -> DeepgramAgent -> Deepgram WebSocket
microphone audio -> Deepgram
Deepgram transcripts -> on_deepgram_text
Deepgram streamed speech audio -> speaker output
```

Offline mode:

```text
app.py -> OfflineRecognizer -> keyboard/faster-whisper/Vosk
recognized text -> scan/movement/brain routing
OfflineBrain -> Ollama / fallback reply
SpeechOutput -> Kokoro/Piper/pyttsx3/console
```

Body control:

```text
spoken text -> RecentBodyCommandMemory -> detect_body_command
known command -> BodyCommand -> BodyController.play_command
unknown movement-like text -> MotionCodePlanner -> safe AST -> BodyController
BodyController -> scan_health -> goto/goto_degrees -> Poppy REST
```

Vision:

```text
CameraTracker -> OpenCV camera/Poppy REST camera/HTTP source
OpenCV cascades + hand detection + object detector -> VisionScene
optional OllamaVisionAnalyzer -> open-vocabulary image description
app.py prompt context -> Deepgram prompt updates or OfflineBrain context
```

Face:

```text
FaceWindow -> pygame face state
app.py and voice modules update emotion, viseme, state, and eye target
FaceMirrorClient optionally forwards state snapshots to Pi mirror server
```

## 13. Main Module Responsibilities

### app.py

Main desktop entrypoint. Responsibilities:

- Load `.env.local` and `.env` values.
- Parse all runtime flags.
- Create body, face, camera, and optional face mirror.
- Choose online Deepgram or offline local mode.
- Route Deepgram transcripts and offline recognized text.
- Detect scan requests.
- Detect shutdown requests and require confirmation.
- Detect body commands and repeat commands safely.
- Add dynamic prompt context for movement and vision.
- Keep face animation responsive while brain generation runs in a worker thread.
- Close resources on shutdown or Ctrl+C.

Important functions/classes:

- `main()` starts the app.
- `build_parser()` defines CLI surface.
- `run_online()` owns Deepgram runtime loop.
- `run_offline()` owns local STT/TTS/Ollama loop.
- `on_deepgram_text()` handles Deepgram user/assistant/status events.
- `RecentBodyCommandMemory` conservatively detects movement commands and safe repeat requests.
- `ShutdownConfirmation` tracks shutdown confirmation state.
- `is_scan_request()` detects diagnostic requests.
- `is_shutdown_request()`, `is_shutdown_confirmation()`, and `is_shutdown_cancel()` handle shutdown flow.
- `runtime_prompt()` builds the body-aware system prompt.
- `online_prompt_context()` injects dynamic movement and vision context.

### body.py

Poppy REST body control, movement parsing, generated move playback, and motor safety.

Important types:

- `BodyCommand`: normalized movement intent.
- `HealthReport`: scan result spoken to user and used for safety gating.
- `BodyController`: base no-op API.
- `NullBodyController`: used when body control is disabled.
- `ReconnectingRestPoppyBodyController`: lazy/reconnecting wrapper that does not block app startup.
- `RestPoppyBodyController`: direct Poppy REST controller.

Important safety rule:

Every local motor target must pass through `goto()` or `goto_degrees()`, and those functions filter disabled motors before posting to `/motors/goto.json`.

### robot_config.py

Shared body safety constants and capability helpers.

Important constants:

| Constant | Value | Meaning |
|---|---:|---|
| `THERMAL_NORMAL_MAX_C` | 50 | Warm threshold starts at/above this. |
| `THERMAL_WARM_MAX_C` | 59 | Upper warm range. |
| `THERMAL_HOT_MAX_C` | 64 | Hot threshold. Non-essential motion blocked. |
| `THERMAL_CRITICAL_C` | 65 | Critical threshold. Motor is locked out. |
| `THERMAL_RECOVER_C` | 55 | Critical motor must cool below this to recover. |
| `MONITOR_INTERVAL_SEC` | 2.5 | Background thermal monitor interval. |
| `GLOBAL_MAX_SPEED_DPS` | 120 | Global max speed for generated canonical moves. |
| `GLOBAL_MAX_TORQUE_PCT` | 40 | Global max torque limit. |
| `GENERATED_MOVE_QUARANTINE_SCALE` | 0.5 | Slow first runs of generated moves. |
| `SAFE_CHILD_SPEED_SCALE` | 0.8 | Conservative movement speed scale. |

Default disabled motors:

```text
abs_z, abs_y, abs_x, bust_y, bust_x
```

### body_capabilities.json

Defines the safe movement vocabulary for body-part and direct pose commands. The file includes:

- movement verbs such as move, turn, rotate, raise, lift, lower, bend, straighten, extend, look, tilt, swing, open, close, set, and point.
- direction aliases such as up/down/left/right/forward/back/open/close/bend/straight/center.
- safe joint names and radian limits.
- safe body parts and direction-to-joint mappings.

Safe joints currently include:

```text
l_hip_x, l_hip_z, l_hip_y, l_knee_y, l_ankle_y
r_hip_x, r_hip_z, r_hip_y, r_knee_y, r_ankle_y
head_z, head_y
l_shoulder_y, l_shoulder_x, l_arm_z, l_elbow_y
r_shoulder_y, r_shoulder_x, r_arm_z, r_elbow_y
```

The torso body part and spine/trunk joints are intentionally absent.

### movement_code.py

Optional local LLM movement-code planner. It asks Ollama for tiny Python snippets when a user asks for movement not already covered by recorded moves or direct command parsing.

Allowed methods on the generated `motion` object:

```text
motion.play_gesture(name, speed_scale=1.0)
motion.play_pose({joint: radians}, duration=0.7)
motion.create_move(description, mood='curious')
motion.wait(seconds)
```

The validator rejects:

- imports
- variables/assignments
- function definitions
- loops
- arbitrary Python calls
- builtins
- file access
- object access other than `motion`
- unknown joints
- unsupported methods
- autonomous motion
- walking/spinning/balancing/torso motion
- too many statements

### deepgram_agent.py

Deepgram Agent API bridge. Responsibilities:

- Open a WebSocket to `wss://agent.deepgram.com/v1/agent/converse`.
- Send settings for audio input/output and agent listen/think/speak models.
- Stream microphone audio to Deepgram.
- Receive streamed TTS audio and write it to sounddevice output.
- Emit transcript/status events to `app.py`.
- Emit viseme pulses to the face.
- Inject local safety/status messages with `InjectAgentMessage`.
- Reconnect on recoverable network/WebSocket errors.
- Support microphone level logging.

Default online models:

```text
listen: nova-3
speak: aura-2-thalia-en
think provider: open_ai
think model: gpt-4o-mini
```

### voice.py

Offline speech input/output.

Input backends:

- `keyboard`: typed terminal input.
- `whisper`: faster-whisper model using sounddevice audio.
- `vosk`: Vosk recognizer using sounddevice audio.
- `auto`: try Whisper, then Vosk, then keyboard.

Output backends:

- `kokoro`: preferred local female voice when model files are present.
- `piper`: high-quality offline fallback.
- `pyttsx3`: low-latency Windows speech.
- `console`: prints spoken output.
- `auto`: tries Kokoro, then Piper, then pyttsx3, then console.

The module also provides:

- microphone/speaker device listing.
- microphone gain.
- audio level reports.
- recognizer mute windows while TTS is speaking.
- viseme timing for face animation.

### brain.py

Offline/local brain helper.

Responsibilities:

- Talk to Ollama `/api/tags` and `/api/chat`.
- Normalize model aliases.
- Select fallback models if the requested model is unavailable.
- Keep optional local conversation history.
- Keep models warm through Ollama `keep_alive`.
- Clean markdown and parse emotion tags.
- Fall back to a simple local reply when Ollama is unavailable.

Default preferred profile:

```text
qwen3.7-max
```

Fallback candidates include Qwen 3/Qwen 2.5 variants, qwen2.5-coder variants, llama3.2, and phi3:mini.

### vision.py

Camera capture, object detection, scene summaries, and face eye target tracking.

Supported camera backends:

- `auto`
- `opencv`
- `picamera2`
- `poppy-rest`
- `http`

Vision features:

- OpenCV camera capture.
- Optional Poppy REST or HTTP camera source.
- face/profile/body cascades.
- eye/smile cues.
- optional hand detection.
- object detection through YOLO ONNX, MobileNet SSD fallback, or Roboflow serverless API.
- near-object detection fallback.
- brightness, edge density, motion level, and scene summary.
- camera preview window.
- latest-frame JPEG generation for AI vision.

### vision_ai.py

Optional local Ollama vision-language analyzer.

Default model:

```text
moondream:latest
```

It sends an image plus prompt context to Ollama `/api/chat`, caches the result, rate-limits requests, and can refresh in the background for online prompt context.

### face.py

Pygame face renderer. Responsibilities:

- Draw Iris's face.
- Maintain emotion, state, viseme, and eye target.
- Render at about 30 FPS.
- Handle touch/mouse events.
- Convert taps/swipes/long-presses into `Touch` objects.
- Notify face mirror callback when state changes.

### face_mirror.py

HTTP face mirror system.

Desktop side:

- `FaceMirrorClient` receives face snapshots.
- Latest snapshot is sent to an HTTP endpoint with rate limiting and heartbeat resend.

Robot Pi side:

- `run_face_mirror_server()` opens `FaceWindow` fullscreen.
- A `ThreadingHTTPServer` listens for POSTed face snapshots.
- Endpoint default is `http://0.0.0.0:8089/face`.

### prompts.py

Persona and startup text. The persona states:

- Iris is a Poppy robot/STEM assistant.
- Replies should be short, spoken, and natural.
- Vision context is sensor evidence, not a script.
- Poppy body control is only through the local Poppy REST controller.
- Safety comes first.
- Damaged spine/trunk motors are disabled.
- Autonomous motion is unavailable.
- Shutdown requires confirmation.
- Offline replies must end with one emotion tag.

### types.py

Shared dataclasses for cross-module communication, including face/vision/touch/reply types.

## 14. Poppy REST API Contract

Iris expects a Poppy/pypot style REST API. Important endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/motors/list.json` | GET | List available motors. |
| `/motors/goto.json` | POST | Command one or more motors to target positions. |
| `/motors/registers/present_position/list.json` | GET | Read current positions for motion verification. |
| `/motors/registers/present_temperature/list.json` | GET | Read motor temperatures. |
| `/motors/registers/present_load/list.json` | GET | Read motor load. |
| `/motors/registers/present_current/list.json` | GET | Read motor current. |
| `/motors/<motor>/registers/torque_limit/value.json` | POST | Set torque limit before enabling a motor. |
| `/motors/<motor>/registers/compliant/value.json` | POST | Enable or release torque/compliance. |
| `/records/list.json` | GET | List REST-recorded moves. |
| `/records/<move>/play.json` | POST | Play a REST-recorded move when allowed. |
| `/sensors/list.json` | GET | Check whether REST camera sensor exists. |
| `/sensors/camera/frame.png` | GET | Read camera frame from REST camera if available. |

`/motors/goto.json` payload generated by Iris looks like:

```json
{
  "motors": ["head_y", "head_z"],
  "positions": [5.0, -10.0],
  "duration": "0.700",
  "wait": "false"
}
```

Positions sent to `/motors/goto.json` are in degrees. `goto()` converts radians to degrees. `goto_degrees()` accepts degrees directly.

## 15. Body Safety Pipeline

The safety pipeline is layered:

1. CLI and persona tell users the body is guarded and not autonomous.
2. Natural language command parsing avoids fillers and accidental repeats.
3. Shutdown commands require confirmation.
4. Movement commands resolve to `BodyCommand` or safe movement-code results.
5. Spine-dependent gestures are filtered before playback.
6. Hanging moves are blocked unless hanging mode is enabled.
7. `scan_health()` runs before every high-level movement.
8. Damaged and missing motors are reported.
9. Critical motors are disabled and locked out until cool.
10. Hot motors block non-essential motion.
11. Warm motors reduce intensity through mood/speed handling.
12. REST-recorded moves are disabled while damaged motors are configured.
13. Canonical move files are validated against joint limits and available motors.
14. Generated moves run with quarantine speed scaling.
15. Low-level `goto()` and `goto_degrees()` filter disabled and unavailable motors.
16. Poppy REST commands use conservative torque limits.
17. Motion verification compares encoder positions before and after movement.
18. `close()` releases enabled motors by setting them compliant when configured.

## 16. Health Scan Semantics

`scan_health()` reads:

```text
present_temperature
present_load
present_current
```

It builds a `HealthReport` containing:

- `spoken`: user-facing sentence.
- `damaged`: disabled or missing motors.
- `critical`: locked-out motors.
- `hot`: motors too hot for non-essential movement.
- `warm`: motors getting warm.
- `warnings`: machine-readable warning text.
- `ok`: false if critical or hot motors are present.

Thermal state transitions:

- normal: below warm thresholds.
- warm: temperature at/above `THERMAL_NORMAL_MAX_C`, high load, or high current.
- hot: temperature at/above `THERMAL_HOT_MAX_C`.
- critical: temperature at/above `THERMAL_CRITICAL_C`.
- recovery: critical motors remain locked until below `THERMAL_RECOVER_C`.

## 17. Recorded Moves And Generated Moves

Move files live under:

```text
desktop/iris_desktop/moves/
```

Most current moves are canonical JSON moves with keyframes, joint targets, timing, mood, and safety metadata. `.bak` files are kept as repair backups.

Canonical move validation checks:

- schema shape.
- keyframe presence.
- motor names.
- joint limits.
- available motors.
- disabled motor filtering.
- max speed.
- return-to-rest behavior.

Generated movement flow:

```text
user asks for unsupported movement
  -> MotionCodePlanner asks Ollama for tiny code
  -> AST validator parses only motion.* calls
  -> BodyController executes allowed action
  -> generated canonical move may be saved under moves/
  -> first runs may be slowed by quarantine scale
```

## 18. Command Routing Details

`detect_body_command()` resolves movement text in this order:

1. Normalize speech transcription quirks.
2. Detect speed words: gentle/slow/careful -> slower; fast/quick/excited/big -> faster.
3. Match direct joint pose, such as `set head_z to 20 degrees`.
4. Match recorded move names from move files or body-reported safe moves.
5. Match built-in command patterns.
6. Match body-part pose through `body_capabilities.json`.
7. Return no command if nothing is safe and explicit.

`RecentBodyCommandMemory` adds safety around multi-fragment speech and repeats:

- Maintains a short rolling text window.
- Clears command fragments on filler words.
- Does not repeat moves on yes/okay/wait.
- Repeats only when user says `again`, `repeat that`, `do that`, `do it`, or `one more time` within the repeat window.

## 19. Shutdown Confirmation Details

The shutdown flow is local logic in `app.py`, not a model promise.

Request examples:

```text
shutdown
shut down
turn yourself off
will you turn off
power down
close Iris
stop Iris
quit
exit
go offline
```

After a request, `ShutdownConfirmation` opens a 20-second confirmation window and Iris asks:

```text
Do you want me to shut down? Please say yes or no.
```

Confirm examples:

```text
yes
yep
confirm
go ahead
do it
shut down
turn yourself off
quit
exit
```

Cancel examples:

```text
no
nope
cancel
never mind
stay online
keep running
do not shut down
don't shut down
```

Online path:

```text
Deepgram transcript -> on_deepgram_text -> ShutdownConfirmation -> InjectAgentMessage -> delayed stop event -> run_online returns 0
```

Offline path:

```text
OfflineRecognizer text -> run_offline loop -> ShutdownConfirmation -> SpeechOutput.speak -> return 0
```

## 20. Vision Architecture Details

`CameraTracker` opens the selected camera backend and keeps the latest scene state. In threaded mode, `camera.start_background(rate_hz)` polls at `--vision-hz`, default 5 Hz.

Object detector choices:

- YOLO ONNX preferred. Default filename `yolo26l.onnx`.
- MobileNet SSD fallback.
- Roboflow hosted model if configured with model ID/API key.

Scene information includes:

- objects and labels.
- people count.
- face count.
- body count.
- hand count.
- nearby object count.
- brightness.
- motion level.
- edge density.
- natural-language summary.

Prompt integration:

- Online mode uses `online_prompt_context()` and can update the Deepgram prompt when the user asks a visual question.
- Offline mode uses `vision_prompt_context()` when the local brain needs visual context.
- AI vision can run synchronously for offline requests or refresh in the background for online mode.

## 21. Voice Architecture Details

Online voice uses Deepgram:

```text
sounddevice InputStream -> linear16 16 kHz -> WebSocket -> Deepgram Agent
Deepgram output -> linear16 24 kHz -> sounddevice RawOutputStream
```

Deepgram settings include:

```json
{
  "audio": {
    "input": {"encoding": "linear16", "sample_rate": 16000},
    "output": {"encoding": "linear16", "sample_rate": 24000, "container": "none"}
  },
  "agent": {
    "language": "en",
    "listen": {"provider": {"type": "deepgram", "model": "nova-3"}},
    "think": {"provider": {"type": "open_ai", "model": "gpt-4o-mini"}},
    "speak": {"provider": {"type": "deepgram", "model": "aura-2-thalia-en"}}
  }
}
```

Offline STT uses a recognizer object with a `poll()` method, so the main loop can keep the face responsive. Offline TTS uses `speak_async()` for normal replies and synchronous `speak()` for shutdown acknowledgement.

## 22. AI Model And Service Matrix

| Use | Service/Model | Online/Offline | Code |
|---|---|---|---|
| Online STT | Deepgram `nova-3` | Online | `deepgram_agent.py` |
| Online TTS | Deepgram `aura-2-thalia-en` | Online | `deepgram_agent.py` |
| Online brain | Deepgram Agent think provider `open_ai`, default `gpt-4o-mini` | Online | `deepgram_agent.py` |
| Offline brain | Ollama Qwen profile, e.g. `qwen3:8b`, `qwen2.5:3b` | Offline/local | `brain.py` |
| Movement code | Ollama `qwen2.5-coder:*` preferred | Offline/local | `movement_code.py` |
| AI vision | Ollama `moondream:latest` | Offline/local | `vision_ai.py` |
| Offline STT | faster-whisper | Offline/local | `voice.py` |
| Offline STT fallback | Vosk | Offline/local | `voice.py` |
| Offline TTS | Kokoro | Offline/local | `voice.py` |
| Offline TTS fallback | Piper | Offline/local | `voice.py` |
| Offline TTS fallback | pyttsx3 | Offline/local | `voice.py` |
| Object detection | YOLO ONNX | Offline/local | `vision.py` |
| Object detection fallback | MobileNet SSD | Offline/local | `vision.py` |
| Hosted object detection | Roboflow serverless | Online optional | `vision.py` |

## 23. Build And Packaging

Windows package:

```powershell
powershell -ExecutionPolicy Bypass -File desktop\scripts\build_windows_exe.ps1
```

Raspberry Pi package:

```bash
bash desktop/scripts/build_raspberry_pi_app.sh
```

Generated outputs are placed under `build/` and `release/`. These are generated artifacts and are not part of the trimmed source tree.

## 24. Test And Diagnostic Scripts

| Script | Purpose |
|---|---|
| `desktop/scripts/check_motion_software.py` | Main safety regression: compile package, check routing, damaged motor removal, movement code safety, and disabled-motor goto filtering. |
| `desktop/scripts/check_poppy_rest.py` | Verify Poppy REST connect, motors list, present positions, records list, and camera frame if reported. |
| `desktop/scripts/check_microphone.py` | List input devices, record a short sample, report levels, and optionally run Vosk transcription. |
| `desktop/scripts/check_local_brain.py` | Verify local Ollama brain can reply. |
| `desktop/scripts/check_vision_ai.py` | Verify Ollama vision model with generated image. |
| `desktop/scripts/download_desktop_models.py` | Download STT/TTS/object detection models. |
| `desktop/scripts/repair_moves.py` | Repair/canonicalize movement files. |
| `desktop/scripts/setup_windows.ps1` | Windows setup. |
| `desktop/scripts/setup_raspberry_pi_os.sh` | Raspberry Pi/Linux setup. |
| `desktop/scripts/build_windows_exe.ps1` | Windows packaging. |
| `desktop/scripts/build_raspberry_pi_app.sh` | Raspberry Pi packaging. |
| `check_motors.py` | Quick manual Poppy motor-list probe; read-only. |
| `list_registers.py` | Low-level register-list diagnostic for selected motors; read-only. |
| `probe_poppy_v2.py` | Manual safe-compliance diagnostic for selected motors; can write safe_compliant for listed motors and should be used carefully. |
| `diag_benchmark.py` | Simple local Ollama model benchmark and offline asset check. |

## 25. Development Workflow

Recommended checks after code changes:

```powershell
.\.venv\Scripts\python.exe -m compileall -q desktop\iris_desktop desktop\scripts check_motors.py diag_benchmark.py list_registers.py probe_poppy_v2.py
.\.venv\Scripts\python.exe desktop\scripts\check_motion_software.py
```

After prompt/entrypoint changes:

```powershell
.\.venv\Scripts\python.exe -m compileall -q desktop\iris_desktop\app.py desktop\iris_desktop\prompts.py
```

After voice changes:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --list
.\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --no-transcribe
```

After Poppy REST/body changes:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_poppy_rest.py --discover
.\.venv\Scripts\python.exe desktop\scripts\check_motion_software.py
```

After brain/vision model changes:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_local_brain.py
.\.venv\Scripts\python.exe desktop\scripts\check_vision_ai.py
```

Clean generated Python cache folders when done:

```powershell
Get-ChildItem -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
```

## 26. Design Constraints And Safety Principles

- Keep Poppy body safety centralized in `body.py` and `robot_config.py`.
- Do not bypass `goto()` or `goto_degrees()` for motor commands.
- Do not restore spine/trunk moves until hardware is repaired.
- Do not enable REST-recorded moves while damaged motors are configured.
- Do not add autonomous motion, automatic walking, or self-balancing routines.
- Keep movement command parsing conservative.
- Treat filler words as conversation, not movement repeat commands.
- Require explicit confirmation before shutdown.
- Keep Deepgram and offline prompts aligned with actual controller capability.
- Keep online/offline modes functionally similar where possible.
- Prefer package-local config and moves over external paths.

## 27. Important Known Runtime Facts

- Default body backend is `none`; pass `--body-backend rest` to connect Poppy.
- Poppy connection is non-blocking at startup; the app can run voice/vision while the robot is unavailable.
- Face mirror defaults to active when body backend is REST unless disabled.
- Camera defaults can be disabled by environment; use `--camera` to force enable.
- Ollama URL defaults to `http://127.0.0.1:11434`.
- Online mode requires `DEEPGRAM_API_KEY`.
- Auto mode falls back to offline if Deepgram is not configured or transport is unavailable.
- Shutdown request no longer exits immediately; confirmation is required.
- The latest live test confirmed online Deepgram can hear and respond, and shutdown confirmation behavior was validated offline.

## 28. Quick Reference Commands

Full online mode with all main features:

```powershell
.\.venv\Scripts\python.exe -m iris_desktop.app --mode online --camera --object-detection on --hand-detection auto --vision-ai ollama --body-backend rest --movement-code --deepgram-dynamic-prompt --stt-levels 1
```

Offline local mode with camera and body:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode offline --camera --object-detection on --vision-ai ollama --offline-llm ollama --body-backend rest --movement-code
```

Safe no-hardware test:

```powershell
.\.venv\Scripts\python.exe -m iris_desktop.app --mode offline --body-backend none --no-camera --face-mirror off --stt-backend keyboard --tts-backend console --offline-llm none --no-ollama-warmup
```

Poppy REST check:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_poppy_rest.py --discover
```

Safety regression:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_motion_software.py
```

Microphone level test:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --gain 2.0 --no-transcribe
```

Local brain check:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_local_brain.py
```

AI vision check:

```powershell
.\.venv\Scripts\python.exe desktop\scripts\check_vision_ai.py
```
