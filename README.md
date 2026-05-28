# Iris

A ROS 2 stack that turns a **Poppy Humanoid** into an interactive AI
companion for STEM outreach. Iris talks to kids, tracks their faces and
hand gestures, shows an animated face on a touchscreen, balances itself,
and remembers new gestures you teach it by moving its arms.

## What's in the box

| Capability | ROS 2 package | Tools |
|---|---|---|
| Brain (LLM) | `iris_brain` | Gemini (default), Groq fallback, Ollama local fallback |
| Eyes | `iris_eyes` | OpenCV face detection + optional MediaPipe hand gestures |
| Ears | `iris_ears` / `iris-desktop` | Vosk offline STT, keyboard fallback, Deepgram Agent online |
| Mouth | `iris_mouth` / `iris-desktop` | Piper or pyttsx3 offline TTS, Deepgram Agent online, visemes |
| Animated face | `iris_face` | Pygame touchscreen face + touch zones |
| Balance | `iris_balance` | MPU6050 IMU + PID |
| Motion | `iris_motion` | `pypot` ↔ ROS 2 bridge, move recorder |
| Conversation FSM | `iris_orchestrator` | lightweight ROS behavior coordinator |
| Bring-up | `iris_bringup` | launch files, configs, systemd |

Every hardware-facing node has a simulation or fallback path, so you can
bring the whole graph up before connecting motors, camera, microphone, or
speaker hardware. The voice, mic, camera, and animated face can also run
without ROS through the `iris-desktop` runtime on Windows and Raspberry Pi
Desktop OS.

## Digital Iris Web

Digital Iris Web is a separate web product in [digital-iris-web](digital-iris-web).
It is not the physical robot runtime. It has its own React, Three.js, browser
vision, voice, Node API, Docker, and model-provider setup so it can be shipped
independently from the ROS and desktop projects.

```bash
cd digital-iris-web
npm install
cp .env.example .env
npm run dev
```

Docker deployment is also self-contained:

```bash
cd digital-iris-web
docker compose up --build
```

The web product supports Ollama plus user-provided API keys for OpenAI,
Anthropic, Google Gemini, Groq, DeepSeek, Kimi/Moonshot, GLM/Zhipu, and Mistral.
It also includes recommended Ollama model lists and scripts for publishing a
Docker Hub image that contains the local open-weight models. See
[digital-iris-web/README.md](digital-iris-web/README.md) for setup details.

## Run on the Iris robot

Start with the desktop runtime when you want to test Iris's face, voice,
microphone, camera, object recognition, and Deepgram interaction on Raspberry
Pi Desktop OS. Use the ROS 2 runtime when you are ready to control the Poppy
body, gestures, balance, and robot hardware topics.

On Windows or Raspberry Pi Desktop OS, the desktop runtime can also drive simple
Poppy gestures directly through the robot's pypot REST API while keeping the
desktop face, camera, object recognition, Deepgram voice, and local/online brain
features running:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --no-fullscreen --camera-backend opencv --object-detection on `
    --body-backend rest --poppy-rest-url http://poppy.local
```

When object detection is on, the desktop camera preview opens with bounding
boxes, labels, confidence scores, detector status, lighting/motion metrics, and
safety cues. Add `--no-camera-preview` if you want Iris to keep using vision
without showing the camera window.

To show the face on the robot's own screen, run Iris on the computer that owns
that screen, or point SDL at that display. For a 7" 800x480 robot touchscreen,
start the face in fullscreen kiosk mode:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --camera-backend opencv --object-detection on `
    --body-backend rest --poppy-rest-url http://poppy.local `
    --fullscreen --width 800 --height 480 --hide-cursor
```

On Linux/Raspberry Pi Desktop OS, add `--face-display :0` when Iris is started
from SSH and the robot screen is display `:0`. The Poppy REST API controls
motors only, so the face process must run on the robot display host or target
that display explicitly.

If the school gives you `http://poppy.local` without a port, Iris will also try
the standard pypot REST port and connect to `http://poppy.local:8080`. Start
with supported, safe gestures such as `Iris, wave`, `Iris, nod your head`,
`Iris, give a thumbs up`, `Iris, salute`, `Iris, dance`,
`Iris, lift both hands`, `Iris, lift your right arm`, `Iris, lift your left arm`,
`Iris, lift your left foot`, `Iris, lift your right foot`,
`Iris, stand balanced`, `Iris, walk forward`, and `Iris, relax your body`.

### Option 1: PC controls Poppy through REST

Use this setup when you do not have much access to the robot's onboard
computer. Iris runs on your PC, and the school robot only needs its existing
Poppy/pypot REST API running on the same network.

```text
Your Ubuntu 22.04 PC running Iris ROS 2
        -> Wi-Fi/Ethernet
        -> Poppy REST API on the robot controller
        -> Dynamixel motors
```

Use Ubuntu 22.04 with ROS 2 Humble on the PC for the full system. Native
Ubuntu is best for the face window, microphone, speaker, and webcam. WSL2 can
work for keyboard/console control tests, but camera, audio, and GUI access are
less predictable.

First, get the robot's REST URL from the school. It is often one of these:

```bash
http://poppy.local:8080
http://<robot-ip-address>:8080
```

Test the REST API from your PC before launching Iris:

```bash
curl http://poppy.local:8080/motors/list.json
curl http://poppy.local:8080/motors/registers/present_position/list.json
python desktop/scripts/check_poppy_rest.py --url http://poppy.local:8080
python desktop/scripts/check_poppy_rest.py --url http://poppy.local:8080 --discover
```

If `poppy.local` does not resolve, use the robot's IP address instead.
If the saved IP stopped responding, the `--discover` check also tries common
Poppy hostnames and local ARP-neighbor IPs on port 8080 without moving the robot.
Iris follows the upstream pypot REST routes from the Poppy project: motor lists
come from `/motors/list.json`, multi-joint goals use `/motors/goto.json`,
recorded moves play through `/records/<move>/play.json` with a speed payload,
and the robot camera is read from `/sensors/camera/frame.png` when available.

Set up Iris on the PC:

```bash
mkdir -p ~/iris_ws/src
cd ~/iris_ws/src
git clone <your-github-repo-url> Iris

cd ~/iris_ws
source /opt/ros/humble/setup.bash
IRIS_ALLOW_NON_PI=1 bash src/Iris/src/iris_bringup/scripts/install_deps.sh
bash src/Iris/src/iris_bringup/scripts/download_models.sh
cp src/Iris/src/iris_bringup/config/iris.remote_rest.example.yaml iris.remote.yaml
nano .env.local
```

Put your cloud brain key in `~/iris_ws/.env.local`:

```bash
GEMINI_API_KEY=your-gemini-key
# Optional secondary cloud fallback:
# GROQ_API_KEY=your-groq-key
```

Build the workspace:

```bash
cd ~/iris_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Start with keyboard input and console speech so the first test only checks the
brain, ROS graph, and REST motor path:

```bash
ros2 launch iris_bringup remote_rest.launch.py \
    params_file:=$HOME/iris_ws/iris.remote.yaml \
    poppy_rest_url:=http://poppy.local:8080 \
    speech_backend:=keyboard \
    tts_backend:=console
```

When that works, switch to microphone, speaker, face, and camera on the PC:

```bash
ros2 launch iris_bringup remote_rest.launch.py \
    params_file:=$HOME/iris_ws/iris.remote.yaml \
    poppy_rest_url:=http://poppy.local:8080 \
    speech_backend:=auto \
    tts_backend:=auto
```

If this launch is running on the robot display host, make the ROS face node fill
the robot screen:

```bash
ros2 launch iris_bringup remote_rest.launch.py \
    params_file:=$HOME/iris_ws/iris.remote.yaml \
    poppy_rest_url:=http://poppy.local:8080 \
    speech_backend:=auto \
    tts_backend:=auto \
    face_fullscreen:=true \
    face_width:=800 \
    face_height:=480 \
    face_display:=:0 \
    face_hide_cursor:=true
```

Keep the robot supported and ask the school to stay near the robot for the
first movement test. Try safe commands first:

```text
Iris, wave.
Iris, nod your head.
Iris, relax your body.
```

Useful checks from another terminal:

```bash
source /opt/ros/humble/setup.bash
source ~/iris_ws/install/setup.bash
ros2 topic echo /body/command
ros2 topic echo /joint_states
```

### Pi Desktop face, voice, and vision

Use this path on normal Raspberry Pi Desktop OS. It does not require Ubuntu,
ROS 2, or colcon.

```bash
# 1. Get the project onto the Pi.
git clone <your-github-repo-url> ~/Iris
cd ~/Iris

# 2. Install Python dependencies and download local models.
bash desktop/scripts/setup_raspberry_pi_os.sh

# 3. Add online API keys.
nano .env.local
```

Put this in `.env.local`:

```bash
# Used by iris-desktop online voice mode.
DEEPGRAM_API_KEY=your-deepgram-key

# Used by the ROS brain. Gemini is tried before Groq and Ollama.
GEMINI_API_KEY=your-gemini-key
# Optional secondary cloud fallback:
# GROQ_API_KEY=your-groq-key
```

Run Iris with face, camera, mic, speaker, Deepgram, and named object detection:

```bash
cd ~/Iris
source .venv/bin/activate
iris-desktop --mode auto --camera-backend auto --object-detection on --no-fullscreen
```

Run fully offline, using local open-source speech and vision tools:

```bash
cd ~/Iris
source .venv/bin/activate
iris-desktop --mode offline --camera-backend auto --object-detection on --no-fullscreen
```

Say or type prompts such as:

```text
Iris, what can you see?
Iris, look around.
Iris, can you see me?
Iris, what advice can you give me about what you see?
```

Iris can track faces and, when the MobileNet SSD model is installed, name
common objects such as person, bottle, chair, car, dog, cat, bicycle, bus,
potted plant, sofa, train, and TV. Sight-based questions are routed through
Iris's thinking backend with the latest local vision context, so she can reason
from the detections instead of only repeating a fixed scene sentence. The setup
script downloads the object model under `~/.iris/models/object_detection`.

### Full ROS robot body runtime

Use this path on Ubuntu 22.04 64-bit with ROS 2 Humble when you are ready to
run the Poppy body, gestures, IMU, balance, speech, face, and camera nodes.

```bash
# 1. Create the ROS workspace.
mkdir -p ~/iris_ws/src
cd ~/iris_ws/src
git clone <your-github-repo-url> Iris

# 2. Install OS, Python, camera, audio, ROS, and hardware dependencies.
cd ~/iris_ws
bash src/Iris/src/iris_bringup/scripts/install_deps.sh
sudo reboot
```

After reboot:

```bash
cd ~/iris_ws
source /opt/ros/humble/setup.bash

# 3. Download local Vosk, Piper, and MobileNet SSD object-recognition models.
bash src/Iris/src/iris_bringup/scripts/download_models.sh

# 4. Copy and edit the Pi hardware config.
cp src/Iris/src/iris_bringup/config/iris.pi.example.yaml iris.pi.yaml
nano iris.pi.yaml

# 5. Add Gemini as Iris's default brain key. Groq can be added as fallback.
nano .env.local
```

Put this in `~/iris_ws/.env.local`:

```bash
GEMINI_API_KEY=your-gemini-key
# Optional secondary cloud fallback:
# GROQ_API_KEY=your-groq-key
```

Continue setup:

```bash
# 6. Check Pi camera/audio/I2C/groups/models before trusting hardware.
bash src/Iris/src/iris_bringup/scripts/check_pi.sh

# 7. Build the ROS workspace.
colcon build --symlink-install
source install/setup.bash
```

Run the full graph safely in simulation first:

```bash
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml \
    simulate:=true speech_backend:=keyboard tts_backend:=console
```

Run the real robot body through Poppy's REST API:

```bash
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml \
    simulate:=false \
    motion_backend:=rest \
    poppy_rest_url:=http://poppy.local:8080
```

Run the real robot body through local `pypot` instead:

```bash
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml \
    simulate:=false \
    motion_backend:=local
```

Keep the robot physically supported during first hardware tests. Start with low
torque and conservative velocity settings in `iris.pi.yaml`, verify the e-stop,
then try simple body commands:

```text
Iris, wave.
Iris, nod your head.
Iris, give me a thumbs up.
Iris, salute.
Iris, dance.
Iris, lift both hands.
Iris, lift your right arm.
Iris, lift your left arm.
Iris, lift your left foot.
Iris, lift your right foot.
Iris, stand balanced.
Iris, walk forward.
Iris, turn left.
Iris, move autonomously.
Iris, move your whole body automatically.
Iris, stop walking.
Iris, stop autonomous motion.
Iris, relax your body.
```

For continuous walking, launch the ROS walker only after the robot is held or
on a support rig, the IMU is publishing, and `/safety/estop` has been verified:

```bash
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml \
    simulate:=false \
    motion_backend:=rest \
    poppy_rest_url:=http://poppy.local:8080 \
    use_balance:=true \
    use_walker:=true
```

The walker listens on `/motion/walk_command` and `/body/command`, publishes
small smoothed cyclic targets to `/joint_commands`, and stops when the IMU/e-stop
gate is unsafe. Its adaptive gait starts with a reduced stride, slows down when
tilt rises, and slowly increases stride again when the robot remains stable.

Procedural autonomous motion is handled by `autonomous_motion_node`. It does not
need a trained Poppy motion model. Upper-body autonomy can run through
data-driven joint poses, while whole-body autonomy can hand off to the walker
and stays gated by the IMU/e-stop safety topics. Tune movement gradually with the
`walk_controller_node` and `autonomous_motion_node` parameters in the config
YAMLs, using a support rig until balance and step timing are reliable.

For the first real-robot software test, use this order: verify `/safety/estop`,
run `Iris, move autonomously` for upper-body motion, run `Iris, stand balanced`,
then enable `use_walker:=true` before trying `Iris, move your whole body
automatically`. Whole-body autonomy publishes upper-body poses and sends walking
commands to the walker, so the walker must be launched for leg movement.

Useful ROS checks while the robot is running:

```bash
ros2 topic echo /vision/scene
ros2 topic echo /vision/faces
ros2 topic echo /gesture/detected
ros2 topic echo /body/command
ros2 topic echo /joint_states
```

## Desktop voice and face testing

Use this mode for real-world microphone, speaker, camera, Deepgram, and
face testing on Windows or normal Raspberry Pi Desktop OS. It does not
require Ubuntu, ROS 2, or colcon.

### Windows

```powershell
powershell -ExecutionPolicy Bypass -File .\desktop\scripts\setup_windows.ps1

# Offline voice/body mode while the desktop camera is blocked by IT policy.
ollama pull qwen2.5:3b
.\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0 --tts-backend pyttsx3 --offline-llm ollama --ollama-model qwen2.5:3b --ollama-timeout 90 --ollama-num-predict 64

# More natural offline voice, still with the camera disabled.
.\.venv\Scripts\iris-desktop.exe --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0 --tts-backend piper --offline-llm ollama --ollama-model qwen2.5:3b --ollama-timeout 90 --ollama-num-predict 64

# Online when internet is available: Deepgram Voice Agent API.
$env:DEEPGRAM_API_KEY="your-deepgram-key"
.\.venv\Scripts\iris-desktop.exe --mode auto --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0
```

### Raspberry Pi Desktop OS

```bash
bash desktop/scripts/setup_raspberry_pi_os.sh
source .venv/bin/activate

# Offline voice/body mode while the desktop camera is blocked by IT policy.
ollama pull qwen2.5:3b
iris-desktop --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0 --tts-backend pyttsx3 --offline-llm ollama --ollama-model qwen2.5:3b --ollama-timeout 90 --ollama-num-predict 64

# More natural offline voice, still with the camera disabled.
iris-desktop --mode offline --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0 --tts-backend piper --offline-llm ollama --ollama-model qwen2.5:3b --ollama-timeout 90 --ollama-num-predict 64

# Online when internet is available: Deepgram Voice Agent API.
export DEEPGRAM_API_KEY=your-deepgram-key
iris-desktop --mode auto --no-fullscreen --no-camera --object-detection off --vision-ai off --stt-gain 2.0
```

`--mode auto` uses Deepgram Agent only when `DEEPGRAM_API_KEY` is set and
the Deepgram WebSocket TLS preflight succeeds. The desktop runtime also reads
`.env` and `.env.local` from the workspace, `desktop`, and `digital-iris-web`
folders, so a key already stored for Digital Iris web can be reused without
printing it. If Deepgram is blocked by a network TLS policy, Iris falls back to local,
open-source resources: Vosk for STT, Piper or pyttsx3 for TTS, OpenCV for
face tracking, Pygame for the face, Moondream for AI vision, and Qwen 2.5
through Ollama for local logical reasoning if the models are installed. The
default local desktop brain is `qwen2.5:3b` because it is the smoothest reliable
Qwen model already installed on this PC. Use `--ollama-model qwen2.5:7b` when
you want stronger reasoning and can tolerate slower responses.
The downloaded desktop models live under `~/.iris/models` by default.
Deepgram `nova-3` and `aura-2-thalia-en` are hosted Deepgram models, so they
cannot be downloaded for offline use. The desktop downloader installs the local
fallback instead: Vosk `vosk-model-en-us-0.22` for listening and Piper
`en_US-amy-medium` for speaking. The downloader also tries Piper
`en_US-lessac-high`, but corporate TLS policy may block Hugging Face downloads.
For the fastest local female voice on Windows, use `--tts-backend pyttsx3`; Iris
will select Microsoft Zira when it is installed. For a more natural offline voice,
use `--tts-backend piper`. The desktop camera is disabled by default for now;
pass `--camera` when it is unblocked.

Offline speech recognition works best with the full local Vosk model
`vosk-model-en-us-0.22`, which the desktop model downloader installs by default.
Iris falls back to `vosk-model-en-us-0.22-lgraph` and then the small model if the
full model is missing. If Iris hears nonsense, first check that Windows is giving her the right
microphone and enough signal:

```powershell
.\.venv\Scripts\iris-desktop.exe --list-mics
.\.venv\Scripts\python.exe desktop\scripts\check_microphone.py --seconds 5 --gain 2.0
```

Then run Iris with the chosen microphone index, live partial transcripts, and
level reports while tuning gain:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode offline --vision-ai ollama --offline-llm ollama `
    --mic-device 1 --stt-gain 2.0 --stt-show-partials --stt-levels 2
```

Good speech levels are usually around -30 dBFS to -12 dBFS RMS without clipping.
If the peak stays near zero, choose a different `--mic-device` or move closer to
the microphone. If it clips, lower `--stt-gain` or the Windows input volume.

The desktop face opens in a normal window by default. Use `--fullscreen` only
when you intentionally want kiosk mode on the robot screen.

The desktop Ollama URL defaults to `http://127.0.0.1:11434` so Windows uses the
same local server as the Ollama CLI. Override it with `IRIS_OLLAMA_URL`,
`IRIS_VISION_AI_URL`, or `--ollama-url` if your Ollama server runs elsewhere.

Object recognition is local and free/open source on every supported runtime.
The setup scripts download the MIT-licensed MobileNet SSD Caffe detector from
https://github.com/chuanqi305/MobileNet-SSD and load it with OpenCV DNN. That
fast detector is useful for common objects and face tracking, but it only knows
VOC classes such as person, bottle, chair, car, bicycle, bus, cat, dog, sofa,
train, and TV monitor.
Because this camera/model combination has produced repeated false bicycle labels,
Iris suppresses `bicycle` detections by default in desktop, web, and ROS vision.
Set `IRIS_OBJECT_ALLOW_BICYCLES=1` when you specifically need bicycle detection.

For open-vocabulary visual understanding, Iris can also use a free local Ollama
vision-language model. Install Ollama, then pull the lightweight Moondream model:

```powershell
winget install Ollama.Ollama
ollama pull moondream
```

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull moondream
```

Run desktop Iris with AI vision enabled:

```powershell
.\.venv\Scripts\iris-desktop.exe --mode auto --vision-ai ollama --vision-ai-model moondream:latest
```

The AI vision layer receives the latest camera frame for questions like “what is
this?”, “what kind of plant is that?”, “explain what you see”, or “is this safe?”
and can describe unfamiliar objects, correct weak MobileNet labels, explain what
something might be, and give practical advice from what is visible. It stays
local after the Ollama model is pulled. The object model files are stored under
`~/.iris/models/object_detection` for the desktop app and under
`~/iris_models/object_detection` for ROS/Pi launches. A local
`OPEN_SOURCE_MODELS.txt` notice is written beside the OpenCV detector files.

To install or refresh the object model for each system:

```powershell
# Windows desktop app
powershell -ExecutionPolicy Bypass -File .\desktop\scripts\setup_windows.ps1
```

```bash
# Raspberry Pi Desktop OS app
bash desktop/scripts/setup_raspberry_pi_os.sh

# ROS robot runtime on Ubuntu/Raspberry Pi
bash src/iris_bringup/scripts/download_models.sh
```

### Standalone desktop app builds

You can build a standalone app folder for Windows and a separate app folder for
Raspberry Pi OS. The app folders include the executable, run scripts, example
env file, and local models. They do not include `.env.local`, so paste API keys
after copying the release to another machine.

Build the Windows PC app from this repository on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\desktop\scripts\build_windows_exe.ps1
```

The output is:

```text
release\iris-windows\run_iris_online.bat
release\iris-windows\run_iris_offline.bat
release\iris-windows\IrisDesktop\IrisDesktop.exe
release\iris-windows.zip
```

Build the Raspberry Pi OS app on the Raspberry Pi itself:

```bash
bash desktop/scripts/build_raspberry_pi_app.sh
```

The output is:

```text
release/iris-raspberry-pi/run_iris_online.sh
release/iris-raspberry-pi/run_iris_offline.sh
release/iris-raspberry-pi/IrisDesktop/IrisDesktop
release/iris-raspberry-pi.tar.gz
```

Windows `.exe` files do not run on Raspberry Pi OS. The Pi release must be
built on the Pi so PyInstaller creates the correct ARM Linux executable.

Useful desktop flags:

```bash
iris-desktop --mode offline --stt-backend keyboard
iris-desktop --list-mics
python desktop/scripts/check_microphone.py --seconds 5 --gain 2.0
iris-desktop --mode offline --tts-backend pyttsx3
iris-desktop --mode offline --offline-llm ollama --ollama-model qwen2.5:3b --ollama-timeout 90 --ollama-num-predict 64 --vision-ai off
iris-desktop --mode offline --stt-gain 2.0 --stt-show-partials --stt-levels 2
iris-desktop --mode auto --no-fullscreen
iris-desktop --mode auto --fullscreen              # Kiosk mode only
iris-desktop --mode auto --camera-backend opencv     # Windows/USB webcam
iris-desktop --mode auto --camera-backend picamera2  # Raspberry Pi Camera Module
iris-desktop --mode auto --object-detection on       # Show labeled YOLO/Roboflow object names
iris-desktop --mode auto --object-confidence 0.65    # Stricter object labels, fewer false positives
iris-desktop --mode auto --object-ignore-labels bicycle  # Suppress a repeated false label in this room
iris-desktop --mode auto --object-confidence 0.70 --object-ignore-labels bicycle
iris-desktop --mode auto --no-camera-preview         # Hide the labeled camera window
iris-desktop --mode auto --camera-preview-width 1280 --camera-preview-height 720
iris-desktop --mode auto --vision-ai ollama --vision-ai-model moondream:latest
iris-desktop --mode auto --deepgram-think-provider open_ai --deepgram-think-model gpt-4o-mini
```

Camera tracking is enabled by default. On Windows, `iris-desktop` uses
OpenCV with the default webcam. On Raspberry Pi Desktop OS, `--camera-backend
auto` tries Picamera2/libcamera first for Pi Camera modules, then OpenCV for
USB webcams. Use `--camera-index 1` when the camera is not the first device,
or `--no-camera` to run the face without vision. The desktop camera layer also
keeps an OpenCV scene summary for faces, profile faces, upper/full body shapes,
eyes, smiles, hands, motion, lighting, and nearby object-sized contours. When
the MobileNet SSD model is installed, Iris can also name common objects such as
person, bottle, chair, car, dog, cat, bicycle, bus, potted plant, sofa, train,
and TV. When Ollama is running with a vision model such as `moondream:latest`, Iris
adds an AI visual description to vision questions so she can reason about many
objects outside the MobileNet label list and give advice or explanations based
on the current frame. The setup scripts download the OpenCV detector into
`~/.iris/models/object_detection` for desktop mode and
`~/iris_models/object_detection` for ROS mode.

## Hardware targets

- **Raspberry Pi 5** (8 GB recommended) — best performance.
- **Raspberry Pi 4** (4 GB+) — works with smaller models.
- For the full ROS robot stack: 64-bit Ubuntu 22.04 arm64 with ROS 2
    Humble is the simplest supported image.
- For voice, mic, camera, and face testing only: Windows and Raspberry Pi
    Desktop OS are supported through `iris-desktop`.
- Pi Camera Module 3 or USB webcam
- USB microphone + speaker
- 7" 800×480 touchscreen
- MPU6050 IMU (I2C)
- Poppy Humanoid with Dynamixel motors

## Quick start

```bash
# 1. Flash Ubuntu 22.04 Server arm64, boot, create user.
# 2. Install ROS 2 Humble (official debs)
sudo apt install software-properties-common curl
sudo add-apt-repository universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list
sudo apt update && sudo apt install -y ros-humble-ros-base python3-colcon-common-extensions

# 3. Workspace
git clone -b claude/poppy-robot-ai-interface-O5MdU <this-repo> ~/iris_ws
cd ~/iris_ws
bash src/iris_bringup/scripts/install_deps.sh

# Reboot or log out/in after install_deps.sh so i2c/dialout/audio/video
# group changes and Pi firmware config are active.
sudo reboot

cd ~/iris_ws
bash src/iris_bringup/scripts/download_models.sh
cp src/iris_bringup/config/iris.pi.example.yaml iris.pi.yaml
bash src/iris_bringup/scripts/check_pi.sh

# 4. Environment
# Gemini is the default brain. Groq is the secondary cloud fallback.
nano .env.local
```

Add these values to `.env.local`:

```bash
GEMINI_API_KEY=your-gemini-key
# Optional secondary cloud fallback:
# GROQ_API_KEY=your-groq-key
```

```bash
# 5. Build
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash

# 6. Run in safe simulation mode first
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml \
    simulate:=true speech_backend:=keyboard tts_backend:=console

# 7. Hardware sanity, then full robot
ros2 launch iris_bringup hardware_only.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml simulate:=false
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml simulate:=false

# If your Poppy hardware is exposed through pypot's REST server instead of
# a local Dynamixel bus, use the REST motion backend.
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml simulate:=false \
    motion_backend:=rest poppy_rest_url:=http://poppy.local:8080

# 8. Autostart (optional)
sudo cp src/iris_bringup/systemd/iris@.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now iris@$USER
```

Before the hardware run, edit `~/iris_ws/iris.pi.yaml` for that Pi:
camera index, fullscreen/headless face mode, microphone device, Piper path,
IMU address, motor safety limits, and whether each hardware node should
start in simulation. Keep motor velocity and torque conservative until the
robot is physically supported.

## Useful launch modes

```bash
# Perception UI only: camera/keyboard/TTS/face, no robot motors.
ros2 launch iris_bringup perception.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml \
    simulate:=true speech_backend:=keyboard tts_backend:=console

# Motor + IMU/balance only.
ros2 launch iris_bringup hardware_only.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml simulate:=true

# Full stack with a local Ollama model instead of Gemini/Groq.
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml simulate:=true
ros2 param set /brain_node backend ollama

# Full voice + body control through Poppy's REST API.
ros2 launch iris_bringup full.launch.py \
    params_file:=$HOME/iris_ws/iris.pi.yaml simulate:=false \
    motion_backend:=rest poppy_rest_url:=http://poppy.local:8080
```

## Voice body commands

Iris recognizes a small safe command set before sending the text to the LLM.
The brain publishes `/body/command`, the orchestrator calls
`/motion/play_gesture`, and the motion driver moves either through local pypot
or pypot's REST API.

Try phrases like:

```text
Iris, wave.
Poppy, nod your head.
Give me a thumbs up.
Salute.
Dance.
Lift both hands.
Lift your right arm.
Lift your left arm.
Lift your left foot.
Lift your right foot.
Stand balanced.
Walk forward.
Turn right.
Step left.
Stop walking.
Move autonomously.
Move your whole body automatically.
Stop autonomous motion.
Play recorded move salute.
Move your head left.
Bend your left knee.
Set head_z to 20 degrees.
Relax your body.
Stop moving.
```

Iris discovers recorded moves from the configured moves directory, so new JSON
files can be played by name through desktop REST, ROS on the Raspberry Pi, or
ROS controlling a remote REST Poppy. Available built-in moves are `wave`, `nod`, `thumbs_up`, `salute`, `dance`,
`lift_both_arms`, `lift_left_arm`, `lift_right_arm`, `lift_left_foot`,
`lift_right_foot`, `walk_forward`, `walk_backward`, `turn_left`, `turn_right`,
`step_left`, `step_right`, `stand_balanced`, `stop_walk`, and `idle`. ROS-only
controller commands include `autonomous_motion`, `autonomous_whole_body`, and
`stop_autonomous_motion`.

For movements that are not recorded yet, Iris can also interpret data-driven
body-part and joint commands from `src/iris_motion/config/body_capabilities.json`.
Edit that JSON to add aliases, safe limits, and direction targets instead of
hard-coding every phrase in Python. Direct joint commands use radians unless the
phrase says degrees, for example `set r_shoulder_y to -35 degrees`.

Record new moves on ROS with the recorder service, then play them by voice or
through `/motion/play_gesture`:

```bash
ros2 service call /motion/record iris_msgs/srv/RecordGesture "{name: my_move, start: true, sample_rate: 10.0}"
# move the robot or run a controller while recording
ros2 service call /motion/record iris_msgs/srv/RecordGesture "{name: my_move, start: false, sample_rate: 10.0}"
```

For REST-backed Poppy hardware, Iris uses the documented pypot endpoints:
`GET /motors/list.json`, `GET /motors/registers/<register>/list.json`,
`POST /motors/<motor>/registers/compliant/value.json`, and
`POST /motors/goto.json`.

## Runtime map

- `/speech/transcript` feeds recognized text into `iris_brain`.
- `/body/command` carries voice body intents from `iris_brain` to
    `iris_orchestrator`.
- `/brain/response` is spoken by `iris_mouth` and mirrored in logs.
- `/emotion/current` and `/mouth/viseme` drive the animated face.
- `/vision/faces`, `/vision/scene`, `/gesture/detected`, and `/touch/event`
    give the orchestrator social and environment context. `/vision/scene`
    includes faces, body regions, hands, named MobileNet SSD objects when the
    model is installed, nearby object-sized contours, brightness, motion level,
    edge density, and a short summary.
- `/motion/play_gesture` and `/motion/play` play recorded Poppy motions.
- `/motion/pose_command` executes data-driven direct joint/body-part targets.
- `/motion/walk_command` starts and stops the ROS walking controller.
- `/motion/autonomy_command` starts and stops procedural autonomous motion.
- `/joint_commands`, `/joint_states`, `/joint_trim`, and `/safety/estop`
    connect motion and balance.

## Model and hardware notes

- `download_models.sh` installs a small Vosk English model, the Piper
    `en_US-amy-medium` voice, and a Piper executable when one is available
    for the Pi architecture.
- For desktop local AI, install Ollama and run `ollama pull qwen2.5:3b` for
    smooth offline reasoning, with `ollama pull qwen2.5:7b` as the stronger but
    slower option. Use `ollama pull moondream` for open-vocabulary AI vision.
    Larger vision models such as LLaVA can be used with
    `--vision-ai-model`, but they need more RAM.
- For broad object detection, `download_desktop_models.py` and
    `download_models.sh` now install Ultralytics `yolo26l.onnx` first, then Iris
    falls back to smaller YOLO/MobileNet models if needed. Optional Roboflow
    Universe hosted models can be enabled with `IRIS_ROBOFLOW_MODEL_ID` and
    `IRIS_ROBOFLOW_API_KEY`.
- To download a Roboflow Universe dataset export for training experiments, use
    `python desktop/scripts/download_roboflow_dataset.py --workspace <workspace> --project <project> --version <version> --format yolov8`.
- `check_pi.sh` verifies ROS 2, colcon, I2C, user groups, camera, audio,
    Dynamixel serial adapters, models, and key Python imports before you
    trust the robot on hardware.
- Set `GEMINI_API_KEY` in `.env.local` for the default brain. If Gemini is not
    available, Iris tries `GROQ_API_KEY` next, then local Ollama.
- Keep `simulate:=true` until the robot is physically supported and the
    Dynamixel bus, IMU, e-stop behavior, and joint directions have been
    checked.
- If `mediapipe`, Piper, camera, or audio packages are unavailable on a
    specific Pi image, Iris still runs with OpenCV face detection, keyboard
    speech input, console/pyttsx3 speech output, and simulation mode.

## License

MIT — free for educational use.