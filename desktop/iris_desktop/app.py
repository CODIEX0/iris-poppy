from __future__ import annotations

import argparse
import asyncio
import os
import random
import re
import socket
import ssl
import sys
import threading
import time
import urllib.parse
from collections import deque
from pathlib import Path

from iris_desktop.body import BodyCommand, BodyController, available_move_names, create_body_controller, detect_body_command
from iris_desktop.brain import OfflineBrain, clean_spoken_text
from iris_desktop.deepgram_agent import DeepgramAgent
from iris_desktop.face import FaceWindow
from iris_desktop.types import Reply, Touch
from iris_desktop.vision import CameraTracker
from iris_desktop.voice import OfflineRecognizer, SpeechOutput, estimate_duration, list_input_devices


PROMPT = (
    "You are Iris, a friendly humanoid robot for kids and STEM demos. "
    "Keep replies short, spoken, warm, and practical. You have local camera "
    "vision, including fast OpenCV detections and, when available, a local free "
    "Ollama vision-language model for open-vocabulary image understanding. "
    "Sight-based questions may include current camera context with detected "
    "objects, people, lighting, motion, and an AI visual description. Treat that "
    "context as sensor evidence, not as a script. Reason from it when the user "
    "asks what you see, asks what something is, or asks for advice about something "
    "visible. Prefer the AI visual description over fixed MobileNet labels when "
    "they conflict, but say when you are unsure. If current camera context reports "
    "faces, bodies, or people above zero, do not say that no people are visible. "
    "Never invent visible objects: if an object is not in the current named detections or AI visual description, say you do not see it clearly. "
    "If detectors disagree or confidence is weak, say you are unsure instead of guessing. Do not claim to identify who "
    "someone is. You can "
    "control a Poppy humanoid body when Iris is connected to the robot through ROS "
    "or the Poppy REST API. When running on this PC, explain that this is face, "
    "voice, camera, and brain testing unless the robot body is connected. If asked "
    "to move, answer briefly and only claim a movement is starting when the latest "
    "user words directly request a supported movement. Do not infer or repeat "
    "movements from fillers such as yes, yeah, okay, wait, or general conversation. "
    "If the user says only yes, yeah, okay, k, or wait after a movement, just say "
    "Okay or stay ready; do not say you are dancing, lifting, starting, or moving. "
    "Only repeat a previous movement when the user explicitly says again, repeat that, "
    "or do that. "
    "Speak in plain text "
    "only. Do not use markdown formatting, bullets, or asterisks for emphasis. "
    "When local vision context is available, answer from it directly instead of "
    "giving setup instructions."
)


STARTUP_GREETINGS = (
    "Hello, I am Iris. My local eyes, ears, voice, and reasoning systems are online.",
    "Hi, I am Iris, a smart humanoid robot. I am ready to see, listen, speak, and think with you.",
    "Iris is awake. I can look around, understand what I see, and reason with you out loud.",
    "Hello there. My robot mind is online, and I am ready for a new mission.",
    "Hi, I am Iris. My camera is curious, my ears are listening, and my local brain is ready.",
    "Iris systems are live. I can use local models to see, hear, speak, and think, even offline.",
    "Hello, I am your smart robot humanoid Iris. Show me something, ask me something, or talk to me.",
    "I am Iris, awake and thinking. Let us explore what I can see and understand today.",
)


def load_env_files() -> None:
    roots = [Path.cwd()]
    if getattr(sys, "frozen", False):
        executable_dir = Path(sys.executable).resolve().parent
        roots.extend([executable_dir, executable_dir.parent])
    source_root = Path(__file__).resolve().parents[2]
    roots.extend([source_root, source_root / "desktop", source_root / "digital-iris-web"])

    seen: set[Path] = set()
    for root in roots:
        for path in (root / ".env.local", root / ".env"):
            if path in seen:
                continue
            seen.add(path)
            if path.exists():
                load_env_file(path)


def load_env_file(path: Path) -> None:
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    load_env_files()
    args = build_parser().parse_args(argv)
    if args.list_mics:
        print(list_input_devices())
        return 0
    model_dir = Path(args.model_dir).expanduser()
    greeting = choose_startup_greeting(args.startup_greeting)
    body = create_body_controller(
        args.body_backend,
        args.poppy_rest_url,
        args.body_moves_dir,
        args.body_capabilities_file,
        args.body_rest_timeout,
        args.body_command_rate,
        args.body_torque_limit,
        args.body_release_on_close,
    )
    print(f"Body bridge: {body.status}")
    camera_backend = resolve_camera_backend(args)
    camera_url = resolve_camera_url(args)
    face = FaceWindow(args.width, args.height, args.fullscreen, args.face_display, args.face_video_driver, args.hide_cursor)
    camera = CameraTracker(
        args.camera_index,
        args.camera_width,
        args.camera_height,
        args.no_camera,
        camera_backend,
        camera_url=camera_url,
        camera_timeout=resolve_camera_timeout(args),
        camera_flip=resolve_camera_flip(args),
        camera_preview=resolve_camera_preview(args),
        camera_preview_width=args.camera_preview_width,
        camera_preview_height=args.camera_preview_height,
        detection_interval=args.camera_detection_interval,
        object_detection_interval=args.object_detection_interval,
        object_detection=args.object_detection,
        object_model_dir=args.object_model_dir,
        yolo_model_file=args.yolo_model_file,
        roboflow_model_id=args.roboflow_model_id,
        roboflow_api_key=args.roboflow_api_key,
        roboflow_api_url=args.roboflow_api_url,
        roboflow_timeout=args.roboflow_timeout,
        roboflow_interval=args.roboflow_interval,
        object_confidence=args.object_confidence,
        object_ignore_labels=args.object_ignore_labels,
        hand_detection=args.hand_detection,
        vision_ai=args.vision_ai,
        vision_ai_model=args.vision_ai_model,
        vision_ai_url=args.vision_ai_url,
        vision_ai_timeout=args.vision_ai_timeout,
        vision_ai_interval=args.vision_ai_interval,
    )
    if args.vision_threaded:
        camera.start_background(args.vision_hz)

    try:
        if should_use_deepgram(args):
            print("Iris desktop: online Deepgram Agent mode")
            return run_online(args, face, camera, body, greeting)
        print("Iris desktop: offline local mode")
        return run_offline(args, model_dir, face, camera, body, greeting)
    except KeyboardInterrupt:
        return 0
    finally:
        body.close()
        camera.close()
        face.close()


def build_parser() -> argparse.ArgumentParser:
    model_dir = Path(os.getenv("IRIS_DESKTOP_MODEL_DIR", Path.home() / ".iris" / "models"))
    default_moves_dir = Path(__file__).resolve().parents[2] / "src" / "iris_motion" / "moves"
    default_capabilities_file = default_moves_dir.parent / "config" / "body_capabilities.json"
    default_ollama_url = os.getenv("IRIS_OLLAMA_URL", os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
    default_vosk_model = _default_vosk_model(model_dir)
    default_no_camera = os.getenv("IRIS_NO_CAMERA", os.getenv("IRIS_DESKTOP_NO_CAMERA", "1")).strip().lower() not in {"0", "false", "no", "off"}
    piper_name = "piper.exe" if sys.platform == "win32" else "piper"
    default_kokoro_model = _default_kokoro_model(model_dir)
    default_kokoro_voices = _default_kokoro_voices(model_dir)
    parser = argparse.ArgumentParser(description="Run Iris voice, mic, camera, and face without ROS.")
    parser.add_argument("--mode", choices=["auto", "online", "offline"], default=os.getenv("IRIS_DESKTOP_MODE", "auto"))
    parser.add_argument("--model-dir", default=str(model_dir))
    parser.add_argument("--width", type=int, default=int(os.getenv("IRIS_FACE_WIDTH", "800")))
    parser.add_argument("--height", type=int, default=int(os.getenv("IRIS_FACE_HEIGHT", "480")))
    parser.add_argument("--fullscreen", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_FULLSCREEN", "0") != "0")
    parser.add_argument("--face-display", default=os.getenv("IRIS_FACE_DISPLAY", ""))
    parser.add_argument("--face-video-driver", default=os.getenv("IRIS_FACE_VIDEO_DRIVER", ""))
    parser.add_argument("--hide-cursor", action="store_true", default=os.getenv("IRIS_HIDE_CURSOR", "0") == "1")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-width", type=int, default=int(os.getenv("IRIS_CAMERA_WIDTH", "640")))
    parser.add_argument("--camera-height", type=int, default=int(os.getenv("IRIS_CAMERA_HEIGHT", "480")))
    parser.add_argument("--camera-backend", choices=["auto", "opencv", "picamera2", "poppy-rest", "http"], default=os.getenv("IRIS_CAMERA_BACKEND", "auto"))
    parser.add_argument("--camera-url", default=os.getenv("IRIS_CAMERA_URL", ""), help="HTTP camera URL or Poppy REST base URL used by the poppy-rest/http camera backends.")
    parser.add_argument("--camera-timeout", type=float, default=float(os.getenv("IRIS_CAMERA_TIMEOUT", "2.0")))
    parser.add_argument("--camera-flip", choices=["auto", "none", "horizontal", "vertical", "rotate-180", "both"], default=os.getenv("IRIS_CAMERA_FLIP", "auto"))
    parser.add_argument("--camera-preview", choices=["auto", "on", "off"], default=os.getenv("IRIS_CAMERA_PREVIEW", "auto"))
    parser.add_argument("--show-camera-preview", dest="camera_preview", action="store_const", const="on")
    parser.add_argument("--no-camera-preview", dest="camera_preview", action="store_const", const="off")
    parser.add_argument("--camera-preview-width", type=int, default=int(os.getenv("IRIS_CAMERA_PREVIEW_WIDTH", "960")))
    parser.add_argument("--camera-preview-height", type=int, default=int(os.getenv("IRIS_CAMERA_PREVIEW_HEIGHT", "720")))
    parser.add_argument("--vision-threaded", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_VISION_THREADED", "1") != "0")
    parser.add_argument("--vision-hz", type=float, default=float(os.getenv("IRIS_VISION_HZ", "5.0")))
    parser.add_argument("--camera-detection-interval", type=float, default=float(os.getenv("IRIS_CAMERA_DETECTION_INTERVAL", "0.12")))
    parser.add_argument("--object-detection", choices=["auto", "on", "off"], default=os.getenv("IRIS_OBJECT_DETECTION", "on"))
    parser.add_argument("--object-detection-interval", type=float, default=float(os.getenv("IRIS_OBJECT_DETECTION_INTERVAL", "0.75")))
    parser.add_argument("--object-model-dir", default=os.getenv("IRIS_OBJECT_MODEL_DIR", str(model_dir / "object_detection")))
    parser.add_argument("--yolo-model-file", default=os.getenv("IRIS_YOLO_MODEL_FILE", ""), help="Preferred YOLO ONNX file path or filename under the object model directory.")
    parser.add_argument("--roboflow-model-id", default=os.getenv("IRIS_ROBOFLOW_MODEL_ID", ""), help="Roboflow Universe hosted model id, for example workspace-project/3.")
    parser.add_argument("--roboflow-api-key", default=os.getenv("IRIS_ROBOFLOW_API_KEY", os.getenv("ROBOFLOW_API_KEY", "")))
    parser.add_argument("--roboflow-api-url", default=os.getenv("IRIS_ROBOFLOW_API_URL", "https://serverless.roboflow.com"))
    parser.add_argument("--roboflow-timeout", type=float, default=float(os.getenv("IRIS_ROBOFLOW_TIMEOUT", "8.0")))
    parser.add_argument("--roboflow-interval", type=float, default=float(os.getenv("IRIS_ROBOFLOW_INTERVAL", "3.0")))
    parser.add_argument("--object-confidence", type=float, default=float(os.getenv("IRIS_OBJECT_CONFIDENCE", "0.55")))
    parser.add_argument("--object-ignore-labels", default=os.getenv("IRIS_OBJECT_IGNORE_LABELS", ""), help="Comma-separated object labels to suppress. Bicycle is suppressed by default; set IRIS_OBJECT_ALLOW_BICYCLES=1 to allow it.")
    parser.add_argument("--hand-detection", choices=["auto", "on", "off"], default=os.getenv("IRIS_HAND_DETECTION", "off"))
    parser.add_argument("--vision-ai", choices=["auto", "ollama", "on", "off"], default=os.getenv("IRIS_VISION_AI", "auto"))
    parser.add_argument("--vision-ai-model", default=os.getenv("IRIS_VISION_AI_MODEL", "moondream:latest"))
    parser.add_argument("--vision-ai-url", default=os.getenv("IRIS_VISION_AI_URL", default_ollama_url))
    parser.add_argument("--vision-ai-timeout", type=float, default=float(os.getenv("IRIS_VISION_AI_TIMEOUT", "18.0")))
    parser.add_argument("--vision-ai-interval", type=float, default=float(os.getenv("IRIS_VISION_AI_INTERVAL", "3.5")))
    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument("--camera", dest="no_camera", action="store_false", help="Enable the desktop camera even when IRIS_NO_CAMERA is set.")
    camera_group.add_argument("--no-camera", dest="no_camera", action="store_true", help="Disable desktop camera capture and vision processing.")
    parser.set_defaults(no_camera=default_no_camera)
    parser.add_argument("--stt-backend", choices=["auto", "vosk", "keyboard"], default="auto")
    parser.add_argument("--list-mics", action="store_true", help="List microphone input devices and exit.")
    parser.add_argument("--mic-device", default=os.getenv("IRIS_MIC_DEVICE", ""))
    parser.add_argument("--stt-sample-rate", type=int, default=int(os.getenv("IRIS_STT_SAMPLE_RATE", "16000")))
    parser.add_argument("--stt-block-size", type=int, default=int(os.getenv("IRIS_STT_BLOCK_SIZE", "4000")))
    parser.add_argument("--stt-gain", type=float, default=float(os.getenv("IRIS_STT_GAIN", "2.0")))
    parser.add_argument("--stt-show-partials", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_STT_SHOW_PARTIALS", "0") == "1")
    parser.add_argument("--stt-levels", type=float, default=float(os.getenv("IRIS_STT_LEVELS", "0")), help="Print microphone level every N seconds; 0 disables reports.")
    parser.add_argument("--tts-backend", choices=["auto", "kokoro", "piper", "pyttsx3", "console"], default=os.getenv("IRIS_TTS_BACKEND", "auto"), help="Use kokoro for the most natural local female voice, piper for high-quality fallback, or pyttsx3 for low-latency Windows speech.")
    parser.add_argument("--tts-audio-player", default=os.getenv("IRIS_TTS_AUDIO_PLAYER", "auto"))
    parser.add_argument("--pyttsx3-rate", type=int, default=int(os.getenv("IRIS_PYTTSX3_RATE", "165")))
    parser.add_argument("--pyttsx3-volume", type=float, default=float(os.getenv("IRIS_PYTTSX3_VOLUME", "1.0")))
    parser.add_argument("--kokoro-model", default=default_kokoro_model)
    parser.add_argument("--kokoro-voices", default=default_kokoro_voices)
    parser.add_argument("--kokoro-voice", default=os.getenv("IRIS_KOKORO_VOICE", "af_bella"))
    parser.add_argument("--kokoro-speed", type=float, default=float(os.getenv("IRIS_KOKORO_SPEED", "1.0")))
    parser.add_argument("--body-backend", choices=["none", "rest"], default=os.getenv("IRIS_BODY_BACKEND", "none"))
    parser.add_argument("--poppy-rest-url", default=os.getenv("POPPY_REST_URL", os.getenv("IRIS_POPPY_REST_URL", "http://poppy.local:8080")))
    parser.add_argument("--body-moves-dir", default=os.getenv("IRIS_BODY_MOVES_DIR", str(default_moves_dir)))
    parser.add_argument("--body-capabilities-file", default=os.getenv("IRIS_BODY_CAPABILITIES_FILE", str(default_capabilities_file)))
    parser.add_argument("--body-rest-timeout", type=float, default=float(os.getenv("IRIS_BODY_REST_TIMEOUT", "2.0")))
    parser.add_argument("--body-command-rate", type=float, default=float(os.getenv("IRIS_BODY_COMMAND_RATE", "12.0")))
    parser.add_argument("--body-torque-limit", type=float, default=float(os.getenv("IRIS_BODY_TORQUE_LIMIT", "40.0")))
    parser.add_argument("--body-release-on-close", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_BODY_RELEASE_ON_CLOSE", "1") != "0")
    parser.add_argument("--offline-llm", choices=["auto", "ollama", "none"], default=os.getenv("IRIS_OFFLINE_LLM", "auto"))
    parser.add_argument("--ollama-url", default=default_ollama_url)
    parser.add_argument("--ollama-model", default=os.getenv("IRIS_OFFLINE_OLLAMA_MODEL", os.getenv("IRIS_OLLAMA_MODEL", "qwen2.5:3b")))
    parser.add_argument("--ollama-timeout", type=float, default=float(os.getenv("IRIS_OLLAMA_TIMEOUT", "90")))
    parser.add_argument("--ollama-num-predict", type=int, default=int(os.getenv("IRIS_OLLAMA_NUM_PREDICT", "64")))
    parser.add_argument("--startup-greeting", default=os.getenv("IRIS_STARTUP_GREETING", ""))
    parser.add_argument("--vosk-model", default=default_vosk_model)
    parser.add_argument("--piper-executable", default=str(model_dir / "piper" / piper_name))
    parser.add_argument("--piper-voice", default=_default_piper_voice(model_dir))
    parser.add_argument("--deepgram-url", default=os.getenv("DEEPGRAM_AGENT_URL", "wss://agent.deepgram.com/v1/agent/converse"))
    parser.add_argument("--deepgram-listen-model", default=os.getenv("DEEPGRAM_LISTEN_MODEL", "nova-3"))
    parser.add_argument("--deepgram-speak-model", default=os.getenv("DEEPGRAM_SPEAK_MODEL", "aura-2-thalia-en"))
    parser.add_argument("--deepgram-think-provider", default=os.getenv("DEEPGRAM_THINK_PROVIDER", "open_ai"))
    parser.add_argument("--deepgram-think-model", default=os.getenv("DEEPGRAM_THINK_MODEL", "gpt-4o-mini"))
    parser.add_argument("--deepgram-ping-interval", type=optional_float, default=optional_float(os.getenv("DEEPGRAM_PING_INTERVAL", "0")))
    parser.add_argument("--deepgram-ping-timeout", type=optional_float, default=optional_float(os.getenv("DEEPGRAM_PING_TIMEOUT", "0")))
    parser.add_argument("--deepgram-dynamic-prompt", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_DEEPGRAM_DYNAMIC_PROMPT", "1") != "0")
    return parser


def choose_startup_greeting(configured: str = "") -> str:
    configured = (configured or "").strip()
    if configured:
        return configured
    return random.choice(STARTUP_GREETINGS)


def _default_vosk_model(model_dir: Path) -> str:
    configured = os.getenv("IRIS_VOSK_MODEL", "").strip()
    if configured:
        return configured
    for name in (
        "vosk-model-en-us-0.42",
        "vosk-model-en-us-0.42-gigaspeech",
        "vosk-model-en-us-0.22",
        "vosk-model-en-us-0.22-lgraph",
        "vosk-model-small-en-us-0.15",
    ):
        candidate = model_dir / name
        if candidate.exists():
            return str(candidate)
    return str(model_dir / "vosk-model-small-en-us-0.15")


def _default_kokoro_model(model_dir: Path) -> str:
    configured = os.getenv("IRIS_KOKORO_MODEL", "").strip()
    if configured:
        return configured
    return str(model_dir / "kokoro" / "kokoro-v1.0.onnx")


def _default_kokoro_voices(model_dir: Path) -> str:
    configured = os.getenv("IRIS_KOKORO_VOICES", "").strip()
    if configured:
        return configured
    return str(model_dir / "kokoro" / "voices-v1.0.bin")


def _default_piper_voice(model_dir: Path) -> str:
    configured = os.getenv("IRIS_PIPER_VOICE", "").strip()
    if configured:
        return configured
    piper_dir = model_dir / "piper"
    for name in ("en_US-lessac-high.onnx", "en_US-amy-high.onnx", "en_US-amy-medium.onnx"):
        candidate = piper_dir / name
        if candidate.exists():
            return str(candidate)
    return str(piper_dir / "en_US-lessac-high.onnx")


def optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value or value.lower() in {"none", "off", "false", "0"}:
        return None
    return float(value)


def should_use_deepgram(args: argparse.Namespace) -> bool:
    if args.mode == "offline":
        return False
    api_key = os.getenv("DEEPGRAM_API_KEY", "")
    if not api_key:
        if args.mode == "online":
            print("DEEPGRAM_API_KEY is not set; falling back to offline mode.")
        return False
    available, reason = deepgram_transport_status(args.deepgram_url)
    if not available:
        print(f"Deepgram online voice unavailable: {reason}. Falling back to offline mode.")
        return False
    return True


def resolve_camera_backend(args: argparse.Namespace) -> str:
    return args.camera_backend


def resolve_camera_url(args: argparse.Namespace) -> str:
    if args.camera_url:
        return args.camera_url
    if args.camera_backend == "poppy-rest":
        return args.poppy_rest_url
    return ""


def resolve_camera_flip(args: argparse.Namespace) -> str:
    value = (args.camera_flip or "auto").lower()
    if value == "auto":
        return "rotate-180" if args.camera_backend == "poppy-rest" else "none"
    return value


def resolve_camera_preview(args: argparse.Namespace) -> str:
    value = (args.camera_preview or "auto").lower()
    if value == "auto":
        return "on" if args.camera_backend == "poppy-rest" or args.object_detection != "off" else "off"
    return value


def resolve_camera_timeout(args: argparse.Namespace) -> float:
    if args.camera_backend == "poppy-rest" or args.camera_url:
        return max(float(args.camera_timeout), 10.0)
    return float(args.camera_timeout)


def internet_available(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2.0):
            return True
    except OSError:
        return False


def deepgram_transport_status(url: str) -> tuple[bool, str]:
    parsed = urllib.parse.urlparse(url or "wss://agent.deepgram.com/v1/agent/converse")
    host = parsed.hostname or "agent.deepgram.com"
    port = parsed.port or (443 if parsed.scheme in {"wss", "https", ""} else 80)
    try:
        with socket.create_connection((host, port), timeout=3.0) as sock:
            if parsed.scheme in {"ws", "http"} and port != 443:
                return True, f"tcp connected to {host}:{port}"
            context = ssl.create_default_context()
            with context.wrap_socket(sock, server_hostname=host):
                return True, f"tls connected to {host}:{port}"
    except (OSError, ssl.SSLError) as exc:
        return False, f"{host}:{port} TLS check failed ({exc.__class__.__name__}: {exc})"


def run_online(args: argparse.Namespace, face: FaceWindow, camera: CameraTracker, body: BodyController, greeting: str) -> int:
    command_memory = RecentBodyCommandMemory(args.body_moves_dir, args.body_capabilities_file, body=body)
    reconnects = 0
    while True:
        agent = DeepgramAgent(
            api_key=os.environ["DEEPGRAM_API_KEY"],
            prompt=runtime_prompt(body),
            url=args.deepgram_url,
            listen_model=args.deepgram_listen_model,
            speak_model=args.deepgram_speak_model,
            think_provider=args.deepgram_think_provider,
            think_model=args.deepgram_think_model,
            websocket_ping_interval=args.deepgram_ping_interval,
            websocket_ping_timeout=args.deepgram_ping_timeout,
            greeting=greeting,
            on_text=lambda role, text: on_deepgram_text(face, camera, body, command_memory, role, text),
            on_viseme=face.set_viseme,
            prompt_context=(
                (lambda user_text: online_prompt_context(camera, body, command_memory, user_text))
                if args.deepgram_dynamic_prompt
                else None
            ),
        )

        def run_agent() -> None:
            try:
                asyncio.run(agent.run())
            except BaseException as exc:
                agent.error = exc

        thread = threading.Thread(target=run_agent, daemon=True)
        thread.start()
        try:
            while True:
                face.set_eye_target(camera.poll())
                face.step()
                if agent.error is not None:
                    print(f"Deepgram mode stopped: {agent.error}")
                    if args.mode == "online":
                        reconnects += 1
                        delay = min(5.0, 0.75 * reconnects)
                        print(f"Reconnecting to Deepgram in {delay:.1f}s.")
                        time.sleep(delay)
                        break
                    print("Switching to offline mode.")
                    model_dir = Path(args.model_dir).expanduser()
                    return run_offline(args, model_dir, face, camera, body, greeting)
        finally:
            agent.stop_from_thread()
            thread.join(timeout=2.0)


class RecentBodyCommandMemory:
    def __init__(
        self,
        moves_dir: str | Path | None = None,
        capabilities_file: str | Path | None = None,
        body: BodyController | None = None,
        window_seconds: float = 3.0,
        max_fragments: int = 5,
        repeat_window_seconds: float = 20.0,
    ) -> None:
        self.moves_dir = moves_dir
        self.capabilities_file = capabilities_file
        self.body = body
        self.window_seconds = window_seconds
        self.repeat_window_seconds = repeat_window_seconds
        self._fragments: deque[tuple[float, str]] = deque(maxlen=max_fragments)
        self.last_command: BodyCommand | None = None
        self.last_text_had_command = False
        self.last_executed_command: BodyCommand | None = None
        self.last_executed_at = 0.0

    def detect(self, text: str) -> BodyCommand | None:
        self.last_command = None
        self.last_text_had_command = False
        now = time.monotonic()
        if self._is_filler(text):
            self._fragments.clear()
            return None
        self._fragments.append((now, text))
        while self._fragments and now - self._fragments[0][0] > self.window_seconds:
            self._fragments.popleft()
        combined = " ".join(fragment for _at, fragment in self._fragments)
        moves = self._available_moves()
        command = detect_body_command(combined, self.moves_dir, self.capabilities_file, moves)
        if command is None:
            command = detect_body_command(text, self.moves_dir, self.capabilities_file, moves)
        if command is not None:
            self._fragments.clear()
            self._remember(command, now)
            return command
        if self._is_repeat_request(text, now):
            assert self.last_executed_command is not None
            self._fragments.clear()
            self._remember(self.last_executed_command, now)
            return self.last_executed_command
        return command

    def movement_prompt_hint(self) -> str:
        if self.last_text_had_command and self.last_command is not None:
            return (
                f"Latest local movement command: {self.last_command.name}. "
                "The local controller has already started or attempted that command. "
                "Reply with one short acknowledgement and do not offer to repeat it unless the user explicitly says again or do that."
            )
        return (
            "Latest user text did not resolve to a local movement command. "
            "Do not claim that a movement is starting, and do not repeat a previous movement. "
            "Treat yes, yeah, okay, wait, and similar fillers as conversation only."
        )

    def _remember(self, command: BodyCommand, now: float) -> None:
        self.last_command = command
        self.last_text_had_command = True
        self.last_executed_command = command
        self.last_executed_at = now

    def _available_moves(self) -> tuple[str, ...]:
        if self.body is None or not self.body.enabled:
            return ()
        try:
            return self.body.available_moves()
        except Exception:
            return ()

    def _is_repeat_request(self, text: str, now: float) -> bool:
        normalized = " ".join((text or "").lower().split()).strip(" .?!")
        if self.last_executed_command is None or now - self.last_executed_at > self.repeat_window_seconds:
            return False
        return bool(re.search(r"\b(do that|do it|repeat that|again|one more time)\b", normalized))

    def _is_filler(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().split()).strip(" .?!")
        return normalized in {"k", "ok", "okay", "yeah", "yes", "yep", "wait", "hold on", "sure"}


def on_deepgram_text(face: FaceWindow, camera: CameraTracker, body: BodyController, command_memory: RecentBodyCommandMemory, role: str, text: str) -> None:
    print(f"Deepgram {role}: {text}")
    lowered = text.lower()
    if role == "status" and "startedspeaking" in lowered:
        face.set_state("listening")
    elif role == "status" and "thinking" in lowered:
        face.set_state("thinking")
    elif role == "user":
        command = command_memory.detect(text)
        if command is not None:
            moved = body.play_command(command)
            print(f"Iris body: {command.name} ({'started' if moved else body.status})")
        if needs_vision_context(text):
            print(f"Iris vision: {camera.describe_scene()}")
        face.set_state("thinking")
        face.set_emotion(command.emotion if command is not None else "thinking")
    elif role in {"assistant", "agent"}:
        face.set_state("speaking")
        face.set_emotion("happy")


def online_prompt_context(camera: CameraTracker, body: BodyController, command_memory: RecentBodyCommandMemory, user_text: str) -> str | None:
    prompt = runtime_prompt(body)
    if body.enabled:
        prompt = f"{prompt}\n\n{command_memory.movement_prompt_hint()}"
    context = vision_prompt_context(camera, user_text, wait_for_ai=False, online=True)
    if context is None:
        return prompt
    return f"{prompt}\n\n{context}"


def vision_prompt_context(camera: CameraTracker, user_text: str, wait_for_ai: bool = True, online: bool = False) -> str | None:
    if not needs_vision_context(user_text):
        return None
    if online:
        return camera.describe_for_online_prompt(user_text)
    return camera.describe_for_prompt(user_text, wait_for_ai=wait_for_ai)


def run_offline(args: argparse.Namespace, model_dir: Path, face: FaceWindow, camera: CameraTracker, body: BodyController, greeting: str) -> int:
    recognizer = OfflineRecognizer(
        Path(args.vosk_model),
        backend=args.stt_backend,
        sample_rate=args.stt_sample_rate,
        block_size=args.stt_block_size,
        device=args.mic_device,
        publish_partials=args.stt_show_partials,
        gain=args.stt_gain,
        level_report_interval=args.stt_levels,
        on_status=lambda status: on_voice_status(face, status),
    )
    input_backend = recognizer.start()
    speaker = SpeechOutput(
        args.tts_backend,
        Path(args.piper_executable),
        Path(args.piper_voice),
        args.tts_audio_player,
        args.pyttsx3_rate,
        args.pyttsx3_volume,
        Path(args.kokoro_model),
        Path(args.kokoro_voices),
        args.kokoro_voice,
        args.kokoro_speed,
    )
    brain_backend = "none" if args.offline_llm == "none" else args.offline_llm
    brain = OfflineBrain(brain_backend, args.ollama_url, args.ollama_model, args.ollama_timeout, args.ollama_num_predict)
    command_memory = RecentBodyCommandMemory(args.body_moves_dir, args.body_capabilities_file, body=body)

    print(f"Mic/STT backend: {input_backend}")
    print(f"TTS backend: {speaker.backend}")
    print(f"Offline brain: {brain.status}")
    print("Say something, or type into the terminal if keyboard mode is active.")
    face.set_state("listening")

    def handle_touch(touch: Touch) -> None:
        if touch.action == "swipe":
            body.play_gesture("wave", 1.2)
        elif touch.zone in {"left_eye", "right_eye"}:
            body.play_gesture("nod", 1.0)
        reply = Reply(f"You touched my {touch.zone}. That was a {touch.action}.", "happy")
        speak_reply(face, speaker, reply, recognizer)

    face.on_touch = handle_touch
    speak_reply(face, speaker, Reply(greeting, "excited"), recognizer)
    try:
        while True:
            face.set_eye_target(camera.poll())
            text = recognizer.poll()
            if text:
                print(f"You: {text}")
                face.set_emotion("thinking")
                command = command_memory.detect(text)
                if command is not None:
                    moved = body.play_command(command)
                    reply = Reply(command.confirmation if moved else f"I heard the movement command, but {body.status}.", command.emotion if moved else "thinking")
                else:
                    reply = brain.reply(text, vision_prompt_context(camera, text))
                speak_reply(face, speaker, reply, recognizer)
            face.step()
            time.sleep(0.005)
    finally:
        recognizer.stop()


def speak_reply(face: FaceWindow, speaker: SpeechOutput, reply: Reply, recognizer: OfflineRecognizer | None = None) -> None:
    spoken_text = clean_spoken_text(reply.text)
    if recognizer is not None and spoken_text:
        recognizer.mute_for(estimate_duration(spoken_text) + 0.8)
    face.set_emotion(reply.emotion)
    face.set_state("speaking")
    speaker.speak_async(spoken_text, reply.emotion, face.set_viseme, lambda: face.set_state("listening"))


def on_voice_status(face: FaceWindow, status: str) -> None:
    if status in {"listening", "hearing"}:
        face.set_state("listening")
    elif status == "heard":
        face.set_state("thinking")


def runtime_prompt(body: BodyController) -> str:
    if not body.enabled:
        return PROMPT
    moves = body.available_moves() or available_move_names()
    return (
        f"{PROMPT} A local Poppy REST body bridge is configured at {getattr(body, 'base_url', 'the configured robot')}. "
        f"Current body bridge status: {body.status}. "
            f"The local controller can play JSON moves in the moves folder and REST-recorded moves exposed by the robot. Current moves: {', '.join(moves)}. "
        "It can also execute data-driven joint poses from the Poppy body capabilities file, such as moving the head, torso, arms, elbows, legs, knees, or a named motor to a safe target. "
        "When the user asks for one of those movements, the local controller will try to execute it asynchronously outside the language model. "
        "Acknowledge movement briefly and do not say you are not connected to the robot body unless the controller reports a problem. "
        "For unsupported movements, suggest recording a new move or using a direct joint/body-part command."
    )


def is_vision_question(text: str) -> bool:
    lowered = (text or "").lower()
    return any(
        phrase in lowered
        for phrase in VISION_REQUEST_PHRASES
    )


def needs_vision_context(text: str) -> bool:
    lowered = (text or "").lower()
    if is_vision_question(lowered):
        return True
    has_advice_intent = any(phrase in lowered for phrase in VISIBLE_ADVICE_PHRASES)
    has_visual_reference = any(word in lowered for word in VISUAL_REFERENCE_WORDS)
    return has_advice_intent and has_visual_reference


VISION_REQUEST_PHRASES = (
    "what can you see",
    "what do you see",
    "can you see",
    "look around",
    "look at the room",
    "look at this",
    "look at that",
    "what objects",
    "which objects",
    "name the objects",
    "what do you recognize",
    "what can you recognize",
    "what do you recognise",
    "what can you recognise",
    "recognize objects",
    "recognise objects",
    "object recognition",
    "what is in front",
    "what is there",
    "what is around",
    "what is in the room",
    "what is this",
    "what is that",
    "what are these",
    "what are those",
    "what kind of",
    "what type of",
    "what plant",
    "what flower",
    "identify this",
    "identify that",
    "describe this",
    "describe that",
    "explain this",
    "explain that",
    "tell me about this",
    "tell me about that",
    "who is in front",
    "is anyone there",
    "do you see me",
)

VISIBLE_ADVICE_PHRASES = (
    "advice",
    "advise",
    "what should",
    "should i",
    "should we",
    "what can i do",
    "what can we do",
    "how should",
    "help me with",
    "is this safe",
    "is that safe",
    "what do you think",
)

VISUAL_REFERENCE_WORDS = (
    "see",
    "seeing",
    "look",
    "looking",
    "camera",
    "object",
    "objects",
    "thing",
    "things",
    "plant",
    "flower",
    "pot",
    "cat",
    "dog",
    "bottle",
    "screen",
    "paper",
    "room",
    "front",
    "around",
    "this",
    "that",
    "there",
    "person",
    "face",
    "hand",
    "bottle",
    "chair",
    "screen",
    "tv",
)


if __name__ == "__main__":
    raise SystemExit(main())