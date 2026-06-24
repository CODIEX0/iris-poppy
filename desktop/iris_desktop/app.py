"""Desktop entrypoint that wires Iris's face, voice, vision, brain, and Poppy body.

This module is intentionally orchestration-heavy: it parses runtime flags,
chooses online Deepgram or offline local mode, creates the camera/face/body
objects, and routes spoken text into movement, vision, and brain responses.
Keep hardware-specific behavior in the lower-level modules where possible.
"""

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
from typing import Callable

from iris_desktop.awareness import AwarenessMonitor, EmotionEngine
from iris_desktop.body import BodyCommand, BodyController, available_move_names, create_body_controller, detect_body_command
from iris_desktop.brain import DEFAULT_OLLAMA_MODEL, OfflineBrain, clean_spoken_text
from iris_desktop.deepgram_agent import DeepgramAgent

# Face v2 (expressive glowing eyes) is the active face. Set IRIS_FACE_V1=1 to
# fall back to the classic face renderer.
if os.getenv("IRIS_FACE_V1", "").strip().lower() in {"1", "true", "yes", "on"}:
    from iris_desktop.face import FaceWindow
else:
    from iris_desktop.face_v2 import FaceWindowV2 as FaceWindow
from iris_desktop.face_mirror import FaceMirrorClient, mirror_url_from_base
from iris_desktop.movement_code import MotionCodePlanner
from iris_desktop.prompts import IRIS_PERSONA_PROMPT, STARTUP_GREETINGS
from iris_desktop.types import Reply, Touch
from iris_desktop.vision import CameraTracker
from iris_desktop.voice import OfflineRecognizer, SpeechOutput, estimate_duration, list_audio_devices, list_input_devices


PROMPT = IRIS_PERSONA_PROMPT
SHUTDOWN_CONFIRMATION_PROMPT = "Do you want me to shut down? Please say yes or no."
SHUTDOWN_REPLY = "Okay, shutting down now."
SHUTDOWN_CANCEL_REPLY = "Okay, staying online."
_SHUTDOWN_REQUEST_RE = re.compile(
    r"\b("
    r"shutdown"
    r"|shut\s+(?:me|yourself|iris|the\s+app|the\s+program|it)?\s*(?:down|off)"
    r"|turn\s+(?:yourself|iris|the\s+app|the\s+program|it)\s+off"
    r"|(?:can|could|will|would)\s+you\s+(?:turn\s+off|shut\s+down|power\s+down|go\s+offline)"
    r"|power\s+(?:yourself|iris|the\s+app|the\s+program|it)?\s*(?:down|off)"
    r"|close\s+(?:yourself|iris|the\s+app|the\s+program)"
    r"|stop\s+(?:iris|the\s+app|the\s+program|running)"
    r"|quit(?:\s+(?:iris|the\s+app|the\s+program))?"
    r"|exit(?:\s+(?:iris|the\s+app|the\s+program))?"
    r"|go\s+offline"
    r")\b",
    re.IGNORECASE,
)
_SHUTDOWN_CONFIRM_RE = re.compile(
    r"\b("
    r"yes|yeah|yep|confirm|confirmed|go\s+ahead|do\s+it|please\s+do"
    r"|shut\s+(?:me|yourself|iris|the\s+app|the\s+program|it)?\s*(?:down|off)"
    r"|turn\s+(?:yourself|iris|the\s+app|the\s+program|it)\s+off"
    r"|power\s+(?:yourself|iris|the\s+app|the\s+program|it)?\s*(?:down|off)"
    r"|quit(?:\s+(?:iris|the\s+app|the\s+program))?"
    r"|exit(?:\s+(?:iris|the\s+app|the\s+program))?"
    r")\b",
    re.IGNORECASE,
)
_SHUTDOWN_CANCEL_RE = re.compile(
    r"\b(no|nope|cancel|never\s+mind|stay\s+online|keep\s+running|do\s+not\s+shut\s+down|don't\s+shut\s+down)\b",
    re.IGNORECASE,
)


class ShutdownConfirmation:
    """Track a short-lived shutdown confirmation prompt."""

    def __init__(self, timeout_seconds: float = 20.0) -> None:
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._pending_until = 0.0
        self._lock = threading.Lock()

    def request(self) -> None:
        with self._lock:
            self._pending_until = time.monotonic() + self.timeout_seconds

    def consume(self, text: str) -> bool | None:
        with self._lock:
            if self._pending_until <= time.monotonic():
                self._pending_until = 0.0
                return None
            if is_shutdown_confirmation(text):
                self._pending_until = 0.0
                return True
            if is_shutdown_cancel(text):
                self._pending_until = 0.0
                return False
            self._pending_until = 0.0
            return None


def load_env_files() -> None:
    roots = [Path.cwd()]
    if getattr(sys, "frozen", False):
        executable_dir = Path(sys.executable).resolve().parent
        roots.extend([executable_dir, executable_dir.parent])
    source_root = Path(__file__).resolve().parents[2]
    roots.extend([source_root, source_root / "desktop"])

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
    """Start Iris and keep the chosen online/offline runtime alive."""
    load_env_files()
    args = build_parser().parse_args(argv)
    if args.list_mics:
        print(list_input_devices())
        return 0
    if args.list_audio_devices:
        print(list_audio_devices())
        return 0
    model_dir = Path(args.model_dir).expanduser()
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
    greeting = choose_startup_greeting(args.startup_greeting, args, body)
    print(f"Iris startup prompt: {greeting}")
    if args.show_initial_prompt:
        try:
            print("\nIris system prompt:\n")
            print(runtime_prompt(body))
            return 0
        finally:
            body.close()

    camera_backend = resolve_camera_backend(args)
    camera_url = resolve_camera_url(args)
    face_fullscreen = resolve_face_fullscreen(args)
    face_hide_cursor = args.hide_cursor or (face_fullscreen and is_raspberry_pi())
    if face_fullscreen and not args.fullscreen:
        print("Iris head screen: full-screen face on Raspberry Pi (Poppy REST link active)")
    face = FaceWindow(args.width, args.height, face_fullscreen, args.face_display, args.face_video_driver, face_hide_cursor)
    face_mirror: FaceMirrorClient | None = None
    mirror_url = resolve_face_mirror_url(args)
    mirror_provider = resolve_face_mirror_url_provider(args, body)
    if mirror_url or mirror_provider is not None:
        face_mirror = FaceMirrorClient(mirror_url, url_provider=mirror_provider)
        face.set_mirror(face_mirror.send)
        print(f"Iris face mirror: projecting face to robot Pi screen at {face_mirror.url or 'the Poppy REST host once connected'}")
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
        if face_mirror is not None:
            face_mirror.close()


def build_parser() -> argparse.ArgumentParser:
    model_dir = Path(os.getenv("IRIS_DESKTOP_MODEL_DIR", Path.home() / ".iris" / "models"))
    default_moves_dir = Path(__file__).resolve().parent / "moves"
    default_capabilities_file = Path(__file__).resolve().parent / "config" / "body_capabilities.json"
    default_ollama_url = os.getenv("IRIS_OLLAMA_URL", os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
    default_vosk_model = _default_vosk_model(model_dir)
    default_whisper_model = _default_whisper_model(model_dir)
    default_no_camera = os.getenv("IRIS_NO_CAMERA", os.getenv("IRIS_DESKTOP_NO_CAMERA", "1")).strip().lower() not in {"0", "false", "no", "off"}
    piper_name = "piper.exe" if sys.platform == "win32" else "piper"
    default_kokoro_model = _default_kokoro_model(model_dir)
    default_kokoro_voices = _default_kokoro_voices(model_dir)
    parser = argparse.ArgumentParser(description="Run Iris voice, brain, vision, face, and Poppy REST controls.")
    parser.add_argument("--mode", choices=["auto", "online", "offline"], default=os.getenv("IRIS_DESKTOP_MODE", "auto"))
    parser.add_argument("--model-dir", default=str(model_dir))
    parser.add_argument("--width", type=int, default=int(os.getenv("IRIS_FACE_WIDTH", "800")))
    parser.add_argument("--height", type=int, default=int(os.getenv("IRIS_FACE_HEIGHT", "480")))
    parser.add_argument("--fullscreen", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_FULLSCREEN", "0") != "0")
    parser.add_argument("--face-display", default=os.getenv("IRIS_FACE_DISPLAY", ""))
    parser.add_argument("--face-video-driver", default=os.getenv("IRIS_FACE_VIDEO_DRIVER", ""))
    parser.add_argument("--hide-cursor", action="store_true", default=os.getenv("IRIS_HIDE_CURSOR", "0") == "1")
    parser.add_argument("--face-mirror", choices=["auto", "on", "off"], default=os.getenv("IRIS_FACE_MIRROR", "auto"), help="Project the desktop face onto the robot's Raspberry Pi screen. 'auto' mirrors whenever Iris is connected over the Poppy REST API.")
    parser.add_argument("--face-mirror-url", default=os.getenv("IRIS_FACE_MIRROR_URL", ""), help="Explicit face-mirror endpoint, e.g. http://poppy.local:8089/face. Defaults to the Poppy REST host on the face-mirror port.")
    parser.add_argument("--awareness", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_AWARENESS", "1") != "0", help="React to sensors: greet people the camera sees, notice waves, new objects, lighting, and warm motors, and shape face emotions from the conversation.")
    parser.add_argument("--awareness-comments", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_AWARENESS_COMMENTS", "1") != "0", help="Allow short spoken ambient observations (rate-limited). Disable to keep awareness on the face only.")
    parser.add_argument("--vision-stream", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_VISION_STREAM", "1") != "0", help="Continuously refresh the online agent prompt with the live camera summary whenever it changes, so Iris always knows what she is seeing.")
    parser.add_argument("--vision-stream-interval", type=float, default=float(os.getenv("IRIS_VISION_STREAM_INTERVAL", "5.0")), help="Minimum seconds between live vision prompt refreshes.")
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
    parser.add_argument("--stt-backend", choices=["auto", "whisper", "vosk", "keyboard"], default=os.getenv("IRIS_STT_BACKEND", "auto"), help="Use whisper for the most Deepgram-like offline STT, vosk for lower-latency fallback, or keyboard for typed input.")
    parser.add_argument("--list-mics", action="store_true", help="List microphone input devices and exit.")
    parser.add_argument("--list-audio-devices", action="store_true", help="List microphone and speaker device indexes and exit.")
    parser.add_argument("--mic-device", default=os.getenv("IRIS_MIC_DEVICE", ""))
    parser.add_argument("--stt-sample-rate", type=int, default=int(os.getenv("IRIS_STT_SAMPLE_RATE", "16000")))
    parser.add_argument("--stt-block-size", type=int, default=int(os.getenv("IRIS_STT_BLOCK_SIZE", "4000")))
    parser.add_argument("--stt-gain", type=float, default=float(os.getenv("IRIS_STT_GAIN", "1.0")))
    parser.add_argument("--stt-show-partials", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_STT_SHOW_PARTIALS", "0") == "1")
    parser.add_argument("--stt-levels", type=float, default=float(os.getenv("IRIS_STT_LEVELS", "0")), help="Print microphone level every N seconds; 0 disables reports.")
    parser.add_argument("--whisper-model", default=default_whisper_model, help="Path to a local faster-whisper model directory.")
    parser.add_argument("--whisper-device", default=os.getenv("IRIS_WHISPER_DEVICE", "cpu"))
    parser.add_argument("--whisper-compute-type", default=os.getenv("IRIS_WHISPER_COMPUTE_TYPE", "int8"))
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
    parser.add_argument("--movement-code", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_MOVEMENT_CODE", "1") != "0", help="Enable the local text-to-Python movement planner for body requests not covered by recorded moves.")
    parser.add_argument("--movement-code-model", default=os.getenv("IRIS_MOVEMENT_CODE_MODEL", "qwen2.5-coder:latest"), help="Preferred local Ollama model for writing safe Python movement commands.")
    parser.add_argument("--movement-code-timeout", type=float, default=float(os.getenv("IRIS_MOVEMENT_CODE_TIMEOUT", "25")))
    parser.add_argument("--movement-code-show-code", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_MOVEMENT_CODE_SHOW_CODE", "1") != "0", help="Print generated movement Python after it passes the local safety validator.")
    parser.add_argument("--offline-llm", choices=["auto", "ollama", "none"], default=os.getenv("IRIS_OFFLINE_LLM", "auto"))
    parser.add_argument("--ollama-url", default=default_ollama_url)
    parser.add_argument("--ollama-model", default=os.getenv("IRIS_OFFLINE_OLLAMA_MODEL", os.getenv("IRIS_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)))
    parser.add_argument("--ollama-timeout", type=float, default=float(os.getenv("IRIS_OLLAMA_TIMEOUT", "90")))
    parser.add_argument("--ollama-num-predict", type=int, default=int(os.getenv("IRIS_OLLAMA_NUM_PREDICT", "64")))
    parser.add_argument("--ollama-keep-alive", default=os.getenv("IRIS_OLLAMA_KEEP_ALIVE", "30m"), help="How long Ollama keeps the offline model resident between turns (for example 30m or -1 to keep it loaded). Keeps big models hot on capable machines.")
    parser.add_argument("--ollama-warmup", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_OLLAMA_WARMUP", "1") != "0", help="Preload the offline brain model at startup so the first reply is fast.")
    parser.add_argument("--startup-greeting", default=os.getenv("IRIS_STARTUP_GREETING", ""))
    parser.add_argument("--show-initial-prompt", action="store_true", default=os.getenv("IRIS_SHOW_INITIAL_PROMPT", "0") == "1", help="Print Iris's startup greeting and full system prompt, then exit without opening face, camera, mic, or speaker.")
    parser.add_argument("--vosk-model", default=default_vosk_model)
    parser.add_argument("--piper-executable", default=str(model_dir / "piper" / piper_name))
    parser.add_argument("--piper-voice", default=_default_piper_voice(model_dir))
    parser.add_argument("--deepgram-url", default=os.getenv("DEEPGRAM_AGENT_URL", "wss://agent.deepgram.com/v1/agent/converse"))
    parser.add_argument("--deepgram-listen-model", default=os.getenv("DEEPGRAM_LISTEN_MODEL", "nova-3"))
    parser.add_argument("--deepgram-speak-model", default=os.getenv("DEEPGRAM_SPEAK_MODEL", "aura-2-thalia-en"))
    parser.add_argument("--deepgram-think-provider", default=os.getenv("DEEPGRAM_THINK_PROVIDER", "open_ai"))
    parser.add_argument("--deepgram-think-model", default=os.getenv("DEEPGRAM_THINK_MODEL", "gpt-4o-mini"))
    parser.add_argument("--deepgram-output-device", default=os.getenv("IRIS_DEEPGRAM_OUTPUT_DEVICE", os.getenv("IRIS_SPEAKER_DEVICE", "")), help="Optional sounddevice output index or name for Deepgram speech playback.")
    parser.add_argument("--deepgram-ping-interval", type=optional_float, default=optional_float(os.getenv("DEEPGRAM_PING_INTERVAL", "0")))
    parser.add_argument("--deepgram-ping-timeout", type=optional_float, default=optional_float(os.getenv("DEEPGRAM_PING_TIMEOUT", "0")))
    parser.add_argument("--deepgram-dynamic-prompt", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_DEEPGRAM_DYNAMIC_PROMPT", "1") != "0")
    return parser


def choose_startup_greeting(
    configured: str = "",
    args: argparse.Namespace | None = None,
    body: BodyController | None = None,
) -> str:
    configured = (configured or "").strip()
    if configured:
        return configured
    base = random.choice(("Hi, I'm Iris.", "Iris online.", "Hello, I'm Iris."))
    abilities = startup_ability_summary(args, body)
    if not abilities:
        return base
    return f"{base} {abilities}"


def startup_ability_summary(
    args: argparse.Namespace | None = None,
    body: BodyController | None = None,
) -> str:
    if args is None:
        return "Online: basic voice."

    online: list[str] = []
    unavailable: list[str] = []

    mode = str(getattr(args, "mode", "auto") or "auto").lower()
    has_deepgram_key = bool(os.getenv("DEEPGRAM_API_KEY", "").strip())
    has_online_voice = mode == "online" or (mode == "auto" and has_deepgram_key)
    if has_online_voice:
        online.append("online voice")
    else:
        unavailable.append("online voice")

    has_camera = not getattr(args, "no_camera", True)
    if has_camera:
        online.append("camera")
    else:
        unavailable.append("camera")

    has_objects = has_camera and getattr(args, "object_detection", "off") != "off"
    if has_objects:
        online.append("object detection")
    else:
        unavailable.append("object detection")

    has_vision_ai = getattr(args, "vision_ai", "off") != "off"
    if has_vision_ai:
        online.append("ai vision")
    else:
        unavailable.append("ai vision")

    has_body = body is not None and body.enabled
    if has_body:
        online.append("body control")
    else:
        unavailable.append("body control")

    online_text = ", ".join(online) if online else "none"
    if not unavailable:
        return f"Online: {online_text}."
    unavailable_text = ", ".join(unavailable)
    return f"Online: {online_text}. Unavailable: {unavailable_text}."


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


def _default_whisper_model(model_dir: Path) -> str:
    configured = os.getenv("IRIS_WHISPER_MODEL", "").strip()
    if configured:
        return configured
    whisper_root = model_dir / "whisper"
    preferred = ("faster-whisper-small.en", "faster-whisper-base.en", "faster-whisper-medium.en", "faster-whisper-large-v3")
    for name in preferred:
        candidate = whisper_root / name
        if candidate.exists():
            return str(candidate)
    if whisper_root.exists():
        for candidate in sorted(whisper_root.iterdir()):
            if candidate.is_dir():
                return str(candidate)
    return str(whisper_root / "faster-whisper-small.en")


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


def is_raspberry_pi() -> bool:
    """Best-effort detection of the Raspberry Pi that drives Iris' head screen."""
    forced = os.getenv("IRIS_FORCE_RASPBERRY_PI", "").strip().lower()
    if forced in {"1", "true", "yes", "on"}:
        return True
    if forced in {"0", "false", "no", "off"}:
        return False
    if sys.platform != "linux":
        return False
    try:
        model = Path("/sys/firmware/devicetree/base/model").read_bytes().decode("utf-8", "ignore")
        if "raspberry pi" in model.lower():
            return True
    except OSError:
        pass
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        if "raspberry pi" in cpuinfo or "bcm2" in cpuinfo:
            return True
    except OSError:
        pass
    return False


def resolve_face_fullscreen(args: argparse.Namespace) -> bool:
    """Iris fills the head screen full-screen only on the Raspberry Pi while
    embodied through the Poppy REST API; on a regular desktop it stays windowed."""
    if args.fullscreen:
        return True
    auto = os.getenv("IRIS_FACE_FULLSCREEN_AUTO", "1").strip().lower() not in {"0", "false", "no", "off"}
    if auto and args.body_backend == "rest" and is_raspberry_pi():
        return True
    return False


def resolve_face_mirror_url(args: argparse.Namespace) -> str:
    """Where to project the face so it also shows on the robot's Pi screen.

    The mirror only runs when Iris is embodied over the Poppy REST API, so by
    default it streams the face to the same host as the Poppy REST server (on
    the face-mirror port). ``--face-mirror off`` disables it; a custom URL or
    ``IRIS_FACE_MIRROR_URL`` overrides the derived address."""
    mode = (getattr(args, "face_mirror", "auto") or "auto").strip().lower()
    if mode == "off":
        return ""
    explicit = (getattr(args, "face_mirror_url", "") or "").strip()
    if explicit:
        return explicit
    if mode == "on" or args.body_backend == "rest":
        return mirror_url_from_base(args.poppy_rest_url)
    return ""


def resolve_face_mirror_url_provider(args: argparse.Namespace, body: BodyController):
    """Follow the robot host the body actually connects to.

    Without an explicit ``--face-mirror-url``, the mirror should track
    ``body.base_url`` so it targets the host that answered the Poppy REST
    probes (which can differ from the configured hostname, e.g. when
    ``poppy.local`` is replaced by a direct IP after connecting)."""
    mode = (getattr(args, "face_mirror", "auto") or "auto").strip().lower()
    if mode == "off":
        return None
    if (getattr(args, "face_mirror_url", "") or "").strip():
        return None
    if mode != "on" and args.body_backend != "rest":
        return None

    def provider() -> str:
        base = getattr(body, "base_url", "") or args.poppy_rest_url
        return mirror_url_from_base(base)

    return provider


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


class LiveVisionStreamer:
    """Keep the online agent's prompt fresh with what the camera sees now.

    Instead of only attaching camera data when the user's words match a vision
    phrase, Iris streams a compact scene summary into the Deepgram prompt every
    few seconds when it changes. The agent then always has current sensor
    context, so requests like "look at the camera" answer from real data. The
    summary is only committed after a successful send, so context produced
    while the websocket is down is retried instead of lost.
    """

    _SKIP_SUMMARIES = {"", "camera idle", "camera unavailable", "camera frame unavailable"}

    def __init__(self, camera: CameraTracker, body: BodyController, interval: float = 5.0) -> None:
        self.camera = camera
        self.body = body
        self.interval = max(2.0, float(interval))
        self._next_at = 0.0
        self._last_summary = ""

    def maybe_stream(self, update_prompt: Callable[[str], bool], now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if now < self._next_at:
            return False
        self._next_at = now + self.interval
        try:
            summary = self.camera.describe_scene()
        except Exception:
            return False
        if summary in self._SKIP_SUMMARIES or summary == self._last_summary:
            return False
        prompt = (
            f"{runtime_prompt(self.body)}\n\n"
            f"Live camera context, refreshed automatically a few seconds ago: {summary}\n"
            "You are connected to this camera, so when the user asks what you can see, answer "
            "directly from this context and never say you cannot see or are not connected to a camera. "
            "Only mention the camera or describe your surroundings when the user's latest words ask "
            "about them; otherwise keep this context to yourself and stay on the user's topic."
        )
        if update_prompt(prompt):
            self._last_summary = summary
            return True
        return False


def run_online(args: argparse.Namespace, face: FaceWindow, camera: CameraTracker, body: BodyController, greeting: str) -> int:
    """Run the Deepgram-backed loop: audio, agent text events, face, and camera."""
    command_memory = RecentBodyCommandMemory(args.body_moves_dir, args.body_capabilities_file, body=body)
    movement_planner = create_movement_planner(args, body)
    shutdown_confirmation = ShutdownConfirmation()
    emotion_engine = EmotionEngine() if args.awareness else None
    awareness = AwarenessMonitor(camera, body, comments_enabled=args.awareness_comments) if args.awareness else None
    if awareness is not None:
        print("Iris awareness: watching camera, body, and conversation for reactions")
    vision_streamer = LiveVisionStreamer(camera, body, args.vision_stream_interval) if args.vision_stream and not args.no_camera else None
    if vision_streamer is not None:
        print(f"Iris live vision: streaming camera context into the online prompt every {vision_streamer.interval:.0f}s when it changes")
    applied_emotion = ""
    shutdown_requested = threading.Event()
    shutdown_scheduled = threading.Event()

    def request_shutdown(delay_seconds: float = 2.0) -> None:
        if shutdown_scheduled.is_set():
            return
        shutdown_scheduled.set()

        def stop_later() -> None:
            time.sleep(max(0.0, delay_seconds))
            shutdown_requested.set()

        threading.Thread(target=stop_later, daemon=True).start()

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
            input_sample_rate=args.stt_sample_rate,
            input_device=args.mic_device,
            output_device=args.deepgram_output_device,
            input_level_report_seconds=args.stt_levels,
            websocket_ping_interval=args.deepgram_ping_interval,
            websocket_ping_timeout=args.deepgram_ping_timeout,
            greeting=greeting,
            on_text=lambda role, text: on_deepgram_text(
                face,
                camera,
                body,
                command_memory,
                movement_planner,
                role,
                text,
                inject=agent.inject_message,
                request_shutdown=request_shutdown,
                shutdown_confirmation=shutdown_confirmation,
                emotion_engine=emotion_engine,
                awareness=awareness,
            ),
            on_viseme=face.set_viseme,
            prompt_context=(
                (lambda user_text: online_prompt_context(camera, body, command_memory, movement_planner, user_text))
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
                if shutdown_requested.is_set():
                    print("Iris shutdown: command received")
                    return 0
                face.set_eye_target(camera.poll())
                if vision_streamer is not None:
                    vision_streamer.maybe_stream(agent.update_prompt)
                if awareness is not None and emotion_engine is not None:
                    update = awareness.poll()
                    if update is not None:
                        emotion_engine.set(update.emotion, EmotionEngine.AMBIENT, update.hold)
                        if update.reason:
                            print(f"Iris awareness: {update.reason}")
                        if update.comment:
                            agent.inject_message(update.comment)
                    current_emotion = emotion_engine.current()
                    if current_emotion != applied_emotion:
                        face.set_emotion(current_emotion)
                        applied_emotion = current_emotion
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
    """Remember recent movement commands so "again" has a safe target.

    The detector is deliberately conservative: it only repeats a body command
    when the user explicitly asks for a repeat, which prevents conversational
    fillers from accidentally re-triggering robot motion.
    """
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
                "The desktop runtime is checking and executing that command outside the language model. "
                "Do not say the robot is moving, starting a move, or has done the move until a later local controller result says encoder confirmation succeeded. "
                "If you answer before that result, say only that you are checking whether it can be done safely."
            )
        return (
            "Latest user text did not resolve to a local movement command. "
            "Do not claim that a movement is starting, and do not repeat a previous movement. "
            "Treat yes, yeah, okay, wait, and similar fillers as conversation only."
        )

    def _remember(self, command: BodyCommand, now: float) -> None:
        self.last_command = command
        self.last_text_had_command = True

    def remember_executed(self, command: BodyCommand, now: float | None = None) -> None:
        self.last_executed_command = command
        self.last_executed_at = time.monotonic() if now is None else now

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


def create_movement_planner(args: argparse.Namespace, body: BodyController) -> MotionCodePlanner:
    return MotionCodePlanner(
        enabled=args.movement_code,
        body=body,
        moves_dir=args.body_moves_dir,
        capabilities_file=args.body_capabilities_file,
        ollama_url=args.ollama_url,
        model=args.movement_code_model or args.ollama_model,
        timeout_sec=args.movement_code_timeout,
        show_code=args.movement_code_show_code,
    )


_SCAN_REQUEST_RE = re.compile(
    r"\b("
    r"scan(\s+(your|the))?\s+(motors?|servos?|body|joints?)"
    r"|run\s+a\s+(scan|diagnostic|self[-\s]?test|systems?\s+check)"
    r"|diagnostics?"
    r"|systems?\s+check"
    r"|self[-\s]?test"
    r"|health\s+check"
    r"|motor\s+(check|status)"
    r"|check\s+(your|the)\s+(motors?|servos?|body|joints?)"
    r"|are\s+(your|the)\s+motors?\s+(ok|okay|alright|fine|healthy)"
    r"|how\s+are\s+(your|the)\s+motors?"
    r"|any\s+(motors?\s+)?(damaged|overheating|too\s+hot)"
    r")\b"
)


def is_scan_request(text: str) -> bool:
    """Return True when the user is asking Iris to scan/report her motor health."""
    return bool(_SCAN_REQUEST_RE.search(text.lower()))


def is_shutdown_request(text: str) -> bool:
    """Return True when the user is asking the desktop runtime to exit."""
    return bool(_SHUTDOWN_REQUEST_RE.search((text or "").lower()))


def is_shutdown_confirmation(text: str) -> bool:
    """Return True when the user confirms a pending shutdown request."""
    return bool(_SHUTDOWN_CONFIRM_RE.search((text or "").lower()))


def is_shutdown_cancel(text: str) -> bool:
    """Return True when the user cancels a pending shutdown request."""
    return bool(_SHUTDOWN_CANCEL_RE.search((text or "").lower()))


def body_confirmation_timeout() -> float:
    try:
        return max(0.5, float(os.getenv("IRIS_BODY_CONFIRM_TIMEOUT", "20")))
    except ValueError:
        return 20.0


def is_body_mode_command(command: BodyCommand) -> bool:
    return command.name in {"enable_hanging_mode", "disable_hanging_mode"}


def verified_body_reply(command: BodyCommand, report: object | None = None) -> str:
    prefix = ""
    if report is not None and getattr(report, "warnings", ()):
        prefix = f"{getattr(report, 'spoken', '')} "
    label = body_command_label(command)
    if command.targets:
        return f"{prefix}Confirmed on my motor encoders: I moved {label}."
    return f"{prefix}Confirmed on my motor encoders: I completed {label}."


def body_command_label(command: BodyCommand) -> str:
    if command.name == "pose":
        confirmation = command.confirmation.strip().rstrip(".")
        for prefix in ("Carefully moving ", "Playing recorded move "):
            if confirmation.startswith(prefix):
                return confirmation[len(prefix) :]
    return command.name.replace("_", " ")


def unverified_body_reply(body: BodyController) -> str:
    return f"I heard the movement command, but I do not have robot encoder confirmation: {body.status}."


def inject_verified_body_result_later(
    body: BodyController,
    command_memory: RecentBodyCommandMemory,
    command: BodyCommand,
    report: object | None,
    inject: Callable[[str], bool] | None,
) -> None:
    def wait_and_report() -> None:
        verified = body.wait_for_current_motion(body_confirmation_timeout())
        if verified:
            command_memory.remember_executed(command)
            print(f"Iris body: {command.name} (encoder verified)")
            if inject is not None:
                inject(verified_body_reply(command, report))
            return
        print(f"Iris body: {command.name} (not encoder verified: {body.status})")
        if inject is not None:
            inject(unverified_body_reply(body))

    threading.Thread(target=wait_and_report, daemon=True).start()


def on_deepgram_text(
    face: FaceWindow,
    camera: CameraTracker,
    body: BodyController,
    command_memory: RecentBodyCommandMemory,
    movement_planner: MotionCodePlanner,
    role: str,
    text: str,
    inject: Callable[[str], bool] | None = None,
    request_shutdown: Callable[[], None] | None = None,
    shutdown_confirmation: ShutdownConfirmation | None = None,
    emotion_engine: EmotionEngine | None = None,
    awareness: AwarenessMonitor | None = None,
) -> None:
    """Handle status/user/assistant events from the Deepgram Agent stream."""
    print(f"Deepgram {role}: {text}")

    def feel(emotion: str, hold: float = 8.0) -> None:
        """Show an emotion now and keep the awareness engine in agreement."""
        if emotion_engine is not None:
            emotion_engine.set(emotion, EmotionEngine.DIRECT, hold)
        face.set_emotion(emotion)

    lowered = text.lower()
    if role == "status" and "startedspeaking" in lowered:
        face.set_state("listening")
        if awareness is not None:
            awareness.note_user_speaking()
    elif role == "status" and "thinking" in lowered:
        face.set_state("thinking")
    elif role == "user":
        if emotion_engine is not None:
            emotion_engine.observe_user_text(text)
        if shutdown_confirmation is not None:
            confirmation = shutdown_confirmation.consume(text)
            if confirmation is True:
                print("Iris shutdown: confirmed; stopping after acknowledgement")
                face.set_state("speaking")
                feel("neutral")
                if inject is not None:
                    inject(SHUTDOWN_REPLY)
                if request_shutdown is not None:
                    request_shutdown()
                return
            if confirmation is False:
                print("Iris shutdown: cancelled")
                face.set_state("speaking")
                feel("neutral")
                if inject is not None:
                    inject(SHUTDOWN_CANCEL_REPLY)
                return
        if is_shutdown_request(text):
            print("Iris shutdown: confirmation requested")
            face.set_state("speaking")
            feel("neutral")
            if shutdown_confirmation is not None:
                shutdown_confirmation.request()
            if inject is not None:
                inject(SHUTDOWN_CONFIRMATION_PROMPT)
            return
        if body.enabled and is_scan_request(text):
            report = body.scan_health()
            print(f"Iris motor scan: {report.spoken}")
            face.set_state("speaking")
            feel("thinking")
            if inject is not None:
                inject(report.spoken)
            return
        command = command_memory.detect(text)
        movement_result = None
        if command is not None:
            # Scan before moving so Iris can warn about damaged or hot motors first.
            report = body.scan_health() if body.enabled else None
            if report is not None and report.warnings:
                print(f"Iris motor scan: {report.spoken}")
                if inject is not None:
                    inject(report.spoken)
            moved = body.play_command(command)
            if moved and is_body_mode_command(command):
                command_memory.remember_executed(command)
                print(f"Iris body: {command.name} ({body.status})")
                if inject is not None:
                    inject(command.confirmation)
            elif moved:
                print(f"Iris body: {command.name} (accepted; waiting for encoder confirmation)")
                inject_verified_body_result_later(body, command_memory, command, report, inject)
            else:
                print(f"Iris body: {command.name} ({body.status})")
                if inject is not None:
                    inject(f"I heard the movement command, but {body.status}.")
        else:
            movement_result = movement_planner.consume_last_result() or movement_planner.handle(text)
            if movement_result is not None:
                print(f"Iris movement code: {movement_result.action} ({'encoder verified' if movement_result.executed else body.status})")
        if needs_vision_context(text):
            print(f"Iris vision: {camera.describe_scene()}")
        face.set_state("thinking")
        feel(command.emotion if command is not None else movement_result.emotion if movement_result is not None else "thinking")
    elif role in {"assistant", "agent"}:
        face.set_state("speaking")
        if emotion_engine is not None:
            feel(emotion_engine.observe_assistant_text(text))
        else:
            face.set_emotion("happy")


def online_prompt_context(camera: CameraTracker, body: BodyController, command_memory: RecentBodyCommandMemory, movement_planner: MotionCodePlanner, user_text: str) -> str | None:
    prompt = runtime_prompt(body)
    if body.enabled:
        prompt = f"{prompt}\n\n{command_memory.movement_prompt_hint()}"
        movement_result = movement_planner.handle(user_text)
        if movement_result is not None:
            prompt = (
                f"{prompt}\n\n{movement_result.prompt_context}\n"
                "Only say the robot moved if this context says encoder confirmation succeeded; otherwise say the controller could not verify movement."
            )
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
    """Run the local STT/TTS/Ollama loop without Deepgram."""
    recognizer = OfflineRecognizer(
        Path(args.vosk_model),
        backend=args.stt_backend,
        sample_rate=args.stt_sample_rate,
        block_size=args.stt_block_size,
        device=args.mic_device,
        publish_partials=args.stt_show_partials,
        gain=args.stt_gain,
        level_report_interval=args.stt_levels,
        whisper_model_path=Path(args.whisper_model),
        whisper_device=args.whisper_device,
        whisper_compute_type=args.whisper_compute_type,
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
    brain = OfflineBrain(brain_backend, args.ollama_url, args.ollama_model, args.ollama_timeout, args.ollama_num_predict, keep_alive=args.ollama_keep_alive)
    command_memory = RecentBodyCommandMemory(args.body_moves_dir, args.body_capabilities_file, body=body)
    movement_planner = create_movement_planner(args, body)
    shutdown_confirmation = ShutdownConfirmation()
    emotion_engine = EmotionEngine() if args.awareness else None
    awareness = AwarenessMonitor(camera, body, comments_enabled=args.awareness_comments) if args.awareness else None
    if awareness is not None:
        print("Iris awareness: watching camera, body, and conversation for reactions")
    applied_emotion = ""

    def say(reply: Reply) -> None:
        """Speak a reply and keep the emotion engine in sync with the face."""
        if emotion_engine is not None:
            emotion_engine.set(reply.emotion, EmotionEngine.DIRECT, max(6.0, estimate_duration(reply.text) + 3.0))
        speak_reply(face, speaker, reply, recognizer)

    print(f"Mic/STT backend: {input_backend}")
    print(f"TTS backend: {speaker.backend}")
    print(f"Offline brain: {brain.status}")
    if brain.use_ollama and args.ollama_warmup:
        # Preload the model off the main thread so the face/camera start immediately
        # while a capable machine loads a large model in the background.
        def _warmup() -> None:
            if brain.warmup():
                print(f"Offline brain warm: {brain.status}")
        threading.Thread(target=_warmup, daemon=True).start()
    if body.enabled and movement_planner.enabled:
        print("Movement code layer: enabled (local Ollama, safe Python motion calls)")
    print("Say something, or type into the terminal if keyboard mode is active.")
    face.set_state("listening")

    def handle_touch(touch: Touch) -> None:
        if touch.action == "swipe":
            body.play_gesture("wave", 1.2)
        elif touch.zone in {"left_eye", "right_eye"}:
            body.play_gesture("nod", 1.0)
        emotion = "excited" if touch.action in {"swipe", "long_press"} else "happy"
        reply = Reply(f"You touched my {touch.zone}. That was a {touch.action}.", emotion)
        say(reply)

    face.on_touch = handle_touch
    say(Reply(greeting, "excited"))
    try:
        camera_stats_interval = max(0.0, float(os.getenv("IRIS_CAMERA_STATS_INTERVAL", "0")))
        next_camera_stats_at = time.monotonic() + camera_stats_interval if camera_stats_interval > 0 else 0.0
        # The brain reply can take a while with a large local model. Run it on a
        # worker thread so the face animation and eye tracking stay smooth while
        # Iris is thinking, then speak the reply once it is ready.
        thinking_reply: list[Reply] = []
        thinking_thread: threading.Thread | None = None

        def _think(prompt_text: str) -> None:
            try:
                thinking_reply.append(brain.reply(prompt_text, vision_prompt_context(camera, prompt_text)))
            except Exception as exc:
                thinking_reply.append(Reply(f"My thinking brain hit a snag: {exc.__class__.__name__}.", "thinking"))

        while True:
            face.set_eye_target(camera.poll())
            if awareness is not None and emotion_engine is not None:
                update = awareness.poll()
                if update is not None:
                    emotion_engine.set(update.emotion, EmotionEngine.AMBIENT, update.hold)
                    if update.reason:
                        print(f"Iris awareness: {update.reason}")
                    if update.comment and thinking_thread is None:
                        say(Reply(update.comment, update.emotion))
                current_emotion = emotion_engine.current()
                if current_emotion != applied_emotion:
                    face.set_emotion(current_emotion)
                    applied_emotion = current_emotion
            if thinking_thread is not None:
                if not thinking_thread.is_alive() and thinking_reply:
                    reply = thinking_reply.pop()
                    thinking_thread = None
                    say(reply)
                else:
                    face.step()
                    time.sleep(0.005)
                    continue
            text = recognizer.poll()
            if text:
                print(f"You: {text}")
                if emotion_engine is not None:
                    emotion_engine.observe_user_text(text)
                if awareness is not None:
                    awareness.note_user_speaking()
                face.set_emotion("thinking")
                confirmation = shutdown_confirmation.consume(text)
                if confirmation is True:
                    print("Iris shutdown: confirmed")
                    speak_shutdown_reply(face, speaker, recognizer)
                    return 0
                if confirmation is False:
                    print("Iris shutdown: cancelled")
                    say(Reply(SHUTDOWN_CANCEL_REPLY, "neutral"))
                    continue
                if is_shutdown_request(text):
                    print("Iris shutdown: confirmation requested")
                    shutdown_confirmation.request()
                    say(Reply(SHUTDOWN_CONFIRMATION_PROMPT, "neutral"))
                    continue
                if body.enabled and is_scan_request(text):
                    report = body.scan_health()
                    say(Reply(report.spoken, "thinking"))
                    face.step()
                    continue
                command = command_memory.detect(text)
                if command is not None:
                    # Scan before moving so Iris warns about damaged or hot motors first.
                    report = body.scan_health() if body.enabled else None
                    moved = body.play_command(command)
                    if moved and is_body_mode_command(command):
                        command_memory.remember_executed(command)
                        reply = Reply(command.confirmation, command.emotion)
                    elif moved and body.wait_for_current_motion(body_confirmation_timeout()):
                        command_memory.remember_executed(command)
                        reply = Reply(verified_body_reply(command, report), command.emotion)
                    else:
                        reply = Reply(unverified_body_reply(body), "thinking")
                    say(reply)
                elif (movement_result := movement_planner.handle(text)) is not None:
                    say(Reply(movement_result.spoken_reply, movement_result.emotion))
                else:
                    # Heavy path: generate the reply off the main loop.
                    face.set_state("thinking")
                    if emotion_engine is not None:
                        emotion_engine.set("thinking", EmotionEngine.DIRECT, 30.0)
                    thinking_reply.clear()
                    thinking_thread = threading.Thread(target=_think, args=(text,), daemon=True)
                    thinking_thread.start()
            face.step()
            if next_camera_stats_at and time.monotonic() >= next_camera_stats_at:
                stats = camera.camera_stats()
                print(f"[Camera] fps={stats['fps']} frames={int(stats['frames'])} dropped={int(stats['dropped'])} analysis_ms={stats['analysis_ms']}")
                next_camera_stats_at = time.monotonic() + camera_stats_interval
            time.sleep(0.005)
    finally:
        recognizer.stop()
        camera.stop_background()


def speak_reply(face: FaceWindow, speaker: SpeechOutput, reply: Reply, recognizer: OfflineRecognizer | None = None) -> None:
    spoken_text = clean_spoken_text(reply.text)
    if recognizer is not None and spoken_text:
        recognizer.mute_for(estimate_duration(spoken_text) + 0.8)
    face.set_emotion(reply.emotion)
    face.set_state("speaking")
    speaker.speak_async(spoken_text, reply.emotion, face.set_viseme, lambda: face.set_state("listening"))


def speak_shutdown_reply(face: FaceWindow, speaker: SpeechOutput, recognizer: OfflineRecognizer | None = None) -> None:
    spoken_text = clean_spoken_text(SHUTDOWN_REPLY)
    if recognizer is not None:
        recognizer.mute_for(estimate_duration(spoken_text) + 0.5)
    face.set_emotion("neutral")
    face.set_state("speaking")
    speaker.speak(spoken_text, "neutral", face.set_viseme)


def on_voice_status(face: FaceWindow, status: str) -> None:
    if status in {"listening", "hearing"}:
        face.set_state("listening")
    elif status == "heard":
        face.set_state("thinking")


def runtime_prompt(body: BodyController) -> str:
    base_prompt = PROMPT
    if not body.enabled:
        return base_prompt
    moves = body.available_moves() or available_move_names()
    return (
        f"{base_prompt} A local Poppy REST body bridge is configured at {getattr(body, 'base_url', 'the configured robot')}. "
        f"Current body bridge status: {body.status}. "
        f"The local controller can play controller-approved JSON moves in the moves folder. Current safe moves: {', '.join(moves)}. "
        "REST-recorded robot moves are only available when the controller can verify they do not use disabled motors. "
        "It can also execute data-driven joint poses from the Poppy body capabilities file, such as moving the head, arms, elbows, legs, knees, or a named safe motor to a safe target. "
        "The damaged spine/trunk motors are disabled by default, so torso, spine, bowing, walking, dancing, and trunk-dependent moves may be refused. "
        "Before every movement, the controller scans motor health and may report damaged, missing, warm, hot, critical, or unreachable motors. "
        "When a requested gesture does not already exist, the local controller may synthesize a new safe upper-body move, validate it against joint limits and collision checks, run it slowly the first time, and save it for reuse. "
        "Thermal monitoring runs in the background, so motion may be slowed, reduced, or refused when motors are warm or too hot. "
        "Autonomous motion, wandering, and automatic walking are not available in this runtime. "
        "When the user asks for a movement, the local controller handles it outside the language model and reports back after motor encoder confirmation. "
        "Do not claim you are moving, starting a move, or have completed a move unless that local controller result says encoder confirmation succeeded. "
        "If the controller reports a problem or lacks encoder confirmation, say that plainly instead of pretending the move happened. "
        "For unsupported movements, suggest recording a new safe move or using a direct joint/body-part command that avoids disabled motors."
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
    "what's on camera",
    "what is on camera",
    "what is in the camera",
    "what is in your camera",
    "what is on the camera window",
    "what is in the camera window",
    "what is on the camera preview",
    "what is displayed on the camera",
    "what is being displayed on the camera",
    "camera window",
    "camera preview",
    "can you see",
    "look around",
    "look at the room",
    "look at this",
    "look at that",
    "look at the camera",
    "look through the camera",
    "look through your camera",
    "check the camera",
    "check your camera",
    "use your camera",
    "through your camera",
    "on your camera",
    "see anything",
    "seeing anything",
    "see right now",
    "see me now",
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
    "describe what you see",
    "describe the camera",
    "describe the camera view",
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