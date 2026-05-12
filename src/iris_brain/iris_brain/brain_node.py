"""Brain node: consumes /speech/transcript, calls LLM, publishes reply + emotion."""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from iris_msgs.msg import Emotion, Gesture, VisionScene
from iris_msgs.srv import SpeakText

from iris_brain.body_commands import detect_body_command
from iris_brain.llm_backends import BackendError, build_backend
from iris_brain.personality import load_system_prompt, parse_emotion


PROMPT_EXCLUDED_OBJECT_LABELS = {"face", "profile_face", "upper_body", "full_body", "eye", "smile", "hand", "object", "near_object"}
VISION_CONTEXT_MAX_AGE_SECONDS = 5.0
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


def load_env_files() -> None:
    roots = [
        Path.cwd(),
        Path.cwd() / "src" / "Iris",
        Path.home() / "Iris",
        Path.home() / "iris_ws",
        Path.home() / "iris_ws" / "src" / "Iris",
    ]
    package_path = Path(__file__).resolve()
    roots.extend(package_path.parents[:6])
    seen: set[Path] = set()
    for root in roots:
        for name in (".env.local", ".env"):
            path = (root / name).expanduser()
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


class BrainNode(Node):
    def __init__(self) -> None:
        super().__init__("brain_node")
        load_env_files()
        self.declare_parameter("backend", "auto")
        self.declare_parameter("groq_model", "llama-3.1-8b-instant")
        self.declare_parameter("ollama_url", "http://127.0.0.1:11434")
        self.declare_parameter("ollama_model", "llama3.2:1b")
        self.declare_parameter("gemini_model", "gemini-2.0-flash")
        self.declare_parameter("max_tokens", 150)
        self.declare_parameter("temperature", 0.7)
        self.declare_parameter("personality_file", "kid_prompt.txt")
        self.declare_parameter("history_turns", 6)
        self.declare_parameter("moves_dir", "")
        self.declare_parameter("body_capabilities_file", "")

        self.backend = self._init_backend()
        self.system_prompt = load_system_prompt(
            str(self.get_parameter("personality_file").value))
        self._history: Deque[Dict[str, str]] = collections.deque(
            maxlen=int(self.get_parameter("history_turns").value) * 2)
        self._gesture_hint: Optional[str] = None
        self._latest_scene: Optional[VisionScene] = None
        self._latest_scene_at = 0.0
        self._lock = threading.Lock()

        self.pub_reply = self.create_publisher(String, "/brain/response", 10)
        self.pub_emotion = self.create_publisher(Emotion, "/emotion/current", 10)
        self.pub_body_command = self.create_publisher(String, "/body/command", 10)
        self.create_subscription(String, "/speech/transcript", self._on_transcript, 10)
        self.create_subscription(Gesture, "/gesture/detected", self._on_gesture, 10)
        self.create_subscription(VisionScene, "/vision/scene", self._on_vision_scene, 10)
        self.create_service(SpeakText, "/brain/ask", self._on_ask)

        self.get_logger().info(
            f"brain_node up backend={getattr(self.backend, 'name', self.get_parameter('backend').value)}"
        )

    def _init_backend(self):
        params = {
            "groq_model": self.get_parameter("groq_model").value,
            "ollama_url": self.get_parameter("ollama_url").value,
            "ollama_model": self.get_parameter("ollama_model").value,
            "gemini_model": self.get_parameter("gemini_model").value,
            "max_tokens": int(self.get_parameter("max_tokens").value),
            "temperature": float(self.get_parameter("temperature").value),
        }
        requested = str(self.get_parameter("backend").value or "auto")
        try:
            return build_backend(requested, **params)
        except BackendError as e:
            self.get_logger().error(f"backend init failed ({e}); trying auto fallback order")
            return build_backend("auto", **params)

    def _on_gesture(self, msg: Gesture) -> None:
        if msg.confidence > 0.7:
            with self._lock:
                self._gesture_hint = msg.name

    def _on_vision_scene(self, msg: VisionScene) -> None:
        with self._lock:
            self._latest_scene = msg
            self._latest_scene_at = time.monotonic()

    def _on_transcript(self, msg: String) -> None:
        threading.Thread(target=self._handle, args=(msg.data,), daemon=True).start()

    def _on_ask(self, req: SpeakText.Request, resp: SpeakText.Response):
        text, emotion = self._query(req.text)
        self._publish(text, emotion)
        resp.success = bool(text)
        resp.duration = 1.0
        return resp

    def _handle(self, text: str) -> None:
        if not text.strip():
            return
        body_command = detect_body_command(
            text,
            str(self.get_parameter("moves_dir").value or "") or None,
            str(self.get_parameter("body_capabilities_file").value or "") or None,
        )
        if body_command is not None:
            self._publish_body_command(text, body_command)
            self._publish(body_command.confirmation, body_command.emotion)
            with self._lock:
                self._history.append({"role": "user", "content": text})
                self._history.append({"role": "assistant", "content": body_command.confirmation})
            return
        reply, emotion = self._query(text)
        if not reply:
            return
        self._publish(reply, emotion)

    def _publish_body_command(self, text: str, command) -> None:
        payload = {"name": command.name, "speed_scale": command.speed_scale, "source": "voice", "text": text}
        if command.targets:
            payload["targets"] = command.targets
            payload["duration"] = command.duration
        self.pub_body_command.publish(String(data=json.dumps(payload)))
        self.get_logger().info(f"body command → {command.name} speed={command.speed_scale:.2f}")

    def _query(self, user_text: str):
        with self._lock:
            hint = self._gesture_hint
            self._gesture_hint = None
            vision_context = self._vision_context_for_locked(user_text)
            messages: List[Dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
            messages.extend(self._history)
            context_parts = []
            if hint:
                context_parts.append(f"The user is making a {hint} gesture.")
            if vision_context:
                context_parts.append(vision_context)
            context = user_text if not context_parts else f"{user_text}\n\n" + "\n\n".join(context_parts)
            messages.append({"role": "user", "content": context})
        start = time.monotonic()
        try:
            raw = self.backend.chat(messages)
        except Exception as e:
            self.get_logger().error(f"LLM call failed: {e}")
            return "Hmm, I'm having a little trouble thinking right now.", "thinking"
        cleaned, emotion = parse_emotion(raw)
        with self._lock:
            self._history.append({"role": "user", "content": user_text})
            self._history.append({"role": "assistant", "content": raw})
        self.get_logger().info(f"brain {time.monotonic()-start:.2f}s → {cleaned!r} [{emotion}]")
        return cleaned, emotion

    def _vision_context_for_locked(self, user_text: str) -> Optional[str]:
        if not needs_vision_context(user_text) or self._latest_scene is None:
            return None
        age = time.monotonic() - self._latest_scene_at
        if age > VISION_CONTEXT_MAX_AGE_SECONDS:
            return None
        return format_vision_context(self._latest_scene, age)

    def _publish(self, text: str, emotion: str) -> None:
        self.pub_reply.publish(String(data=text))
        em = Emotion()
        em.emotion = emotion
        em.intensity = 1.0
        em.stamp = self.get_clock().now().to_msg()
        self.pub_emotion.publish(em)


def is_vision_question(text: str) -> bool:
    lowered = (text or "").lower()
    return any(phrase in lowered for phrase in VISION_REQUEST_PHRASES)


def needs_vision_context(text: str) -> bool:
    lowered = (text or "").lower()
    if is_vision_question(lowered):
        return True
    has_advice_intent = any(phrase in lowered for phrase in VISIBLE_ADVICE_PHRASES)
    has_visual_reference = any(word in lowered for word in VISUAL_REFERENCE_WORDS)
    return has_advice_intent and has_visual_reference


def format_vision_context(scene: VisionScene, age_seconds: float) -> str:
    named_objects = [item for item in scene.objects if item.label not in PROMPT_EXCLUDED_OBJECT_LABELS]
    unnamed_objects = [item for item in scene.objects if item.label in {"object", "near_object"}]
    named_details = "; ".join(format_detection_detail(item) for item in named_objects[:10]) or "no named objects detected in the latest frame"
    generic_details = "; ".join(format_detection_detail(item) for item in unnamed_objects[:6]) or "no large unnamed object regions detected"
    light = "bright" if scene.brightness > 0.62 else "dim" if scene.brightness < 0.28 else "moderate"
    motion = "high" if scene.motion_level > 0.12 else "some" if scene.motion_level > 0.035 else "low"
    return (
        "Latest local vision context from Iris's /vision/scene topic.\n"
        f"Scene age: {age_seconds:.1f}s.\n"
        f"Scene summary: {scene.summary}\n"
        f"People and body cues: people={scene.people_count}, faces={scene.face_count}, bodies={scene.body_count}, hands={scene.hand_count}.\n"
        f"Lighting and motion: light={light}, motion={motion}, brightness={scene.brightness:.2f}, motion_level={scene.motion_level:.3f}.\n"
        f"Named object detections: {named_details}.\n"
        f"Unnamed visual regions: {generic_details}.\n"
        "Use these detections as evidence when answering what Iris can see or when giving advice about visible things. "
        "Only name objects listed in named detections, call generic regions unknown objects or shapes, and say you are not identifying who a person is."
    )


def format_detection_detail(item: Any) -> str:
    label = str(item.label).replace("_", " ")
    proximity = "near " if bool(item.near) and not label.startswith("near ") else ""
    return f"{proximity}{label} at {item.zone}, confidence {float(item.confidence):.2f}, area {float(item.area):.2f}"


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()