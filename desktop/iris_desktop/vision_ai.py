"""Optional Ollama vision-language analysis for camera snapshots.

The detector in ``vision.py`` is fast and local but limited to model labels.
This module adds a slower open-vocabulary description path, rate-limited and
cached so it can enrich answers without blocking the face loop on every frame.
"""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass
from typing import Optional

import httpx


VISION_SYSTEM_PROMPT = (
    "You are Iris's local vision-language model. Look at the camera image and answer from visual evidence only. "
    "Identify visible objects, scene details, text, hazards, and useful context when you can. "
    "If the user asks for advice, give practical advice based on what is visible. "
    "If an object is uncertain, say what it might be instead of pretending. "
    "Do not identify a specific person's identity. Keep the response concise and spoken."
)


@dataclass
class VisionAIResult:
    """Cached answer from an optional local vision-language model."""

    text: str = ""
    status: str = "disabled"
    model: str = ""
    created_at: float = 0.0


class OllamaVisionAnalyzer:
    """Rate-limited Ollama vision model client used to enrich scene context."""

    def __init__(
        self,
        mode: str = "auto",
        ollama_url: str = "http://127.0.0.1:11434",
        model: str = "moondream:latest",
        timeout_sec: float = 18.0,
        min_interval_sec: float = 3.5,
    ) -> None:
        self.mode = (mode or "auto").lower()
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model or "moondream:latest"
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._last_result = VisionAIResult(status="not checked", model=self.model)
        self._last_request_at = 0.0
        self._ready_checked_at = 0.0
        self._ready = False
        self._last_status = "not checked"
        self._request_lock = threading.Lock()
        self._background_thread: Optional[threading.Thread] = None

    @property
    def enabled(self) -> bool:
        return self.mode in {"auto", "ollama", "on"}

    def startup_status(self) -> str:
        if not self.enabled:
            return "AI vision backend: off"
        if self._is_ready(force=True):
            return f"AI vision backend: Ollama {self.model}"
        return f"AI vision backend unavailable: {self._last_status}"

    def describe(self, image_jpeg: Optional[bytes], user_text: str, local_context: str) -> VisionAIResult:
        if not self.enabled:
            return VisionAIResult(status="disabled", model=self.model)
        if not image_jpeg:
            return VisionAIResult(status="no current camera frame", model=self.model)
        if not self._request_lock.acquire(blocking=False):
            return self._last_result
        now = time.monotonic()
        try:
            if self._last_result.text and now - self._last_request_at < self.min_interval_sec:
                return self._last_result
            if not self._is_ready():
                return VisionAIResult(status=self._last_status, model=self.model)
            prompt = _vision_user_prompt(user_text, local_context)
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": VISION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt, "images": [base64.b64encode(image_jpeg).decode("ascii")]},
                ],
                "stream": False,
                "options": {"temperature": 0.15, "num_predict": 220},
            }
            self._last_request_at = now
            try:
                response = httpx.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_sec)
                response.raise_for_status()
                text = str(response.json().get("message", {}).get("content", "")).strip()
            except Exception as exc:
                self._last_status = f"Ollama vision request failed: {exc.__class__.__name__}"
                return VisionAIResult(status=self._last_status, model=self.model)
            result = VisionAIResult(text=_clean_ai_text(text), status="ok", model=self.model, created_at=time.monotonic())
            self._last_result = result
            return result
        finally:
            self._request_lock.release()

    def cached_result(self) -> VisionAIResult:
        return self._last_result

    def cached_result_is_recent(self, max_age_sec: float = 8.0) -> bool:
        return bool(
            self._last_result.text
            and self._last_result.created_at
            and time.monotonic() - self._last_result.created_at <= max_age_sec
        )

    def describe_in_background(self, image_jpeg: Optional[bytes], user_text: str, local_context: str) -> None:
        if not self.enabled or not image_jpeg:
            return
        if self._background_thread is not None and self._background_thread.is_alive():
            return
        if self._last_result.text and time.monotonic() - self._last_request_at < self.min_interval_sec:
            return
        self._background_thread = threading.Thread(
            target=self.describe,
            args=(image_jpeg, user_text, local_context),
            daemon=True,
        )
        self._background_thread.start()

    def _is_ready(self, force: bool = False) -> bool:
        if not self.enabled:
            self._ready = False
            self._last_status = "disabled"
            return False
        now = time.monotonic()
        if not force and now - self._ready_checked_at < 30.0:
            return self._ready
        self._ready_checked_at = now
        try:
            response = httpx.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            self._ready = False
            self._last_status = f"Ollama is not reachable at {self.ollama_url} ({exc.__class__.__name__})"
            return False
        names = {str(item.get("name") or item.get("model") or "") for item in payload.get("models", []) if isinstance(item, dict)}
        if not _model_is_available(self.model, names):
            self._ready = False
            self._last_status = f"model {self.model!r} is not installed; run 'ollama pull {self.model.split(':')[0]}'"
            return False
        self._ready = True
        self._last_status = "ok"
        return True


def _vision_user_prompt(user_text: str, local_context: str) -> str:
    question = (user_text or "What can you see?").strip()
    return (
        f"User question: {question}\n\n"
        f"Fast local OpenCV context before the image analysis:\n{local_context}\n\n"
        "Look at the attached image. Describe what is actually visible, correct any obvious weak detector labels, "
        "and include useful advice or explanation if the question asks for it."
    )


def _model_is_available(model: str, names: set[str]) -> bool:
    if model in names:
        return True
    base = model.split(":", 1)[0]
    return f"{base}:latest" in names or any(name.startswith(f"{base}:") for name in names)


def _clean_ai_text(text: str) -> str:
    return " ".join((text or "").replace("\r", " ").split())