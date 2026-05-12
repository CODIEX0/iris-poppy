from __future__ import annotations

import re
from typing import Dict, List

import httpx

from iris_desktop.types import Reply


EMOTION_TAG = re.compile(r"\[EMOTION:\s*(happy|sad|curious|thinking|excited|neutral)\s*\]", re.IGNORECASE)
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
MARKDOWN_BULLET = re.compile(r"(?m)^\s*[*+-]\s+")
WHITESPACE = re.compile(r"\s+")


SYSTEM_PROMPT = (
    "You are Iris, a friendly humanoid robot for kids. Speak in one or two "
    "short spoken sentences. You have local camera vision, including fast OpenCV "
    "detections and, when available, a local free Ollama vision-language model for "
    "open-vocabulary image understanding. Sight-based questions may include a "
    "current vision context with detected objects, people, lighting, motion, and "
    "an AI visual description. Treat that context as sensor evidence, not as a "
    "script. Reason from it when the user asks what you see, asks what something "
    "is, or asks for advice about something visible. Prefer the AI visual "
    "description over fixed MobileNet labels when they conflict, but say when you "
    "are unsure. Do not claim to identify who someone is. End every reply "
    "with [EMOTION: neutral], choosing from happy, sad, curious, thinking, excited, "
    "neutral. Speak in plain text only. Do not use markdown formatting, bullets, or "
    "asterisks for emphasis."
)


def clean_spoken_text(text: str) -> str:
    cleaned = text or ""
    cleaned = MARKDOWN_LINK.sub(r"\1", cleaned)
    cleaned = MARKDOWN_BULLET.sub("", cleaned)
    cleaned = re.sub(r"(?<=\d)\s*\*\s*(?=\d)", " times ", cleaned)
    cleaned = cleaned.replace("**", "")
    cleaned = cleaned.replace("*", "")
    cleaned = re.sub(r"[_`~]+", "", cleaned)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    return WHITESPACE.sub(" ", cleaned).strip()


def parse_emotion(text: str) -> Reply:
    match = EMOTION_TAG.search(text or "")
    if not match:
        return Reply(clean_spoken_text(text), "neutral")
    emotion = match.group(1).lower()
    cleaned = clean_spoken_text(EMOTION_TAG.sub("", text))
    return Reply(cleaned, emotion)


class OfflineBrain:
    def __init__(self, backend: str = "auto", ollama_url: str = "http://127.0.0.1:11434", model: str = "llama3.2:1b") -> None:
        self.backend = backend
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.history: List[Dict[str, str]] = []
        self.status = "local fallback brain"
        self.use_ollama = backend in {"auto", "ollama"} and self._ollama_ready()

    def _ollama_ready(self) -> bool:
        try:
            response = httpx.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            response.raise_for_status()
            models = response.json().get("models", [])
            names = {str(item.get("name") or item.get("model") or "") for item in models if isinstance(item, dict)}
        except Exception as exc:
            self.status = f"Ollama unavailable at {self.ollama_url}: {exc.__class__.__name__}"
            return False
        if _model_is_available(self.model, names):
            self.status = f"local Ollama brain: {self.model}"
            return True
        self.status = f"Ollama is running, but model {self.model!r} is not installed"
        return False

    def reply(self, user_text: str, context: str | None = None) -> Reply:
        user_text = user_text.strip()
        if not user_text:
            return Reply("", "neutral")
        if self.use_ollama:
            try:
                return self._ollama_reply(user_text, context)
            except Exception as exc:
                self.use_ollama = False
                self.status = f"Ollama brain failed: {_ollama_exception_message(exc)}"
        return self._fallback_reply(context)

    def _ollama_reply(self, user_text: str, context: str | None = None) -> Reply:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.history[-6:])
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": user_text})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.7, "num_predict": 140},
        }
        response = httpx.post(f"{self.ollama_url}/api/chat", json=payload, timeout=45.0)
        response.raise_for_status()
        raw = response.json().get("message", {}).get("content", "")
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": raw})
        return parse_emotion(raw)

    def _fallback_reply(self, context: str | None = None) -> Reply:
        summary = _extract_context_value(context, "Scene summary")
        if summary:
            return Reply(
                f"My thinking brain is offline right now, but my local vision reports: {summary}",
                "thinking",
            )
        return Reply(
            "My thinking brain is offline right now. Please start Ollama or online mode so I can reason with you.",
            "thinking",
        )


def _extract_context_value(context: str | None, label: str) -> str:
    if not context:
        return ""
    match = re.search(rf"{re.escape(label)}:\s*(.*?)(?:\n|$)", context)
    return match.group(1).strip() if match else ""


def _model_is_available(model: str, names: set[str]) -> bool:
    if model in names:
        return True
    base = model.split(":", 1)[0]
    return f"{base}:latest" in names or any(name.startswith(f"{base}:") for name in names)


def _ollama_exception_message(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            data = exc.response.json()
        except ValueError:
            detail = exc.response.text.strip().replace("\n", " ")
        else:
            detail = str(data.get("error") or "").strip() if isinstance(data, dict) else ""
        if detail:
            return f"HTTP {exc.response.status_code}: {detail[:180]}"
        return f"HTTP {exc.response.status_code}"
    return exc.__class__.__name__