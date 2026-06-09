"""Offline/local brain helpers for Iris's spoken replies.

The desktop app uses this module when Deepgram is unavailable or when the user
chooses offline mode. It talks to Ollama, keeps a small local conversation
history, normalizes model aliases, and strips text formatting so replies sound
natural through TTS.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List

import httpx

from iris_desktop.prompts import OFFLINE_PERSONA_PROMPT
from iris_desktop.types import Reply


EMOTION_TAG = re.compile(r"\[EMOTION:\s*(happy|sad|curious|thinking|excited|neutral)\s*\]", re.IGNORECASE)
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
MARKDOWN_BULLET = re.compile(r"(?m)^\s*[*+-]\s+")
WHITESPACE = re.compile(r"\s+")


SYSTEM_PROMPT = OFFLINE_PERSONA_PROMPT

QWEN3_MAX_PROFILE = "qwen3-max"
QWEN3_7B_PROFILE = "qwen3-7b-max"
DEFAULT_OLLAMA_MODEL = "qwen3.7-max"
QWEN3_MAX_MODELS = (
    "qwen3:235b-a22b",
    "qwen3:30b-a3b",
    "qwen3:32b",
    "qwen3:14b",
    "qwen3:8b",
    "qwen3:7b",
    "qwen3:4b",
    "qwen3:1.7b",
    "qwen3:0.6b",
    "qwen2.5:72b",
    "qwen2.5:32b",
    "qwen2.5:14b",
    "qwen2.5:7b",
    "qwen2.5:3b",
    "qwen2.5-coder:latest",
    "qwen2.5-coder:3b",
    "qwen2.5-coder:1.5b",
    "qwen2.5-coder:0.5b",
)
QWEN3_7B_MODELS = (
    "qwen3:8b",
    "qwen3:7b",
    "qwen2.5:7b",
    "qwen3:4b",
    "qwen2.5:3b",
    "qwen2.5-coder:latest",
    "qwen2.5-coder:3b",
    "qwen3:1.7b",
    "qwen2.5-coder:1.5b",
    "qwen3:0.6b",
    "qwen2.5-coder:0.5b",
)
MODEL_ALIASES = {
    "qwen3max": QWEN3_MAX_MODELS,
    "qwen3-max": QWEN3_MAX_MODELS,
    "qwen-max": QWEN3_MAX_MODELS,
    "qwen3.7-max": QWEN3_MAX_MODELS,
    "qwen-3.7-max": QWEN3_MAX_MODELS,
    "qwen 3.7 max": QWEN3_MAX_MODELS,
    "qwen3-7b-max": QWEN3_7B_MODELS,
    "qwen3-7-max": QWEN3_7B_MODELS,
    "qwen3.7b-max": QWEN3_7B_MODELS,
    "qwen3 7b max": QWEN3_7B_MODELS,
}
DEFAULT_OLLAMA_FALLBACK_MODELS = (
    QWEN3_7B_PROFILE,
    QWEN3_MAX_PROFILE,
    "qwen2.5:7b",
    "qwen2.5:3b",
    "qwen2.5-coder:latest",
    "qwen2.5-coder:3b",
    "qwen2.5-coder:1.5b",
    "llama3.2:3b",
    "llama3.2:1b",
    "phi3:mini",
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
    """Small Ollama-backed chat brain used by offline mode."""

    def __init__(
        self,
        backend: str = "auto",
        ollama_url: str = "http://127.0.0.1:11434",
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout_sec: float | None = None,
        num_predict: int | None = None,
        history_path: str | os.PathLike[str] | None = None,
        history_limit: int = 20,
        keep_alive: str | None = None,
    ) -> None:
        self.backend = backend
        self.ollama_url = ollama_url.rstrip("/")
        self.requested_model = _normalize_model_name(model or DEFAULT_OLLAMA_MODEL)
        self.model = self.requested_model
        self.timeout_sec = max(15.0, float(timeout_sec if timeout_sec is not None else os.getenv("IRIS_OLLAMA_TIMEOUT", "90")))
        # On capable machines the reply length ceiling can be raised so answers
        # are richer; the floor keeps replies snappy on modest hardware.
        num_predict_max = max(64, int(os.getenv("IRIS_OLLAMA_NUM_PREDICT_MAX", "512")))
        requested_predict = int(num_predict if num_predict is not None else os.getenv("IRIS_OLLAMA_NUM_PREDICT", "64"))
        self.num_predict = max(24, min(num_predict_max, requested_predict))
        # keep_alive controls how long Ollama keeps the model resident. "-1" or
        # a long duration (for example "30m") keeps big models hot between turns
        # so capable machines never pay the reload cost.
        self.keep_alive = (keep_alive if keep_alive is not None else os.getenv("IRIS_OLLAMA_KEEP_ALIVE", "30m")).strip() or "30m"
        self.available_models: set[str] = set()
        self.history_limit = max(2, int(history_limit))
        env_history = os.getenv("IRIS_BRAIN_HISTORY_FILE", "").strip()
        history_source = history_path if history_path is not None else (env_history or None)
        self.history_path: Path | None = Path(history_source).expanduser() if history_source else None
        self.history: List[Dict[str, str]] = self._load_history()
        self.status = "local fallback brain"
        self.use_ollama = backend in {"auto", "ollama"} and self._ollama_ready()

    def _load_history(self) -> List[Dict[str, str]]:
        if self.history_path is None or not self.history_path.exists():
            return []
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        restored: List[Dict[str, str]] = []
        for item in data:
            if isinstance(item, dict) and "role" in item and "content" in item:
                restored.append({"role": str(item["role"]), "content": str(item["content"])})
        return restored[-self.history_limit:]

    def _save_history(self) -> None:
        if self.history_path is None:
            return
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            self.history_path.write_text(json.dumps(self.history[-self.history_limit:], indent=2), encoding="utf-8")
        except OSError:
            pass

    def _ollama_ready(self) -> bool:
        try:
            response = httpx.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            response.raise_for_status()
            models = response.json().get("models", [])
            names = {str(item.get("name") or item.get("model") or "") for item in models if isinstance(item, dict)}
        except Exception as exc:
            self.status = f"Ollama unavailable at {self.ollama_url}: {exc.__class__.__name__}"
            return False
        self.available_models = names
        selected = self._first_available_model([self.requested_model, *DEFAULT_OLLAMA_FALLBACK_MODELS])
        if selected:
            self.model = selected
            self.status = f"local Ollama brain: {self.model}"
            return True
        tried = ", ".join(_expand_model_candidates(self.requested_model, include_alias=False) + list(DEFAULT_OLLAMA_FALLBACK_MODELS))
        self.status = f"Ollama is running, but no supported offline brain model is installed. Tried {tried}"
        return False

    def reply(self, user_text: str, context: str | None = None) -> Reply:
        """Generate one spoken reply and return its text plus face emotion."""
        user_text = user_text.strip()
        if not user_text:
            return Reply("", "neutral")
        if self.use_ollama:
            failures: list[str] = []
            for model in self._reply_models():
                self.model = model
                try:
                    reply = self._ollama_reply(user_text, context)
                    self.status = f"local Ollama brain: {self.model}"
                    return reply
                except Exception as exc:
                    failures.append(f"{model}: {_ollama_exception_message(exc)}")
            self.use_ollama = False
            self.status = f"Ollama brain failed: {'; '.join(failures[:3])}"
        return self._fallback_reply(context)

    def warmup(self) -> bool:
        """Preload the chosen model into Ollama so the first real reply is fast.

        Capable machines keep large models hot; this pays the load cost once at
        startup instead of on the user's first question. Safe to call in a
        background thread. Returns True if a model was loaded."""
        if not self.use_ollama:
            return False
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ok"}],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0, "num_predict": 1},
        }
        try:
            response = httpx.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_sec)
            response.raise_for_status()
        except Exception as exc:
            self.status = f"local Ollama brain: {self.model} (warmup deferred: {exc.__class__.__name__})"
            return False
        self.status = f"local Ollama brain: {self.model} (warm)"
        return True

    def _ollama_reply(self, user_text: str, context: str | None = None) -> Reply:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.history[-self.history_limit:])
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": user_text})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.55, "num_predict": self.num_predict},
        }
        response = httpx.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_sec)
        response.raise_for_status()
        raw = response.json().get("message", {}).get("content", "")
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": raw})
        # Keep a bounded sliding window so memory and context stay stable over long chats.
        if len(self.history) > self.history_limit:
            del self.history[:-self.history_limit]
        self._save_history()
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

    def _first_available_model(self, candidates: list[str]) -> str:
        for candidate in candidates:
            for expanded in _expand_model_candidates(candidate):
                resolved = _resolve_model_name(expanded, self.available_models)
                if resolved:
                    return resolved
        return ""

    def _reply_models(self) -> list[str]:
        candidates = [self.model, self.requested_model, *DEFAULT_OLLAMA_FALLBACK_MODELS]
        ordered: list[str] = []
        for candidate in candidates:
            for expanded in _expand_model_candidates(candidate):
                resolved = _resolve_model_name(expanded, self.available_models)
                if not resolved or resolved in ordered:
                    continue
                ordered.append(resolved)
        return ordered or [self.model]


def _normalize_model_name(model: str) -> str:
    normalized = " ".join((model or "").strip().split())
    return normalized or DEFAULT_OLLAMA_MODEL


def _expand_model_candidates(model: str, include_alias: bool = True) -> list[str]:
    normalized = _normalize_model_name(model)
    key = normalized.lower().replace("_", "-")
    compact_key = key.replace(" ", "")
    alias_models = MODEL_ALIASES.get(key) or MODEL_ALIASES.get(compact_key)
    if alias_models:
        candidates = list(alias_models)
        return ([normalized] if include_alias else []) + candidates
    if normalized == QWEN3_MAX_PROFILE:
        return ([normalized] if include_alias else []) + list(QWEN3_MAX_MODELS)
    if normalized == QWEN3_7B_PROFILE:
        return ([normalized] if include_alias else []) + list(QWEN3_7B_MODELS)
    return [normalized]


def _resolve_model_name(model: str, names: set[str]) -> str:
    if model in names:
        return model
    base = model.split(":", 1)[0]
    latest = f"{base}:latest"
    if latest in names:
        return latest
    for name in sorted(names):
        if name.startswith(f"{base}:"):
            return name
    return ""


def _extract_context_value(context: str | None, label: str) -> str:
    if not context:
        return ""
    match = re.search(rf"{re.escape(label)}:\s*(.*?)(?:\n|$)", context)
    return match.group(1).strip() if match else ""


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