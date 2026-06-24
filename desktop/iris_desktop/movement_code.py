"""Local LLM movement-code planner with a narrow safety validator.

When a user asks for a movement that is not a known command, this module can ask
Ollama for tiny Python snippets using only the ``motion`` object. The AST parser
below rejects imports, loops, arbitrary calls, autonomous motion, and unknown
joints before anything can reach the body controller.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx

from iris_desktop.body import BodyController, SPINE_DEPENDENT_GESTURES, available_move_names, detect_body_command
from iris_desktop.brain import DEFAULT_OLLAMA_FALLBACK_MODELS, DEFAULT_OLLAMA_MODEL, _expand_model_candidates, _resolve_model_name


ALLOWED_METHODS = {"play_gesture", "play_pose", "create_move", "wait"}
MOVEMENT_HINT = re.compile(
    r"\b(move|motion|gesture|pose|salute|wave|nod|clap|point|raise|lift|lower|bend|straighten|arm|hand|leg|foot|knee|elbow|shoulder|head|body)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MotionCodeResult:
    """Outcome passed back to the app after generated motion code is handled."""

    code: str
    executed: bool
    action: str
    spoken_reply: str
    prompt_context: str
    emotion: str = "thinking"


@dataclass(frozen=True)
class MotionAction:
    """Validated single motion operation parsed from LLM-produced Python."""

    method: str
    gesture: str = ""
    description: str = ""
    mood: str = "curious"
    speed_scale: float = 1.0
    targets: dict[str, float] | None = None
    duration: float = 0.7
    seconds: float = 0.0


class MotionCodePlanner:
    """Generate and validate tiny movement snippets for unsupported requests."""

    def __init__(
        self,
        enabled: bool,
        body: BodyController,
        moves_dir: str | Path | None,
        capabilities_file: str | Path | None,
        ollama_url: str,
        model: str = "qwen2.5-coder:latest",
        timeout_sec: float = 25.0,
        show_code: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self.body = body
        self.moves_dir = moves_dir
        self.capabilities_file = Path(capabilities_file).expanduser() if capabilities_file else None
        self.ollama_url = (ollama_url or "http://127.0.0.1:11434").rstrip("/")
        self.requested_model = model or "qwen2.5-coder:latest"
        self.timeout_sec = max(5.0, float(timeout_sec or 25.0))
        self.show_code = bool(show_code)
        self.status = "movement code disabled" if not self.enabled else "movement code ready"
        self._last_result: MotionCodeResult | None = None
        self._models_cache: tuple[float, list[str]] | None = None

    def handle(self, text: str) -> MotionCodeResult | None:
        """Return a movement-code result only when text is a new movement request."""
        self._last_result = None
        if not self.enabled or not self.body.enabled or not _looks_like_movement_request(text):
            return None
        if self._known_command_exists(text):
            return None
        code, model = self._generate_code(text)
        if not code:
            return self._store_result(
                MotionCodeResult(
                    code="pass",
                    executed=False,
                    action="unplanned",
                    spoken_reply="I could not safely write movement code for that yet.",
                    prompt_context="The local movement code planner could not produce safe Python movement commands.",
                    emotion="thinking",
                )
            )
        try:
            actions = _parse_motion_code(code, self._available_moves(), self._capabilities())
        except ValueError as exc:
            return self._store_result(
                MotionCodeResult(
                    code=code,
                    executed=False,
                    action="rejected",
                    spoken_reply="I wrote movement code, but I blocked it because it was not safe for the robot body.",
                    prompt_context=f"Generated movement code was rejected by the local safety validator: {exc}.",
                    emotion="thinking",
                )
            )
        if not actions:
            return self._store_result(
                MotionCodeResult(
                    code="pass",
                    executed=False,
                    action="unsupported",
                    spoken_reply="I could not find a safe movement command for that body request.",
                    prompt_context="The local movement code planner returned pass because no safe body movement was available.",
                    emotion="thinking",
                )
            )
        executed = False
        started = False
        labels: list[str] = []
        for action in actions:
            moved, label = self._run_action(action)
            labels.append(label)
            if moved:
                started = True
                executed = self.body.wait_for_current_motion(_movement_confirmation_timeout()) or executed
        action_text = ", ".join(label for label in labels if label) or "movement code"
        if executed:
            spoken = f"I wrote safe movement code and confirmed {action_text} on the robot encoders."
            prompt = f"LOCAL MOVEMENT CODE ran through the safe validator using {model}:\n{code}\nStatus: encoder confirmation succeeded. {self.body.status}"
            emotion = "excited"
        elif started:
            spoken = f"I wrote movement code, but I do not have robot encoder confirmation: {self.body.status}."
            prompt = f"LOCAL MOVEMENT CODE was safe but the robot did not confirm movement on its encoders: {self.body.status}. Code:\n{code}"
            emotion = "thinking"
        else:
            spoken = f"I wrote movement code, but {self.body.status}."
            prompt = f"LOCAL MOVEMENT CODE was safe but did not start: {self.body.status}. Code:\n{code}"
            emotion = "thinking"
        return self._store_result(MotionCodeResult(code=code, executed=executed, action=action_text, spoken_reply=spoken, prompt_context=prompt, emotion=emotion))

    def consume_last_result(self) -> MotionCodeResult | None:
        result = self._last_result
        self._last_result = None
        return result

    def _store_result(self, result: MotionCodeResult) -> MotionCodeResult:
        self._last_result = result
        if self.show_code and result.code:
            print("Iris movement code:")
            print(result.code)
        return result

    def _known_command_exists(self, text: str) -> bool:
        try:
            return detect_body_command(text, self.moves_dir, self.capabilities_file, self._available_moves()) is not None
        except Exception:
            return False

    def _available_moves(self) -> tuple[str, ...]:
        try:
            moves = self.body.available_moves()
        except Exception:
            moves = ()
        available = moves or available_move_names(self.moves_dir)
        return tuple(name for name in available if name not in SPINE_DEPENDENT_GESTURES)

    def _capabilities(self) -> dict[str, Any]:
        if self.capabilities_file is None or not self.capabilities_file.exists():
            return {}
        try:
            payload = json.loads(self.capabilities_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def _generate_code(self, text: str) -> tuple[str, str]:
        models = self._candidate_models()
        if not models:
            self.status = "movement code unavailable because Ollama has no supported model installed"
            return "", ""
        prompt = _motion_code_prompt(text, self._available_moves(), self._capabilities())
        messages = [
            {"role": "system", "content": _motion_code_system_prompt()},
            {"role": "user", "content": prompt},
        ]
        failures: list[str] = []
        for model in models:
            try:
                response = httpx.post(
                    f"{self.ollama_url}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "options": {"temperature": 0.05, "num_predict": 220},
                    },
                    timeout=self.timeout_sec,
                )
                response.raise_for_status()
                raw = str(response.json().get("message", {}).get("content", ""))
                code = _extract_python_code(raw)
                if code:
                    self.status = f"movement code model: {model}"
                    return code, model
            except Exception as exc:
                failures.append(f"{model}: {_short_error(exc)}")
        self.status = f"movement code generation failed: {'; '.join(failures[:2])}"
        return "", ""

    def _candidate_models(self) -> list[str]:
        cached = self._models_cache
        if cached is not None and (time.monotonic() - cached[0]) < 30.0:
            return list(cached[1])
        try:
            response = httpx.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            response.raise_for_status()
            payload = response.json()
        except Exception:
            return []
        models = payload.get("models", []) if isinstance(payload, dict) else []
        names = {str(item.get("name") or item.get("model") or "") for item in models if isinstance(item, dict)}
        candidates = [
            self.requested_model,
            "qwen2.5-coder:latest",
            "qwen2.5-coder:3b",
            "qwen2.5-coder:1.5b",
            DEFAULT_OLLAMA_MODEL,
            *DEFAULT_OLLAMA_FALLBACK_MODELS,
        ]
        ordered: list[str] = []
        for candidate in candidates:
            for expanded in _expand_model_candidates(candidate):
                resolved = _resolve_model_name(expanded, names)
                if resolved and resolved not in ordered:
                    ordered.append(resolved)
        self._models_cache = (time.monotonic(), list(ordered))
        return ordered

    def _run_action(self, action: MotionAction) -> tuple[bool, str]:
        if action.method == "play_gesture":
            return self.body.play_gesture(action.gesture, action.speed_scale), action.gesture.replace("_", " ")
        if action.method == "play_pose":
            assert action.targets is not None
            return self.body.play_pose(action.targets, action.duration), "a joint pose"
        if action.method == "create_move":
            return self.body.create_move(action.description, action.mood), action.description or "a new safe move"
        if action.method == "wait":
            time.sleep(action.seconds)
            return False, "a short pause"
        return False, action.method


def _movement_confirmation_timeout() -> float:
    try:
        return max(0.5, float(os.getenv("IRIS_BODY_CONFIRM_TIMEOUT", "20")))
    except ValueError:
        return 20.0


def _looks_like_movement_request(text: str) -> bool:
    return bool(MOVEMENT_HINT.search(text or ""))


def _motion_code_system_prompt() -> str:
    return (
        "You write Python movement commands for Iris's local robot body controller. "
        "Return only Python code, no markdown and no explanation. "
        "Use only this object: motion. Allowed calls are motion.play_gesture(name, speed_scale=1.0), "
        "motion.play_pose({joint: radians}, duration=0.7), motion.create_move(description, mood='curious'), and motion.wait(seconds). "
        "Do not import, assign variables, define functions, loop, access files, call builtins, or use any object except motion. "
        "Prefer motion.create_move for a safe new upper-body gesture when no recorded gesture fits. "
        "Never create autonomous motion, walking, spinning, balancing, torso motion, or unsupported balance-risk leg motions. "
        "If the user is not asking for a safe physical movement, return pass."
    )


def _motion_code_prompt(text: str, moves: Iterable[str], capabilities: dict[str, Any]) -> str:
    move_list = ", ".join(sorted(set(moves))) or "none"
    joints = capabilities.get("joints", {}) if isinstance(capabilities, dict) else {}
    joint_names = ", ".join(sorted(str(name) for name in joints.keys())) if isinstance(joints, dict) else ""
    return (
        f"User request: {text}\n"
        f"Recorded/supported gestures: {move_list}\n"
        f"Allowed joint names for play_pose: {joint_names or 'none'}\n"
        "Use radians for joint values. Keep durations between 0.05 and 3.0 seconds. "
        "Prefer a recorded gesture when one matches the request. For a new gesture that is not already recorded, use motion.create_move with a short description and mood. For new poses, use only listed joint names. "
        "Write at most five Python statements."
    )


def _extract_python_code(raw: str) -> str:
    text = (raw or "").strip()
    fence = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith(("Here", "Sure", "I ")):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def _parse_motion_code(code: str, moves: Iterable[str], capabilities: dict[str, Any]) -> list[MotionAction]:
    """Parse only straight-line ``motion.method(...)`` calls from generated code."""
    try:
        tree = ast.parse(code or "pass", mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"invalid Python syntax: {exc.msg}") from exc
    actions: list[MotionAction] = []
    for statement in tree.body:
        if isinstance(statement, ast.Pass):
            continue
        # Validate one AST statement and turn it into a safe motion action.
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            raise ValueError("only direct motion method calls are allowed")
        actions.append(_parse_call(statement.value, moves, capabilities))
    if len(actions) > 5:
        raise ValueError("too many motion commands")
    return actions


def _parse_call(call: ast.Call, moves: Iterable[str], capabilities: dict[str, Any]) -> MotionAction:
    """Validate one AST call and turn it into a safe motion action."""
    if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name) or call.func.value.id != "motion":
        raise ValueError("calls must use the motion object")
    method = call.func.attr
    if method not in ALLOWED_METHODS:
        raise ValueError(f"motion.{method} is not allowed")
    if method == "play_gesture":
        _validate_call_shape(call, max_args=2, allowed_keywords={"speed_scale"})
        gesture = _literal_arg(call, 0, "")
        if not isinstance(gesture, str):
            raise ValueError("play_gesture needs a string gesture name")
        gesture = _resolve_move_name(gesture, moves)
        speed_scale = _number_arg(call, "speed_scale", 1, 1.0, 0.2, 2.0)
        return MotionAction(method="play_gesture", gesture=gesture, speed_scale=speed_scale)
    if method == "play_pose":
        _validate_call_shape(call, max_args=2, allowed_keywords={"duration"})
        targets = _literal_arg(call, 0, {})
        # Keep generated poses inside known joints, joint limits, and motor safety.
        if not isinstance(targets, dict):
            raise ValueError("play_pose needs a dictionary of joint targets")
        duration = _number_arg(call, "duration", 1, 0.7, 0.05, 3.0)
        return MotionAction(method="play_pose", targets=_validate_targets(targets, capabilities), duration=duration)
    if method == "create_move":
        _validate_call_shape(call, max_args=2, allowed_keywords={"mood"})
        description = _literal_arg(call, 0, "")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("create_move needs a short string description")
        mood = _literal_keyword(call, "mood", "curious")
        if not isinstance(mood, str):
            raise ValueError("create_move mood must be a string")
        return MotionAction(method="create_move", description=description.strip(), mood=str(mood).strip().lower() or "curious")
    _validate_call_shape(call, max_args=1, allowed_keywords={"seconds"})
    seconds = _number_arg(call, "seconds", 0, 0.2, 0.0, 1.5)
    return MotionAction(method="wait", seconds=seconds)


def _validate_call_shape(call: ast.Call, max_args: int, allowed_keywords: set[str]) -> None:
    if len(call.args) > max_args:
        raise ValueError("too many positional arguments")
    for keyword in call.keywords:
        if keyword.arg is None or keyword.arg not in allowed_keywords:
            raise ValueError(f"unsupported keyword argument: {keyword.arg}")


def _literal_arg(call: ast.Call, index: int, default: Any) -> Any:
    if len(call.args) <= index:
        return default
    return _literal(call.args[index])


def _literal_keyword(call: ast.Call, name: str, default: Any) -> Any:
    for keyword in call.keywords:
        if keyword.arg == name:
            return _literal(keyword.value)
    return default


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception as exc:
        raise ValueError("only literal values are allowed in motion code") from exc


def _number_arg(call: ast.Call, keyword: str, position: int, default: float, lower: float, upper: float) -> float:
    value = _literal_keyword(call, keyword, None)
    if value is None:
        value = _literal_arg(call, position, default)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{keyword} must be numeric") from exc
    return max(lower, min(upper, number))


def _resolve_move_name(value: str, moves: Iterable[str]) -> str:
    requested = _safe_name(value)
    move_map = {_safe_name(move): str(move) for move in moves}
    if requested in move_map:
        return move_map[requested]
    raise ValueError(f"unsupported gesture: {value}")


def _validate_targets(raw_targets: dict[Any, Any], capabilities: dict[str, Any]) -> dict[str, float]:
    """Keep generated poses inside known joints, joint limits, and motor safety."""
    joints = capabilities.get("joints", {}) if isinstance(capabilities, dict) else {}
    if not isinstance(joints, dict) or not joints:
        raise ValueError("joint capabilities are unavailable")
    targets: dict[str, float] = {}
    for raw_name, raw_value in raw_targets.items():
        name = str(raw_name)
        if name not in joints:
            raise ValueError(f"unknown joint: {name}")
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"target for {name} is not numeric") from exc
        spec = joints.get(name, {})
        lower = float(spec.get("min", -1.6)) if isinstance(spec, dict) else -1.6
        upper = float(spec.get("max", 1.6)) if isinstance(spec, dict) else 1.6
        targets[name] = max(lower, min(upper, value))
    if not targets:
        raise ValueError("play_pose has no valid joint targets")
    return targets


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value or "").strip()).strip("_").lower()


def _short_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            payload = exc.response.json()
        except ValueError:
            detail = exc.response.text.strip().replace("\n", " ")
        else:
            detail = str(payload.get("error") or "").strip() if isinstance(payload, dict) else ""
        return f"HTTP {exc.response.status_code}{': ' + detail if detail else ''}"
    return str(exc).replace("\n", " ").strip() or exc.__class__.__name__