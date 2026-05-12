from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class BodyCommand:
    name: str
    speed_scale: float
    confirmation: str
    emotion: str = "happy"
    targets: Optional[dict[str, float]] = None
    duration: float = 0.7


_COMMAND_PATTERNS = [
    (
        "thumbs_up",
        "Sure. I will give a thumbs up.",
        "excited",
        [
            re.compile(r"\bthumbs?\s+up\b"),
            re.compile(r"\bgive\s+(me\s+)?a\s+thumbs?\s+up\b"),
        ],
    ),
    (
        "wave",
        "Sure. I will wave.",
        "happy",
        [
            re.compile(r"\bwave\b"),
            re.compile(r"\bsay\s+hello\s+with\s+(your\s+)?hand\b"),
            re.compile(r"\bmove\s+your\s+hand\b"),
        ],
    ),
    (
        "salute",
        "Sure. I will salute.",
        "excited",
        [
            re.compile(r"\bsalutes?\b"),
            re.compile(r"\bsaluting\b"),
            re.compile(r"\bgive\s+(me\s+)?a\s+salute\b"),
        ],
    ),
    (
        "dance",
        "Sure. I will do a careful dance.",
        "excited",
        [
            re.compile(r"\bdance\b"),
            re.compile(r"\bdo\s+a\s+dance\b"),
            re.compile(r"\bshow\s+(me\s+)?a\s+dance\b"),
        ],
    ),
    (
        "walk_forward",
        "Carefully walking forward.",
        "thinking",
        [
            re.compile(r"\bwalk\s+forward\b"),
            re.compile(r"\bwalk\b(?!\s+(?:back(?:ward)?|autonomously|automatically|by\s+yourself|on\s+your\s+own)\b)"),
            re.compile(r"\btake\s+a\s+step\s+forward\b"),
            re.compile(r"\bmove\s+forward\b"),
        ],
    ),
    (
        "walk_backward",
        "Carefully walking backward.",
        "thinking",
        [
            re.compile(r"\bwalk\s+back(ward)?\b"),
            re.compile(r"\btake\s+a\s+step\s+back\b"),
            re.compile(r"\bmove\s+back(ward)?\b"),
        ],
    ),
    (
        "turn_left",
        "Carefully turning left.",
        "thinking",
        [
            re.compile(r"\bturn\s+left\b"),
            re.compile(r"\brotate\s+left\b"),
        ],
    ),
    (
        "turn_right",
        "Carefully turning right.",
        "thinking",
        [
            re.compile(r"\bturn\s+right\b"),
            re.compile(r"\brotate\s+right\b"),
        ],
    ),
    (
        "step_left",
        "Carefully stepping left.",
        "thinking",
        [
            re.compile(r"\bstep\s+left\b"),
            re.compile(r"\bmove\s+left\b"),
        ],
    ),
    (
        "step_right",
        "Carefully stepping right.",
        "thinking",
        [
            re.compile(r"\bstep\s+right\b"),
            re.compile(r"\bmove\s+right\b"),
        ],
    ),
    (
        "stand_balanced",
        "Standing balanced.",
        "neutral",
        [
            re.compile(r"\bstand\s+balanced\b"),
            re.compile(r"\bbalance\s+(yourself|your\s+body)\b"),
            re.compile(r"\bstand\s+still\b"),
            re.compile(r"\bstay\s+balanced\b"),
        ],
    ),
    (
        "stop_walk",
        "Stopping walking motion.",
        "neutral",
        [
            re.compile(r"\bstop\s+walking\b"),
            re.compile(r"\bstop\s+moving\b(?!\s+(?:by\s+yourself|on\s+your\s+own)\b)"),
            re.compile(r"\bfreeze\b"),
        ],
    ),
    (
        "stop_autonomous_motion",
        "Stopping autonomous motion.",
        "neutral",
        [
            re.compile(r"\bstop\s+autonomous\s+(motion|movement|walk|walking)\b"),
            re.compile(r"\bstop\s+automatic\s+(motion|movement|walk|walking)\b"),
            re.compile(r"\bstop\s+moving\s+(by\s+yourself|on\s+your\s+own)\b"),
        ],
    ),
    (
        "autonomous_whole_body",
        "Starting autonomous whole-body movement.",
        "thinking",
        [
            re.compile(r"\bautonomous\s+(whole\s+body|walking|walk)\b"),
            re.compile(r"\bmove\s+(your\s+)?whole\s+body\s+(automatically|autonomously)\b"),
            re.compile(r"\bwalk\s+(by\s+yourself|on\s+your\s+own|autonomously|automatically)\b"),
        ],
    ),
    (
        "autonomous_motion",
        "Starting autonomous movement.",
        "thinking",
        [
            re.compile(r"\bautonomous\s+(motion|movement)\b"),
            re.compile(r"\bautomatic\s+(motion|movement)\b"),
            re.compile(r"\bmove\s+(automatically|autonomously)\b"),
            re.compile(r"\bmove\s+(by\s+yourself|on\s+your\s+own)\b"),
        ],
    ),
    (
        "lift_both_arms",
        "Sure. I will lift both arms.",
        "excited",
        [
            re.compile(r"\blift\s+(your\s+)?both\s+(arms|hands)\b"),
            re.compile(r"\braise\s+(your\s+)?both\s+(arms|hands)\b"),
            re.compile(r"\bmove\s+(your\s+)?both\s+(arms|hands)\b"),
            re.compile(r"\bleft\s+(arm|hand)\b.*\bright\s+(arm|hand)\b"),
            re.compile(r"\bright\s+(arm|hand)\b.*\bleft\s+(arm|hand)\b"),
        ],
    ),
    (
        "lift_left_arm",
        "Sure. I will lift my left arm.",
        "excited",
        [
            re.compile(r"\blift\s+(your\s+)?left\s+arm\b"),
            re.compile(r"\blift\s+(your\s+)?left\s+hand\b"),
            re.compile(r"\braise\s+(your\s+)?left\s+arm\b"),
            re.compile(r"\braise\s+(your\s+)?left\s+hand\b"),
            re.compile(r"\bmove\s+(your\s+)?left\s+arm\b"),
            re.compile(r"\bmove\s+(your\s+)?left\s+hand\b"),
            re.compile(r"\bleft\s+arm\b"),
            re.compile(r"\bleft\s+hand\b"),
        ],
    ),
    (
        "lift_right_arm",
        "Sure. I will lift my right arm.",
        "excited",
        [
            re.compile(r"\blift\s+(your\s+)?right\s+arm\b"),
            re.compile(r"\blift\s+(your\s+)?right\s+hand\b"),
            re.compile(r"\braise\s+(your\s+)?right\s+arm\b"),
            re.compile(r"\braise\s+(your\s+)?right\s+hand\b"),
            re.compile(r"\bmove\s+(your\s+)?right\s+arm\b"),
            re.compile(r"\bmove\s+(your\s+)?right\s+hand\b"),
            re.compile(r"\bright\s+arm\b"),
            re.compile(r"\bright\s+hand\b"),
        ],
    ),
    (
        "nod",
        "Sure. I will nod my head.",
        "happy",
        [
            re.compile(r"\bnod\b"),
            re.compile(r"\bnod\s+your\s+head\b"),
            re.compile(r"\bsay\s+yes\s+with\s+your\s+head\b"),
            re.compile(r"\byes\s+gesture\b"),
        ],
    ),
    (
        "lift_left_foot",
        "Carefully lifting my left foot.",
        "thinking",
        [
            re.compile(r"\blift\s+(your\s+)?left\s+foot\b"),
            re.compile(r"\blift\s+(your\s+)?left\s+leg\b"),
            re.compile(r"\braise\s+(your\s+)?left\s+foot\b"),
            re.compile(r"\braise\s+(your\s+)?left\s+leg\b"),
            re.compile(r"\bmove\s+(your\s+)?left\s+foot\b"),
            re.compile(r"\bmove\s+(your\s+)?left\s+leg\b"),
            re.compile(r"\bleft\s+foot\b"),
            re.compile(r"\bleft\s+leg\b"),
        ],
    ),
    (
        "lift_right_foot",
        "Carefully lifting my right foot.",
        "thinking",
        [
            re.compile(r"\blift\s+(your\s+)?right\s+foot\b"),
            re.compile(r"\blift\s+(your\s+)?right\s+leg\b"),
            re.compile(r"\braise\s+(your\s+)?right\s+foot\b"),
            re.compile(r"\braise\s+(your\s+)?right\s+leg\b"),
            re.compile(r"\bmove\s+(your\s+)?right\s+foot\b"),
            re.compile(r"\bmove\s+(your\s+)?right\s+leg\b"),
            re.compile(r"\bright\s+foot\b"),
            re.compile(r"\bright\s+leg\b"),
        ],
    ),
    (
        "idle",
        "Okay. I will relax my body.",
        "neutral",
        [
            re.compile(r"\bgo\s+idle\b"),
            re.compile(r"\brest\s+position\b"),
            re.compile(r"\brelax\s+(your\s+)?body\b"),
            re.compile(r"\bstop\s+moving\b"),
            re.compile(r"\bbe\s+still\b"),
        ],
    ),
]


def detect_body_command(text: str, moves_dir: str | Path | None = None, capabilities_file: str | Path | None = None) -> Optional[BodyCommand]:
    normalized = _normalize_command_text(text)
    if not normalized:
        return None
    speed_scale = _speed_scale(normalized)

    pose = _match_direct_joint_pose(normalized, capabilities_file)
    if pose is not None:
        label, targets = pose
        return BodyCommand(
            name="pose",
            speed_scale=speed_scale,
            confirmation=f"Carefully moving {label}.",
            emotion="thinking",
            targets=targets,
            duration=0.8 / max(0.2, speed_scale),
        )

    for name, confirmation, emotion, patterns in _COMMAND_PATTERNS:
        if any(pattern.search(normalized) for pattern in patterns):
            return BodyCommand(name=name, speed_scale=speed_scale, confirmation=confirmation, emotion=emotion)

    move_name = _match_recorded_move(normalized, moves_dir)
    if move_name is not None:
        return BodyCommand(
            name=move_name,
            speed_scale=speed_scale,
            confirmation=f"Playing recorded move {move_name.replace('_', ' ')}.",
            emotion="excited",
        )

    pose = _match_body_part_pose(normalized, capabilities_file)
    if pose is not None:
        label, targets = pose
        return BodyCommand(
            name="pose",
            speed_scale=speed_scale,
            confirmation=f"Carefully moving {label}.",
            emotion="thinking",
            targets=targets,
            duration=0.8 / max(0.2, speed_scale),
        )
    return None


def _normalize_command_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").lower()).strip()
    replacements = {
        "left league": "left leg",
        "right league": "right leg",
        "left lead": "left leg",
        "right lead": "right leg",
    }
    for old, new in replacements.items():
        normalized = re.sub(rf"\b{re.escape(old)}\b", new, normalized)
    return normalized


def _speed_scale(text: str) -> float:
    if re.search(r"\b(slow|slowly|gentle|gently|careful|carefully)\b", text):
        return 0.65
    if re.search(r"\b(fast|quick|quickly|excited|big)\b", text):
        return 1.35
    return 1.0


BUILT_IN_GESTURES = (
    "wave",
    "nod",
    "thumbs_up",
    "salute",
    "dance",
    "walk_forward",
    "walk_backward",
    "turn_left",
    "turn_right",
    "step_left",
    "step_right",
    "stand_balanced",
    "stop_walk",
    "lift_both_arms",
    "lift_left_arm",
    "lift_right_arm",
    "lift_left_foot",
    "lift_right_foot",
    "idle",
)

_CAPABILITY_CACHE: dict[str, dict[str, Any]] = {}


def available_move_names(moves_dir: str | Path | None = None) -> tuple[str, ...]:
    directory = Path(moves_dir).expanduser() if moves_dir else _default_moves_dir()
    names: set[str] = set()
    if directory.exists():
        for path in directory.glob("*.json"):
            if _safe_move_name(path.stem) == path.stem:
                names.add(path.stem)
    if names:
        return tuple(sorted(names))
    return BUILT_IN_GESTURES


def _match_recorded_move(normalized: str, moves_dir: str | Path | None) -> Optional[str]:
    moves = available_move_names(moves_dir)
    explicit = bool(re.search(r"\b(play|run|perform|do|start)\b", normalized)) or bool(
        re.search(r"\b(recorded\s+)?(move|motion|gesture|sequence)\b", normalized)
    )
    for name in sorted(moves, key=len, reverse=True):
        aliases = {name.replace("_", " "), name.replace("-", " "), name}
        for alias in sorted(aliases, key=len, reverse=True):
            alias = re.sub(r"\s+", " ", alias.lower()).strip()
            if not alias:
                continue
            if normalized == alias or (explicit and re.search(rf"\b{re.escape(alias)}\b", normalized)):
                return name
    return None


def _match_direct_joint_pose(normalized: str, capabilities_file: str | Path | None) -> Optional[tuple[str, dict[str, float]]]:
    capabilities = _load_capabilities(capabilities_file)
    joints = capabilities.get("joints", {}) if isinstance(capabilities, dict) else {}
    if not isinstance(joints, dict):
        return None
    value_match = re.search(r"\b(?:to|at)\s+(-?\d+(?:\.\d+)?)\s*(degrees?|deg|radians?|rad)?\b", normalized)
    if value_match is None:
        return None
    prefix = normalized[: value_match.start()]
    value = float(value_match.group(1))
    unit = (value_match.group(2) or "rad").lower()
    if unit.startswith("deg") or unit.startswith("degree"):
        value = math.radians(value)
    for joint, aliases in _iter_joint_aliases(joints):
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", prefix):
                return alias, _clamp_targets({joint: value}, capabilities)
    return None


def _match_body_part_pose(normalized: str, capabilities_file: str | Path | None) -> Optional[tuple[str, dict[str, float]]]:
    capabilities = _load_capabilities(capabilities_file)
    if not capabilities:
        return None
    verbs = [str(item).lower() for item in capabilities.get("movement_verbs", [])]
    if verbs and not any(re.search(rf"\b{re.escape(verb)}\b", normalized) for verb in verbs):
        return None
    body_parts = capabilities.get("body_parts", {})
    direction_aliases = capabilities.get("direction_aliases", {})
    if not isinstance(body_parts, dict) or not isinstance(direction_aliases, dict):
        return None
    part = _find_body_part(normalized, body_parts)
    if part is None:
        return None
    part_key, part_alias, part_spec = part
    directions = part_spec.get("directions", {}) if isinstance(part_spec, dict) else {}
    if not isinstance(directions, dict):
        return None
    direction = _find_direction(normalized, direction_aliases, set(directions.keys()))
    if direction is None or direction not in directions:
        return None
    raw_targets = directions.get(direction, {})
    if not isinstance(raw_targets, dict):
        return None
    targets = _clamp_targets({str(name): float(value) for name, value in raw_targets.items()}, capabilities)
    if not targets:
        return None
    return f"{part_alias or part_key.replace('_', ' ')} {direction}", targets


def _find_body_part(normalized: str, body_parts: dict[str, Any]) -> Optional[tuple[str, str, dict[str, Any]]]:
    matches: list[tuple[int, str, str, dict[str, Any]]] = []
    for key, spec in body_parts.items():
        if not isinstance(spec, dict):
            continue
        aliases = [str(key).replace("_", " ")]
        aliases.extend(str(item).lower() for item in spec.get("aliases", []))
        for alias in aliases:
            alias = re.sub(r"\s+", " ", alias).strip()
            if alias and re.search(rf"\b{re.escape(alias)}\b", normalized):
                matches.append((len(alias), str(key), alias, spec))
    if not matches:
        return None
    _, key, alias, spec = max(matches, key=lambda item: item[0])
    return key, alias, spec


def _find_direction(normalized: str, direction_aliases: dict[str, Any], allowed: Optional[set[str]] = None) -> Optional[str]:
    matches: list[tuple[int, str]] = []
    for direction, aliases in direction_aliases.items():
        if allowed is not None and str(direction) not in allowed:
            continue
        values = [str(direction).lower()]
        if isinstance(aliases, list):
            values.extend(str(item).lower() for item in aliases)
        for alias in values:
            alias = re.sub(r"\s+", " ", alias).strip()
            if alias and re.search(rf"\b{re.escape(alias)}\b", normalized):
                matches.append((len(alias), str(direction)))
    if not matches:
        return None
    return max(matches, key=lambda item: item[0])[1]


def _iter_joint_aliases(joints: dict[str, Any]) -> Iterable[tuple[str, list[str]]]:
    for joint, spec in joints.items():
        aliases = [str(joint).lower(), str(joint).replace("_", " ").lower()]
        if isinstance(spec, dict):
            aliases.extend(str(item).lower() for item in spec.get("aliases", []))
        yield str(joint), sorted(set(alias.strip() for alias in aliases if alias.strip()), key=len, reverse=True)


def _clamp_targets(targets: dict[str, float], capabilities: dict[str, Any]) -> dict[str, float]:
    joints = capabilities.get("joints", {}) if isinstance(capabilities, dict) else {}
    clipped: dict[str, float] = {}
    for joint, value in targets.items():
        spec = joints.get(joint, {}) if isinstance(joints, dict) else {}
        lower = float(spec.get("min", -1.6)) if isinstance(spec, dict) else -1.6
        upper = float(spec.get("max", 1.6)) if isinstance(spec, dict) else 1.6
        clipped[joint] = max(lower, min(upper, float(value)))
    return clipped


def _load_capabilities(capabilities_file: str | Path | None = None) -> dict[str, Any]:
    path = Path(capabilities_file).expanduser() if capabilities_file else _default_capabilities_file()
    key = str(path)
    if key in _CAPABILITY_CACHE:
        return _CAPABILITY_CACHE[key]
    if not path.exists():
        _CAPABILITY_CACHE[key] = {}
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    _CAPABILITY_CACHE[key] = payload if isinstance(payload, dict) else {}
    return _CAPABILITY_CACHE[key]


def _safe_move_name(name: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "").strip()).strip("_")
    return value.lower()


def _default_moves_dir() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory("iris_motion")) / "moves"
    except Exception:
        return Path(__file__).resolve().parents[2] / "iris_motion" / "moves"


def _default_capabilities_file() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory("iris_motion")) / "config" / "body_capabilities.json"
    except Exception:
        return Path(__file__).resolve().parents[2] / "iris_motion" / "config" / "body_capabilities.json"
