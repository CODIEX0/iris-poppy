"""Shared motion and thermal safety constants for the Poppy body controller."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any


THERMAL_NORMAL_MAX_C = 50.0
THERMAL_WARM_MAX_C = 59.0
THERMAL_HOT_MAX_C = 64.0
THERMAL_CRITICAL_C = 65.0
THERMAL_RECOVER_C = 55.0

MONITOR_INTERVAL_SEC = 2.5
POSTURE_DRIFT_THRESHOLD_DEG = 5.0
HIGH_LOAD_THRESHOLD = 70.0
HIGH_CURRENT_THRESHOLD = 250.0
GLOBAL_MAX_SPEED_DPS = 120.0
GLOBAL_MAX_TORQUE_PCT = 40.0
GENERATED_MOVE_QUARANTINE_SCALE = 0.5

SAFE_CHILD_SPEED_SCALE = 0.8
IDLE_MICRO_MOTION_INTERVAL_SEC = 10.0

# Motors that are physically damaged and must never be commanded. Poppy's spine
# (abdomen + bust) motors are disabled by default because the trunk is damaged;
# override with the IRIS_DISABLED_MOTORS env var (comma-separated motor names).
DEFAULT_DISABLED_MOTORS = ("abs_z", "abs_y", "abs_x", "bust_y", "bust_x")


def disabled_motors() -> frozenset[str]:
    """Return the set of damaged motors that must never receive a goal."""
    raw = os.getenv("IRIS_DISABLED_MOTORS")
    if raw is None:
        return frozenset(DEFAULT_DISABLED_MOTORS)
    names = {part.strip() for part in raw.split(",") if part.strip()}
    return frozenset(names)


MOOD_STYLE = {
    "happy": {"amplitude": 1.0, "speed": 1.0},
    "curious": {"amplitude": 0.8, "speed": 0.85},
    "calm": {"amplitude": 0.55, "speed": 0.7},
    "excited": {"amplitude": 1.15, "speed": 1.15},
    "tired": {"amplitude": 0.4, "speed": 0.55},
}

SAFE_IDLE_PATTERN = (
    {"head_z": 7.0},
    {"head_z": -7.0},
    {"head_y": -4.0},
    {"head_y": 3.0},
    {},
)


def load_capabilities(path: str | Path) -> dict[str, Any]:
    file_path = Path(path).expanduser()
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def joint_limits_degrees(capabilities: dict[str, Any]) -> dict[str, tuple[float, float]]:
    joints = capabilities.get("joints", {}) if isinstance(capabilities, dict) else {}
    limits: dict[str, tuple[float, float]] = {}
    if not isinstance(joints, dict):
        return limits
    for name, spec in joints.items():
        if not isinstance(spec, dict):
            continue
        lower = math.degrees(float(spec.get("min", -1.6)))
        upper = math.degrees(float(spec.get("max", 1.6)))
        limits[str(name)] = (lower, upper)
    return limits


def default_rest_pose_degrees(capabilities: dict[str, Any]) -> dict[str, float]:
    body_parts = capabilities.get("body_parts", {}) if isinstance(capabilities, dict) else {}
    rest: dict[str, float] = {}
    if not isinstance(body_parts, dict):
        return rest
    for _part_name, part_spec in body_parts.items():
        if not isinstance(part_spec, dict):
            continue
        directions = part_spec.get("directions", {})
        if not isinstance(directions, dict):
            continue
        preferred = None
        for key in ("center", "down", "straight", "close"):
            candidate = directions.get(key)
            if isinstance(candidate, dict):
                preferred = candidate
                break
        if preferred is None:
            continue
        for motor, value in preferred.items():
            rest[str(motor)] = math.degrees(float(value))
    return rest
