from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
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


class BodyController:
    enabled = False
    status = "body control is disabled"

    def play_command(self, command: BodyCommand) -> bool:
        return False

    def play_gesture(self, name: str, speed_scale: float = 1.0) -> bool:
        return False

    def play_pose(self, targets: dict[str, float], duration: float = 0.7) -> bool:
        return False

    def start_autonomy(self, whole_body: bool = False) -> bool:
        return False

    def stop_autonomy(self) -> bool:
        return False

    def available_moves(self) -> tuple[str, ...]:
        return ()

    def close(self) -> None:
        return


class NullBodyController(BodyController):
    def __init__(self, status: str = "body control is disabled") -> None:
        self.status = status


class ReconnectingRestPoppyBodyController(BodyController):
    enabled = True

    def __init__(
        self,
        base_url: str,
        moves_dir: Path,
        capabilities_file: Path,
        timeout_sec: float = 2.0,
        command_rate_hz: float = 12.0,
        torque_limit_pct: float = 40.0,
        release_on_close: bool = True,
        initial_error: str = "",
    ) -> None:
        self.requested_base_url = base_url
        self.moves_dir = moves_dir
        self.capabilities_file = capabilities_file
        self.timeout_sec = max(0.2, float(timeout_sec))
        self.command_rate_hz = float(command_rate_hz)
        self.torque_limit_pct = float(torque_limit_pct)
        self.release_on_close = bool(release_on_close)
        self._controller: Optional[RestPoppyBodyController] = None
        self._play_lock = threading.Lock()
        self._active_thread: Optional[threading.Thread] = None
        self._connect_thread: Optional[threading.Thread] = None
        self._autonomy_stop = threading.Event()
        detail = f": {initial_error}" if initial_error else ""
        self.status = f"Poppy REST body will reconnect on the next movement command{detail}"

    @property
    def base_url(self) -> str:
        if self._controller is not None:
            return self._controller.base_url
        return _normalize_base_url(self.requested_base_url)

    def available_moves(self) -> tuple[str, ...]:
        return available_move_names(self.moves_dir)

    def play_command(self, command: BodyCommand) -> bool:
        if command.name == "autonomous_motion":
            return self.start_autonomy(False)
        if command.name == "autonomous_whole_body":
            return self.start_autonomy(True)
        if command.name == "stop_autonomous_motion":
            return self.stop_autonomy()
        if command.name in {"idle", "stop_walk", "stop_autonomous_motion"}:
            self.stop_autonomy()
        if command.targets:
            return self.play_pose(command.targets, command.duration)
        return self.play_gesture(command.name, command.speed_scale)

    def start_autonomy(self, whole_body: bool = False) -> bool:
        if self._active_thread is not None and self._active_thread.is_alive():
            if not self._autonomy_stop.is_set():
                self.status = "autonomous body motion is already running"
                return True
            self.status = "Poppy body is still finishing the previous move"
            return False
        self._autonomy_stop.clear()
        mode = "whole body" if whole_body else "safe upper body"
        self.status = f"Poppy REST body starting autonomous {mode} motion"
        thread = threading.Thread(target=self._autonomy_thread, args=(whole_body,), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def stop_autonomy(self) -> bool:
        self._autonomy_stop.set()
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "stopping autonomous body motion"
            return True
        return True

    def play_pose(self, targets: dict[str, float], duration: float = 0.7) -> bool:
        if not targets:
            self.status = "body pose has no joint targets"
            return False
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        self.status = "Poppy REST body reconnecting to run a joint pose"
        thread = threading.Thread(target=self._play_pose_thread, args=(targets, duration), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def play_gesture(self, name: str, speed_scale: float = 1.0) -> bool:
        if name == "autonomous_motion":
            return self.start_autonomy(False)
        if name == "autonomous_whole_body":
            return self.start_autonomy(True)
        if name == "stop_autonomous_motion":
            return self.stop_autonomy()
        move_path = self.moves_dir / f"{_safe_move_name(name)}.json"
        if not move_path.exists():
            self.status = f"body move not found: {move_path}"
            return False
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        self.status = f"Poppy REST body reconnecting to run {name}"
        thread = threading.Thread(target=self._play_gesture_thread, args=(name, speed_scale), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def start_connect(self) -> None:
        if self._controller is not None:
            return
        if self._connect_thread is not None and self._connect_thread.is_alive():
            return
        self.status = f"Poppy REST body connecting in the background at {self.base_url}"
        thread = threading.Thread(target=self._connect_in_background, daemon=True)
        self._connect_thread = thread
        thread.start()

    def close(self) -> None:
        self._autonomy_stop.set()
        if self._active_thread is not None and self._active_thread.is_alive():
            self._active_thread.join(timeout=1.0)
        if self._connect_thread is not None and self._connect_thread.is_alive():
            self._connect_thread.join(timeout=1.0)
        if self._controller is not None:
            self._controller.close()

    def _connect_in_background(self) -> None:
        try:
            with self._play_lock:
                if self._controller is None:
                    self._connect()
        except Exception as exc:
            self.status = f"Poppy REST body unavailable: {exc}"
            print(f"Iris body: {self.status}")

    def _play_gesture_thread(self, name: str, speed_scale: float) -> None:
        try:
            with self._play_lock:
                controller = self._controller or self._connect()
                controller._play_gesture(name, speed_scale)
                controller.status = f"Poppy REST body connected at {controller.base_url}"
                self.status = controller.status
        except Exception as exc:
            self.status = f"Poppy REST body unavailable: {exc}"
            print(f"Iris body: {self.status}")

    def _play_pose_thread(self, targets: dict[str, float], duration: float) -> None:
        try:
            with self._play_lock:
                controller = self._controller or self._connect()
                controller.goto(targets.keys(), targets.values(), duration)
                controller.status = f"Poppy REST body connected at {controller.base_url}"
                self.status = controller.status
        except Exception as exc:
            self.status = f"Poppy REST body unavailable: {exc}"
            print(f"Iris body: {self.status}")

    def _autonomy_thread(self, whole_body: bool) -> None:
        try:
            with self._play_lock:
                controller = self._controller or self._connect()
            plan = _autonomous_motion_plan(self.capabilities_file, controller.motor_names, whole_body)
            if not plan:
                self.status = "autonomous body motion has no safe targets for this hardware"
                return
            self.status = "autonomous body motion running"
            while not self._autonomy_stop.is_set():
                for targets, duration, pause in plan:
                    if self._autonomy_stop.is_set():
                        break
                    with self._play_lock:
                        controller.goto(targets.keys(), targets.values(), duration)
                    if self._autonomy_stop.wait(max(0.05, duration + pause)):
                        break
            self.status = f"Poppy REST body connected at {controller.base_url}"
        except Exception as exc:
            self.status = f"Poppy REST body unavailable: {exc}"
            print(f"Iris body: {self.status}")

    def _connect(self) -> "RestPoppyBodyController":
        controller = RestPoppyBodyController(
            self.requested_base_url,
            self.moves_dir,
            self.capabilities_file,
            self.timeout_sec,
            self.command_rate_hz,
            self.torque_limit_pct,
            self.release_on_close,
        )
        self._controller = controller
        self.status = controller.status
        return controller


class RestPoppyBodyController(BodyController):
    enabled = True

    def __init__(
        self,
        base_url: str,
        moves_dir: Path,
        capabilities_file: Path,
        timeout_sec: float = 2.0,
        command_rate_hz: float = 12.0,
        torque_limit_pct: float = 40.0,
        release_on_close: bool = True,
    ) -> None:
        self.timeout_sec = max(0.2, float(timeout_sec))
        self.moves_dir = moves_dir
        self.capabilities_file = capabilities_file
        self.command_period = 1.0 / max(1.0, float(command_rate_hz))
        self.torque_limit_pct = float(torque_limit_pct)
        self.release_on_close = bool(release_on_close)
        self._enabled_motors: set[str] = set()
        self._play_lock = threading.Lock()
        self._active_thread: Optional[threading.Thread] = None
        self._autonomy_stop = threading.Event()
        self.base_url, self.motor_names = self._resolve_base_url(base_url)
        self.status = f"Poppy REST body connected at {self.base_url} with {len(self.motor_names)} motors"

    def available_moves(self) -> tuple[str, ...]:
        return available_move_names(self.moves_dir)

    def play_command(self, command: BodyCommand) -> bool:
        if command.name == "autonomous_motion":
            return self.start_autonomy(False)
        if command.name == "autonomous_whole_body":
            return self.start_autonomy(True)
        if command.name == "stop_autonomous_motion":
            return self.stop_autonomy()
        if command.name in {"idle", "stop_walk", "stop_autonomous_motion"}:
            self.stop_autonomy()
        if command.targets:
            return self.play_pose(command.targets, command.duration)
        return self.play_gesture(command.name, command.speed_scale)

    def start_autonomy(self, whole_body: bool = False) -> bool:
        if self._active_thread is not None and self._active_thread.is_alive():
            if not self._autonomy_stop.is_set():
                self.status = "autonomous body motion is already running"
                return True
            self.status = "Poppy body is still finishing the previous move"
            return False
        self._autonomy_stop.clear()
        thread = threading.Thread(target=self._autonomy_thread, args=(whole_body,), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def stop_autonomy(self) -> bool:
        self._autonomy_stop.set()
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "stopping autonomous body motion"
        return True

    def play_pose(self, targets: dict[str, float], duration: float = 0.7) -> bool:
        if not targets:
            self.status = "body pose has no joint targets"
            return False
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        thread = threading.Thread(target=self._play_pose_thread, args=(targets, duration), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def play_gesture(self, name: str, speed_scale: float = 1.0) -> bool:
        if name == "autonomous_motion":
            return self.start_autonomy(False)
        if name == "autonomous_whole_body":
            return self.start_autonomy(True)
        if name == "stop_autonomous_motion":
            return self.stop_autonomy()
        move_path = self.moves_dir / f"{_safe_move_name(name)}.json"
        if not move_path.exists():
            self.status = f"body move not found: {move_path}"
            return False
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        thread = threading.Thread(target=self._play_gesture_thread, args=(name, speed_scale), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def close(self) -> None:
        self._autonomy_stop.set()
        if self._active_thread is not None and self._active_thread.is_alive():
            self._active_thread.join(timeout=1.0)
        if self.release_on_close:
            try:
                self.go_compliant()
            except Exception:
                return

    def _play_gesture_thread(self, name: str, speed_scale: float) -> None:
        try:
            with self._play_lock:
                self._play_gesture(name, speed_scale)
                self.status = f"Poppy REST body connected at {self.base_url}"
        except Exception as exc:
            self.status = f"Poppy body move failed: {exc}"
            print(f"Iris body: {self.status}")

    def _play_pose_thread(self, targets: dict[str, float], duration: float) -> None:
        try:
            with self._play_lock:
                self.goto(targets.keys(), targets.values(), duration)
                self.status = f"Poppy REST body connected at {self.base_url}"
        except Exception as exc:
            self.status = f"Poppy body pose failed: {exc}"
            print(f"Iris body: {self.status}")

    def _autonomy_thread(self, whole_body: bool) -> None:
        try:
            plan = _autonomous_motion_plan(self.capabilities_file, self.motor_names, whole_body)
            if not plan:
                self.status = "autonomous body motion has no safe targets for this hardware"
                return
            self.status = "autonomous body motion running"
            while not self._autonomy_stop.is_set():
                for targets, duration, pause in plan:
                    if self._autonomy_stop.is_set():
                        break
                    with self._play_lock:
                        self.goto(targets.keys(), targets.values(), duration)
                    if self._autonomy_stop.wait(max(0.05, duration + pause)):
                        break
            self.status = f"Poppy REST body connected at {self.base_url}"
        except Exception as exc:
            self.status = f"Poppy body autonomous motion failed: {exc}"
            print(f"Iris body: {self.status}")

    def _play_gesture(self, name: str, speed_scale: float) -> None:
        safe_name = _safe_move_name(name)
        move = json.loads((self.moves_dir / f"{safe_name}.json").read_text(encoding="utf-8"))
        names = [str(item) for item in move.get("names", [])]
        times = [float(item) / max(0.1, min(float(speed_scale or 1.0), 4.0)) for item in move.get("times", [])]
        positions = move.get("positions", [])
        if not names or not times or len(times) != len(positions):
            raise RuntimeError(f"bad move format for {name}")
        previous_t = 0.0
        for index, row in enumerate(positions):
            target_t = times[index]
            duration = 0.12 if index == 0 else max(self.command_period, target_t - previous_t)
            self.goto(names, [float(value) for value in row], duration)
            time.sleep(duration)
            previous_t = target_t

    def goto(self, names: Iterable[str], positions_rad: Iterable[float], duration: float) -> None:
        valid_names = []
        valid_positions = []
        for name, position_rad in zip(names, positions_rad):
            if name not in self.motor_names:
                continue
            valid_names.append(name)
            valid_positions.append(math.degrees(float(position_rad)))
        if not valid_names:
            return
        for name in valid_names:
            self._enable_motor(name)
        self._post(
            "/motors/goto.json",
            {
                "motors": valid_names,
                "positions": valid_positions,
                "duration": f"{max(0.05, float(duration)):.3f}",
                "wait": "false",
            },
        )

    def go_compliant(self) -> None:
        for name in list(self._enabled_motors):
            self._post(f"/motors/{name}/registers/compliant/value.json", True, quiet=True)
        self._enabled_motors.clear()

    def _enable_motor(self, name: str) -> None:
        if name in self._enabled_motors:
            return
        self._post(f"/motors/{name}/registers/torque_limit/value.json", self.torque_limit_pct, quiet=True)
        self._post(f"/motors/{name}/registers/compliant/value.json", False)
        self._enabled_motors.add(name)

    def _resolve_base_url(self, value: str) -> tuple[str, set[str]]:
        errors = []
        for base_url in _candidate_base_urls(value):
            try:
                names = self._motor_names(base_url)
                return base_url, names
            except Exception as exc:
                errors.append(f"{base_url}: {exc}")
        raise RuntimeError("; ".join(errors) or "Poppy REST API unavailable")

    def _motor_names(self, base_url: str) -> set[str]:
        payload = self._get_from(base_url, "/motors/list.json")
        names = payload.get("motors", [])
        if not isinstance(names, list) or not names:
            raise RuntimeError("no motors returned")
        return {str(name) for name in names}

    def _get_from(self, base_url: str, path: str) -> dict:
        request = urllib.request.Request(_join_url(base_url, path), headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
            return json.loads(response.read().decode("utf-8"))

    def _post(self, path: str, payload, quiet: bool = False) -> Optional[dict]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            _join_url(self.base_url, path),
            data=data,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw) if raw else None
        except (urllib.error.URLError, TimeoutError):
            if quiet:
                return None
            raise


def create_body_controller(
    backend: str,
    base_url: str,
    moves_dir: str,
    capabilities_file: str,
    timeout_sec: float,
    command_rate_hz: float,
    torque_limit_pct: float,
    release_on_close: bool,
) -> BodyController:
    backend = (backend or "none").lower()
    if backend == "none":
        return NullBodyController()
    controller = ReconnectingRestPoppyBodyController(
        base_url,
        Path(moves_dir).expanduser(),
        Path(capabilities_file).expanduser(),
        timeout_sec,
        command_rate_hz,
        torque_limit_pct,
        release_on_close,
        "startup connection is non-blocking",
    )
    controller.start_connect()
    return controller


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
    if not moves:
        return None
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
    for joint, spec in _iter_joint_aliases(joints):
        for alias in spec:
            if re.search(rf"\b{re.escape(alias)}\b", prefix):
                targets = _clamp_targets({joint: value}, capabilities)
                return alias, targets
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
    label = f"{part_alias or part_key.replace('_', ' ')} {direction}"
    return label, targets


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


def _autonomous_motion_plan(
    capabilities_file: str | Path | None,
    motor_names: Iterable[str],
    whole_body: bool = False,
) -> list[tuple[dict[str, float], float, float]]:
    capabilities = _load_capabilities(capabilities_file)
    body_parts = capabilities.get("body_parts", {}) if isinstance(capabilities, dict) else {}
    if not isinstance(body_parts, dict):
        return []
    available = {str(name) for name in motor_names}

    def targets(part: str, direction: str) -> dict[str, float]:
        part_spec = body_parts.get(part, {})
        directions = part_spec.get("directions", {}) if isinstance(part_spec, dict) else {}
        raw = directions.get(direction, {}) if isinstance(directions, dict) else {}
        if not isinstance(raw, dict):
            return {}
        clipped = _clamp_targets({str(name): float(value) for name, value in raw.items()}, capabilities)
        return {name: value for name, value in clipped.items() if name in available}

    sequence = [
        ("head", "left", 0.55, 0.08),
        ("head", "right", 0.55, 0.08),
        ("head", "center", 0.45, 0.06),
        ("both_arms", "open", 0.75, 0.12),
        ("both_arms", "forward", 0.75, 0.12),
        ("both_arms", "down", 0.75, 0.12),
        ("torso", "left", 0.75, 0.10),
        ("torso", "right", 0.75, 0.10),
        ("torso", "center", 0.65, 0.10),
    ]
    if whole_body:
        sequence.extend([
            ("left_leg", "forward", 0.8, 0.15),
            ("left_leg", "down", 0.7, 0.12),
            ("right_leg", "forward", 0.8, 0.15),
            ("right_leg", "down", 0.7, 0.12),
            ("left_knee", "bend", 0.75, 0.12),
            ("left_knee", "straight", 0.7, 0.12),
            ("right_knee", "bend", 0.75, 0.12),
            ("right_knee", "straight", 0.7, 0.12),
        ])

    plan: list[tuple[dict[str, float], float, float]] = []
    for part, direction, duration, pause in sequence:
        pose = targets(part, direction)
        if pose:
            plan.append((pose, duration, pause))
    return plan


def _safe_move_name(name: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "").strip()).strip("_")
    return value.lower()


def _default_moves_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "src" / "iris_motion" / "moves"


def _default_capabilities_file() -> Path:
    return Path(__file__).resolve().parents[2] / "src" / "iris_motion" / "config" / "body_capabilities.json"


def _candidate_base_urls(value: str) -> list[str]:
    base_url = _normalize_base_url(value)
    candidates = [base_url]
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.hostname and parsed.port is None:
        netloc = parsed.hostname
        if parsed.username:
            userinfo = parsed.username
            if parsed.password:
                userinfo = f"{userinfo}:{parsed.password}"
            netloc = f"{userinfo}@{netloc}"
        candidates.append(urllib.parse.urlunsplit((parsed.scheme, f"{netloc}:8080", parsed.path, parsed.query, parsed.fragment)).rstrip("/"))
    return list(dict.fromkeys(candidates))


def _normalize_base_url(value: str) -> str:
    value = (value or "http://poppy.local:8080").strip().rstrip("/")
    if not urllib.parse.urlsplit(value).scheme:
        value = f"http://{value}"
    return value


def _join_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


SUPPORTED_GESTURES = available_move_names()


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