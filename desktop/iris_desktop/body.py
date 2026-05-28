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
        if self._controller is not None:
            return self._controller.available_moves()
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
        if self._ensure_connected() is None:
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
        if self._ensure_connected() is None:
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
        controller = self._ensure_connected()
        if controller is None:
            return False
        has_rest_record = controller.has_rest_record(name)
        if not move_path.exists() and not has_rest_record:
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

    def _ensure_connected(self) -> Optional["RestPoppyBodyController"]:
        if self._controller is not None:
            return self._controller
        if self._connect_thread is not None and self._connect_thread.is_alive():
            self.status = f"Poppy REST body is still connecting at {self.base_url}"
            return None
        try:
            with self._play_lock:
                if self._controller is None:
                    self._connect()
        except Exception as exc:
            self.status = f"Poppy REST body unavailable: {exc}"
            print(f"Iris body: {self.status}")
            return None
        return self._controller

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
                if controller._last_motion_verified:
                    controller.status = f"Poppy REST body connected at {controller.base_url}"
                else:
                    controller.status = "Poppy accepted the move, but encoder positions did not change"
                    print(f"Iris body: {controller.status}")
                self.status = controller.status
        except Exception as exc:
            self.status = f"Poppy REST body unavailable: {exc}"
            print(f"Iris body: {self.status}")

    def _play_pose_thread(self, targets: dict[str, float], duration: float) -> None:
        try:
            with self._play_lock:
                controller = self._controller or self._connect()
                controller._play_pose(targets, duration)
                if controller._last_motion_verified:
                    controller.status = f"Poppy REST body connected at {controller.base_url}"
                else:
                    controller.status = "Poppy accepted the pose goals, but encoder positions did not change"
                    print(f"Iris body: {controller.status}")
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
        self.rest_record_names = self._record_names(self.base_url)
        self.rest_record_aliases = self._record_aliases(self.rest_record_names)
        self._last_motion_verified = True
        record_detail = f" and {len(self.rest_record_names)} REST records" if self.rest_record_names else ""
        self.status = f"Poppy REST body connected at {self.base_url} with {len(self.motor_names)} motors{record_detail}"

    def available_moves(self) -> tuple[str, ...]:
        moves = set(available_move_names(self.moves_dir))
        moves.update(self.rest_record_aliases.keys())
        return tuple(sorted(moves))

    def has_rest_record(self, name: str) -> bool:
        return self._resolve_rest_record(name) is not None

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
        if not move_path.exists() and not self.has_rest_record(name):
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
                if self._last_motion_verified:
                    self.status = f"Poppy REST body connected at {self.base_url}"
                else:
                    self.status = "Poppy accepted the move, but encoder positions did not change"
                    print(f"Iris body: {self.status}")
        except Exception as exc:
            self.status = f"Poppy body move failed: {exc}"
            print(f"Iris body: {self.status}")

    def _play_pose_thread(self, targets: dict[str, float], duration: float) -> None:
        try:
            with self._play_lock:
                self._play_pose(targets, duration)
                if self._last_motion_verified:
                    self.status = f"Poppy REST body connected at {self.base_url}"
                else:
                    self.status = "Poppy accepted the pose goals, but encoder positions did not change"
                    print(f"Iris body: {self.status}")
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
        move_path = self.moves_dir / f"{safe_name}.json"
        record_name = self._resolve_rest_record(name)
        if record_name is not None:
            try:
                self._play_rest_record(record_name, speed_scale)
                return
            except Exception as exc:
                if not move_path.exists():
                    raise
                print(f"Iris body: REST record {record_name} failed: {exc}; falling back to JSON move")
        if not move_path.exists():
            raise RuntimeError(f"body move not found: {name}")
        move = json.loads(move_path.read_text(encoding="utf-8"))
        names = [str(item) for item in move.get("names", [])]
        times = [float(item) / max(0.1, min(float(speed_scale or 1.0), 4.0)) for item in move.get("times", [])]
        positions = move.get("positions", [])
        if not names or not times or len(times) != len(positions):
            raise RuntimeError(f"bad move format for {name}")
        before = self._present_positions(names)
        previous_t = 0.0
        for index, row in enumerate(positions):
            target_t = times[index]
            duration = 0.12 if index == 0 else max(self.command_period, target_t - previous_t)
            self.goto(names, [float(value) for value in row], duration)
            time.sleep(duration)
            previous_t = target_t
        after = self._present_positions(names)
        self._last_motion_verified = self._motion_changed(before, after)

    def _play_rest_record(self, record_name: str, speed_scale: float = 1.0) -> None:
        before = self._present_positions(self.motor_names)
        encoded_name = urllib.parse.quote(record_name, safe="")
        path = f"/records/{encoded_name}/play.json"
        speed = max(0.1, min(float(speed_scale or 1.0), 4.0))
        self._post(path, {"speed": f"{speed:.3f}"})
        self._last_motion_verified = self._wait_for_motion_change(before, self.motor_names, 3.0)

    def _resolve_rest_record(self, name: str) -> Optional[str]:
        safe_name = _safe_move_name(name)
        candidates = {safe_name}
        if safe_name.startswith("move_"):
            candidates.add(safe_name.removeprefix("move_"))
        elif safe_name:
            candidates.add(f"move_{safe_name}")
        for candidate in candidates:
            record_name = self.rest_record_aliases.get(candidate)
            if record_name is not None:
                return record_name
        return None

    def _wait_for_motion_change(self, before: dict[str, float], names: Iterable[str], timeout_sec: float) -> bool:
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        after: dict[str, float] = {}
        while time.monotonic() < deadline:
            time.sleep(0.2)
            after = self._present_positions(names)
            if self._motion_changed(before, after):
                return True
        return self._motion_changed(before, after)

    def _play_pose(self, targets: dict[str, float], duration: float) -> None:
        names = list(targets.keys())
        before = self._present_positions(names)
        self.goto(names, targets.values(), duration)
        time.sleep(max(0.05, float(duration)) + 0.1)
        after = self._present_positions(names)
        self._last_motion_verified = self._motion_changed(before, after)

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

    def _present_positions(self, names: Iterable[str]) -> dict[str, float]:
        try:
            payload = self._get_from(self.base_url, "/motors/registers/present_position/list.json")
        except Exception:
            return {}
        raw_values = payload.get("present_position", {}) if isinstance(payload, dict) else {}
        if not isinstance(raw_values, dict):
            return {}
        wanted = set(names)
        positions: dict[str, float] = {}
        for name, value in raw_values.items():
            if name not in wanted:
                continue
            try:
                positions[str(name)] = float(value)
            except (TypeError, ValueError):
                continue
        return positions

    def _motion_changed(self, before: dict[str, float], after: dict[str, float], threshold_deg: float = 2.0) -> bool:
        if not before or not after:
            return True
        common = set(before).intersection(after)
        if not common:
            return True
        return any(abs(after[name] - before[name]) >= threshold_deg for name in common)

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

    def _record_names(self, base_url: str) -> set[str]:
        try:
            payload = self._get_from(base_url, "/records/list.json")
        except Exception:
            return set()
        names = payload.get("moves", payload.get("records", [])) if isinstance(payload, dict) else []
        if not isinstance(names, list):
            return set()
        return {str(name) for name in names if str(name).strip()}

    def _record_aliases(self, record_names: Iterable[str]) -> dict[str, str]:
        aliases: dict[str, str] = {}
        for record_name in sorted(record_names):
            safe_name = _safe_move_name(record_name)
            if not safe_name:
                continue
            values = {safe_name}
            if safe_name.startswith("move_"):
                values.add(safe_name.removeprefix("move_"))
            else:
                values.add(f"move_{safe_name}")
            for alias in values:
                aliases.setdefault(alias, record_name)
        return aliases

    def _get_from(self, base_url: str, path: str) -> dict:
        request = urllib.request.Request(_join_url(base_url, path), headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
            return json.loads(response.read().decode("utf-8"))

    def _request_optional(self, path: str, method: str = "GET", data: bytes | None = None) -> Optional[dict]:
        request = urllib.request.Request(
            _join_url(self.base_url, path),
            data=data,
            headers={"Accept": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
            raw = response.read().decode("utf-8").strip()
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"response": raw}
        return parsed if isinstance(parsed, dict) else {"response": parsed}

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


def detect_body_command(
    text: str,
    moves_dir: str | Path | None = None,
    capabilities_file: str | Path | None = None,
    extra_moves: Iterable[str] | None = None,
) -> Optional[BodyCommand]:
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

    move_name = _match_recorded_move(normalized, moves_dir, extra_moves)
    if move_name is not None:
        return BodyCommand(
            name=move_name,
            speed_scale=speed_scale,
            confirmation=f"Playing recorded move {move_name.replace('_', ' ')}.",
            emotion="excited",
        )

    for name, confirmation, emotion, patterns in _COMMAND_PATTERNS:
        if any(pattern.search(normalized) for pattern in patterns):
            return BodyCommand(name=name, speed_scale=speed_scale, confirmation=confirmation, emotion=emotion)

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
    normalized = re.sub(r"[^\w\s-]", " ", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    replacements = {
        "move underscore r arm": "move r arm",
        "move underscore l arm": "move l arm",
        "move underscore right arm": "move right arm",
        "move underscore left arm": "move left arm",
        "move r m": "move r arm",
        "move l m": "move l arm",
        "left league": "left leg",
        "right league": "right leg",
        "left lead": "left leg",
        "right lead": "right leg",
    }
    for old, new in replacements.items():
        normalized = re.sub(rf"\b{re.escape(old)}\b", new, normalized)
    normalized = re.sub(r"\bunderscore\b", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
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
    "lift_left_foot_high",
    "lift_right_foot_high",
    "kick_left",
    "kick_right",
    "clap",
    "macarena",
    "celebration",
    "bow",
    "big_wave",
    "robot_disco",
    "shake_head_no",
    "look_around",
    "point_left",
    "point_right",
    "point_forward",
    "point_up",
    "high_five_left",
    "high_five_right",
    "double_high_five",
    "hug",
    "shrug",
    "thinking_pose",
    "peekaboo",
    "superhero",
    "ta_da",
    "arms_cross",
    "air_guitar",
    "drum_roll",
    "stretch",
    "sleepy",
    "wake_up",
    "hands_on_hips",
    "boxing",
    "dab",
    "heart_pose",
    "present_left",
    "present_right",
    "push_away",
    "come_here",
    "calm_down",
    "idle",
)


MOVE_ALIASES: dict[str, tuple[str, ...]] = {
    "clap": ("clap", "clap hands", "clap your hands", "clamping", "clamp"),
    "big_wave": ("big wave", "wave big", "wave both hands", "wave both arms"),
    "macarena": ("macarena", "macarena dance", "macarita", "macarita dance", "makarina", "makarina dance", "macarina", "macarina dance"),
    "robot_disco": ("robot disco", "disco", "funky dance", "funky move"),
    "celebration": ("celebrate", "celebration", "victory pose", "victory dance", "impressive move", "show off"),
    "bow": ("bow", "take a bow"),
    "lift_left_foot_high": ("lift left foot high", "lift left foot higher", "lift left leg high", "lift left leg higher", "high left foot lift"),
    "lift_right_foot_high": ("lift right foot high", "lift right foot higher", "lift right leg high", "lift right leg higher", "high right foot lift"),
    "kick_left": ("kick left", "left kick", "kick with left foot", "kick with left leg"),
    "kick_right": ("kick", "kick right", "right kick", "kick with right foot", "kick with right leg"),
    "shake_head_no": ("shake head no", "say no", "no gesture", "shake your head"),
    "look_around": ("look around", "scan room", "scan the room", "look left and right"),
    "point_left": ("point left", "point to the left", "show left"),
    "point_right": ("point right", "point to the right", "show right"),
    "point_forward": ("point forward", "point ahead", "point at me", "point in front"),
    "point_up": ("point up", "point upward", "point to the sky"),
    "high_five_left": ("left high five", "high five left", "give left high five", "high five with left hand", "high five with your left hand", "left hand high five"),
    "high_five_right": ("high five", "right high five", "high five right", "give right high five", "high five with right hand", "high five with your right hand", "right hand high five"),
    "double_high_five": ("double high five", "both high five", "two high fives"),
    "hug": ("hug", "give a hug", "virtual hug"),
    "shrug": ("shrug", "i do not know", "confused pose", "confused"),
    "thinking_pose": ("thinking pose", "look thoughtful", "ponder"),
    "peekaboo": ("peekaboo", "peek a boo", "hide your face"),
    "superhero": ("superhero", "superhero pose", "hero pose", "power pose"),
    "ta_da": ("ta da", "tada", "grand reveal", "present yourself"),
    "arms_cross": ("cross arms", "cross your arms", "fold arms", "fold your arms"),
    "air_guitar": ("air guitar", "play guitar", "guitar solo"),
    "drum_roll": ("drum roll", "play drums", "drumming"),
    "stretch": ("stretch", "stretch arms", "stretch your arms"),
    "sleepy": ("sleepy", "go to sleep", "sleep pose", "tired"),
    "wake_up": ("wake up", "wake", "morning stretch"),
    "hands_on_hips": ("hands on hips", "put hands on hips", "boss pose"),
    "boxing": ("boxing", "box", "throw punches", "shadow boxing"),
    "dab": ("dab", "do a dab"),
    "heart_pose": ("heart", "heart pose", "love", "make a heart"),
    "present_left": ("present left", "show left side", "display left"),
    "present_right": ("present right", "show right side", "display right"),
    "push_away": ("push away", "push forward", "stop gesture", "back up gesture"),
    "come_here": ("come here", "come closer", "beckon", "call me over"),
    "calm_down": ("calm down", "settle down", "easy", "slow down gesture"),
}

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


def _match_recorded_move(normalized: str, moves_dir: str | Path | None, extra_moves: Iterable[str] | None = None) -> Optional[str]:
    moves = _combined_move_names(moves_dir, extra_moves)
    if not moves:
        return None
    explicit = bool(re.search(r"\b(play|run|perform|do|start|show|give|make|try|please|could|can|clap|kick|lift|raise|wave|dance|bow|salute|cross|fold|point|hug|shrug|stretch|box|boxing|dab|drum|present|push|beckon|calm|sleep|wake|look|shake)\b", normalized)) or bool(
        re.search(r"\b(recorded\s+)?(move|motion|gesture|sequence)\b", normalized)
    )
    matches: list[tuple[int, int, str]] = []
    for name in sorted(moves, key=len, reverse=True):
        aliases = {name.replace("_", " "), name.replace("-", " "), name}
        aliases.update(MOVE_ALIASES.get(name, ()))
        for alias in sorted(aliases, key=len, reverse=True):
            alias = re.sub(r"\s+", " ", alias.lower()).strip()
            if not alias:
                continue
            if normalized == alias:
                matches.append((1, len(alias), name))
            elif explicit and re.search(rf"\b{re.escape(alias)}\b", normalized):
                matches.append((0, len(alias), name))
    if not matches:
        return None
    return max(matches)[2]


def _combined_move_names(moves_dir: str | Path | None, extra_moves: Iterable[str] | None = None) -> tuple[str, ...]:
    moves = set(available_move_names(moves_dir))
    for name in extra_moves or ():
        safe_name = _safe_move_name(name)
        if safe_name:
            moves.add(safe_name)
    return tuple(sorted(moves))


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
        "clap",
        "Sure. I will clap my hands.",
        "excited",
        [
            re.compile(r"\bclap\b"),
            re.compile(r"\bclap\s+(your\s+)?hands\b"),
            re.compile(r"\bclapping\b"),
            re.compile(r"\bclamp\b"),
        ],
    ),
    (
        "big_wave",
        "Sure. I will do a big wave.",
        "excited",
        [
            re.compile(r"\bbig\s+wave\b"),
            re.compile(r"\bwave\s+big\b"),
            re.compile(r"\bwave\s+(both\s+)?(arms|hands)\b"),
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
        "bow",
        "Sure. I will take a bow.",
        "happy",
        [
            re.compile(r"\bbow\b"),
            re.compile(r"\btake\s+a\s+bow\b"),
        ],
    ),
    (
        "celebration",
        "Sure. I will do a celebration move.",
        "excited",
        [
            re.compile(r"\bcelebrat(e|ion)\b"),
            re.compile(r"\bvictory\s+(pose|move|dance)\b"),
            re.compile(r"\bshow\s+off\b"),
            re.compile(r"\bimpressive\s+(move|dance|pose)\b"),
            re.compile(r"\b(do|show|try)\s+(any|another|a|one)\s+(move|motion|gesture)\b"),
            re.compile(r"\b(do|show|try)\s+something\s+cool\b"),
            re.compile(r"\b(move|gesture)\s+(you\s+can\s+)?actually\s+do\b"),
        ],
    ),
    (
        "robot_disco",
        "Sure. I will do a robot disco move.",
        "excited",
        [
            re.compile(r"\brobot\s+disco\b"),
            re.compile(r"\bdisco\b"),
            re.compile(r"\bfunky\s+(dance|move)\b"),
        ],
    ),
    (
        "macarena",
        "Sure. I will do a Macarena-style dance.",
        "excited",
        [
            re.compile(r"\bmacarena\b"),
            re.compile(r"\bmacarita\b"),
            re.compile(r"\bmakarina\b"),
            re.compile(r"\bmacarina\b"),
            re.compile(r"\bmacarena\s+dance\b"),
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
            re.compile(r"\bwalk\b(?!\s+(?:back(?:wards?)?|autonomously|automatically|by\s+yourself|on\s+your\s+own)\b)"),
            re.compile(r"\btake\s+a\s+step\s+forward\b"),
            re.compile(r"\bmove\s+forward\b"),
        ],
    ),
    (
        "walk_backward",
        "Carefully walking backward.",
        "thinking",
        [
            re.compile(r"\bwalk\s+back(?:wards?)?\b"),
            re.compile(r"\btake\s+a\s+step\s+back\b"),
            re.compile(r"\bmove\s+back(?:wards?)?\b"),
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
            re.compile(r"^(please\s+)?((can|could|would)\s+you\s+)?stop\s+(walking|moving)$"),
            re.compile(r"\b(iris|poppy|robot)\b.*\bstop\s+(walking|moving)\b"),
            re.compile(r"\bstop\s+(walking|moving)\b.*\b(iris|poppy|robot)\b"),
            re.compile(r"^(please\s+)?((can|could|would)\s+you\s+)?freeze$"),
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
            re.compile(r"\bmove\s+(your\s+)?(arms|hands)\b"),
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
        "kick_left",
        "Carefully kicking with my left foot.",
        "thinking",
        [
            re.compile(r"\bkick\s+(with\s+)?(your\s+)?left\s+(foot|leg)\b"),
            re.compile(r"\bleft\s+(foot|leg)\s+kick\b"),
        ],
    ),
    (
        "kick_right",
        "Carefully kicking with my right foot.",
        "thinking",
        [
            re.compile(r"\bkick\s+(with\s+)?(your\s+)?right\s+(foot|leg)\b"),
            re.compile(r"\bright\s+(foot|leg)\s+kick\b"),
            re.compile(r"\bkick\b"),
        ],
    ),
    (
        "lift_left_foot_high",
        "Carefully lifting my left foot higher.",
        "thinking",
        [
            re.compile(r"\blift\s+(your\s+)?left\s+(foot|leg)\s+(up\s+)?(higher|high)\b"),
            re.compile(r"\braise\s+(your\s+)?left\s+(foot|leg)\s+(up\s+)?(higher|high)\b"),
            re.compile(r"\bhigh\s+left\s+(foot|leg)\s+lift\b"),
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
        "lift_right_foot_high",
        "Carefully lifting my right foot higher.",
        "thinking",
        [
            re.compile(r"\blift\s+(your\s+)?right\s+(foot|leg)\s+(up\s+)?(higher|high)\b"),
            re.compile(r"\braise\s+(your\s+)?right\s+(foot|leg)\s+(up\s+)?(higher|high)\b"),
            re.compile(r"\bhigh\s+right\s+(foot|leg)\s+lift\b"),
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
            re.compile(r"^(please\s+)?((can|could|would)\s+you\s+)?be\s+still$"),
            re.compile(r"\bbe\s+still\b"),
        ],
    ),
]