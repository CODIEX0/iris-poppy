"""Poppy REST body control, movement intent parsing, and motor safety checks.

The important safety rule lives here: every locally generated motor goal must
pass through ``goto`` or ``goto_degrees``, which filter damaged motors before
anything reaches the Poppy REST API. Recorded moves, generated moves, direct
joint poses, and voice command detection all share this file so safety policy is
centralized instead of scattered through the app.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from iris_desktop.robot_config import (
    GENERATED_MOVE_QUARANTINE_SCALE,
    GLOBAL_MAX_SPEED_DPS,
    GLOBAL_MAX_TORQUE_PCT,
    HIGH_CURRENT_THRESHOLD,
    HIGH_LOAD_THRESHOLD,
    IDLE_MICRO_MOTION_INTERVAL_SEC,
    MONITOR_INTERVAL_SEC,
    MOOD_STYLE,
    POSTURE_DRIFT_THRESHOLD_DEG,
    SAFE_CHILD_SPEED_SCALE,
    SAFE_IDLE_PATTERN,
    THERMAL_CRITICAL_C,
    THERMAL_HOT_MAX_C,
    THERMAL_NORMAL_MAX_C,
    THERMAL_RECOVER_C,
    THERMAL_WARM_MAX_C,
    default_rest_pose_degrees,
    disabled_motors,
    joint_limits_degrees,
    load_capabilities,
)


@dataclass(frozen=True)
class BodyCommand:
    """A normalized body intent produced by voice text or direct parsing."""

    name: str
    speed_scale: float
    confirmation: str
    emotion: str = "happy"
    targets: Optional[dict[str, float]] = None
    duration: float = 0.7


@dataclass(frozen=True)
class HealthReport:
    """Result of a motor health scan that Iris can speak before moving."""
    spoken: str
    damaged: tuple[str, ...] = ()
    critical: tuple[str, ...] = ()
    hot: tuple[str, ...] = ()
    warm: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    ok: bool = True


class BodyController:
    """Common no-op body API used whether hardware is connected or not."""

    enabled = False
    status = "body control is disabled"
    current_mood = "calm"

    def play_command(self, command: BodyCommand) -> bool:
        return False

    def play_gesture(self, name: str, speed_scale: float = 1.0) -> bool:
        return False

    def play_pose(self, targets: dict[str, float], duration: float = 0.7) -> bool:
        return False

    def create_move(self, request: str, mood: str = "curious") -> bool:
        return False

    def wait_for_current_motion(self, timeout_sec: float | None = None) -> bool:
        return False

    def last_motion_verified(self) -> bool:
        return False

    def scan_health(self) -> HealthReport:
        return HealthReport(spoken="My body controller is turned off, so I can't scan my motors right now.", ok=False)

    def health_spoken(self) -> str:
        return self.scan_health().spoken

    def available_moves(self) -> tuple[str, ...]:
        return ()

    def close(self) -> None:
        return


class NullBodyController(BodyController):
    """Body controller used when the user disables Poppy control."""

    def __init__(self, status: str = "body control is disabled") -> None:
        self.status = status


class ReconnectingRestPoppyBodyController(BodyController):
    """Lazy/reconnecting wrapper around the real REST body controller.

    Startup should not fail just because the robot is still booting or the
    network is late. This class presents the same body API and creates the real
    controller on first movement or scan request.
    """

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
        self.hanging_mode = _env_flag("IRIS_HANGING_MODE", False)
        self.disabled_motors = disabled_motors()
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
        return tuple(name for name in available_move_names(self.moves_dir) if name not in SPINE_DEPENDENT_GESTURES)

    @property
    def current_mood(self) -> str:
        if self._controller is not None:
            return self._controller.current_mood
        return "calm"

    def play_command(self, command: BodyCommand) -> bool:
        if command.name in {"enable_hanging_mode", "disable_hanging_mode"}:
            return self.set_hanging_mode(command.name == "enable_hanging_mode")
        if command.targets:
            return self.play_pose(command.targets, command.duration)
        return self.play_gesture(command.name, command.speed_scale)

    def set_hanging_mode(self, on: bool) -> bool:
        self.hanging_mode = bool(on)
        if self._controller is not None:
            self._controller.hanging_mode = self.hanging_mode
        self.status = (
            "hanging mode on: suspended leg moves are now allowed"
            if self.hanging_mode
            else "hanging mode off: suspended leg moves are blocked"
        )
        return True

    def scan_health(self) -> HealthReport:
        controller = self._ensure_connected()
        if controller is None:
            return HealthReport(
                spoken=f"I can't reach my body to scan my motors right now: {self.status}",
                ok=False,
            )
        report = controller.scan_health()
        self.status = controller.status
        return report

    def health_spoken(self) -> str:
        return self.scan_health().spoken

    def wait_for_current_motion(self, timeout_sec: float | None = None) -> bool:
        thread = self._active_thread
        if thread is not None and thread.is_alive():
            thread.join(None if timeout_sec is None else max(0.0, float(timeout_sec)))
        if thread is not None and thread.is_alive():
            return False
        return self.last_motion_verified()

    def last_motion_verified(self) -> bool:
        controller = self._controller
        return bool(controller is not None and controller.last_motion_verified())

    def play_pose(self, targets: dict[str, float], duration: float = 0.7) -> bool:
        if not targets:
            self.status = "body pose has no joint targets"
            return False
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        if self._ensure_connected() is None:
            return False
        controller = self._controller
        if controller is None or not controller._scan_before_motion():
            self.status = controller.status if controller is not None else self.status
            return False
        self.status = "Poppy REST body reconnecting to run a joint pose"
        thread = threading.Thread(target=self._play_pose_thread, args=(targets, duration), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def play_gesture(self, name: str, speed_scale: float = 1.0) -> bool:
        safe_name = _safe_move_name(name)
        if safe_name in SPINE_DEPENDENT_GESTURES:
            self.status = _spine_blocked_status(safe_name)
            return False
        if name in HANGING_MOVES and not self.hanging_mode:
            self.status = _hanging_blocked_status(name)
            return False
        move_path = self.moves_dir / f"{safe_name}.json"
        controller = self._ensure_connected()
        if controller is None:
            return False
        has_rest_record = controller.has_rest_record(name)
        if not move_path.exists() and not has_rest_record:
            self.status = f"body move not found: {move_path}"
            return False
        if not controller._scan_before_motion():
            self.status = controller.status
            return False
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        self.status = f"Poppy REST body reconnecting to run {name}"
        thread = threading.Thread(target=self._play_gesture_thread, args=(name, speed_scale), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def create_move(self, request: str, mood: str = "curious") -> bool:
        controller = self._ensure_connected()
        if controller is None:
            return False
        if not controller._scan_before_motion():
            self.status = controller.status
            return False
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        self.status = f"Poppy REST body reconnecting to create a new move for {request}"
        thread = threading.Thread(target=self._create_move_thread, args=(request, mood), daemon=True)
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
                controller._last_motion_verified = False
                controller._play_gesture(name, speed_scale)
                if controller._last_motion_verified:
                    controller.status = f"Poppy REST body connected at {controller.base_url}"
                    print(f"Iris body: verified move {name} on robot encoders")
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
                controller._last_motion_verified = False
                controller._play_pose(targets, duration)
                if controller._last_motion_verified:
                    controller.status = f"Poppy REST body connected at {controller.base_url}"
                    print("Iris body: verified pose on robot encoders")
                else:
                    controller.status = "Poppy accepted the pose goals, but encoder positions did not change"
                    print(f"Iris body: {controller.status}")
                self.status = controller.status
        except Exception as exc:
            self.status = f"Poppy REST body unavailable: {exc}"
            print(f"Iris body: {self.status}")

    def _create_move_thread(self, request: str, mood: str) -> None:
        try:
            with self._play_lock:
                controller = self._controller or self._connect()
                controller._last_motion_verified = False
                controller._create_and_run_move(request, mood)
                if controller._last_motion_verified:
                    print(f"Iris body: verified generated move for {request} on robot encoders")
                self.status = controller.status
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
    """Direct Poppy REST controller with thermal and damaged-motor protection."""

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
        self._http_retries = max(0, int(os.getenv("IRIS_BODY_HTTP_RETRIES", "2")))
        self._http_retry_backoff = max(0.0, float(os.getenv("IRIS_BODY_HTTP_BACKOFF", "0.15")))
        self.moves_dir = moves_dir
        self.capabilities_file = capabilities_file
        self.command_period = 1.0 / max(1.0, float(command_rate_hz))
        self.torque_limit_pct = float(torque_limit_pct)
        self.release_on_close = bool(release_on_close)
        self._enabled_motors: set[str] = set()
        self._play_lock = threading.Lock()
        self._active_thread: Optional[threading.Thread] = None
        self.hanging_mode = _env_flag("IRIS_HANGING_MODE", False)
        self.disabled_motors = disabled_motors()
        self.base_url, self.motor_names = self._resolve_base_url(base_url)
        self.rest_record_names = self._record_names(self.base_url)
        self.rest_record_aliases = self._record_aliases(self.rest_record_names)
        self._last_motion_verified = True
        self._monitor_stop = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._capabilities = load_capabilities(self.capabilities_file)
        self._joint_limits_deg = joint_limits_degrees(self._capabilities)
        self._rest_pose_deg = default_rest_pose_degrees(self._capabilities)
        self._motor_temperatures: dict[str, float] = {}
        self._motor_heat_state: dict[str, str] = {}
        self._critical_motors: set[str] = set()
        # Motors the robot should expose but does not report are treated as damaged.
        expected_motors = set(self._joint_limits_deg.keys())
        self.missing_motors = frozenset(expected_motors - self.motor_names) if expected_motors else frozenset()
        self._move_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        # Last commanded target per motor, used to estimate movement size so the
        # low-level goto gate can stretch durations to a safe speed.
        self._last_commanded_deg: dict[str, float] = {}
        self._limit_warn_at: dict[str, float] = {}
        self._last_idle_motion_at = 0.0
        self._last_posture_correction_at = 0.0
        self.current_mood = "calm"
        # Keep damaged motors compliant from the start so they are never driven.
        for motor in sorted(self.disabled_motors & self.motor_names):
            self._post(f"/motors/{motor}/registers/compliant/value.json", True, quiet=True)
        record_detail = f" and {len(self.rest_record_names)} REST records" if self.rest_record_names else ""
        damaged = sorted(self.disabled_motors | self.missing_motors)
        damaged_detail = f"; damaged motors disabled: {', '.join(damaged)}" if damaged else ""
        self.status = f"Poppy REST body connected at {self.base_url} with {len(self.motor_names)} motors{record_detail}{damaged_detail}"
        self._start_monitor()

    def available_moves(self) -> tuple[str, ...]:
        moves = {name for name in available_move_names(self.moves_dir) if name not in SPINE_DEPENDENT_GESTURES}
        if not self.disabled_motors:
            moves.update(self.rest_record_aliases.keys())
        return tuple(sorted(moves))

    def has_rest_record(self, name: str) -> bool:
        if self.disabled_motors:
            return False
        return self._resolve_rest_record(name) is not None

    def play_command(self, command: BodyCommand) -> bool:
        if command.name in {"enable_hanging_mode", "disable_hanging_mode"}:
            return self.set_hanging_mode(command.name == "enable_hanging_mode")
        if command.targets:
            return self.play_pose(command.targets, command.duration)
        return self.play_gesture(command.name, command.speed_scale)

    def set_hanging_mode(self, on: bool) -> bool:
        self.hanging_mode = bool(on)
        self.status = (
            "hanging mode on: suspended leg moves are now allowed"
            if self.hanging_mode
            else "hanging mode off: suspended leg moves are blocked"
        )
        return True

    def play_pose(self, targets: dict[str, float], duration: float = 0.7) -> bool:
        """Start a safe asynchronous joint pose after a fresh health scan."""
        if not targets:
            self.status = "body pose has no joint targets"
            return False
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        if not self._scan_before_motion():
            return False
        self._last_motion_verified = False
        thread = threading.Thread(target=self._play_pose_thread, args=(targets, duration), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def play_gesture(self, name: str, speed_scale: float = 1.0) -> bool:
        """Start a recorded/generated gesture if it is allowed for this hardware."""
        safe_name = _safe_move_name(name)
        if safe_name in SPINE_DEPENDENT_GESTURES:
            self.status = _spine_blocked_status(safe_name)
            return False
        if name in HANGING_MOVES and not self.hanging_mode:
            self.status = _hanging_blocked_status(name)
            return False
        move_path = self.moves_dir / f"{safe_name}.json"
        if not move_path.exists() and not self.has_rest_record(name):
            return self.create_move(name, self.current_mood)
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        if not self._scan_before_motion():
            return False
        self._last_motion_verified = False
        thread = threading.Thread(target=self._play_gesture_thread, args=(name, speed_scale), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def create_move(self, request: str, mood: str = "curious") -> bool:
        if self._active_thread is not None and self._active_thread.is_alive():
            self.status = "Poppy body is still finishing the previous move"
            return False
        if not self._scan_before_motion():
            return False
        self._last_motion_verified = False
        thread = threading.Thread(target=self._create_move_thread, args=(request, mood), daemon=True)
        self._active_thread = thread
        thread.start()
        return True

    def wait_for_current_motion(self, timeout_sec: float | None = None) -> bool:
        thread = self._active_thread
        if thread is not None and thread.is_alive():
            thread.join(None if timeout_sec is None else max(0.0, float(timeout_sec)))
        if thread is not None and thread.is_alive():
            return False
        return self.last_motion_verified()

    def last_motion_verified(self) -> bool:
        return bool(self._last_motion_verified)

    def close(self) -> None:
        self._monitor_stop.set()
        if self._active_thread is not None and self._active_thread.is_alive():
            self._active_thread.join(timeout=1.0)
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=1.0)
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
                    print(f"Iris body: verified move {name} on robot encoders")
                else:
                    self.status = "Poppy accepted the move, but encoder positions did not change"
                    print(f"Iris body: {self.status}")
        except Exception as exc:
            self._last_motion_verified = False
            self.status = f"Poppy body move failed: {exc}"
            print(f"Iris body: {self.status}")

    def _play_pose_thread(self, targets: dict[str, float], duration: float) -> None:
        try:
            with self._play_lock:
                self._play_pose(targets, duration)
                if self._last_motion_verified:
                    self.status = f"Poppy REST body connected at {self.base_url}"
                    print("Iris body: verified pose on robot encoders")
                else:
                    self.status = "Poppy accepted the pose goals, but encoder positions did not change"
                    print(f"Iris body: {self.status}")
        except Exception as exc:
            self._last_motion_verified = False
            self.status = f"Poppy body pose failed: {exc}"
            print(f"Iris body: {self.status}")

    def _create_move_thread(self, request: str, mood: str) -> None:
        try:
            with self._play_lock:
                self._create_and_run_move(request, mood)
                if self._last_motion_verified:
                    print(f"Iris body: verified generated move for {request} on robot encoders")
        except Exception as exc:
            self._last_motion_verified = False
            self.status = f"Poppy body move failed: {exc}"
            print(f"Iris body: {self.status}")

    def _play_gesture(self, name: str, speed_scale: float) -> None:
        safe_name = _safe_move_name(name)
        move_path = self.moves_dir / f"{safe_name}.json"
        record_name = None if self.disabled_motors else self._resolve_rest_record(name)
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
        move = self._load_move(move_path)
        if _is_canonical_move(move):
            self._play_canonical_move(move, move_path, speed_scale)
            return
        names = [str(item) for item in move.get("names", [])]
        if not self._ensure_motion_allowed(names):
            return
        times = [float(item) / max(0.1, min(float(speed_scale or 1.0), 4.0)) for item in move.get("times", [])]
        positions = move.get("positions", [])
        if not names or not times or len(times) != len(positions):
            raise RuntimeError(f"bad move format for {name}")
        before = self._present_positions(names)
        motion_seen = False
        previous_t = 0.0
        for index, row in enumerate(positions):
            target_t = times[index]
            duration = 0.12 if index == 0 else max(self.command_period, target_t - previous_t)
            self.goto(names, [float(value) for value in row], duration)
            time.sleep(duration)
            motion_seen = motion_seen or self._motion_changed(before, self._present_positions(names))
            previous_t = target_t
        after = self._present_positions(names)
        self._last_motion_verified = motion_seen or self._motion_changed(before, after)

    def _play_rest_record(self, record_name: str, speed_scale: float = 1.0) -> None:
        before = self._present_positions(self.motor_names)
        encoded_name = urllib.parse.quote(record_name, safe="")
        path = f"/records/{encoded_name}/play.json"
        # Cap playback speed conservatively: recorded moves were captured at
        # 1.0x and cannot be re-validated locally, so never play them faster
        # than a gentle 1.5x even when the user asks for a fast move.
        speed = max(0.1, min(float(speed_scale or 1.0), 1.5))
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
        if not self._ensure_motion_allowed(names):
            return
        before = self._present_positions(names)
        self.goto(names, targets.values(), max(0.05, float(duration)) / max(0.2, self._mood_speed_scale()))
        time.sleep(max(0.05, float(duration)) + 0.1)
        after = self._present_positions(names)
        self._last_motion_verified = self._motion_changed(before, after)

    def goto(self, names: Iterable[str], positions_rad: Iterable[float], duration: float) -> None:
        """Send radian targets through the guarded low-level goto gate."""
        self._send_goto(list(names), [math.degrees(float(value)) for value in positions_rad], duration)

    def goto_degrees(self, names: Iterable[str], positions_deg: Iterable[float], duration: float) -> None:
        """Send degree targets through the guarded low-level goto gate."""
        self._send_goto(list(names), [float(value) for value in positions_deg], duration)

    def _send_goto(self, names: list[str], positions_deg: list[float], duration: float) -> None:
        """Final safety gate in front of ``/motors/goto.json``.

        Every motor target passes through here, no matter which higher-level
        path produced it. The gate:

        * drops damaged, unavailable, and critically overheated motors;
        * clamps each target into the motor's configured joint limits;
        * stretches the duration so no motor exceeds ``GLOBAL_MAX_SPEED_DPS``,
          which keeps malformed moves or tiny durations from whipping joints.
        """
        valid_names: list[str] = []
        valid_positions: list[float] = []
        skipped_hot: list[str] = []
        for name, position_deg in zip(names, positions_deg):
            if name not in self.motor_names or name in self.disabled_motors:
                continue
            if name in self._critical_motors:
                skipped_hot.append(name)
                continue
            valid_names.append(name)
            valid_positions.append(self._clamp_to_limits(name, float(position_deg)))
        if skipped_hot:
            print(f"Iris body: skipping overheated motors {', '.join(sorted(skipped_hot))} until they cool down")
        if not valid_names:
            return
        duration = self._safe_duration(valid_names, valid_positions, duration)
        for name in valid_names:
            self._enable_motor(name)
        self._post(
            "/motors/goto.json",
            {
                "motors": valid_names,
                "positions": valid_positions,
                "duration": f"{duration:.3f}",
                "wait": "false",
            },
        )
        for name, position in zip(valid_names, valid_positions):
            self._last_commanded_deg[name] = position

    def _clamp_to_limits(self, name: str, position_deg: float) -> float:
        """Clamp a target into the motor's joint limits from the capabilities file."""
        limits = self._joint_limits_deg.get(name)
        if not limits:
            return position_deg
        low, high = limits
        clamped = min(max(position_deg, low), high)
        if abs(clamped - position_deg) > 1.0:
            now = time.monotonic()
            if now - self._limit_warn_at.get(name, 0.0) >= 5.0:
                self._limit_warn_at[name] = now
                print(f"Iris body: clamped {name} target {position_deg:.1f} deg into safe range [{low:.0f}, {high:.0f}]")
        return clamped

    def _safe_duration(self, names: list[str], positions_deg: list[float], duration: float) -> float:
        """Stretch the duration so the fastest motor stays under the speed cap."""
        duration = max(0.05, float(duration))
        start_positions = self._known_positions(names)
        max_delta = 0.0
        for name, target in zip(names, positions_deg):
            start = start_positions.get(name)
            if start is None:
                continue
            max_delta = max(max_delta, abs(target - start))
        if max_delta <= 0.0:
            return duration
        min_duration = max_delta / GLOBAL_MAX_SPEED_DPS
        if min_duration > duration:
            if min_duration > duration * 1.5:
                print(f"Iris body: slowing a {max_delta:.0f} deg move to {min_duration:.2f}s to protect the motors")
            return min_duration
        return duration

    def _known_positions(self, names: list[str]) -> dict[str, float]:
        """Best-known current position per motor (last command, encoders, or rest)."""
        missing = [name for name in names if name not in self._last_commanded_deg]
        if missing:
            for name, value in self._present_positions(missing).items():
                self._last_commanded_deg[name] = value
        return {name: self._last_commanded_deg.get(name, self._rest_pose_deg.get(name, 0.0)) for name in names}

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
            return False
        common = set(before).intersection(after)
        if not common:
            return False
        return any(abs(after[name] - before[name]) >= threshold_deg for name in common)

    def _enable_motor(self, name: str) -> None:
        if name in self._enabled_motors:
            return
        self._post(f"/motors/{name}/registers/torque_limit/value.json", min(self.torque_limit_pct, GLOBAL_MAX_TORQUE_PCT), quiet=True)
        self._post(f"/motors/{name}/registers/compliant/value.json", False)
        self._enabled_motors.add(name)

    def _start_monitor(self) -> None:
        thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread = thread
        thread.start()

    def _ensure_motion_allowed(self, names: Iterable[str]) -> bool:
        """Reject moves that would only touch damaged motors or hot motors."""
        affected = {str(name) for name in names}
        # A move that only targets damaged motors can never run safely.
        damaged_targets = sorted(name for name in affected if name in self.disabled_motors)
        movable = affected - set(damaged_targets)
        if damaged_targets and not movable:
            self.status = (
                f"I can't do that move: it only uses my damaged motors ({', '.join(damaged_targets)}), "
                "which I keep disabled to avoid more damage."
            )
            return False
        blocked = sorted(name for name in movable if name in self._critical_motors)
        if blocked:
            self.status = f"motor safety lockout: {', '.join(blocked)} need to cool below {THERMAL_RECOVER_C:.0f} C"
            return False
        hottest = max((self._motor_temperatures.get(name, 0.0) for name in movable), default=0.0)
        if hottest >= THERMAL_HOT_MAX_C:
            self.current_mood = "tired"
            self.status = "motors are too hot for non-essential motion right now"
            return False
        if damaged_targets:
            print(f"Iris body: skipping damaged motors {', '.join(damaged_targets)} for this move")
        return True

    def _scan_before_motion(self) -> bool:
        """Run the health scan gate that every high-level movement uses."""
        report = self.scan_health()
        if not report.ok:
            self.status = report.spoken
            return False
        if report.warnings:
            self.status = report.spoken
            print(f"Iris motor scan: {report.spoken}")
        return True

    def scan_health(self) -> HealthReport:
        """Read motor temperatures and report damaged, hot, or warm motors.

        Iris runs this before moving so she can warn about anything that could
        cause more damage to the robot.
        """
        try:
            temps = self._register_map("present_temperature")
            loads = self._register_map("present_load")
            currents = self._register_map("present_current")
            self._update_thermal_state(temps, loads, currents)
            merged = dict(self._motor_temperatures)
            merged.update(temps)
            self._motor_temperatures = merged
        except Exception as exc:
            return HealthReport(
                spoken=f"I tried to scan my motors but couldn't read them: {exc}",
                ok=False,
            )

        damaged = tuple(sorted(self.disabled_motors | self.missing_motors))
        critical = tuple(sorted(self._critical_motors))
        hot: list[str] = []
        warm: list[str] = []
        for name, state in sorted(self._motor_heat_state.items()):
            if name in self.disabled_motors:
                continue
            if state == "hot":
                hot.append(name)
            elif state == "warm":
                warm.append(name)

        warnings: list[str] = []
        if damaged:
            warnings.append(
                f"Damaged or unreachable motors kept disabled: {', '.join(damaged)}."
            )
        if critical:
            warnings.append(
                f"Overheating motors locked out until they cool below {THERMAL_RECOVER_C:.0f} C: {', '.join(critical)}."
            )
        if hot:
            warnings.append(f"Hot motors, pausing non-essential motion: {', '.join(hot)}.")
        if warm:
            warnings.append(f"Warm motors, reducing intensity: {', '.join(warm)}.")
        if self.disabled_motors and self.rest_record_names:
            warnings.append("REST recorded moves are disabled because their motor targets cannot be verified locally.")

        parts: list[str] = []
        if damaged:
            parts.append(
                "My damaged motors " + _spoken_list(damaged) + " are disabled, so I won't move them."
            )
        if critical:
            parts.append(
                _spoken_list(critical) + (" is" if len(critical) == 1 else " are")
                + " overheating, so I've locked them until they cool down."
            )
        if hot:
            parts.append(_spoken_list(hot) + (" is" if len(hot) == 1 else " are") + " running hot.")
        if warm and not hot and not critical:
            parts.append(_spoken_list(warm) + (" is" if len(warm) == 1 else " are") + " a little warm.")
        if self.disabled_motors and self.rest_record_names:
            parts.append("I also disabled REST recorded moves because I can't verify whether they use my damaged spine motors.")
        if not parts:
            spoken = "I scanned my motors and everything healthy is in good shape, so it's safe to move."
        else:
            spoken = "Motor check: " + " ".join(parts)

        ok = not critical and not hot
        return HealthReport(
            spoken=spoken,
            damaged=damaged,
            critical=critical,
            hot=tuple(hot),
            warm=tuple(warm),
            warnings=tuple(warnings),
            ok=ok,
        )

    def health_spoken(self) -> str:
        return self.scan_health().spoken

    def _mood_speed_scale(self) -> float:
        style = MOOD_STYLE.get(self.current_mood, MOOD_STYLE["calm"])
        return float(style.get("speed", 1.0))

    def _mood_amplitude_scale(self) -> float:
        style = MOOD_STYLE.get(self.current_mood, MOOD_STYLE["calm"])
        return float(style.get("amplitude", 1.0))

    def _register_map(self, register_name: str) -> dict[str, float]:
        payload = self._request_optional(f"/motors/registers/{register_name}/list.json")
        raw = payload.get(register_name, {}) if isinstance(payload, dict) else {}
        if not isinstance(raw, dict):
            return {}
        values: dict[str, float] = {}
        for name, value in raw.items():
            try:
                values[str(name)] = float(value)
            except (TypeError, ValueError):
                continue
        return values

    def _load_move(self, move_path: Path) -> dict[str, Any]:
        """Load a move JSON, caching by path and invalidating on file mtime change."""
        key = str(move_path)
        try:
            mtime = move_path.stat().st_mtime
        except OSError:
            mtime = 0.0
        cached = self._move_cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        move = json.loads(move_path.read_text(encoding="utf-8"))
        self._move_cache[key] = (mtime, move)
        return move

    def _monitor_loop(self) -> None:
        while not self._monitor_stop.wait(MONITOR_INTERVAL_SEC):
            try:
                temps = self._register_map("present_temperature")
                loads = self._register_map("present_load")
                currents = self._register_map("present_current")
                # Reassign a fresh dict so concurrent readers never see a partial update.
                merged = dict(self._motor_temperatures)
                merged.update(temps)
                self._motor_temperatures = merged
                self._update_thermal_state(temps, loads, currents)
            except Exception:
                continue

    def _update_thermal_state(self, temps: dict[str, float], loads: dict[str, float], currents: dict[str, float]) -> None:
        for name, temp in temps.items():
            load = abs(loads.get(name, 0.0))
            current = abs(currents.get(name, 0.0))
            previous = self._motor_heat_state.get(name, "normal")
            state = "normal"
            if temp >= THERMAL_CRITICAL_C:
                state = "critical"
            elif temp >= THERMAL_HOT_MAX_C:
                state = "hot"
            elif temp >= THERMAL_NORMAL_MAX_C or load >= HIGH_LOAD_THRESHOLD or current >= HIGH_CURRENT_THRESHOLD:
                state = "warm"
            if previous == "critical" and temp >= THERMAL_RECOVER_C:
                state = "critical"
            if previous != state:
                print(f"Iris body thermal: {name} {temp:.1f} C -> {state}")
            self._motor_heat_state[name] = state
            if state == "critical":
                self._critical_motors.add(name)
                self._disable_motor(name)
                self.current_mood = "tired"
                self.status = f"My motor {name} is too hot - I need to cool down before moving it."
            elif name in self._critical_motors and temp < THERMAL_RECOVER_C:
                self._critical_motors.discard(name)
            elif state == "hot":
                self.current_mood = "tired"
                self.status = f"Motor {name} is hot; pausing non-essential motion."
            elif state == "warm":
                if self.current_mood != "tired":
                    self.current_mood = "calm"
                self.status = f"Motor {name} is getting warm; reducing motion intensity."

    def _disable_motor(self, name: str) -> None:
        self._post(f"/motors/{name}/registers/compliant/value.json", True, quiet=True)
        self._enabled_motors.discard(name)

    def _maybe_posture_correction(self) -> None:
        if self._active_thread is not None and self._active_thread.is_alive():
            return
        if time.monotonic() - self._last_posture_correction_at < 6.0:
            return
        if not self._enabled_motors or self._critical_motors:
            return
        if not self._rest_pose_deg:
            return
        current = self._present_positions(self._rest_pose_deg.keys())
        drift_targets: dict[str, float] = {}
        for name, target in self._rest_pose_deg.items():
            if name not in current:
                continue
            if abs(current[name] - target) > POSTURE_DRIFT_THRESHOLD_DEG:
                drift_targets[name] = target
        if not drift_targets:
            return
        if not self._play_lock.acquire(blocking=False):
            return
        try:
            self.goto_degrees(drift_targets.keys(), drift_targets.values(), 1.2)
            self._last_posture_correction_at = time.monotonic()
            self.status = "gently correcting posture drift"
        finally:
            self._play_lock.release()

    def _maybe_idle_micro_motion(self) -> None:
        if self._active_thread is not None and self._active_thread.is_alive():
            return
        if self._critical_motors:
            return
        if time.monotonic() - self._last_idle_motion_at < IDLE_MICRO_MOTION_INTERVAL_SEC:
            return
        if not self._rest_pose_deg:
            return
        if not self._play_lock.acquire(blocking=False):
            return
        try:
            amplitude = self._mood_amplitude_scale() * 0.6
            pattern = SAFE_IDLE_PATTERN[int(time.monotonic()) % len(SAFE_IDLE_PATTERN)]
            if not pattern:
                self._last_idle_motion_at = time.monotonic()
                return
            targets = {
                name: self._rest_pose_deg.get(name, 0.0) + float(offset) * amplitude
                for name, offset in pattern.items()
                if name in self.motor_names and name not in self._critical_motors
            }
            if not targets:
                return
            self.goto_degrees(targets.keys(), targets.values(), 0.55 / max(0.3, self._mood_speed_scale()) * SAFE_CHILD_SPEED_SCALE)
            time.sleep(0.6)
            rest_targets = {name: self._rest_pose_deg.get(name, 0.0) for name in targets.keys()}
            self.goto_degrees(rest_targets.keys(), rest_targets.values(), 0.65)
            self._last_idle_motion_at = time.monotonic()
        finally:
            self._play_lock.release()

    def _play_canonical_move(self, move: dict[str, Any], move_path: Path, speed_scale: float) -> None:
        ok, reason = _validate_canonical_move(move, self._joint_limits_deg, self.motor_names)
        if not ok:
            raise RuntimeError(reason)
        keyframes = move.get("keyframes", []) if isinstance(move.get("keyframes"), list) else []
        if not keyframes:
            raise RuntimeError("canonical move has no keyframes")
        used_names = {str(name) for frame in keyframes if isinstance(frame, dict) for name in (frame.get("positions") or {}).keys()}
        if not self._ensure_motion_allowed(used_names):
            return
        style_speed = self._mood_speed_scale()
        style_amp = self._mood_amplitude_scale()
        quarantine_runs = int(move.get("quarantine_runs_remaining", 0) or 0)
        if quarantine_runs > 0:
            style_speed *= GENERATED_MOVE_QUARANTINE_SCALE
        previous_positions = {name: self._rest_pose_deg.get(name, 0.0) for name in used_names}
        previous_t = 0.0
        before = self._present_positions(used_names)
        motion_seen = False
        for index, frame in enumerate(keyframes):
            if not isinstance(frame, dict):
                continue
            raw_positions = frame.get("positions", {})
            if not isinstance(raw_positions, dict):
                continue
            target_t = float(frame.get("t", previous_t))
            target_positions: dict[str, float] = {}
            for motor, value in raw_positions.items():
                rest = self._rest_pose_deg.get(str(motor), 0.0)
                target_positions[str(motor)] = rest + (float(value) - rest) * style_amp
            max_speed = min(float(frame.get("max_speed_dps", GLOBAL_MAX_SPEED_DPS)), GLOBAL_MAX_SPEED_DPS)
            min_duration = 0.05
            for motor, value in target_positions.items():
                delta = abs(value - previous_positions.get(motor, 0.0))
                min_duration = max(min_duration, delta / max(1.0, max_speed))
            delta_t = 0.12 if index == 0 else max(0.05, target_t - previous_t)
            duration = max(min_duration, delta_t / max(0.2, min(float(speed_scale or 1.0), 4.0) * style_speed))
            self.goto_degrees(target_positions.keys(), target_positions.values(), duration)
            time.sleep(duration)
            motion_seen = motion_seen or self._motion_changed(before, self._present_positions(used_names))
            previous_positions.update(target_positions)
            previous_t = target_t
        if bool(move.get("return_to_rest", True)) and not bool(move.get("loop", False)):
            rest_targets = {name: self._rest_pose_deg.get(name, 0.0) for name in used_names}
            if rest_targets:
                self.goto_degrees(rest_targets.keys(), rest_targets.values(), 0.8)
                time.sleep(0.8)
        if quarantine_runs > 0:
            move["quarantine_runs_remaining"] = max(0, quarantine_runs - 1)
            move_path.write_text(json.dumps(move, indent=2), encoding="utf-8")
        after = self._present_positions(used_names)
        self._last_motion_verified = motion_seen or self._motion_changed(before, after)
        move_mood = str(move.get("mood") or "").strip().lower()
        if move_mood in MOOD_STYLE:
            self.current_mood = move_mood

    def _create_and_run_move(self, request: str, mood: str) -> None:
        move = _synthesize_canonical_move(request, mood, self._joint_limits_deg, self._rest_pose_deg)
        ok, reason = _validate_canonical_move(move, self._joint_limits_deg, self.motor_names)
        if not ok:
            self.status = f"I can't do that one safely because {reason}"
            return
        if any(self._motor_temperatures.get(name, 0.0) >= THERMAL_HOT_MAX_C for frame in move.get("keyframes", []) for name in (frame.get("positions") or {}).keys()):
            self.current_mood = "tired"
            self.status = "My motors are warm - let me rest a moment first."
            return
        move_path = self.moves_dir / f"{_safe_move_name(str(move.get('name', 'generated_move')))}.json"
        move_path.write_text(json.dumps(move, indent=2), encoding="utf-8")
        self.status = f"Watch me {move.get('description', 'move')}"
        self._play_canonical_move(move, move_path, 1.0)
        if self._last_motion_verified:
            self.status = f"Poppy REST body connected at {self.base_url}"
        else:
            self.status = "Poppy accepted the generated move, but encoder positions did not change"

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
        payload = self._get_from(base_url, "/motors/list.json", retries=0)
        names = payload.get("motors", [])
        if not isinstance(names, list) or not names:
            raise RuntimeError("no motors returned")
        return {str(name) for name in names}

    def _record_names(self, base_url: str) -> set[str]:
        try:
            payload = self._get_from(base_url, "/records/list.json", retries=0)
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

    def _urlopen_read(self, request: urllib.request.Request, retries: int) -> str:
        """Perform an HTTP request, retrying transient network/server errors.

        4xx responses are treated as permanent (not retried). Connection drops,
        timeouts, and 5xx/429 responses are retried with a short linear backoff so
        a single dropped packet does not abort an in-progress move.
        """
        attempts = max(0, int(retries))
        last_exc: Optional[BaseException] = None
        for attempt in range(attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                    return response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    raise
                last_exc = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
            if attempt < attempts and self._http_retry_backoff > 0:
                time.sleep(self._http_retry_backoff * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("HTTP request failed")

    def _get_from(self, base_url: str, path: str, retries: Optional[int] = None) -> dict:
        request = urllib.request.Request(_join_url(base_url, path), headers={"Accept": "application/json"})
        raw = self._urlopen_read(request, self._http_retries if retries is None else retries)
        return json.loads(raw) if raw else {}

    def _request_optional(self, path: str, method: str = "GET", data: bytes | None = None) -> Optional[dict]:
        request = urllib.request.Request(
            _join_url(self.base_url, path),
            data=data,
            headers={"Accept": "application/json"},
            method=method,
        )
        raw = self._urlopen_read(request, self._http_retries).strip()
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
            raw = self._urlopen_read(request, self._http_retries)
        except (urllib.error.URLError, TimeoutError, OSError):
            if quiet:
                return None
            raise
        return json.loads(raw) if raw else None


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
    """Create the configured body backend without blocking app startup."""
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
    """Convert natural-language movement text into a safe body command object."""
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
    "lift_both_arms",
    "lift_left_arm",
    "lift_right_arm",
    "lift_left_foot",
    "lift_right_foot",
    "hanging_bicycle",
    "hanging_flutter_kick",
    "hanging_scissor_legs",
    "hanging_knee_tuck",
    "hanging_air_run",
    "hanging_frog_kick",
    "clap",
    "big_wave",
    "shake_head_no",
    "point_forward",
    "point_up",
    "high_five_left",
    "high_five_right",
    "double_high_five",
    "hug",
    "peekaboo",
    "arms_cross",
    "drum_roll",
    "wake_up",
    "hands_on_hips",
    "dab",
    "heart_pose",
    "push_away",
    "come_here",
    "calm_down",
)


SPINE_DEPENDENT_GESTURES = frozenset(
    {
        "air_guitar",
        "bow",
        "boxing",
        "celebration",
        "dance",
        "hanging_pendulum_swing",
        "idle",
        "kick_left",
        "kick_right",
        "lift_left_foot_high",
        "lift_right_foot_high",
        "look_around",
        "macarena",
        "point_left",
        "point_right",
        "present_left",
        "present_right",
        "robot_disco",
        "shrug",
        "sleepy",
        "stand_balanced",
        "step_left",
        "step_right",
        "stop_walk",
        "stretch",
        "superhero",
        "ta_da",
        "thinking_pose",
        "turn_left",
        "turn_right",
        "walk_backward",
        "walk_forward",
    }
)


# Leg moves that are only safe when Iris is suspended on her hook with both feet
# off the ground. They are blocked unless hanging mode is explicitly enabled.
HANGING_MOVES = frozenset(
    {
        "hanging_bicycle",
        "hanging_flutter_kick",
        "hanging_scissor_legs",
        "hanging_knee_tuck",
        "hanging_air_run",
        "hanging_frog_kick",
        "hanging_pendulum_swing",
    }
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
    "hanging_bicycle": ("bicycle", "bicycle legs", "pedal", "pedal your legs", "pedal legs", "ride a bike", "ride bicycle", "cycling legs", "air bicycle"),
    "hanging_flutter_kick": ("flutter kick", "flutter kicks", "flutter your legs", "swim kick", "swimming kick", "kick like swimming"),
    "hanging_scissor_legs": ("scissor legs", "scissor kick", "scissor your legs", "open and close legs", "leg scissors"),
    "hanging_knee_tuck": ("knee tuck", "tuck your knees", "tuck knees", "knees to chest", "pull knees up", "tuck legs"),
    "hanging_air_run": ("run in the air", "air run", "running in the air", "air running", "run legs", "high knees"),
    "hanging_frog_kick": ("frog kick", "frog kicks", "breaststroke", "breaststroke kick", "frog legs"),
    "hanging_pendulum_swing": ("swing legs", "swing your legs", "pendulum swing", "pendulum legs", "swing legs side to side", "leg swing"),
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

MOVE_ACTION_WORDS = frozenset(
    {
        "bend",
        "call",
        "clap",
        "cross",
        "curl",
        "dab",
        "do",
        "flex",
        "fold",
        "give",
        "hug",
        "kick",
        "lift",
        "look",
        "lower",
        "make",
        "nod",
        "open",
        "play",
        "point",
        "present",
        "push",
        "raise",
        "run",
        "salute",
        "shake",
        "show",
        "straighten",
        "stretch",
        "swing",
        "turn",
        "wave",
    }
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


def _match_recorded_move(normalized: str, moves_dir: str | Path | None, extra_moves: Iterable[str] | None = None) -> Optional[str]:
    moves = _combined_move_names(moves_dir, extra_moves)
    if not moves:
        return None
    explicit = bool(re.search(r"\b(play|run|perform|do|start|show|give|make|try|please|could|can|clap|kick|lift|raise|wave|dance|bow|salute|cross|fold|point|hug|shrug|stretch|box|boxing|dab|drum|present|push|beckon|calm|sleep|wake|look|shake|swing|pedal|bicycle|tuck|scissor|flutter|frog|pendulum|swim|cycling)\b", normalized)) or bool(
        re.search(r"\b(recorded\s+)?(move|motion|gesture|sequence)\b", normalized)
    )
    matches: list[tuple[int, int, str]] = []
    for name in sorted(moves, key=len, reverse=True):
        aliases = _move_aliases(name, moves_dir)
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


def _move_aliases(name: str, moves_dir: str | Path | None) -> set[str]:
    safe_name = _safe_move_name(name)
    aliases = {safe_name, safe_name.replace("_", " "), safe_name.replace("-", " ")}
    aliases.update(MOVE_ALIASES.get(safe_name, ()))
    aliases.update(_generated_move_aliases(safe_name))
    aliases.update(_move_file_aliases(safe_name, moves_dir))
    return {alias for alias in aliases if alias}


def _generated_move_aliases(name: str) -> set[str]:
    phrase = re.sub(r"[_-]+", " ", name).strip()
    if not phrase:
        return set()
    words = phrase.split()
    aliases = {phrase, f"do {phrase}", f"perform {phrase}", f"show me {phrase}", f"try {phrase}"}
    if len(words) > 1 and words[0] in MOVE_ACTION_WORDS:
        rest = " ".join(words[1:])
        aliases.update({f"{words[0]} your {rest}", f"{words[0]} my {rest}", f"please {words[0]} {rest}"})
    return aliases


def _move_file_aliases(name: str, moves_dir: str | Path | None) -> set[str]:
    if not moves_dir:
        return set()
    path = Path(moves_dir).expanduser() / f"{name}.json"
    if not path.exists():
        return set()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if not isinstance(payload, dict):
        return set()
    aliases: set[str] = set()
    for key in ("name", "description"):
        value = str(payload.get(key) or "").strip().lower()
        if value:
            aliases.add(value)
            aliases.update(_generated_move_aliases(value))
    for key in ("aliases", "keywords", "phrases", "triggers"):
        values = payload.get(key, ())
        if isinstance(values, str):
            values = [values]
        if isinstance(values, list):
            for value in values:
                alias = str(value).strip().lower()
                if alias:
                    aliases.add(alias)
                    aliases.update(_generated_move_aliases(alias))
    return aliases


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


def _spoken_list(items: Iterable[str]) -> str:
    """Join motor names into a natural spoken phrase."""
    names = [str(item) for item in items]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _is_canonical_move(move: Any) -> bool:
    return isinstance(move, dict) and isinstance(move.get("keyframes"), list)


def _validate_canonical_move(
    move: dict[str, Any],
    joint_limits_deg: dict[str, tuple[float, float]],
    motor_names: Iterable[str],
) -> tuple[bool, str]:
    available = {str(name) for name in motor_names}
    keyframes = move.get("keyframes", []) if isinstance(move, dict) else []
    if not isinstance(keyframes, list) or not keyframes:
        return False, "no keyframes"
    previous_t = -1.0
    for frame in keyframes:
        if not isinstance(frame, dict):
            return False, "bad keyframe"
        try:
            t_value = float(frame.get("t", 0.0))
        except (TypeError, ValueError):
            return False, "invalid keyframe time"
        if t_value < previous_t:
            return False, "keyframes out of order"
        previous_t = t_value
        max_speed = float(frame.get("max_speed_dps", GLOBAL_MAX_SPEED_DPS))
        if max_speed > GLOBAL_MAX_SPEED_DPS:
            return False, "speed too high"
        positions = frame.get("positions", {})
        if not isinstance(positions, dict) or not positions:
            return False, "keyframe missing positions"
        for motor, deg in positions.items():
            name = str(motor)
            if name not in joint_limits_deg or name not in available:
                return False, f"unknown motor {name}"
            lower, upper = joint_limits_deg[name]
            if not (lower <= float(deg) <= upper):
                return False, f"{name} out of range"
    if _violates_self_collision(keyframes):
        return False, "self-collision risk"
    if bool(move.get("generated", False)) and _generated_move_uses_legs(keyframes):
        return False, "generated leg motion requires seated or supported mode"
    return True, "ok"


def _violates_self_collision(keyframes: Iterable[dict[str, Any]]) -> bool:
    for frame in keyframes:
        positions = frame.get("positions", {}) if isinstance(frame, dict) else {}
        if not isinstance(positions, dict):
            continue
        left_cross = float(positions.get("l_shoulder_x", 0.0)) < -18.0 and float(positions.get("l_elbow_y", 0.0)) < -60.0
        right_cross = float(positions.get("r_shoulder_x", 0.0)) > 18.0 and float(positions.get("r_elbow_y", 0.0)) < -60.0
        hands_to_head = (
            float(positions.get("l_shoulder_y", 0.0)) < -120.0 and float(positions.get("r_shoulder_y", 0.0)) < -120.0
        )
        if left_cross or right_cross or hands_to_head:
            return True
    return False


def _generated_move_uses_legs(keyframes: Iterable[dict[str, Any]]) -> bool:
    leg_tokens = ("hip", "knee", "ankle")
    for frame in keyframes:
        positions = frame.get("positions", {}) if isinstance(frame, dict) else {}
        if not isinstance(positions, dict):
            continue
        for motor in positions.keys():
            name = str(motor)
            if any(token in name for token in leg_tokens):
                return True
    return False


def _detect_move_format(raw_move: Any) -> str:
    if not isinstance(raw_move, dict):
        return "unknown"
    if isinstance(raw_move.get("keyframes"), list):
        return "canonical"
    if all(isinstance(raw_move.get(key), list) for key in ("names", "times", "positions")):
        return "legacy"
    return "unknown"


def _normalize_move_format(raw_move: dict[str, Any]) -> dict[str, Any]:
    """Convert any supported move format to canonical degrees, repairing ragged arrays."""
    fmt = _detect_move_format(raw_move)
    if fmt == "canonical":
        move = json.loads(json.dumps(raw_move))
        move.setdefault("name", "move")
        move.setdefault("description", move.get("name", "move"))
        move.setdefault("mood", "calm")
        move.setdefault("loop", False)
        move.setdefault("return_to_rest", True)
        keyframes = move.get("keyframes", [])
        clean: list[dict[str, Any]] = []
        for frame in keyframes:
            if not isinstance(frame, dict):
                continue
            positions = frame.get("positions", {})
            if not isinstance(positions, dict) or not positions:
                continue
            clean.append(
                {
                    "t": float(frame.get("t", 0.0)),
                    "positions": {str(name): float(value) for name, value in positions.items()},
                    "max_speed_dps": float(frame.get("max_speed_dps", GLOBAL_MAX_SPEED_DPS)),
                }
            )
        move["keyframes"] = clean
        return move

    if fmt == "legacy":
        names = [str(name) for name in raw_move.get("names", [])]
        times = [float(value) for value in raw_move.get("times", [])]
        rows = raw_move.get("positions", [])
        keyframes: list[dict[str, Any]] = []
        width = len(names)
        for index, row in enumerate(rows):
            if not isinstance(row, (list, tuple)):
                continue
            values = list(row)[:width]
            # Repair ragged rows by padding with the rest value (0 rad).
            if len(values) < width:
                values = values + [0.0] * (width - len(values))
            t_value = times[index] if index < len(times) else (times[-1] + 0.4 if times else index * 0.4)
            positions = {names[i]: math.degrees(float(values[i])) for i in range(width)}
            keyframes.append({"t": float(t_value), "positions": positions, "max_speed_dps": GLOBAL_MAX_SPEED_DPS})
        return {
            "name": str(raw_move.get("name", "move")),
            "description": str(raw_move.get("description", raw_move.get("name", "move"))),
            "mood": str(raw_move.get("mood", "calm")),
            "duration_s": float(times[-1]) if times else 0.0,
            "loop": bool(raw_move.get("loop", False)),
            "return_to_rest": True,
            "migrated_from": "legacy",
            "keyframes": keyframes,
        }

    raise ValueError("unsupported move format")


def _fix_timeline(move: dict[str, Any], rest_pose_deg: dict[str, float]) -> tuple[dict[str, Any], list[str]]:
    """Ensure strictly increasing times starting at 0 and rest-framed start/end."""
    issues: list[str] = []
    keyframes = list(move.get("keyframes", []))
    if not keyframes:
        return move, issues

    ordered = sorted(keyframes, key=lambda frame: float(frame.get("t", 0.0)))
    if ordered != keyframes:
        issues.append("reordered keyframes into increasing time")
    keyframes = ordered

    # Force strictly increasing times starting at 0.
    base = float(keyframes[0].get("t", 0.0))
    previous = -1.0
    for frame in keyframes:
        shifted = float(frame.get("t", 0.0)) - base
        if shifted <= previous:
            shifted = previous + 0.4
            issues.append("adjusted non-monotonic keyframe time")
        frame["t"] = round(shifted, 4)
        previous = shifted

    used = sorted({name for frame in keyframes for name in frame.get("positions", {}).keys()})
    rest_positions = {name: float(rest_pose_deg.get(name, 0.0)) for name in used}

    first = keyframes[0]
    if any(abs(float(first["positions"].get(name, rest_positions[name])) - rest_positions[name]) > 1.0 for name in used):
        keyframes.insert(0, {"t": 0.0, "positions": dict(rest_positions), "max_speed_dps": GLOBAL_MAX_SPEED_DPS})
        for offset, frame in enumerate(keyframes[1:], start=1):
            frame["t"] = round(float(frame["t"]) + 0.4, 4)
        issues.append("added rest pose start frame")

    last = keyframes[-1]
    if move.get("return_to_rest", True) and not move.get("loop", False):
        if any(abs(float(last["positions"].get(name, rest_positions[name])) - rest_positions[name]) > 1.0 for name in used):
            keyframes.append({"t": round(float(last["t"]) + 0.6, 4), "positions": dict(rest_positions), "max_speed_dps": GLOBAL_MAX_SPEED_DPS})
            issues.append("added rest pose end frame")

    move["keyframes"] = keyframes
    move["duration_s"] = float(keyframes[-1]["t"])
    return move, issues


def _clamp_canonical_to_limits(move: dict[str, Any], joint_limits_deg: dict[str, tuple[float, float]]) -> tuple[dict[str, Any], list[str]]:
    issues: list[str] = []
    for frame in move.get("keyframes", []):
        positions = frame.get("positions", {})
        for motor, value in list(positions.items()):
            limits = joint_limits_deg.get(str(motor))
            if limits is None:
                issues.append(f"removed unknown motor {motor}")
                positions.pop(motor, None)
                continue
            lower, upper = limits
            clamped = max(lower, min(upper, float(value)))
            if abs(clamped - float(value)) > 0.01:
                issues.append(f"clamped {motor} from {float(value):.1f} to {clamped:.1f} deg at t={frame.get('t')}")
            positions[motor] = clamped
    return move, issues


def _retime_for_speed(move: dict[str, Any], max_speed_dps: float) -> tuple[dict[str, Any], list[str]]:
    """Stretch timing (never drop frames) so implied velocity stays within the speed cap.

    Stretching one segment shifts later frames, which can cascade, so the pass is
    repeated until stable. A small tolerance avoids re-triggering at the exact cap.
    """
    issues: list[str] = []
    keyframes = move.get("keyframes", [])
    tolerance = max_speed_dps * 1.001
    stretched_segments: set[float] = set()
    for _ in range(50):
        changed = False
        for index in range(1, len(keyframes)):
            previous = keyframes[index - 1]
            current = keyframes[index]
            dt = float(current["t"]) - float(previous["t"])
            if dt <= 0:
                dt = 0.05
            max_delta = 0.0
            for motor, value in current.get("positions", {}).items():
                prev_value = float(previous.get("positions", {}).get(motor, value))
                max_delta = max(max_delta, abs(float(value) - prev_value))
            if max_delta <= 0:
                continue
            implied_velocity = max_delta / dt
            if implied_velocity > tolerance:
                required_dt = max_delta / max_speed_dps
                shift = required_dt - dt
                stretched_segments.add(round(float(current["t"]), 2))
                for later in keyframes[index:]:
                    later["t"] = round(float(later["t"]) + shift, 4)
                changed = True
        if not changed:
            break
    for t_value in sorted(stretched_segments):
        issues.append(f"stretched a segment near t={t_value} to respect {max_speed_dps:.0f} dps cap")
    if keyframes:
        move["duration_s"] = float(keyframes[-1]["t"])
    return move, issues


def _audit_move(move: dict[str, Any], joint_limits_deg: dict[str, tuple[float, float]]) -> list[str]:
    findings: list[str] = []
    keyframes = move.get("keyframes", [])
    if _violates_self_collision(keyframes):
        findings.append("self-collision risk detected in one or more keyframes")
    for frame in keyframes:
        positions = frame.get("positions", {})
        mirror_pairs = (("l_shoulder_x", "r_shoulder_x"), ("l_arm_z", "r_arm_z"))
        for left, right in mirror_pairs:
            if left in positions and right in positions:
                left_value = float(positions[left])
                right_value = float(positions[right])
                # Mirrored joints usually have opposite signs; flag matching signs for review.
                if abs(left_value) > 3.0 and abs(right_value) > 3.0 and (left_value * right_value) > 0:
                    findings.append(f"symmetry check: {left}/{right} share a sign at t={frame.get('t')}, verify mirror on hardware")
    return findings


def improve_move(
    raw_move: dict[str, Any],
    joint_limits_deg: dict[str, tuple[float, float]],
    rest_pose_deg: dict[str, float],
    motor_names: Iterable[str],
) -> tuple[Optional[dict[str, Any]], list[str]]:
    """Audit and repair an existing move, returning (repaired_move, change_log)."""
    issues: list[str] = []
    move = _normalize_move_format(raw_move)
    move, timeline_issues = _fix_timeline(move, rest_pose_deg)
    move, clamp_issues = _clamp_canonical_to_limits(move, joint_limits_deg)
    move, retime_issues = _retime_for_speed(move, GLOBAL_MAX_SPEED_DPS)
    audit_issues = _audit_move(move, joint_limits_deg)
    issues.extend(timeline_issues + clamp_issues + retime_issues + audit_issues)

    ok, reason = _validate_canonical_move(move, joint_limits_deg, motor_names)
    if not ok:
        return None, issues + [f"validation failed: {reason}"]
    move["quarantine_runs_remaining"] = 1
    return move, issues


def _synthesize_canonical_move(
    request: str,
    mood: str,
    joint_limits_deg: dict[str, tuple[float, float]],
    rest_pose_deg: dict[str, float],
) -> dict[str, Any]:
    lowered = (request or "").lower()
    safe_name = _safe_move_name(request) or "generated_move"
    move_mood = mood if mood in MOOD_STYLE else "curious"

    def clamp(motor: str, value: float) -> float:
        lower, upper = joint_limits_deg.get(motor, (-180.0, 180.0))
        return max(lower, min(upper, float(value)))

    def rest(names: Iterable[str]) -> dict[str, float]:
        return {name: clamp(name, rest_pose_deg.get(name, 0.0)) for name in names}

    def move_dict(name: str, description: str, keyframes: list[dict[str, Any]], duration_s: float) -> dict[str, Any]:
        return {
            "name": name,
            "description": description,
            "mood": move_mood,
            "duration_s": duration_s,
            "loop": False,
            "generated": True,
            "quarantine_runs_remaining": 1,
            "return_to_rest": True,
            "keyframes": keyframes,
        }

    if "wave" in lowered:
        motors = ("r_shoulder_y", "r_elbow_y", "r_arm_z")
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 60.0},
            {"t": 0.7, "positions": {"r_shoulder_y": clamp("r_shoulder_y", -75.0), "r_elbow_y": clamp("r_elbow_y", -85.0), "r_arm_z": clamp("r_arm_z", 10.0)}, "max_speed_dps": 60.0},
            {"t": 1.2, "positions": {"r_shoulder_y": clamp("r_shoulder_y", -75.0), "r_elbow_y": clamp("r_elbow_y", -55.0), "r_arm_z": clamp("r_arm_z", -12.0)}, "max_speed_dps": 60.0},
            {"t": 1.7, "positions": {"r_shoulder_y": clamp("r_shoulder_y", -75.0), "r_elbow_y": clamp("r_elbow_y", -85.0), "r_arm_z": clamp("r_arm_z", 12.0)}, "max_speed_dps": 60.0},
        ]
        return move_dict(safe_name, "friendly greeting wave", keyframes, 2.3)

    if "nod" in lowered:
        motors = ("head_y",)
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 45.0},
            {"t": 0.5, "positions": {"head_y": clamp("head_y", 12.0)}, "max_speed_dps": 45.0},
            {"t": 1.0, "positions": {"head_y": clamp("head_y", -8.0)}, "max_speed_dps": 45.0},
        ]
        return move_dict(safe_name, "gentle nod", keyframes, 1.4)

    if "shake" in lowered and "head" in lowered:
        motors = ("head_z",)
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 45.0},
            {"t": 0.45, "positions": {"head_z": clamp("head_z", 16.0)}, "max_speed_dps": 45.0},
            {"t": 0.9, "positions": {"head_z": clamp("head_z", -16.0)}, "max_speed_dps": 45.0},
        ]
        return move_dict(safe_name, "gentle head shake", keyframes, 1.3)

    if "bow" in lowered:
        motors = ("head_y",)
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 40.0},
            {"t": 0.8, "positions": {"head_y": clamp("head_y", 10.0)}, "max_speed_dps": 40.0},
        ]
        return move_dict(safe_name, "small polite head bow", keyframes, 1.6)

    if "shrug" in lowered:
        motors = ("l_shoulder_x", "r_shoulder_x", "l_elbow_y", "r_elbow_y")
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 50.0},
            {"t": 0.7, "positions": {"l_shoulder_x": clamp("l_shoulder_x", 18.0), "r_shoulder_x": clamp("r_shoulder_x", -18.0), "l_elbow_y": clamp("l_elbow_y", -45.0), "r_elbow_y": clamp("r_elbow_y", -45.0)}, "max_speed_dps": 50.0},
        ]
        return move_dict(safe_name, "friendly shrug", keyframes, 1.5)

    if "left arm" in lowered or "raise left" in lowered:
        motors = ("l_shoulder_y", "l_elbow_y")
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 55.0},
            {"t": 0.9, "positions": {"l_shoulder_y": clamp("l_shoulder_y", -70.0), "l_elbow_y": clamp("l_elbow_y", -40.0)}, "max_speed_dps": 55.0},
        ]
        return move_dict(safe_name, "lift left arm", keyframes, 1.8)

    if "right arm" in lowered or "raise right" in lowered:
        motors = ("r_shoulder_y", "r_elbow_y")
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 55.0},
            {"t": 0.9, "positions": {"r_shoulder_y": clamp("r_shoulder_y", -70.0), "r_elbow_y": clamp("r_elbow_y", -40.0)}, "max_speed_dps": 55.0},
        ]
        return move_dict(safe_name, "lift right arm", keyframes, 1.8)

    if "both arms" in lowered or "hands up" in lowered or "raise arms" in lowered:
        motors = ("l_shoulder_y", "r_shoulder_y", "l_elbow_y", "r_elbow_y")
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 55.0},
            {"t": 1.0, "positions": {"l_shoulder_y": clamp("l_shoulder_y", -72.0), "r_shoulder_y": clamp("r_shoulder_y", -72.0), "l_elbow_y": clamp("l_elbow_y", -35.0), "r_elbow_y": clamp("r_elbow_y", -35.0)}, "max_speed_dps": 55.0},
        ]
        return move_dict(safe_name, "raise both arms", keyframes, 1.9)

    if "look left" in lowered or "turn left" in lowered:
        motors = ("head_z",)
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 40.0},
            {"t": 0.7, "positions": {"head_z": clamp("head_z", 18.0)}, "max_speed_dps": 40.0},
        ]
        return move_dict(safe_name, "look left", keyframes, 1.4)

    if "look right" in lowered or "turn right" in lowered:
        motors = ("head_z",)
        keyframes = [
            {"t": 0.0, "positions": rest(motors), "max_speed_dps": 40.0},
            {"t": 0.7, "positions": {"head_z": clamp("head_z", -18.0)}, "max_speed_dps": 40.0},
        ]
        return move_dict(safe_name, "look right", keyframes, 1.4)

    motors = ("head_z", "head_y")
    keyframes = [
        {"t": 0.0, "positions": rest(motors), "max_speed_dps": 35.0},
        {"t": 0.8, "positions": {"head_z": clamp("head_z", 10.0), "head_y": clamp("head_y", -6.0)}, "max_speed_dps": 35.0},
    ]
    return move_dict(safe_name, f"safe generated move for {request}", keyframes, 1.6)


def _safe_move_name(name: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "").strip()).strip("_")
    return value.lower()


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _hanging_blocked_status(name: str) -> str:
    pretty = str(name or "").replace("hanging_", "").replace("_", " ").strip() or "that move"
    return (
        f"I can only do the {pretty} move while I'm hanging on my hook with my feet off "
        "the ground. Say 'hanging mode on' first."
    )


def _spine_blocked_status(name: str) -> str:
    pretty = str(name or "that move").replace("_", " ")
    return f"I can't do {pretty} because it uses spine motors that are marked damaged and disabled."


def _default_moves_dir() -> Path:
    return Path(__file__).resolve().parent / "moves"


def _default_capabilities_file() -> Path:
    return Path(__file__).resolve().parent / "config" / "body_capabilities.json"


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
        "enable_hanging_mode",
        "Okay, hanging mode is on. I can move my legs freely now that I am up on my hook.",
        "excited",
        [
            re.compile(r"\bhanging\s+mode\s+(on|enabled?)\b"),
            re.compile(r"\b(enable|enter|turn\s+on|activate|start)\s+hanging\s+mode\b"),
            re.compile(r"\bi\s*('?m|am)?\s*(going\s+to\s+|gonna\s+)?(hang|hanging)\s+you\s+up\b"),
            re.compile(r"\byou\s*('?re|are)?\s*(now\s+)?(hanging|hung|on\s+the\s+hook|suspended)\b"),
            re.compile(r"\bfeet\s+(are\s+)?off\s+the\s+ground\b"),
        ],
    ),
    (
        "disable_hanging_mode",
        "Okay, hanging mode is off. I will keep my legs still for balance.",
        "neutral",
        [
            re.compile(r"\bhanging\s+mode\s+(off|disabled?)\b"),
            re.compile(r"\b(disable|turn\s+off|deactivate|stop|exit)\s+hanging\s+mode\b"),
            re.compile(r"\byou\s*('?re|are)?\s*(back\s+)?(on\s+the\s+ground|standing|down)\b"),
            re.compile(r"\b(feet|foot)\s+(back\s+)?on\s+the\s+ground\b"),
        ],
    ),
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