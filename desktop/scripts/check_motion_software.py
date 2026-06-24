"""Regression checks for Iris body-command routing and motor-safety policy.

Run this after changing movement parsing, generated movement code, body
capabilities, or move JSON files. It does not contact hardware; it verifies the
software gates that protect the damaged Poppy spine motors.
"""

from __future__ import annotations

import compileall
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = ROOT / "desktop" / "iris_desktop"
MOVES_DIR = PACKAGE_DIR / "moves"
CAPABILITIES_FILE = PACKAGE_DIR / "config" / "body_capabilities.json"
COMMAND_CASES = {
    "open both arms": "pose",
    "lift both hands": "lift_both_arms",
    "do the macarina": "macarena",
    "do the macarena dance": "macarena",
    "set head_z to 20 degrees": "pose",
}
BLOCKED_SPINE_COMMANDS = {
    "walk backward": "walk_backward",
    "walk forward": "walk_forward",
    "turn left": "turn_left",
    "dance": "dance",
    "take a bow": "bow",
}
UNSUPPORTED_AUTONOMY_COMMANDS = (
    "move autonomously",
    "move automatically",
    "move your whole body automatically",
    "walk autonomously",
    "stop autonomous motion",
    "stop moving by yourself",
)
DISABLED_MOTORS = {"abs_z", "abs_y", "abs_x", "bust_y", "bust_x"}


def main() -> int:
    """Run every local motion-safety check and print a short status report."""
    _compile_python()
    _check_command_routing()
    _check_disabled_motors()
    _check_canonical_moves()
    _check_motion_code_safety()
    _check_goto_filters_disabled_motors()
    print("motion software checks passed")
    return 0


def _compile_python() -> None:
    if not compileall.compile_dir(str(PACKAGE_DIR), quiet=1, force=True):
        raise RuntimeError(f"Python compile failed: {PACKAGE_DIR.relative_to(ROOT)}")
    print(f"compile ok: {PACKAGE_DIR.relative_to(ROOT)}")


def _check_command_routing() -> None:
    """Make sure spoken commands route to safe moves or intentional blocks."""
    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.body import SPINE_DEPENDENT_GESTURES, detect_body_command

    for text, expected in COMMAND_CASES.items():
        command = detect_body_command(text, MOVES_DIR, CAPABILITIES_FILE)
        actual = command.name if command else None
        if actual != expected:
            raise RuntimeError(f"command route failed: {text!r} -> {actual!r}, expected {expected!r}")
    for text, expected in BLOCKED_SPINE_COMMANDS.items():
        command = detect_body_command(text, MOVES_DIR, CAPABILITIES_FILE)
        actual = command.name if command else None
        if actual != expected or actual not in SPINE_DEPENDENT_GESTURES:
            raise RuntimeError(f"spine command should route to a blocked move: {text!r} -> {actual!r}")
    for text in UNSUPPORTED_AUTONOMY_COMMANDS:
        command = detect_body_command(text, MOVES_DIR, CAPABILITIES_FILE)
        if command is not None:
            raise RuntimeError(f"autonomous command should not route anymore: {text!r} -> {command.name!r}")
    print("command routing ok: desktop")


def _check_disabled_motors() -> None:
    """Verify damaged spine motors are disabled and absent from the capabilities."""
    import json

    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.robot_config import disabled_motors

    disabled = disabled_motors()
    missing = DISABLED_MOTORS - set(disabled)
    if missing:
        raise RuntimeError(f"damaged motors not disabled: {sorted(missing)}")

    capabilities = json.loads(CAPABILITIES_FILE.read_text(encoding="utf-8"))
    joints = set(capabilities.get("joints", {}))
    leaked = joints & DISABLED_MOTORS
    if leaked:
        raise RuntimeError(f"damaged motors still present in capabilities joints: {sorted(leaked)}")
    if "torso" in capabilities.get("body_parts", {}):
        raise RuntimeError("torso body part should be removed for the damaged spine")

    leftover = sorted(
        path.name
        for path in MOVES_DIR.glob("*.json")
        if any(motor in path.read_text(encoding="utf-8") for motor in DISABLED_MOTORS)
    )
    if leftover:
        raise RuntimeError(f"recorded moves still reference damaged motors: {leftover}")
    print(f"damaged-motor safety ok: {sorted(disabled)}")


def _check_canonical_moves() -> None:
    """Validate package-local move JSON against the Poppy joint limits."""
    import json

    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.body import _validate_canonical_move
    from iris_desktop.robot_config import joint_limits_degrees

    capabilities = json.loads(CAPABILITIES_FILE.read_text(encoding="utf-8"))
    joint_limits = joint_limits_degrees(capabilities)
    motor_names = set(joint_limits)
    failures: list[str] = []
    for path in sorted(MOVES_DIR.glob("*.json")):
        move = json.loads(path.read_text(encoding="utf-8"))
        ok, reason = _validate_canonical_move(move, joint_limits, motor_names)
        if not ok:
            failures.append(f"{path.name}: {reason}")
    if failures:
        raise RuntimeError("canonical move validation failed: " + "; ".join(failures))
    print(f"canonical moves ok: {len(list(MOVES_DIR.glob('*.json')))} files")


def _check_motion_code_safety() -> None:
    sys.path.insert(0, str(ROOT / "desktop"))
    try:
        from iris_desktop.movement_code import ALLOWED_METHODS, _parse_motion_code
    except ModuleNotFoundError as exc:
        if exc.name != "httpx":
            raise
        source = (PACKAGE_DIR / "movement_code.py").read_text(encoding="utf-8")
        if "start_autonomy" in source or "stop_autonomy" in source:
            raise RuntimeError("movement code source still references autonomy methods") from exc
        print("movement code safety ok: autonomy methods absent (httpx not installed for parser import)")
        return

    forbidden = {"start_autonomy", "stop_autonomy"}
    if forbidden & ALLOWED_METHODS:
        raise RuntimeError(f"autonomy methods still allowed in movement code: {sorted(forbidden & ALLOWED_METHODS)}")
    try:
        _parse_motion_code("motion.start_autonomy()", (), {"joints": {"head_y": {"min": -0.4, "max": 0.4}}})
    except ValueError:
        pass
    else:
        raise RuntimeError("movement code parser accepted motion.start_autonomy()")
    print("movement code safety ok: autonomy rejected")


def _check_goto_filters_disabled_motors() -> None:
    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.body import RestPoppyBodyController

    controller = object.__new__(RestPoppyBodyController)
    controller.motor_names = {"abs_y", "head_y", "r_shoulder_y"}
    controller.disabled_motors = frozenset({"abs_y"})
    controller._enabled_motors = set()
    controller.torque_limit_pct = 40.0
    controller._critical_motors = {"r_shoulder_y"}
    controller._joint_limits_deg = {"head_y": (-20.0, 20.0)}
    controller._rest_pose_deg = {"head_y": 0.0}
    controller._last_commanded_deg = {"head_y": 0.0}
    controller._limit_warn_at = {}

    posts: list[tuple[str, object]] = []
    enabled: list[str] = []

    def fake_post(path: str, payload: object, quiet: bool = False) -> None:
        posts.append((path, payload))

    def fake_enable(name: str) -> None:
        enabled.append(name)

    controller._post = fake_post
    controller._enable_motor = fake_enable
    controller._present_positions = lambda names: {}

    # Damaged (abs_y) and overheated (r_shoulder_y) motors must be dropped, and
    # the wild 500-degree target must be clamped into the joint limits.
    controller.goto_degrees(["abs_y", "head_y", "r_shoulder_y"], [12.0, 500.0, 30.0], 0.05)
    goto_posts = [payload for path, payload in posts if path == "/motors/goto.json"]
    if not goto_posts:
        raise RuntimeError("goto_degrees did not post the safe motor target")
    payload = goto_posts[-1]
    motors = payload.get("motors") if isinstance(payload, dict) else None
    if motors != ["head_y"] or enabled != ["head_y"]:
        raise RuntimeError(f"disabled motor filter failed: motors={motors!r}, enabled={enabled!r}")
    positions = payload.get("positions")
    if positions != [20.0]:
        raise RuntimeError(f"joint limit clamp failed: positions={positions!r}")
    duration = float(payload.get("duration", "0"))
    if duration < 20.0 / 120.0 - 1e-6:
        raise RuntimeError(f"speed cap failed: a 20 deg move was allowed in {duration:.3f}s")
    print("disabled-motor goto filter ok")
    print(f"goto safety gate ok: clamp to 20.0 deg, duration {duration:.3f}s, hot motor skipped")


if __name__ == "__main__":
    raise SystemExit(main())