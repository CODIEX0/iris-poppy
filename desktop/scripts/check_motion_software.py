from __future__ import annotations

import compileall
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COMMAND_CASES = {
    "move autonomously": "autonomous_motion",
    "move automatically": "autonomous_motion",
    "move your whole body automatically": "autonomous_whole_body",
    "walk autonomously": "autonomous_whole_body",
    "stop autonomous motion": "stop_autonomous_motion",
    "stop moving by yourself": "stop_autonomous_motion",
    "walk backward": "walk_backward",
    "open both arms": "pose",
    "lift both hands": "lift_both_arms",
    "set head_z to 20 degrees": "pose",
}


def main() -> int:
    _compile_python()
    _check_command_routing()
    _check_autonomous_plan()
    _check_removed_poppy_neural_policy()
    print("motion software checks passed")
    return 0


def _compile_python() -> None:
    paths = [
        ROOT / "desktop" / "iris_desktop",
        ROOT / "src" / "iris_brain" / "iris_brain",
        ROOT / "src" / "iris_motion" / "iris_motion",
        ROOT / "src" / "iris_orchestrator" / "iris_orchestrator",
        ROOT / "src" / "iris_bringup" / "launch",
    ]
    for path in paths:
        if not compileall.compile_dir(str(path), quiet=1, force=True):
            raise RuntimeError(f"Python compile failed: {path.relative_to(ROOT)}")
        print(f"compile ok: {path.relative_to(ROOT)}")


def _check_command_routing() -> None:
    sys.path.insert(0, str(ROOT / "desktop"))
    sys.path.insert(0, str(ROOT / "src" / "iris_brain"))
    from iris_desktop.body import detect_body_command as detect_desktop
    from iris_brain.body_commands import detect_body_command as detect_ros

    moves_dir = ROOT / "src" / "iris_motion" / "moves"
    capabilities_file = ROOT / "src" / "iris_motion" / "config" / "body_capabilities.json"
    for label, detector in (("desktop", detect_desktop), ("ros", detect_ros)):
        for text, expected in COMMAND_CASES.items():
            command = detector(text, moves_dir, capabilities_file)
            actual = command.name if command else None
            if actual != expected:
                raise RuntimeError(f"{label} command route failed: {text!r} -> {actual!r}, expected {expected!r}")
        print(f"command routing ok: {label}")


def _check_autonomous_plan() -> None:
    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.body import _autonomous_motion_plan

    capabilities_file = ROOT / "src" / "iris_motion" / "config" / "body_capabilities.json"
    motors = {
        "head_z",
        "head_y",
        "abs_x",
        "bust_x",
        "l_shoulder_y",
        "r_shoulder_y",
        "l_hip_y",
        "r_hip_y",
        "l_knee_y",
        "r_knee_y",
    }
    upper = _autonomous_motion_plan(capabilities_file, motors, whole_body=False)
    whole = _autonomous_motion_plan(capabilities_file, motors, whole_body=True)
    if not upper or len(whole) <= len(upper):
        raise RuntimeError(f"Autonomous plan sizes look wrong: upper={len(upper)} whole={len(whole)}")

    node_source = (ROOT / "src" / "iris_motion" / "iris_motion" / "autonomous_motion_node.py").read_text(encoding="utf-8")
    if "plan = self._whole_plan if self.whole_body and not use_walker else self._upper_plan" not in node_source:
        raise RuntimeError("Whole-body autonomy can conflict with the walker pose stream")
    print(f"autonomous plans ok: upper={len(upper)} whole={len(whole)}")


def _check_removed_poppy_neural_policy() -> None:
    forbidden = ("neural_policy", "neural_motion", "use_neural_motion", "neural_enable")
    files = [ROOT / "README.md"]
    files.extend((ROOT / "src").rglob("*"))
    files.extend((ROOT / "desktop").rglob("*"))
    for path in files:
        if path == Path(__file__).resolve():
            continue
        if not path.is_file() or path.suffix.lower() in {".pyc", ".png", ".jpg", ".jpeg", ".gif", ".webp"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for token in forbidden:
            if token in text:
                raise RuntimeError(f"Found removed Poppy neural policy token {token!r} in {path.relative_to(ROOT)}")
    print("removed Poppy neural policy references ok")


if __name__ == "__main__":
    raise SystemExit(main())