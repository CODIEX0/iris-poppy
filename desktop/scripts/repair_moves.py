"""Audit and repair every move in a moves library.

Detects legacy parallel-array (radians) vs canonical keyframe (degrees) format,
migrates to canonical degrees, fixes timelines, clamps to joint limits, retimes
for the global speed cap, and runs the safety validator. The original file is
kept as a ``.bak`` and every change is reported. Repaired moves are not promoted
unless they pass validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly from the repo without installing the package.
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from iris_desktop.body import improve_move  # noqa: E402
from iris_desktop.robot_config import (  # noqa: E402
    default_rest_pose_degrees,
    joint_limits_degrees,
    load_capabilities,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair and improve move JSON files.")
    parser.add_argument(
        "--moves-dir",
        default=str(_PACKAGE_ROOT / "iris_desktop" / "moves"),
        help="Directory containing move JSON files.",
    )
    parser.add_argument(
        "--capabilities",
        default=str(_PACKAGE_ROOT / "iris_desktop" / "config" / "body_capabilities.json"),
        help="Path to body_capabilities.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report changes without writing files.",
    )
    args = parser.parse_args()

    capabilities = load_capabilities(Path(args.capabilities))
    joint_limits = joint_limits_degrees(capabilities)
    rest_pose = default_rest_pose_degrees(capabilities)
    motor_names = list(joint_limits.keys())

    moves_dir = Path(args.moves_dir)
    move_files = sorted(moves_dir.glob("*.json"))
    if not move_files:
        print(f"No move files found in {moves_dir}")
        return 1

    repaired = 0
    failed = 0
    unchanged = 0

    for move_file in move_files:
        try:
            raw_move = json.loads(move_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[SKIP] {move_file.name}: could not read ({exc})")
            failed += 1
            continue

        try:
            move, issues = improve_move(raw_move, joint_limits, rest_pose, motor_names)
        except ValueError as exc:
            print(f"[SKIP] {move_file.name}: {exc}")
            failed += 1
            continue

        if move is None:
            print(f"[FAIL] {move_file.name}: {issues[-1] if issues else 'validation failed'}")
            for issue in issues[:-1]:
                print(f"          - {issue}")
            failed += 1
            continue

        # Preserve each move's identity from its filename (legacy files have no name).
        generic = str(move.get("name", "")).strip().lower() in ("", "move")
        move["name"] = move_file.stem
        if generic or not str(move.get("description", "")).strip():
            move["description"] = move_file.stem.replace("_", " ")

        if not issues:
            print(f"[OK]   {move_file.name}: migrated to canonical (no safety changes)")
            unchanged += 1
        else:
            print(f"[FIX]  {move_file.name}:")
            for issue in issues:
                print(f"          - {issue}")
            repaired += 1

        if not args.dry_run:
            backup = move_file.with_suffix(".json.bak")
            if not backup.exists():
                backup.write_text(json.dumps(raw_move, indent=2), encoding="utf-8")
            move_file.write_text(json.dumps(move, indent=2), encoding="utf-8")

    print()
    print(f"Summary: {repaired} repaired, {unchanged} already healthy, {failed} failed.")
    if args.dry_run:
        print("(dry run — no files written)")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
