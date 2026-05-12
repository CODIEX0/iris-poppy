"""Procedural autonomous motion and supervised gait training for Iris.

This node intentionally does not use a learned model. It cycles through safe,
data-driven body poses and can hand off whole-body autonomous walking to the
walk controller. IMU and e-stop gates stop the motion when the body is unsafe.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, String


AUTONOMOUS_COMMANDS = {"autonomous_motion", "autonomous_whole_body"}
STOP_COMMANDS = {"stop_autonomous_motion", "idle", "stop_walk"}


def _roll_pitch_from_imu(msg: Imu) -> tuple[float, float]:
    q = msg.orientation
    sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
    cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    return roll, pitch


def _default_capabilities_file() -> Path:
    return Path(get_package_share_directory("iris_motion")) / "config" / "body_capabilities.json"


class AutonomousMotionNode(Node):
    def __init__(self) -> None:
        super().__init__("autonomous_motion_node")
        self.declare_parameter("enabled", False)
        self.declare_parameter("capabilities_file", "")
        self.declare_parameter("rate_hz", 12.0)
        self.declare_parameter("require_imu", True)
        self.declare_parameter("require_imu_for_whole_body", True)
        self.declare_parameter("max_tilt_deg", 12.0)
        self.declare_parameter("tilt_slowdown_deg", 6.0)
        self.declare_parameter("min_motion_scale", 0.35)
        self.declare_parameter("max_motion_scale", 1.0)
        self.declare_parameter("adaptation_rate", 0.06)
        self.declare_parameter("pose_duration_sec", 0.7)
        self.declare_parameter("pose_pause_sec", 0.12)
        self.declare_parameter("command_timeout_sec", 20.0)
        self.declare_parameter("whole_body_uses_walk_controller", True)
        self.declare_parameter("walk_command_interval_sec", 4.0)

        self.enabled = bool(self.get_parameter("enabled").value)
        self.whole_body = False
        self.motion_scale = float(self.get_parameter("min_motion_scale").value)
        self._latest_imu: Optional[Imu] = None
        self._estop = False
        self._last_command_at = time.monotonic()
        self._last_pose_at = 0.0
        self._pose_index = 0
        self._last_walk_at = 0.0
        self._walk_index = 0
        self._capabilities = self._load_capabilities()
        self._upper_plan = self._make_plan(False)
        self._whole_plan = self._make_plan(True)

        self._pose_pub = self.create_publisher(String, "/motion/pose_command", 10)
        self._walk_pub = self.create_publisher(String, "/motion/walk_command", 10)
        self._state_pub = self.create_publisher(String, "/motion/autonomy_state", 10)
        self.create_subscription(String, "/motion/autonomy_command", self._on_command, 10)
        self.create_subscription(String, "/body/command", self._on_command, 10)
        self.create_subscription(Imu, "/imu/data", self._on_imu, 20)
        self.create_subscription(Bool, "/safety/estop", self._on_estop, 10)

        rate = float(self.get_parameter("rate_hz").value)
        self.create_timer(1.0 / max(1.0, rate), self._tick)
        self.get_logger().info(
            f"autonomous_motion_node up enabled={self.enabled} upper_steps={len(self._upper_plan)} whole_steps={len(self._whole_plan)}"
        )

    def _load_capabilities(self) -> dict[str, Any]:
        raw = str(self.get_parameter("capabilities_file").value or "").strip()
        path = Path(raw).expanduser() if raw else _default_capabilities_file()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.get_logger().warn(f"autonomy capabilities unavailable: {path} ({exc})")
            return {}
        return payload if isinstance(payload, dict) else {}

    def _make_plan(self, whole_body: bool) -> list[dict[str, float]]:
        sequence = [
            ("head", "left"),
            ("head", "right"),
            ("head", "center"),
            ("both_arms", "open"),
            ("both_arms", "forward"),
            ("both_arms", "down"),
            ("torso", "left"),
            ("torso", "right"),
            ("torso", "center"),
        ]
        if whole_body:
            sequence.extend([
                ("left_leg", "forward"),
                ("left_leg", "down"),
                ("right_leg", "forward"),
                ("right_leg", "down"),
                ("left_knee", "bend"),
                ("left_knee", "straight"),
                ("right_knee", "bend"),
                ("right_knee", "straight"),
            ])
        return [targets for part, direction in sequence if (targets := self._targets(part, direction))]

    def _targets(self, part: str, direction: str) -> dict[str, float]:
        body_parts = self._capabilities.get("body_parts", {}) if isinstance(self._capabilities, dict) else {}
        joints = self._capabilities.get("joints", {}) if isinstance(self._capabilities, dict) else {}
        part_spec = body_parts.get(part, {}) if isinstance(body_parts, dict) else {}
        directions = part_spec.get("directions", {}) if isinstance(part_spec, dict) else {}
        raw = directions.get(direction, {}) if isinstance(directions, dict) else {}
        if not isinstance(raw, dict):
            return {}
        output: dict[str, float] = {}
        for name, value in raw.items():
            spec = joints.get(name, {}) if isinstance(joints, dict) else {}
            lower = float(spec.get("min", -1.6)) if isinstance(spec, dict) else -1.6
            upper = float(spec.get("max", 1.6)) if isinstance(spec, dict) else 1.6
            output[str(name)] = max(lower, min(upper, float(value)))
        return output

    def _on_command(self, msg: String) -> None:
        name = ""
        try:
            payload = json.loads(msg.data or "{}")
            name = str(payload.get("name", "")) if isinstance(payload, dict) else ""
        except (TypeError, ValueError, json.JSONDecodeError):
            name = (msg.data or "").strip()
        if name in AUTONOMOUS_COMMANDS:
            self.enabled = True
            self.whole_body = name == "autonomous_whole_body"
            self._last_command_at = time.monotonic()
            self._pose_index = 0
            self._publish_state("running")
            self.get_logger().info(f"autonomy enabled whole_body={self.whole_body}")
        elif name in STOP_COMMANDS:
            self.enabled = False
            self._publish_state("stopped")
            self.get_logger().info("autonomy stopped")

    def _on_imu(self, msg: Imu) -> None:
        self._latest_imu = msg

    def _on_estop(self, msg: Bool) -> None:
        self._estop = bool(msg.data)
        if self._estop:
            self.enabled = False
            self._publish_state("estop")

    def _tick(self) -> None:
        if not self.enabled or self._estop:
            return
        if time.monotonic() - self._last_command_at > float(self.get_parameter("command_timeout_sec").value):
            self.enabled = False
            self._publish_state("timeout")
            return
        tilt = self._tilt_magnitude()
        if tilt is None and self._imu_is_required_for_current_mode():
            return
        if tilt is not None and tilt > math.radians(float(self.get_parameter("max_tilt_deg").value)):
            self.enabled = False
            self._publish_state("tilt_stop")
            self.get_logger().warn("autonomy stopped: tilt gate")
            return
        self._adapt_motion_scale(tilt or 0.0)
        now = time.monotonic()
        duration = float(self.get_parameter("pose_duration_sec").value)
        pause = float(self.get_parameter("pose_pause_sec").value)
        if now - self._last_pose_at >= duration + pause:
            self._last_pose_at = now
            self._publish_next_pose(duration)
        if self.whole_body and bool(self.get_parameter("whole_body_uses_walk_controller").value):
            interval = float(self.get_parameter("walk_command_interval_sec").value)
            if now - self._last_walk_at >= interval:
                self._last_walk_at = now
                self._publish_next_walk_command()

    def _tilt_magnitude(self) -> Optional[float]:
        if self._latest_imu is None:
            return None
        roll, pitch = _roll_pitch_from_imu(self._latest_imu)
        return max(abs(roll), abs(pitch))

    def _imu_is_required_for_current_mode(self) -> bool:
        if bool(self.get_parameter("require_imu").value):
            return True
        return self.whole_body and bool(self.get_parameter("require_imu_for_whole_body").value)

    def _adapt_motion_scale(self, tilt: float) -> None:
        lower = float(self.get_parameter("min_motion_scale").value)
        upper = float(self.get_parameter("max_motion_scale").value)
        rate = float(self.get_parameter("adaptation_rate").value)
        slowdown = math.radians(float(self.get_parameter("tilt_slowdown_deg").value))
        if tilt > slowdown:
            self.motion_scale = max(lower, self.motion_scale - rate)
        else:
            self.motion_scale = min(upper, self.motion_scale + rate * 0.35)

    def _publish_next_pose(self, duration: float) -> None:
        use_walker = bool(self.get_parameter("whole_body_uses_walk_controller").value)
        plan = self._whole_plan if self.whole_body and not use_walker else self._upper_plan
        if not plan:
            return
        raw_targets = plan[self._pose_index % len(plan)]
        self._pose_index += 1
        targets = {name: value * self.motion_scale for name, value in raw_targets.items()}
        payload = {
            "name": "pose",
            "source": "autonomous_motion_node",
            "speed_scale": 1.0,
            "duration": max(0.1, duration),
            "targets": targets,
        }
        self._pose_pub.publish(String(data=json.dumps(payload)))

    def _publish_next_walk_command(self) -> None:
        commands = ["walk_forward", "stand_balanced", "turn_left", "stand_balanced", "turn_right", "stand_balanced"]
        name = commands[self._walk_index % len(commands)]
        self._walk_index += 1
        payload = {"name": name, "speed_scale": max(0.25, min(1.0, self.motion_scale)), "source": "autonomous_motion_node"}
        self._walk_pub.publish(String(data=json.dumps(payload)))

    def _publish_state(self, state: str) -> None:
        self._state_pub.publish(String(data=json.dumps({"state": state, "scale": self.motion_scale, "whole_body": self.whole_body})))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AutonomousMotionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
