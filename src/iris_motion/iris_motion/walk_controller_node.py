"""Conservative whole-body walking controller for Iris.

This node is intentionally cautious: it generates small cyclic joint targets and
relies on the IMU e-stop plus balance_node trims for hardware safety. It is a
starter gait, not a certified humanoid locomotion stack.
"""
from __future__ import annotations

import json
import math
import time
from typing import Optional

import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


WALK_COMMANDS = {
    "walk_forward",
    "walk_backward",
    "turn_left",
    "turn_right",
    "step_left",
    "step_right",
    "stand_balanced",
    "stop_walk",
}

LEG_JOINTS = [
    "l_hip_x",
    "l_hip_z",
    "l_hip_y",
    "l_knee_y",
    "l_ankle_y",
    "r_hip_x",
    "r_hip_z",
    "r_hip_y",
    "r_knee_y",
    "r_ankle_y",
    "abs_x",
    "abs_y",
    "bust_x",
    "bust_y",
    "l_shoulder_y",
    "r_shoulder_y",
]


def _duration(seconds: float) -> Duration:
    msg = Duration()
    msg.sec = int(seconds)
    msg.nanosec = int((seconds - int(seconds)) * 1e9)
    return msg


def _roll_pitch_from_imu(msg: Imu) -> tuple[float, float]:
    q = msg.orientation
    sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
    cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    return roll, pitch


class WalkControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("walk_controller_node")
        self.declare_parameter("enabled", False)
        self.declare_parameter("publish_rate_hz", 30.0)
        self.declare_parameter("gait_frequency_hz", 0.42)
        self.declare_parameter("command_timeout_sec", 8.0)
        self.declare_parameter("require_imu", True)
        self.declare_parameter("max_tilt_deg", 12.0)
        self.declare_parameter("step_hip_rad", 0.14)
        self.declare_parameter("step_knee_rad", 0.30)
        self.declare_parameter("step_ankle_rad", 0.11)
        self.declare_parameter("hip_roll_rad", 0.055)
        self.declare_parameter("turn_hip_z_rad", 0.075)
        self.declare_parameter("arm_swing_rad", 0.12)
        self.declare_parameter("trajectory_point_sec", 0.12)
        self.declare_parameter("adaptive_gait", True)
        self.declare_parameter("target_smoothing", 0.35)
        self.declare_parameter("tilt_slowdown_deg", 6.0)
        self.declare_parameter("min_stride_scale", 0.35)
        self.declare_parameter("max_stride_scale", 1.0)
        self.declare_parameter("adaptation_rate", 0.08)

        self.enabled = bool(self.get_parameter("enabled").value)
        self.mode = "stand_balanced" if self.enabled else "stop_walk"
        self.speed_scale = 1.0
        self._adaptive_stride_scale = float(self.get_parameter("min_stride_scale").value)
        self.phase = 0.0
        self._last_step = time.monotonic()
        self._last_command = time.monotonic()
        self._latest_imu: Optional[Imu] = None
        self._estop = False
        self._step_until: Optional[float] = None
        self._last_targets: dict[str, float] = {}

        self._cmd_pub = self.create_publisher(JointTrajectory, "/joint_commands", 10)
        self.create_subscription(String, "/motion/walk_command", self._on_walk_command, 10)
        self.create_subscription(String, "/body/command", self._on_body_command, 10)
        self.create_subscription(Bool, "/safety/estop", self._on_estop, 10)
        self.create_subscription(Imu, "/imu/data", self._on_imu, 20)

        rate = float(self.get_parameter("publish_rate_hz").value)
        self.create_timer(1.0 / max(1.0, rate), self._tick)
        self.get_logger().info(
            f"walk_controller_node up enabled={self.enabled} mode={self.mode} rate={rate:.1f}Hz"
        )

    def _on_walk_command(self, msg: String) -> None:
        self._apply_command(msg.data)

    def _on_body_command(self, msg: String) -> None:
        self._apply_command(msg.data)

    def _apply_command(self, raw: str) -> None:
        name = ""
        speed_scale = 1.0
        try:
            payload = json.loads(raw or "{}")
            name = str(payload.get("name", ""))
            speed_scale = float(payload.get("speed_scale", 1.0) or 1.0)
        except (TypeError, ValueError, json.JSONDecodeError):
            name = (raw or "").strip()
        if name not in WALK_COMMANDS:
            return
        self.speed_scale = max(0.2, min(1.5, speed_scale))
        self.enabled = name != "stop_walk"
        self.mode = "stand_balanced" if name == "stop_walk" else name
        if name in {"step_left", "step_right"}:
            self._step_until = time.monotonic() + 2.0 / max(0.2, self.speed_scale)
        else:
            self._step_until = None
        self.phase = 0.0
        self._last_command = time.monotonic()
        self.get_logger().info(f"walk command: {name} speed={self.speed_scale:.2f}")

    def _on_estop(self, msg: Bool) -> None:
        self._estop = bool(msg.data)
        if self._estop:
            self.enabled = False
            self.mode = "stop_walk"

    def _on_imu(self, msg: Imu) -> None:
        self._latest_imu = msg

    def _tick(self) -> None:
        now = time.monotonic()
        dt = max(1e-3, now - self._last_step)
        self._last_step = now
        if self._estop:
            return
        if now - self._last_command > float(self.get_parameter("command_timeout_sec").value):
            if self.mode not in {"stand_balanced", "stop_walk"}:
                self.mode = "stand_balanced"
                self.enabled = True
        if not self.enabled:
            return
        if not self._tilt_is_safe():
            self.enabled = False
            self.mode = "stop_walk"
            self.get_logger().warn("walk stopped: tilt/IMU gate is not safe")
            return
        self._adapt_gait_scale()
        self.phase = (self.phase + dt * float(self.get_parameter("gait_frequency_hz").value) * self.speed_scale) % 1.0
        if self._step_until is not None and now >= self._step_until:
            self.mode = "stand_balanced"
            self._step_until = None
        self._publish_targets(self._smooth_targets(self._targets_for_mode(self.mode, self.phase)))

    def _tilt_is_safe(self) -> bool:
        tilt = self._tilt_magnitude()
        if tilt is None:
            return not bool(self.get_parameter("require_imu").value)
        limit = math.radians(float(self.get_parameter("max_tilt_deg").value))
        return tilt <= limit

    def _tilt_magnitude(self) -> Optional[float]:
        if self._latest_imu is None:
            return None
        roll, pitch = _roll_pitch_from_imu(self._latest_imu)
        return max(abs(roll), abs(pitch))

    def _adapt_gait_scale(self) -> None:
        if not bool(self.get_parameter("adaptive_gait").value):
            self._adaptive_stride_scale = 1.0
            return
        lower = float(self.get_parameter("min_stride_scale").value)
        upper = float(self.get_parameter("max_stride_scale").value)
        rate = float(self.get_parameter("adaptation_rate").value)
        tilt = self._tilt_magnitude()
        if tilt is None:
            self._adaptive_stride_scale = max(lower, min(upper, self._adaptive_stride_scale))
            return
        slowdown = math.radians(float(self.get_parameter("tilt_slowdown_deg").value))
        if tilt > slowdown:
            self._adaptive_stride_scale = max(lower, self._adaptive_stride_scale - rate)
        else:
            self._adaptive_stride_scale = min(upper, self._adaptive_stride_scale + rate * 0.35)

    def _smooth_targets(self, targets: dict[str, float]) -> dict[str, float]:
        alpha = max(0.0, min(1.0, float(self.get_parameter("target_smoothing").value)))
        if not self._last_targets or alpha >= 1.0:
            self._last_targets = dict(targets)
            return targets
        smoothed = {}
        for name, value in targets.items():
            previous = self._last_targets.get(name, 0.0)
            smoothed[name] = previous + (float(value) - previous) * alpha
        self._last_targets = smoothed
        return smoothed

    def _targets_for_mode(self, mode: str, phase: float) -> dict[str, float]:
        if mode in {"stand_balanced", "stop_walk"}:
            return {name: 0.0 for name in LEG_JOINTS}

        stride = self._adaptive_stride_scale
        step_hip = float(self.get_parameter("step_hip_rad").value) * stride
        step_knee = float(self.get_parameter("step_knee_rad").value) * stride
        step_ankle = float(self.get_parameter("step_ankle_rad").value) * stride
        hip_roll = float(self.get_parameter("hip_roll_rad").value) * stride
        turn_hip_z = float(self.get_parameter("turn_hip_z_rad").value) * stride
        arm_swing = float(self.get_parameter("arm_swing_rad").value) * max(0.5, stride)

        wave = math.sin(phase * math.tau)
        left_swing = max(0.0, wave)
        right_swing = max(0.0, -wave)
        support_shift = math.sin(phase * math.tau)
        direction = -1.0 if mode == "walk_forward" else 1.0 if mode == "walk_backward" else 0.0
        turn = 0.0
        lateral = 0.0
        if mode == "turn_left":
            turn = 1.0
            direction = -0.45
        elif mode == "turn_right":
            turn = -1.0
            direction = -0.45
        elif mode == "step_left":
            lateral = 1.0
            left_swing = max(left_swing, 0.55)
            right_swing = 0.0
        elif mode == "step_right":
            lateral = -1.0
            right_swing = max(right_swing, 0.55)
            left_swing = 0.0

        targets = {name: 0.0 for name in LEG_JOINTS}
        targets["l_hip_y"] = direction * step_hip * left_swing
        targets["r_hip_y"] = direction * step_hip * right_swing
        targets["l_knee_y"] = step_knee * left_swing
        targets["r_knee_y"] = step_knee * right_swing
        targets["l_ankle_y"] = -step_ankle * left_swing
        targets["r_ankle_y"] = -step_ankle * right_swing
        targets["l_hip_x"] = -hip_roll * support_shift + lateral * hip_roll
        targets["r_hip_x"] = -hip_roll * support_shift + lateral * hip_roll
        targets["l_hip_z"] = turn * turn_hip_z * left_swing
        targets["r_hip_z"] = turn * turn_hip_z * right_swing
        targets["abs_x"] = hip_roll * support_shift * 0.45
        targets["bust_x"] = -hip_roll * support_shift * 0.35
        targets["l_shoulder_y"] = -0.08 - arm_swing * wave
        targets["r_shoulder_y"] = -0.08 + arm_swing * wave
        return targets

    def _publish_targets(self, targets: dict[str, float]) -> None:
        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = list(targets.keys())
        point = JointTrajectoryPoint()
        point.positions = [float(targets[name]) for name in msg.joint_names]
        point.time_from_start = _duration(float(self.get_parameter("trajectory_point_sec").value))
        msg.points.append(point)
        self._cmd_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WalkControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
