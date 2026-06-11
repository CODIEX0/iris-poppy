"""Iris face v2 - candidate upgraded face renderer (NOT wired into the app yet).

This is a separate, drop-in compatible implementation of
:class:`iris_desktop.face.FaceWindow` with a more modern "expressive robot
eyes" look: glowing rounded eyes that change shape with emotion, smooth
eased motion, organic blinking, gaze highlights, and a mouth that switches
between an equalizer (speaking), a waveform (listening), and thinking dots.

Try it without changing the app:

    python -m iris_desktop.face_v2 --preview

Preview keys:
    E next emotion   S next state    V speaking burst   B blink
    A toggle auto demo   H toggle help overlay   Esc/Q quit
    Move the mouse to steer the eyes.

If you like it, the app can adopt it later by importing ``FaceWindowV2``
in place of ``FaceWindow`` (the public API is identical).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import threading
import time
from typing import Callable, Optional, Tuple

from iris_desktop.types import EyeTarget, Touch


# Logical design space; everything scales from 800x480.
DESIGN_W, DESIGN_H = 800.0, 480.0

# Per-emotion shape/colour targets. All values are smoothly interpolated, so
# switching emotion morphs the face rather than snapping it.
EMOTION_STYLES: dict[str, dict[str, float | tuple[int, int, int]]] = {
    "neutral": {},
    "happy": {"color": (110, 235, 190), "smile": 0.85, "scale_h": 0.98, "bounce": 2.0},
    "excited": {"color": (255, 186, 96), "smile": 0.32, "scale_w": 1.1, "scale_h": 1.12, "bounce": 6.0, "glow": 1.25},
    "curious": {"color": (120, 222, 210), "asym": 0.16, "tilt": 6.0, "gaze_y": -0.06},
    "thinking": {"color": (150, 172, 255), "lid": 0.30, "gaze_x": 0.10, "gaze_y": -0.16},
    "sad": {"color": (96, 142, 215), "tilt": -13.0, "scale_h": 0.72, "gaze_y": 0.14, "glow": 0.7},
    "tired": {"color": (172, 162, 150), "lid": 0.5, "glow": 0.65, "blink_slow": 1.0},
}

DEFAULT_STYLE: dict[str, float | tuple[int, int, int]] = {
    "color": (96, 205, 255),
    "scale_w": 1.0,
    "scale_h": 1.0,
    "smile": 0.0,
    "tilt": 0.0,
    "lid": 0.06,
    "bounce": 0.0,
    "asym": 0.0,
    "gaze_x": 0.0,
    "gaze_y": 0.0,
    "glow": 1.0,
    "blink_slow": 0.0,
}

VISEME_LEVELS = {"rest": 0.10, "MM": 0.18, "FF": 0.34, "EE": 0.55, "OH": 0.82, "AA": 0.95}


def _is_low_power_device() -> bool:
    """Disable supersampling on small ARM boards such as the robot's Pi."""
    machine = os.uname().machine if hasattr(os, "uname") else ""
    return machine.startswith(("arm", "aarch64"))


class FaceWindowV2:
    """Drop-in replacement candidate for :class:`iris_desktop.face.FaceWindow`."""

    def __init__(
        self,
        width: int = 800,
        height: int = 480,
        fullscreen: bool = False,
        display: str = "",
        video_driver: str = "",
        hide_cursor: bool = False,
    ) -> None:
        if display:
            os.environ["DISPLAY"] = display
        if video_driver:
            os.environ["SDL_VIDEODRIVER"] = video_driver
        import pygame

        self.emotion = "neutral"
        self.viseme = "rest"
        self.state = "listening"
        self.eye_target = EyeTarget()
        self.on_touch: Optional[Callable[[Touch], None]] = None
        self._lock = threading.Lock()
        self._mouse_down: Optional[Tuple[int, int, float]] = None
        self._pygame = pygame
        pygame.init()
        flags = 0
        if fullscreen:
            flags = pygame.FULLSCREEN | pygame.SCALED
            try:
                info = pygame.display.Info()
                if info.current_w > 0 and info.current_h > 0:
                    width = info.current_w
                    height = info.current_h
            except pygame.error:
                pass
        self.width = width
        self.height = height
        self._screen = pygame.display.set_mode((width, height), flags)
        pygame.display.set_caption("Iris Desktop (face v2)")
        pygame.mouse.set_visible(not hide_cursor)
        self._clock = pygame.time.Clock()
        self._last_viseme_at = 0.0
        self._mirror: Optional[Callable[[dict], None]] = None

        # Render at 2x and downscale for smooth anti-aliased edges, except on
        # low-power boards where the 1x path keeps the frame rate up.
        self._render_scale = 1 if _is_low_power_device() else 2
        self._canvas = pygame.Surface((width * self._render_scale, height * self._render_scale))
        self._unit = self._render_scale * min(width / DESIGN_W, height / DESIGN_H)

        # Animated parameters, eased toward their targets every frame.
        self._cur: dict[str, float] = {}
        for key, value in DEFAULT_STYLE.items():
            if key == "color":
                r, g, b = value  # type: ignore[misc]
                self._cur.update({"color_r": float(r), "color_g": float(g), "color_b": float(b)})
            else:
                self._cur[key] = float(value)  # type: ignore[arg-type]
        self._gaze = [0.5, 0.4]
        self._blink_started = -10.0
        self._next_blink_at = time.monotonic() + random.uniform(2.0, 4.0)
        self._bar_heights = [0.0] * 11
        self._last_step_at = time.monotonic()
        self._glow_sprite = self._make_radial_sprite(256)
        self._eye_rects_screen: list[Tuple[float, float, float, float]] = []

    # ------------------------------------------------------------------
    # Public API (identical to FaceWindow)
    # ------------------------------------------------------------------

    def set_mirror(self, mirror: Optional[Callable[[dict], None]]) -> None:
        self._mirror = mirror
        if mirror is not None:
            self._notify_mirror()

    def _notify_mirror(self) -> None:
        mirror = self._mirror
        if mirror is None:
            return
        with self._lock:
            snapshot = {
                "emotion": self.emotion,
                "state": self.state,
                "viseme": self.viseme,
                "eye_x": self.eye_target.x,
                "eye_y": self.eye_target.y,
            }
        try:
            mirror(snapshot)
        except Exception:
            pass

    def set_emotion(self, emotion: str) -> None:
        with self._lock:
            self.emotion = emotion or "neutral"
        self._notify_mirror()

    def set_state(self, state: str) -> None:
        with self._lock:
            self.state = state or "listening"
        self._notify_mirror()

    def set_viseme(self, phoneme: str, duration: float = 0.1, intensity: float = 1.0) -> None:
        with self._lock:
            self.viseme = phoneme or "rest"
            if self.viseme != "rest":
                self.state = "speaking"
                self._last_viseme_at = time.monotonic()
            elif self.state == "speaking":
                self.state = "listening"
        self._notify_mirror()

    def set_eye_target(self, target: EyeTarget) -> None:
        with self._lock:
            self.eye_target = target
        self._notify_mirror()

    def step(self) -> bool:
        """Process input, advance animation, and draw one frame (60 FPS)."""
        self._handle_events()
        self._draw()
        self._pygame.display.flip()
        self._clock.tick(60)
        return True

    def close(self) -> None:
        self._pygame.quit()

    # ------------------------------------------------------------------
    # Input handling (same touch semantics as FaceWindow)
    # ------------------------------------------------------------------

    def _handle_events(self) -> None:
        pygame = self._pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt
            if event.type == pygame.MOUSEBUTTONDOWN:
                self._mouse_down = (event.pos[0], event.pos[1], time.monotonic())
            elif event.type == pygame.MOUSEBUTTONUP and self._mouse_down is not None:
                start_x, start_y, start_t = self._mouse_down
                self._mouse_down = None
                touch = self._touch_for(start_x, start_y, event.pos[0], event.pos[1], time.monotonic() - start_t)
                if self.on_touch is not None:
                    self.on_touch(touch)

    def _touch_for(self, start_x: int, start_y: int, end_x: int, end_y: int, held: float) -> Touch:
        distance = math.hypot(end_x - start_x, end_y - start_y)
        if distance > 50:
            action = "swipe"
        elif held > 0.7:
            action = "long_press"
        else:
            action = "tap"
        return Touch(self._zone_for(start_x, start_y), action)

    def _zone_for(self, x: int, y: int) -> str:
        for index, (left, top, w, h) in enumerate(self._eye_rects_screen):
            if left <= x <= left + w and top <= y <= top + h:
                return "left_eye" if index == 0 else "right_eye"
        if self.height * 0.66 <= y <= self.height * 0.92 and self.width * 0.3 <= x <= self.width * 0.7:
            return "mouth"
        return "screen"

    # ------------------------------------------------------------------
    # Animation plumbing
    # ------------------------------------------------------------------

    def _style_targets(self, emotion: str) -> dict[str, float]:
        style: dict[str, float | tuple[int, int, int]] = dict(DEFAULT_STYLE)
        style.update(EMOTION_STYLES.get(emotion, {}))
        targets: dict[str, float] = {}
        for key, value in style.items():
            if key == "color":
                r, g, b = value  # type: ignore[misc]
                targets.update({"color_r": float(r), "color_g": float(g), "color_b": float(b)})
            else:
                targets[key] = float(value)  # type: ignore[arg-type]
        return targets

    def _advance(self, dt: float, emotion: str, state: str, target: EyeTarget) -> None:
        targets = self._style_targets(emotion)
        ease = 1.0 - math.exp(-dt * 7.0)
        for key, value in targets.items():
            self._cur[key] += (value - self._cur[key]) * ease
        gaze_ease = 1.0 - math.exp(-dt * 9.0)
        self._gaze[0] += (target.x - self._gaze[0]) * gaze_ease
        self._gaze[1] += (target.y - self._gaze[1]) * gaze_ease

    def _snap(self) -> None:
        """Jump the animation to its targets (used by screenshot mode)."""
        with self._lock:
            emotion = self.emotion
            target = self.eye_target
        self._cur.update(self._style_targets(emotion))
        self._gaze = [target.x, target.y]
        self._bar_heights = [0.5] * len(self._bar_heights)

    def _blink_amount(self, now: float, slow: float) -> float:
        duration = 0.24 + 0.3 * slow
        if now >= self._next_blink_at:
            self._blink_started = now
            self._next_blink_at = now + random.uniform(2.8, 6.5) - 1.5 * slow
        progress = (now - self._blink_started) / duration
        if 0.0 <= progress <= 1.0:
            tri = 1.0 - abs(1.0 - 2.0 * progress)
            return tri * tri * (3 - 2 * tri)
        return 0.0

    def blink_now(self) -> None:
        self._next_blink_at = time.monotonic()

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _s(self, value: float) -> int:
        return int(value * self._unit)

    def _mix(self, a, b, amount: float):
        amount = max(0.0, min(1.0, amount))
        return tuple(int(a[i] + (b[i] - a[i]) * amount) for i in range(3))

    def _make_radial_sprite(self, size: int):
        """Radial gradient sprite with falloff in BOTH rgb and alpha.

        Encoding the falloff in the colour channels (not just alpha) makes the
        sprite usable for additive blits, where alpha is ignored.
        """
        pygame = self._pygame
        sprite = pygame.Surface((size, size), pygame.SRCALPHA)
        center = size / 2
        for radius in range(int(center), 0, -2):
            falloff = (1.0 - radius / center) ** 2
            value = int(255 * falloff)
            pygame.draw.circle(sprite, (value, value, value, value), (int(center), int(center)), radius)
        return sprite

    def _tinted_radial(self, size: int, tint) -> "object":
        pygame = self._pygame
        sprite = pygame.transform.smoothscale(self._glow_sprite, (size, size))
        sprite.fill(tuple(tint) + (255,), special_flags=pygame.BLEND_RGBA_MULT)
        return sprite

    def _draw(self) -> None:
        pygame = self._pygame
        with self._lock:
            emotion = self.emotion
            viseme = self.viseme
            state = self.state
            target = self.eye_target
            last_viseme_at = self._last_viseme_at
        if state == "speaking" and viseme == "rest" and time.monotonic() - last_viseme_at > 0.35:
            state = "listening"
        if emotion not in EMOTION_STYLES:
            emotion = "neutral"
        if state == "thinking" and emotion == "neutral":
            emotion = "thinking"

        now = time.monotonic()
        dt = max(0.001, min(0.1, now - self._last_step_at))
        self._last_step_at = now
        self._advance(dt, emotion, state, target)

        canvas = self._canvas
        self._draw_background(canvas, pygame, now)
        self._draw_eyes(canvas, pygame, now, state)
        self._draw_mouth(canvas, pygame, now, state, viseme)

        if self._render_scale > 1:
            pygame.transform.smoothscale(canvas, (self.width, self.height), self._screen)
        else:
            self._screen.blit(canvas, (0, 0))

    def _draw_background(self, canvas, pygame, now: float) -> None:
        height = canvas.get_height()
        strips = 24
        strip_h = height // strips + 1
        for index in range(strips):
            t = index / (strips - 1)
            color = self._mix((7, 9, 16), (18, 23, 38), t)
            pygame.draw.rect(canvas, color, pygame.Rect(0, index * strip_h, canvas.get_width(), strip_h))

    def _eye_color(self) -> tuple[int, int, int]:
        return (int(self._cur["color_r"]), int(self._cur["color_g"]), int(self._cur["color_b"]))

    def _draw_eyes(self, canvas, pygame, now: float, state: str) -> None:
        cur = self._cur
        color = self._eye_color()
        center_x = canvas.get_width() / 2
        bounce = math.sin(now * 5.2) * cur["bounce"]
        eye_y = self._s(212) + self._s(bounce)
        spread = self._s(163)
        base_w = self._s(150) * cur["scale_w"]
        base_h = self._s(184) * cur["scale_h"]
        blink = self._blink_amount(now, cur["blink_slow"])
        close = max(0.0, min(1.0, cur["lid"] + blink))

        glow_strength = cur["glow"]
        if state in {"listening", "hearing"}:
            glow_strength *= 1.1 + 0.15 * math.sin(now * 4.0)
        elif state == "speaking":
            glow_strength *= 1.2

        gaze_x = self._gaze[0] - 0.5 + cur["gaze_x"]
        gaze_y = self._gaze[1] - 0.4 + cur["gaze_y"]
        # Idle micro-drift keeps the face alive without darting around.
        gaze_x += math.sin(now * 0.7) * 0.015
        gaze_y += math.sin(now * 0.9 + 2.0) * 0.012

        self._eye_rects_screen = []
        for side, side_sign in (("left", -1), ("right", 1)):
            asym = 1.0 + cur["asym"] * (0.5 if side_sign > 0 else -0.5)
            ew = max(8, int(base_w * asym))
            eh_open = max(8, int(base_h * asym))
            eh = max(self._s(7), int(eh_open * (1.0 - 0.93 * close)))
            cx = center_x + side_sign * spread
            cy = eye_y

            glow_size = int(ew * 2.7 * glow_strength)
            if glow_size > 4:
                halo_tint = self._mix(color, (0, 0, 0), 0.45)
                halo = self._tinted_radial(glow_size, halo_tint)
                canvas.blit(halo, (cx - glow_size / 2, cy - glow_size / 2), special_flags=pygame.BLEND_RGB_ADD)

            eye = self._render_eye_surface(pygame, ew, eh, color, gaze_x, gaze_y, close)
            tilt = cur["tilt"] * side_sign
            if abs(tilt) > 0.5:
                eye = pygame.transform.rotozoom(eye, tilt, 1.0)
            rect = eye.get_rect(center=(int(cx), int(cy)))
            canvas.blit(eye, rect)
            scale = self._render_scale
            self._eye_rects_screen.append((rect.left / scale, rect.top / scale, rect.width / scale, rect.height / scale))

    def _render_eye_surface(self, pygame, ew: int, eh: int, color, gaze_x: float, gaze_y: float, close: float):
        margin = max(2, self._s(6))
        surf = pygame.Surface((ew + margin * 2, eh + margin * 2), pygame.SRCALPHA)
        body = pygame.Rect(margin, margin, ew, eh)
        radius = int(min(ew, eh) * 0.42)

        # Vertical gradient inside a rounded-rect mask.
        gradient = pygame.Surface((ew, eh), pygame.SRCALPHA)
        top_color = self._mix(color, (255, 255, 255), 0.38)
        bottom_color = self._mix(color, (8, 16, 40), 0.5)
        strips = max(24, eh // 3)
        strip_h = eh / strips
        for index in range(strips):
            t = index / max(1, strips - 1)
            pygame.draw.rect(gradient, self._mix(top_color, bottom_color, t), pygame.Rect(0, int(index * strip_h), ew, int(strip_h) + 1))
        mask = pygame.Surface((ew, eh), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), pygame.Rect(0, 0, ew, eh), border_radius=radius)
        gradient.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(gradient, body.topleft)

        # Gaze highlight: a soft bright core that follows the eye target. The
        # core is tinted toward the eye colour so the eye stays colourful
        # instead of blowing out to white.
        core_size = int(ew * 0.96)
        if core_size > 4 and close < 0.85:
            core_tint = self._mix(color, (255, 255, 255), 0.30)
            core_tint = self._mix(core_tint, (0, 0, 0), 0.35)
            core = self._tinted_radial(core_size, core_tint)
            offset_x = body.centerx + gaze_x * ew * 0.42 - core_size / 2
            offset_y = body.centery + gaze_y * eh * 0.34 - core_size / 2
            surf.blit(core, (offset_x, offset_y), special_flags=pygame.BLEND_RGB_ADD)

        # Happy/excited smile carve: scoop the bottom edge into a crescent.
        smile = self._cur["smile"]
        if smile > 0.03:
            punch = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
            carve_h = int(eh * 0.95 * smile)
            carve = pygame.Rect(0, 0, int(ew * 1.5), carve_h * 2)
            carve.center = (body.centerx, body.bottom + carve_h // 3)
            pygame.draw.ellipse(punch, (255, 255, 255, 255), carve)
            surf.blit(punch, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)

        # Small specular dot keeps the surface looking glassy.
        if close < 0.7:
            spec_r = max(2, int(ew * 0.085))
            spec_x = body.left + int(ew * 0.27 + gaze_x * ew * 0.1)
            spec_y = body.top + int(eh * 0.2 + gaze_y * eh * 0.1)
            spec_color = self._mix(color, (255, 255, 255), 0.85)
            pygame.draw.circle(surf, tuple(spec_color) + (255,), (spec_x, spec_y), spec_r)
        return surf

    def _draw_mouth(self, canvas, pygame, now: float, state: str, viseme: str) -> None:
        color = self._mix(self._eye_color(), (255, 255, 255), 0.25)
        center_x = canvas.get_width() // 2
        mouth_y = self._s(388)
        if state == "speaking" or viseme != "rest":
            self._draw_mouth_bars(canvas, pygame, now, center_x, mouth_y, color, viseme)
        elif state == "thinking":
            self._draw_mouth_dots(canvas, pygame, now, center_x, mouth_y, color)
        elif state in {"listening", "hearing", "heard"}:
            accent = self._mix(color, (255, 130, 185), 0.32)
            self._draw_mouth_wave(canvas, pygame, now, center_x, mouth_y, accent, boost=state != "listening")
        else:
            self._draw_mouth_idle(canvas, pygame, now, center_x, mouth_y, color)

    def _draw_mouth_bars(self, canvas, pygame, now: float, center_x: int, mouth_y: int, color, viseme: str) -> None:
        bars = len(self._bar_heights)
        spacing = self._s(26)
        bar_w = self._s(10)
        max_h = self._s(56)
        level = VISEME_LEVELS.get(viseme, 0.5)
        middle = (bars - 1) / 2
        start_x = center_x - spacing * (bars - 1) // 2
        for index in range(bars):
            falloff = 1.0 - abs(index - middle) / (middle + 1.0) * 0.45
            wave = 0.35 + 0.65 * abs(math.sin(now * 9.0 + index * 0.74))
            target = max(0.08, level) * wave * falloff
            self._bar_heights[index] += (target - self._bar_heights[index]) * 0.45
            height = max(self._s(5), int(max_h * self._bar_heights[index]))
            x = start_x + index * spacing
            rect = pygame.Rect(x - bar_w // 2, mouth_y - height // 2, bar_w, height)
            pygame.draw.rect(canvas, self._mix(color, (255, 255, 255), 0.2 * falloff), rect, border_radius=bar_w // 2)

    def _draw_mouth_dots(self, canvas, pygame, now: float, center_x: int, mouth_y: int, color) -> None:
        spacing = self._s(34)
        for index in (-1, 0, 1):
            phase = now * 3.4 + index * 0.85
            lift = abs(math.sin(phase)) * self._s(12)
            radius = max(3, self._s(8))
            alpha_color = self._mix(color, (255, 255, 255), 0.25 * abs(math.sin(phase)))
            pygame.draw.circle(canvas, alpha_color, (center_x + index * spacing, int(mouth_y - lift + self._s(5))), radius)

    def _draw_mouth_wave(self, canvas, pygame, now: float, center_x: int, mouth_y: int, color, boost: bool) -> None:
        span = self._s(220)
        amp = self._s(9) + self._s(4) * math.sin(now * 3.2) + (self._s(6) if boost else 0)
        points = []
        steps = 36
        for index in range(steps + 1):
            t = index / steps
            x = center_x - span // 2 + int(span * t)
            envelope = math.sin(t * math.pi)
            y = mouth_y + math.sin(now * 4.6 + t * 9.0) * amp * envelope
            points.append((x, int(y)))
        pygame.draw.lines(canvas, color, False, points, max(2, self._s(4)))

    def _draw_mouth_idle(self, canvas, pygame, now: float, center_x: int, mouth_y: int, color) -> None:
        breath = 0.5 + 0.5 * math.sin(now * 1.6)
        half = self._s(56 + 10 * breath)
        thickness = max(2, self._s(5))
        rect = pygame.Rect(center_x - half, mouth_y - thickness // 2, half * 2, thickness)
        pygame.draw.rect(canvas, self._mix(color, (130, 140, 160), 0.35), rect, border_radius=thickness // 2)


# ----------------------------------------------------------------------
# Preview / screenshot harness
# ----------------------------------------------------------------------

_PREVIEW_EMOTIONS = ("neutral", "happy", "excited", "curious", "thinking", "sad", "tired")
_PREVIEW_STATES = ("listening", "thinking", "speaking", "idle")


def _run_preview(face: FaceWindowV2, auto: bool, seconds: float) -> int:
    pygame = face._pygame
    font = None
    try:
        font = pygame.font.SysFont("consolas,menlo,monospace", 15)
    except Exception:
        pass
    show_help = True
    emotion_index = 0
    state_index = 0
    speak_until = 0.0
    next_auto_at = 0.0
    started = time.monotonic()
    print("Face v2 preview: E emotion, S state, V speak, B blink, A auto, H help, Esc quit")
    while True:
        now = time.monotonic()
        if seconds > 0 and now - started >= seconds:
            return 0
        if auto and now >= next_auto_at:
            emotion_index = (emotion_index + 1) % len(_PREVIEW_EMOTIONS)
            face.set_emotion(_PREVIEW_EMOTIONS[emotion_index])
            if emotion_index % 2 == 0:
                speak_until = now + 1.6
            next_auto_at = now + 3.2
        if now < speak_until:
            face.set_viseme(random.choice(("AA", "EE", "OH", "MM", "FF")), 0.1, 1.0)
        elif face.viseme != "rest":
            face.set_viseme("rest")
        if auto:
            face.set_eye_target(EyeTarget(0.5 + 0.34 * math.sin(now * 0.6), 0.4 + 0.2 * math.sin(now * 0.41 + 1.2)))

        for event in pygame.event.get((pygame.KEYDOWN, pygame.MOUSEMOTION)):
            if event.type == pygame.MOUSEMOTION and not auto:
                face.set_eye_target(EyeTarget(event.pos[0] / face.width, event.pos[1] / face.height))
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return 0
                if event.key == pygame.K_e:
                    emotion_index = (emotion_index + 1) % len(_PREVIEW_EMOTIONS)
                    face.set_emotion(_PREVIEW_EMOTIONS[emotion_index])
                elif event.key == pygame.K_s:
                    state_index = (state_index + 1) % len(_PREVIEW_STATES)
                    face.set_state(_PREVIEW_STATES[state_index])
                elif event.key == pygame.K_v:
                    speak_until = now + 1.8
                elif event.key == pygame.K_b:
                    face.blink_now()
                elif event.key == pygame.K_a:
                    auto = not auto
                elif event.key == pygame.K_h:
                    show_help = not show_help

        try:
            face.step()
        except KeyboardInterrupt:
            return 0
        if font is not None and show_help:
            lines = (
                f"emotion: {face.emotion}   state: {face.state}   viseme: {face.viseme}   auto: {'on' if auto else 'off'}",
                "E emotion  S state  V speak  B blink  A auto  H hide  Esc quit",
            )
            for index, line in enumerate(lines):
                face._screen.blit(font.render(line, True, (170, 190, 210)), (12, 10 + index * 20))
            pygame.display.flip()


def _run_shots(face: FaceWindowV2, out_dir: str) -> int:
    """Render one settled frame per emotion/state and save PNGs (for review)."""
    pygame = face._pygame
    os.makedirs(out_dir, exist_ok=True)
    presets = [(emotion, "listening", "rest") for emotion in _PREVIEW_EMOTIONS]
    presets += [("neutral", "speaking", "AA"), ("neutral", "thinking", "rest"), ("happy", "speaking", "OH"), ("neutral", "idle", "rest")]
    for emotion, state, viseme in presets:
        face.set_emotion(emotion)
        face.set_state(state)
        face.viseme = viseme
        if viseme != "rest":
            face._last_viseme_at = time.monotonic()
        face.set_eye_target(EyeTarget(0.5, 0.4))
        face._snap()
        for _ in range(6):
            face._draw()
        path = os.path.join(out_dir, f"face_v2_{emotion}_{state}.png")
        pygame.image.save(face._screen, path)
        print(f"saved {path}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Preview the candidate Iris face v2 renderer.")
    parser.add_argument("--preview", action="store_true", help="Open the interactive preview window.")
    parser.add_argument("--auto", action=argparse.BooleanOptionalAction, default=True, help="Cycle emotions automatically in the preview.")
    parser.add_argument("--seconds", type=float, default=0.0, help="Exit the preview after this many seconds (0 keeps it open).")
    parser.add_argument("--shots", default="", help="Render a settled PNG per emotion/state into this directory, then exit.")
    parser.add_argument("--width", type=int, default=int(os.getenv("IRIS_FACE_WIDTH", "800")))
    parser.add_argument("--height", type=int, default=int(os.getenv("IRIS_FACE_HEIGHT", "480")))
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--video-driver", default="", help="SDL video driver override (use 'dummy' for headless tests).")
    parser.add_argument("--hide-cursor", action="store_true")
    args = parser.parse_args(argv)
    if not args.preview and not args.shots:
        parser.error("nothing to do: pass --preview or --shots DIR")
    face = FaceWindowV2(args.width, args.height, args.fullscreen, "", args.video_driver, args.hide_cursor)
    try:
        if args.shots:
            return _run_shots(face, args.shots)
        return _run_preview(face, args.auto, args.seconds)
    finally:
        face.close()


if __name__ == "__main__":
    raise SystemExit(main())
