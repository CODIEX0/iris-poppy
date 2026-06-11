"""Ambient awareness and conversational emotion for Iris.

Two cooperating pieces live here:

* :class:`EmotionEngine` decides which face emotion Iris should show right
  now. Emotions come from three priority levels: ambient sensor events
  (lowest), conversation sentiment from what the user or Iris said, and
  direct runtime events such as movement confirmations (highest). Each
  emotion holds for a few seconds and then decays back to neutral so the
  face always settles naturally.
* :class:`AwarenessMonitor` fuses Iris's sensors - the camera scene (YOLO
  detections, people, hands, lighting, motion), the body controller's
  thermal mood, and speech activity - into small ambient reactions: greet a
  person who arrives, notice a wave, get curious about new objects or
  movement, go tired in the dark or when motors are warm.

Both classes accept an explicit ``now`` timestamp so behaviour is fully
deterministic in tests. Neither performs network calls or moves the robot:
awareness only changes the face and may produce a short spoken comment,
which respects the no-autonomous-motion safety profile.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from typing import Optional


# Detector labels that describe people rather than "things"; these never count
# as interesting new objects.
_PERSON_LABELS = {"person", "face", "body", "hand", "smile", "eye", "profile"}

_GREETINGS = (
    "Oh, hello! I can see you now.",
    "Hi there! Good to see you.",
    "Hello! I was hoping someone would come by.",
    "Hey! Welcome back.",
)
_WAVE_COMMENTS = (
    "I see you waving. Hello!",
    "Is that a wave? Hi!",
)
_DARK_COMMENTS = (
    "It's getting quite dark in here.",
    "The room looks pretty dark now.",
)
_NEW_OBJECT_COMMENTS = (
    "Ooh, I can see a {label} now.",
    "Is that a {label} I can see?",
)


@dataclass
class AwarenessUpdate:
    """One ambient reaction: an emotion to show and an optional comment."""

    emotion: str
    hold: float = 5.0
    comment: str = ""
    reason: str = ""


class EmotionEngine:
    """Priority/decay model that picks Iris's current face emotion."""

    AMBIENT = 1
    CONVERSATION = 2
    DIRECT = 3

    def __init__(self) -> None:
        self._emotion = "neutral"
        self._priority = 0
        self._expires_at = 0.0

    def set(self, emotion: str, priority: int, hold: float, now: Optional[float] = None) -> None:
        """Adopt ``emotion`` when it outranks (or outlives) the active one."""
        emotion = (emotion or "").strip().lower()
        if not emotion:
            return
        now = time.monotonic() if now is None else now
        if priority >= self._priority or now >= self._expires_at:
            self._emotion = emotion
            self._priority = priority
            self._expires_at = now + max(0.5, hold)

    def current(self, now: Optional[float] = None) -> str:
        now = time.monotonic() if now is None else now
        if now >= self._expires_at:
            return "neutral"
        return self._emotion

    # ------------------------------------------------------------------
    # Conversation sentiment
    # ------------------------------------------------------------------

    def observe_user_text(self, text: str, now: Optional[float] = None) -> Optional[str]:
        """React emotionally to what the user just said."""
        emotion = _user_sentiment(text)
        if emotion is not None:
            self.set(emotion, self.CONVERSATION, 10.0, now)
        return emotion

    def observe_assistant_text(self, text: str, now: Optional[float] = None) -> str:
        """Choose how Iris's face should look while delivering her reply."""
        emotion = _assistant_sentiment(text)
        self.set(emotion, self.CONVERSATION, 7.0, now)
        return emotion


def _contains_any(text: str, fragments: tuple[str, ...]) -> bool:
    for fragment in fragments:
        if " " in fragment:
            if fragment in text:
                return True
        elif re.search(rf"\b{re.escape(fragment)}\b", text):
            return True
    return False


_SAD_WORDS = (
    "sad", "upset", "unhappy", "lonely", "crying", "cried", "miss you", "hurt",
    "sick", "unwell", "bad day", "angry", "mad at", "frustrated", "depressed",
    "i hate you", "you're useless", "you are useless", "stupid", "shut up",
    "i'm tired", "im tired", "exhausted", "scared", "afraid", "worried", "sorry",
)
_GREETING_WORDS = (
    "hello", "hi", "hey", "good morning", "good afternoon", "good evening",
    "howzit", "what's up", "whats up",
)
_EXCITED_WORDS = (
    "let's play", "lets play", "let's dance", "lets dance", "party", "game",
    "happy birthday", "surprise", "wow", "guess what",
)
_HAPPY_WORDS = (
    "thank you", "thanks", "awesome", "amazing", "great", "cool", "nice",
    "love", "well done", "good job", "perfect", "brilliant", "yay", "haha",
    "lol", "funny", "beautiful", "wonderful", "good girl", "proud of you",
)
_QUESTION_STARTERS = (
    "what", "why", "how", "where", "when", "who", "which", "can", "could",
    "would", "do", "does", "did", "is", "are", "will", "should", "tell me",
)


def _user_sentiment(text: str) -> Optional[str]:
    lowered = " ".join((text or "").lower().split())
    if not lowered:
        return None
    if _contains_any(lowered, _SAD_WORDS):
        return "sad"
    if _contains_any(lowered, _EXCITED_WORDS):
        return "excited"
    if _contains_any(lowered, _GREETING_WORDS):
        return "excited"
    if _contains_any(lowered, _HAPPY_WORDS):
        return "happy"
    if lowered.endswith("?") or lowered.split()[0] in _QUESTION_STARTERS:
        return "curious"
    return None


def _assistant_sentiment(text: str) -> str:
    lowered = " ".join((text or "").lower().split())
    if not lowered:
        return "happy"
    if _contains_any(lowered, ("sorry", "apologize", "apologise", "that's sad", "i can't", "i cannot")):
        return "sad"
    if "?" in lowered:
        return "curious"
    if "!" in (text or "") or _contains_any(lowered, ("wow", "great", "awesome", "amazing", "yay", "love", "exciting")):
        return "excited"
    return "happy"


class AwarenessMonitor:
    """Fuse camera, body, and speech-activity signals into ambient reactions.

    ``poll`` is cheap and safe to call every frame: it throttles itself, reads
    only already-computed state (``camera.scene()`` and the body controller's
    mood attributes), and returns at most one :class:`AwarenessUpdate`.
    """

    def __init__(
        self,
        camera,
        body,
        *,
        scene_interval: float = 0.5,
        comment_interval: float = 45.0,
        greet_cooldown: float = 90.0,
        absence_for_greeting: float = 15.0,
        comments_enabled: bool = True,
    ) -> None:
        self.camera = camera
        self.body = body
        self.scene_interval = max(0.1, scene_interval)
        self.comment_interval = max(5.0, comment_interval)
        self.greet_cooldown = max(10.0, greet_cooldown)
        self.absence_for_greeting = max(0.0, absence_for_greeting)
        self.comments_enabled = comments_enabled
        now = time.monotonic()
        self._last_poll_at = 0.0
        self._present = False
        self._present_since = 0.0
        # Start "long absent" so Iris greets the first person she sees.
        self._absent_since = now - 3600.0
        self._zero_since: Optional[float] = None
        self._seen_streak = 0
        self._last_comment_at = 0.0
        self._last_greet_at = 0.0
        self._last_wave_at = 0.0
        self._last_body_comment_at = 0.0
        self._last_dark_comment_at = 0.0
        self._dark_since: Optional[float] = None
        self._seen_labels: dict[str, float] = {}
        self._user_speaking_boost_until = 0.0

    # ------------------------------------------------------------------
    # External signals (ears)
    # ------------------------------------------------------------------

    def note_user_speaking(self, now: Optional[float] = None) -> None:
        """The microphone heard the user start speaking: stay attentive."""
        now = time.monotonic() if now is None else now
        self._user_speaking_boost_until = now + 6.0

    # ------------------------------------------------------------------
    # Main poll
    # ------------------------------------------------------------------

    def poll(self, now: Optional[float] = None) -> Optional[AwarenessUpdate]:
        now = time.monotonic() if now is None else now
        if now - self._last_poll_at < self.scene_interval:
            return None
        self._last_poll_at = now

        update = self._check_body(now)
        if update is not None:
            return update

        try:
            scene = self.camera.scene()
        except Exception:
            return None
        if scene is None:
            return None

        update = self._check_people(scene, now)
        if update is not None:
            return update
        update = self._check_wave(scene, now)
        if update is not None:
            return update
        update = self._check_new_objects(scene, now)
        if update is not None:
            return update
        update = self._check_lighting(scene, now)
        if update is not None:
            return update
        return self._check_motion(scene, now)

    # ------------------------------------------------------------------
    # Individual sensor checks
    # ------------------------------------------------------------------

    def _comment_allowed(self, now: float) -> bool:
        return self.comments_enabled and now - self._last_comment_at >= self.comment_interval

    def _take_comment(self, now: float, comment: str) -> str:
        if not comment:
            return ""
        self._last_comment_at = now
        return comment

    def _check_body(self, now: float) -> Optional[AwarenessUpdate]:
        mood = str(getattr(self.body, "current_mood", "") or "").lower()
        if mood != "tired":
            return None
        comment = ""
        if self._comment_allowed(now) and now - self._last_body_comment_at >= 120.0:
            self._last_body_comment_at = now
            status = str(getattr(self.body, "status", "") or "").strip()
            comment = self._take_comment(now, status or "My motors are getting warm, so I'll take it easy for a bit.")
        return AwarenessUpdate("tired", hold=10.0, comment=comment, reason="body warm")

    def _check_people(self, scene, now: float) -> Optional[AwarenessUpdate]:
        people = int(getattr(scene, "people_count", 0) or 0)
        if people > 0:
            self._zero_since = None
            self._seen_streak += 1
            if self._present or self._seen_streak < 2:
                return None
            absent_duration = now - self._absent_since
            self._present = True
            self._present_since = now
            if absent_duration >= self.absence_for_greeting:
                comment = ""
                if now - self._last_greet_at >= self.greet_cooldown and self._comment_allowed(now):
                    self._last_greet_at = now
                    comment = self._take_comment(now, random.choice(_GREETINGS))
                return AwarenessUpdate("excited", hold=8.0, comment=comment, reason="person arrived")
            return AwarenessUpdate("happy", hold=5.0, reason="person back")
        self._seen_streak = 0
        if self._zero_since is None:
            self._zero_since = now
        if self._present and now - self._zero_since >= 4.0:
            self._present = False
            self._absent_since = now
            return AwarenessUpdate("sad", hold=6.0, reason="person left")
        return None

    def _check_wave(self, scene, now: float) -> Optional[AwarenessUpdate]:
        hands = int(getattr(scene, "hand_count", 0) or 0)
        people = int(getattr(scene, "people_count", 0) or 0)
        motion = float(getattr(scene, "motion_level", 0.0) or 0.0)
        if hands < 1 or people < 1 or motion < 0.05:
            return None
        if now - self._last_wave_at < 60.0:
            return None
        self._last_wave_at = now
        comment = self._take_comment(now, random.choice(_WAVE_COMMENTS)) if self._comment_allowed(now) else ""
        return AwarenessUpdate("happy", hold=6.0, comment=comment, reason="wave seen")

    def _check_new_objects(self, scene, now: float) -> Optional[AwarenessUpdate]:
        novel: Optional[str] = None
        for detection in getattr(scene, "objects", ()) or ():
            label = str(getattr(detection, "label", "") or "").lower()
            confidence = float(getattr(detection, "confidence", 0.0) or 0.0)
            if not label or label in _PERSON_LABELS or confidence < 0.5:
                continue
            last_seen = self._seen_labels.get(label)
            self._seen_labels[label] = now
            if novel is None and (last_seen is None or now - last_seen > 180.0):
                novel = label
        if len(self._seen_labels) > 64:
            self._seen_labels = {label: at for label, at in self._seen_labels.items() if now - at < 600.0}
        if novel is None:
            return None
        comment = ""
        if self._comment_allowed(now):
            comment = self._take_comment(now, random.choice(_NEW_OBJECT_COMMENTS).format(label=novel))
        return AwarenessUpdate("curious", hold=6.0, comment=comment, reason=f"new object: {novel}")

    def _check_lighting(self, scene, now: float) -> Optional[AwarenessUpdate]:
        brightness = float(getattr(scene, "brightness", 0.0) or 0.0)
        summary = str(getattr(scene, "summary", "") or "")
        if summary in {"camera idle", "camera unavailable"}:
            return None
        if brightness >= 0.2:
            self._dark_since = None
            return None
        if brightness <= 0.0:
            return None
        if self._dark_since is None:
            self._dark_since = now
            return None
        if now - self._dark_since < 6.0:
            return None
        comment = ""
        if self._comment_allowed(now) and now - self._last_dark_comment_at >= 300.0:
            self._last_dark_comment_at = now
            comment = self._take_comment(now, random.choice(_DARK_COMMENTS))
        return AwarenessUpdate("tired", hold=6.0, comment=comment, reason="dark room")

    def _check_motion(self, scene, now: float) -> Optional[AwarenessUpdate]:
        motion = float(getattr(scene, "motion_level", 0.0) or 0.0)
        people = int(getattr(scene, "people_count", 0) or 0)
        if motion > 0.14 and people == 0:
            return AwarenessUpdate("curious", hold=3.0, reason="movement nearby")
        if now < self._user_speaking_boost_until:
            return AwarenessUpdate("curious", hold=2.0, reason="listening closely")
        return None
