from __future__ import annotations

import json
import math
import os
import queue
import shutil
import sys
import subprocess
import tempfile
import threading
import time
import wave
from array import array
from pathlib import Path
from typing import Callable, List, Optional, Tuple


VisemeCallback = Callable[[str, float, float], None]
StatusCallback = Callable[[str], None]


def visemes_for_text(text: str, duration: float) -> List[Tuple[str, float, float]]:
    phonemes: List[str] = []
    for char in text.lower():
        if char in "bmp":
            phonemes.append("MM")
        elif char in "fv":
            phonemes.append("FF")
        elif char == "a":
            phonemes.append("AA")
        elif char in "ei":
            phonemes.append("EE")
        elif char in "ou":
            phonemes.append("OH")
        elif char.isspace() or char in ".,!?;:":
            phonemes.append("rest")
    if not phonemes:
        phonemes = ["rest"]
    step = max(0.05, duration / len(phonemes))
    return [(name, step, 1.0 if name != "rest" else 0.2) for name in phonemes]


def estimate_duration(text: str, wpm: float = 145.0) -> float:
    words = max(1, len(text.split()))
    return max(0.8, words / max(80.0, wpm) * 60.0)


class OfflineRecognizer:
    def __init__(
        self,
        model_path: Path,
        backend: str = "auto",
        sample_rate: int = 16000,
        block_size: int = 4000,
        device: str = "",
        publish_partials: bool = False,
        gain: float = 1.0,
        level_report_interval: float = 0.0,
        on_status: Optional[StatusCallback] = None,
    ) -> None:
        self.model_path = model_path.expanduser()
        self.requested_backend = backend
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device or None
        self.publish_partials = publish_partials
        self.gain = max(0.05, min(12.0, float(gain or 1.0)))
        self.level_report_interval = max(0.0, float(level_report_interval or 0.0))
        self.on_status = on_status
        self.backend = "keyboard"
        self._audio_queue: "queue.Queue[bytes]" = queue.Queue()
        self._text_queue: "queue.Queue[str]" = queue.Queue()
        self._stream = None
        self._recognizer = None
        self._keyboard_thread: Optional[threading.Thread] = None
        self._muted_until = 0.0
        self._last_partial = ""
        self._last_level_report_at = 0.0

    def start(self) -> str:
        if self.requested_backend == "keyboard":
            self._start_keyboard()
            return self.backend
        if self.model_path.exists():
            try:
                import sounddevice
                import vosk

                device = _normalize_input_device(self.device)
                model = vosk.Model(str(self.model_path))
                self._recognizer = vosk.KaldiRecognizer(model, self.sample_rate)
                for method_name in ("SetWords", "SetPartialWords"):
                    method = getattr(self._recognizer, method_name, None)
                    if method is not None:
                        method(True)

                def callback(indata, frames, timestamp, status) -> None:
                    if time.monotonic() < self._muted_until:
                        return
                    if status:
                        print(f"STT input status: {status}")
                    data = _apply_int16_gain(bytes(indata), self.gain)
                    self._maybe_report_level(data)
                    self._audio_queue.put(data)

                self._stream = sounddevice.RawInputStream(
                    samplerate=self.sample_rate,
                    blocksize=self.block_size,
                    device=device,
                    dtype="int16",
                    channels=1,
                    latency="low",
                    callback=callback,
                )
                self._stream.start()
                self.backend = "vosk"
                print(f"Vosk model: {self.model_path}")
                print(_selected_input_device_label(sounddevice, device))
                if self.gain != 1.0:
                    print(f"STT microphone gain: {self.gain:.2f}x")
                self._status("listening")
                return self.backend
            except Exception as exc:
                print(f"Vosk microphone mode unavailable: {exc}")
        else:
            print(f"Vosk model not found at {self.model_path}; using keyboard input.")
        self._start_keyboard()
        return self.backend

    def _start_keyboard(self) -> None:
        if self._keyboard_thread is None:
            self._keyboard_thread = threading.Thread(target=self._keyboard_loop, daemon=True)
            self._keyboard_thread.start()
        self.backend = "keyboard"
        self._status("listening")

    def _keyboard_loop(self) -> None:
        while True:
            try:
                text = input("iris> ").strip()
            except (EOFError, OSError):
                time.sleep(0.5)
                continue
            if text:
                self._text_queue.put(text)

    def poll(self) -> Optional[str]:
        if time.monotonic() < self._muted_until:
            self._drain_audio()
            return None
        while self._recognizer is not None and not self._audio_queue.empty():
            data = self._audio_queue.get_nowait()
            if self._recognizer.AcceptWaveform(data):
                result = json.loads(self._recognizer.Result())
                text = _clean_recognized_text(result.get("text", ""))
                if text:
                    self._last_partial = ""
                    self._status("heard")
                    return text
            else:
                partial = _clean_recognized_text(json.loads(self._recognizer.PartialResult()).get("partial", ""))
                if partial and partial != self._last_partial:
                    self._last_partial = partial
                    if self.publish_partials:
                        print(f"Partial: {partial}")
                    self._status("hearing")
        try:
            text = self._text_queue.get_nowait()
            self._status("heard")
            return text
        except queue.Empty:
            return None

    def _status(self, status: str) -> None:
        if self.on_status is not None:
            self.on_status(status)

    def mute_for(self, seconds: float) -> None:
        self._muted_until = max(self._muted_until, time.monotonic() + max(0.0, seconds))
        self._drain_audio()

    def _drain_audio(self) -> None:
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                return

    def _maybe_report_level(self, data: bytes) -> None:
        if self.level_report_interval <= 0:
            return
        now = time.monotonic()
        if now - self._last_level_report_at < self.level_report_interval:
            return
        self._last_level_report_at = now
        rms, peak = _int16_audio_stats(data)
        if peak <= 0:
            print("Mic level: silence")
            return
        dbfs = 20.0 * math.log10(max(rms, 1.0) / 32768.0)
        peak_pct = peak / 32768.0 * 100.0
        clipping = " clipping" if peak >= 32600 else ""
        print(f"Mic level: rms {dbfs:.1f} dBFS, peak {peak_pct:.0f}%{clipping}")

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()


class SpeechOutput:
    def __init__(
        self,
        backend: str,
        piper_executable: Path,
        piper_voice: Path,
        audio_player: str = "auto",
        pyttsx3_rate: int = 165,
        pyttsx3_volume: float = 1.0,
        kokoro_model: Path | None = None,
        kokoro_voices: Path | None = None,
        kokoro_voice: str = "af_bella",
        kokoro_speed: float = 1.0,
    ) -> None:
        self.backend = backend
        self.piper_executable = piper_executable.expanduser()
        self.piper_voice = piper_voice.expanduser()
        self.kokoro_model = kokoro_model.expanduser() if kokoro_model is not None else Path()
        self.kokoro_voices = kokoro_voices.expanduser() if kokoro_voices is not None else Path()
        self.kokoro_voice = kokoro_voice or "af_bella"
        self.kokoro_speed = max(0.5, min(2.0, float(kokoro_speed or 1.0)))
        self.audio_player = audio_player
        self.pyttsx3_rate = pyttsx3_rate
        self.pyttsx3_volume = max(0.0, min(1.0, pyttsx3_volume))
        self._kokoro_engine = None
        self._pyttsx3_engine = None
        self._lock = threading.Lock()
        self.backend = self._choose_backend(backend)

    def _choose_backend(self, requested: str) -> str:
        requested = (requested or "auto").lower()
        if requested == "kokoro" and self._kokoro_ready():
            return "kokoro"
        if requested == "piper" and self._piper_ready():
            return "piper"
        if requested == "pyttsx3" and self._pyttsx3_ready():
            return "pyttsx3"
        if requested == "console":
            return "console"
        if self._kokoro_ready():
            return "kokoro"
        if self._piper_ready():
            return "piper"
        if self._pyttsx3_ready():
            return "pyttsx3"
        return "console"

    def _kokoro_ready(self) -> bool:
        if not self.kokoro_model.exists() or not self.kokoro_voices.exists():
            return False
        try:
            import kokoro_onnx  # noqa: F401
        except Exception:
            return False
        return True

    def _piper_ready(self) -> bool:
        executable = self._resolve_piper_executable()
        return executable is not None and self.piper_voice.exists()

    def _resolve_piper_executable(self) -> Optional[str]:
        configured = str(self.piper_executable)
        if configured and self.piper_executable.exists():
            return configured
        found = shutil.which("piper")
        return found

    def _pyttsx3_ready(self) -> bool:
        try:
            import pyttsx3  # noqa: F401
        except Exception:
            return False
        return True

    def speak_async(
        self,
        text: str,
        emotion: str,
        on_viseme: Optional[VisemeCallback] = None,
        on_done: Optional[Callable[[], None]] = None,
    ) -> None:
        def run() -> None:
            try:
                self.speak(text, emotion, on_viseme)
            finally:
                if on_done is not None:
                    on_done()

        threading.Thread(target=run, daemon=True).start()

    def speak(self, text: str, emotion: str = "neutral", on_viseme: Optional[VisemeCallback] = None) -> float:
        text = text.strip()
        if not text:
            return 0.0
        with self._lock:
            if self.backend == "kokoro":
                return self._speak_kokoro(text, on_viseme)
            if self.backend == "piper":
                return self._speak_piper(text, on_viseme)
            if self.backend == "pyttsx3":
                return self._speak_pyttsx3(text, on_viseme)
            return self._speak_console(text, emotion, on_viseme)

    def _speak_kokoro(self, text: str, on_viseme: Optional[VisemeCallback]) -> float:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            engine = self._get_kokoro_engine()
            samples, sample_rate = engine.create(text, voice=self.kokoro_voice, speed=self.kokoro_speed)
            _write_float_wav(wav_path, samples, sample_rate)
            duration = _wav_duration(wav_path) or estimate_duration(text)
            thread = _start_viseme_thread(text, duration, on_viseme)
            _play_wav(wav_path, duration, self.audio_player)
            thread.join(timeout=0.2)
            _rest(on_viseme)
            return duration
        except Exception as exc:
            print(f"Kokoro TTS unavailable: {exc}")
            if self._piper_ready():
                return self._speak_piper(text, on_viseme)
            if self._pyttsx3_ready():
                return self._speak_pyttsx3(text, on_viseme)
            return self._speak_console(text, "neutral", on_viseme)
        finally:
            try:
                os.remove(wav_path)
            except OSError:
                pass

    def _get_kokoro_engine(self):
        if self._kokoro_engine is None:
            from kokoro_onnx import Kokoro

            self._kokoro_engine = Kokoro(str(self.kokoro_model), str(self.kokoro_voices))
        return self._kokoro_engine

    def _speak_piper(self, text: str, on_viseme: Optional[VisemeCallback]) -> float:
        executable = self._resolve_piper_executable()
        if executable is None:
            return self._speak_console(text, "neutral", on_viseme)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            subprocess.run(
                [executable, "--model", str(self.piper_voice), "--output_file", wav_path],
                input=text,
                text=True,
                check=True,
                timeout=30,
            )
            duration = _wav_duration(wav_path) or estimate_duration(text)
            thread = _start_viseme_thread(text, duration, on_viseme)
            _play_wav(wav_path, duration, self.audio_player)
            thread.join(timeout=0.2)
            _rest(on_viseme)
            return duration
        finally:
            try:
                os.remove(wav_path)
            except OSError:
                pass

    def _speak_pyttsx3(self, text: str, on_viseme: Optional[VisemeCallback]) -> float:
        duration = estimate_duration(text)
        thread = _start_viseme_thread(text, duration, on_viseme)
        engine = self._get_pyttsx3_engine()
        engine.say(text)
        engine.runAndWait()
        thread.join(timeout=0.2)
        _rest(on_viseme)
        return duration

    def _get_pyttsx3_engine(self):
        if self._pyttsx3_engine is None:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.pyttsx3_rate)
            engine.setProperty("volume", self.pyttsx3_volume)
            preferred_voice = _preferred_voice(engine.getProperty("voices") or [])
            if preferred_voice is not None:
                engine.setProperty("voice", preferred_voice.id)
            self._pyttsx3_engine = engine
        return self._pyttsx3_engine

    def _speak_console(self, text: str, emotion: str, on_viseme: Optional[VisemeCallback]) -> float:
        duration = estimate_duration(text)
        thread = _start_viseme_thread(text, duration, on_viseme)
        print(f"Iris[{emotion}]: {text}")
        time.sleep(duration)
        thread.join(timeout=0.2)
        _rest(on_viseme)
        return duration


def _start_viseme_thread(text: str, duration: float, on_viseme: Optional[VisemeCallback]) -> threading.Thread:
    def run() -> None:
        for phoneme, step, intensity in visemes_for_text(text, duration):
            if on_viseme is not None:
                on_viseme(phoneme, step, intensity)
            time.sleep(step)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def _rest(on_viseme: Optional[VisemeCallback]) -> None:
    if on_viseme is not None:
        on_viseme("rest", 0.1, 0.0)


def _clean_recognized_text(text: str) -> str:
    return " ".join((text or "").split())


def list_input_devices() -> str:
    try:
        import sounddevice
    except Exception as exc:
        return f"Could not list microphones because sounddevice is unavailable: {exc}"
    try:
        devices = sounddevice.query_devices()
        default_input = int(sounddevice.default.device[0])
    except Exception as exc:
        return f"Could not list microphones: {exc}"
    lines = ["Available microphone input devices:"]
    for index, device in enumerate(devices):
        input_channels = int(device.get("max_input_channels", 0) or 0)
        if input_channels <= 0:
            continue
        marker = "*" if index == default_input else " "
        name = str(device.get("name", "unknown"))
        sample_rate = int(float(device.get("default_samplerate", 0.0) or 0.0))
        lines.append(f"{marker} {index}: {name} ({input_channels} channels, default {sample_rate} Hz)")
    if len(lines) == 1:
        lines.append("No microphone input devices were reported by the OS.")
    lines.append("Use --mic-device <index> to force Iris to listen through a specific device.")
    return "\n".join(lines)


def _normalize_input_device(device: str | None):
    value = (device or "").strip()
    if not value:
        return None
    if value.lstrip("+-").isdigit():
        return int(value)
    return value


def _selected_input_device_label(sounddevice, device) -> str:
    try:
        info = sounddevice.query_devices(device, "input")
    except Exception:
        return "Microphone device: system default"
    name = str(info.get("name", "system default"))
    sample_rate = int(float(info.get("default_samplerate", 0.0) or 0.0))
    return f"Microphone device: {name} (default {sample_rate} Hz)"


def _apply_int16_gain(data: bytes, gain: float) -> bytes:
    if not data or abs(gain - 1.0) < 0.01:
        return data
    samples = array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    for index, sample in enumerate(samples):
        boosted = int(round(sample * gain))
        samples[index] = max(-32768, min(32767, boosted))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _int16_audio_stats(data: bytes) -> tuple[float, int]:
    if not data:
        return 0.0, 0
    samples = array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0, 0
    total = 0.0
    peak = 0
    for sample in samples:
        value = abs(int(sample))
        peak = max(peak, value)
        total += float(sample) * float(sample)
    return math.sqrt(total / len(samples)), peak


def _preferred_voice(voices):
    if not voices:
        return None
    preferred_terms = ("zira", "female", "hazel")
    for voice in voices:
        haystack = f"{getattr(voice, 'name', '')} {getattr(voice, 'id', '')}".lower()
        if any(term in haystack for term in preferred_terms):
            return voice
    return voices[0]


def _wav_duration(wav_path: str) -> float:
    try:
        with wave.open(wav_path, "rb") as wav:
            return float(wav.getnframes()) / float(wav.getframerate())
    except Exception:
        return 0.0


def _play_wav(wav_path: str, duration: float, audio_player: str) -> None:
    player = audio_player
    if player == "auto":
        player = "aplay" if shutil.which("aplay") else ""
    if player:
        subprocess.run([player, wav_path], check=False, timeout=max(duration + 3.0, 5.0))
        return
    try:
        import winsound

        winsound.PlaySound(wav_path, winsound.SND_FILENAME)
        return
    except Exception:
        pass
    time.sleep(duration)