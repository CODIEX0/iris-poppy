"""Offline speech input/output helpers used when Iris is not in Deepgram mode.

``OfflineRecognizer`` chooses keyboard, faster-whisper, or Vosk input. 
``SpeechOutput`` chooses pyttsx3, Piper, Kokoro, or console output. Both expose
small callbacks so the face can animate listening and mouth visemes while audio
is being captured or played.
"""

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
    """Offline speech recognizer with keyboard, Whisper, and Vosk backends."""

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
        whisper_model_path: Path | None = None,
        whisper_device: str = "cpu",
        whisper_compute_type: str = "int8",
        on_status: Optional[StatusCallback] = None,
    ) -> None:
        self.model_path = model_path.expanduser()
        self.whisper_model_path = whisper_model_path.expanduser() if whisper_model_path is not None else Path()
        self.whisper_device = (whisper_device or "cpu").strip()
        self.whisper_compute_type = (whisper_compute_type or "int8").strip()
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
        self._whisper_model = None
        self._whisper_audio = bytearray()
        self._whisper_seen_voice = False
        self._whisper_last_voice_at = 0.0
        self._whisper_transcribing = False
        self._whisper_thread: Optional[threading.Thread] = None
        self._whisper_min_audio_sec = float(os.getenv("IRIS_WHISPER_MIN_AUDIO_SEC", "0.75"))
        self._whisper_silence_sec = float(os.getenv("IRIS_WHISPER_SILENCE_SEC", "0.65"))
        self._whisper_max_audio_sec = float(os.getenv("IRIS_WHISPER_MAX_AUDIO_SEC", "8"))
        self._whisper_rms_threshold = float(os.getenv("IRIS_WHISPER_RMS_THRESHOLD", "650"))
        self._whisper_peak_threshold = int(os.getenv("IRIS_WHISPER_PEAK_THRESHOLD", "6500"))
        self._whisper_no_speech_threshold = float(os.getenv("IRIS_WHISPER_NO_SPEECH_THRESHOLD", "0.62"))
        self._whisper_log_prob_threshold = float(os.getenv("IRIS_WHISPER_LOG_PROB_THRESHOLD", "-1.05"))

    def start(self) -> str:
        if self.requested_backend == "keyboard":
            self._start_keyboard()
            return self.backend
        if self.requested_backend in {"auto", "whisper"} and self._start_whisper():
            return self.backend
        if self.requested_backend == "whisper":
            print("Whisper STT unavailable; trying Vosk fallback.")
        if self.requested_backend in {"auto", "vosk", "whisper"} and self._start_vosk():
            return self.backend
        self._start_keyboard()
        return self.backend

    def _start_whisper(self) -> bool:
        if not self.whisper_model_path.exists():
            if self.requested_backend == "whisper":
                print(f"Whisper model not found at {self.whisper_model_path}")
            return False
        try:
            import sounddevice
            from faster_whisper import WhisperModel

            device = _normalize_input_device(self.device)
            self._whisper_model = WhisperModel(
                str(self.whisper_model_path),
                device=self.whisper_device,
                compute_type=self.whisper_compute_type,
                local_files_only=True,
            )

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
            self.backend = "whisper"
            print(f"Whisper STT model: {self.whisper_model_path}")
            print(f"Whisper STT runtime: device={self.whisper_device}, compute={self.whisper_compute_type}")
            print(_selected_input_device_label(sounddevice, device))
            if self.gain != 1.0:
                print(f"STT microphone gain: {self.gain:.2f}x")
            self._status("listening")
            return True
        except Exception as exc:
            print(f"Whisper microphone mode unavailable: {exc}")
            self._whisper_model = None
            return False

    def _start_vosk(self) -> bool:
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
        return False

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
            self._whisper_audio.clear()
            return None
        if self.backend == "whisper":
            return self._poll_whisper()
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

    def _poll_whisper(self) -> Optional[str]:
        now = time.monotonic()
        while not self._audio_queue.empty():
            data = self._audio_queue.get_nowait()
            rms, peak = _int16_audio_stats(data)
            has_voice = rms >= self._whisper_rms_threshold or peak >= self._whisper_peak_threshold
            if has_voice:
                self._whisper_seen_voice = True
                self._whisper_last_voice_at = now
                self._status("hearing")
            self._whisper_audio.extend(data)
            duration = len(self._whisper_audio) / max(1, self.sample_rate * 2)
            if not self._whisper_seen_voice and duration > 1.5:
                del self._whisper_audio[: int(self.sample_rate * 2 * 0.75)]
            elif self._should_transcribe_whisper(now, duration):
                audio = bytes(self._whisper_audio)
                self._whisper_audio.clear()
                self._whisper_seen_voice = False
                self._start_whisper_transcription(audio)
        try:
            text = self._text_queue.get_nowait()
            self._status("heard")
            return text
        except queue.Empty:
            return None

    def _should_transcribe_whisper(self, now: float, duration: float) -> bool:
        if self._whisper_model is None or self._whisper_transcribing or not self._whisper_seen_voice:
            return False
        if duration < self._whisper_min_audio_sec:
            return False
        return now - self._whisper_last_voice_at >= self._whisper_silence_sec or duration >= self._whisper_max_audio_sec

    def _start_whisper_transcription(self, audio: bytes) -> None:
        if self._whisper_model is None:
            return
        self._whisper_transcribing = True
        self._status("thinking")

        def run() -> None:
            try:
                samples = _int16_bytes_to_float32(audio)
                segments, _info = self._whisper_model.transcribe(
                    samples,
                    language="en",
                    beam_size=1,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 650},
                    condition_on_previous_text=False,
                    without_timestamps=True,
                    no_speech_threshold=self._whisper_no_speech_threshold,
                    log_prob_threshold=self._whisper_log_prob_threshold,
                )
                usable_segments = [segment for segment in segments if _usable_whisper_segment(segment, self._whisper_no_speech_threshold, self._whisper_log_prob_threshold)]
                text = _clean_recognized_text(" ".join(segment.text for segment in usable_segments))
                if text and not _looks_like_whisper_hallucination(text):
                    self._text_queue.put(text)
            except Exception as exc:
                print(f"Whisper STT transcription failed: {exc}")
            finally:
                self._whisper_transcribing = False
                self._status("listening")

        self._whisper_thread = threading.Thread(target=run, daemon=True)
        self._whisper_thread.start()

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
    """Speak text through the selected offline TTS backend and drive visemes."""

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


def list_audio_devices() -> str:
    try:
        import sounddevice
    except Exception as exc:
        return f"Could not list audio devices because sounddevice is unavailable: {exc}"
    try:
        devices = sounddevice.query_devices()
        default_input = int(sounddevice.default.device[0])
        default_output = int(sounddevice.default.device[1])
    except Exception as exc:
        return f"Could not list audio devices: {exc}"
    lines = ["Available audio devices:", "Microphones:"]
    for index, device in enumerate(devices):
        input_channels = int(device.get("max_input_channels", 0) or 0)
        if input_channels <= 0:
            continue
        marker = "*" if index == default_input else " "
        name = str(device.get("name", "unknown"))
        sample_rate = int(float(device.get("default_samplerate", 0.0) or 0.0))
        lines.append(f"{marker} {index}: {name} ({input_channels} input channels, default {sample_rate} Hz)")
    lines.append("Speakers:")
    for index, device in enumerate(devices):
        output_channels = int(device.get("max_output_channels", 0) or 0)
        if output_channels <= 0:
            continue
        marker = "*" if index == default_output else " "
        name = str(device.get("name", "unknown"))
        sample_rate = int(float(device.get("default_samplerate", 0.0) or 0.0))
        lines.append(f"{marker} {index}: {name} ({output_channels} output channels, default {sample_rate} Hz)")
    lines.append("Use --mic-device <index> and --deepgram-output-device <index> to force specific Deepgram devices.")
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
    try:
        # Fast path: this runs for every microphone block, so vectorize when
        # numpy is available (it is already required by the Whisper STT path).
        import numpy as np

        samples = np.frombuffer(data, dtype="<i2").astype(np.float64) * gain
        return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()
    except ImportError:
        pass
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
    try:
        import numpy as np

        samples = np.frombuffer(data, dtype="<i2").astype(np.float64)
        if samples.size == 0:
            return 0.0, 0
        return float(np.sqrt(np.mean(samples * samples))), int(np.max(np.abs(samples)))
    except ImportError:
        pass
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


def _int16_bytes_to_float32(data: bytes):
    import numpy as np

    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return samples
    return samples / 32768.0


def _looks_like_whisper_hallucination(text: str) -> bool:
    normalized = _clean_recognized_text(text).lower().strip(" .!?")
    hallucination_fragments = (
        "i thought i'd write on something",
        "i thought i would write on something",
        "i don't know about you that's something",
        "thanks for watching",
        "thank you for watching",
    )
    if any(fragment in normalized for fragment in hallucination_fragments):
        return True
    return normalized in {
        "thanks for watching",
        "thank you for watching",
        "thank you",
        "you",
    }


def _usable_whisper_segment(segment, no_speech_threshold: float, log_prob_threshold: float) -> bool:
    text = _clean_recognized_text(getattr(segment, "text", ""))
    if not text:
        return False
    no_speech_prob = getattr(segment, "no_speech_prob", 0.0)
    avg_logprob = getattr(segment, "avg_logprob", 0.0)
    try:
        if float(no_speech_prob) >= no_speech_threshold:
            return False
    except (TypeError, ValueError):
        pass
    try:
        if float(avg_logprob) < log_prob_threshold:
            return False
    except (TypeError, ValueError):
        pass
    return not _looks_like_whisper_hallucination(text)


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


def _write_float_wav(wav_path: str, samples, sample_rate: int) -> None:
    import numpy as np

    audio = np.asarray(samples)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        audio = np.zeros(1, dtype=np.float32)
    audio = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    int16_audio = np.clip(audio, -1.0, 1.0)
    int16_audio = (int16_audio * 32767.0).astype("<i2")
    with wave.open(wav_path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate or 24000))
        wav.writeframes(int16_audio.tobytes())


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