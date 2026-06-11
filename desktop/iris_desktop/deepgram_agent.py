"""Deepgram Agent API bridge for online voice conversation.

This module owns the bidirectional WebSocket session: microphone audio goes to
Deepgram, streamed TTS audio comes back, and transcript/status events are passed
to the app. The app injects safety messages here when Iris needs to speak a
motor-health warning before or instead of moving.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from array import array
from typing import Callable, Optional


TextCallback = Callable[[str, str], None]
VisemeCallback = Callable[[str, float, float], None]
PromptContextCallback = Callable[[str], Optional[str]]


class DeepgramAgent:
    """Own one Deepgram Agent WebSocket session and its audio streams."""

    def __init__(
        self,
        api_key: str,
        prompt: str,
        url: str = "wss://agent.deepgram.com/v1/agent/converse",
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        listen_model: str = "nova-3",
        speak_model: str = "aura-2-thalia-en",
        think_provider: str = "open_ai",
        think_model: str = "gpt-4o-mini",
        websocket_ping_interval: Optional[float] = None,
        websocket_ping_timeout: Optional[float] = None,
        input_device: str | None = "",
        output_device: str | None = "",
        input_level_report_seconds: float = 0.0,
        greeting: str = "Hi, I am Iris. I am ready to test voice mode.",
        echo_guard_seconds: float = 0.45,
        text_dedupe_seconds: float = 1.0,
        max_reconnect_attempts: int = 5,
        reconnect_base_delay: float = 0.75,
        reconnect_max_delay: float = 5.0,
        on_text: Optional[TextCallback] = None,
        on_viseme: Optional[VisemeCallback] = None,
        prompt_context: Optional[PromptContextCallback] = None,
    ) -> None:
        self.api_key = api_key
        self.prompt = prompt
        self.url = url
        self.input_sample_rate = input_sample_rate
        self.output_sample_rate = output_sample_rate
        self.listen_model = listen_model
        self.speak_model = speak_model
        self.think_provider = think_provider
        self.think_model = think_model
        self.websocket_ping_interval = websocket_ping_interval
        self.websocket_ping_timeout = websocket_ping_timeout
        self.input_device = input_device or ""
        self.output_device = output_device or ""
        self.input_level_report_seconds = max(0.0, float(input_level_report_seconds or 0.0))
        self.greeting = greeting
        self.echo_guard_seconds = echo_guard_seconds
        self.text_dedupe_seconds = text_dedupe_seconds
        self.max_reconnect_attempts = max(0, int(max_reconnect_attempts))
        self.reconnect_base_delay = max(0.1, float(reconnect_base_delay))
        self.reconnect_max_delay = max(self.reconnect_base_delay, float(reconnect_max_delay))
        self.on_text = on_text
        self.on_viseme = on_viseme
        self.prompt_context = prompt_context
        self.error: Optional[BaseException] = None
        self._stop: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._audio_queue: Optional[asyncio.Queue[bytes]] = None
        self._websocket = None
        self._input_stream = None
        self._output_stream = None
        self._input_thread: threading.Thread | None = None
        self._input_stop = threading.Event()
        self._viseme_index = 0
        self._input_muted_until = 0.0
        self._last_text_event: tuple[str, str, float] | None = None
        self._last_prompt_context = prompt
        self._last_input_level_report_at = 0.0
        self._last_input_status = ""
        self._last_output_status = ""

    def stop_from_thread(self) -> None:
        if self._loop is None or self._stop is None or self._loop.is_closed():
            return
        try:
            self._loop.call_soon_threadsafe(self._stop.set)
        except RuntimeError:
            return

    def inject_message(self, text: str) -> bool:
        """Thread-safe: make the agent speak ``text`` (used for reminders/alarms)."""
        message = (text or "").strip()
        if not message:
            return False
        loop = self._loop
        if loop is None or self._websocket is None or loop.is_closed():
            return False
        try:
            loop.call_soon_threadsafe(self._schedule_inject, message)
        except RuntimeError:
            return False
        return True

    def _schedule_inject(self, message: str) -> None:
        websocket = self._websocket
        if websocket is None:
            return
        asyncio.ensure_future(self._send_inject(websocket, message))

    async def _send_inject(self, websocket, message: str) -> None:
        try:
            await websocket.send(json.dumps({"type": "InjectAgentMessage", "content": message}))
        except Exception:
            return

    def update_prompt(self, prompt: str) -> bool:
        """Thread-safe: replace the agent prompt with fresh sensor context.

        Used by the live vision streamer to keep the agent's camera knowledge
        current. Returns False when the websocket is down so callers can retry
        later instead of losing the update.
        """
        text = (prompt or "").strip()
        if not text or text == self._last_prompt_context:
            return False
        loop = self._loop
        if loop is None or self._websocket is None or loop.is_closed():
            return False
        try:
            loop.call_soon_threadsafe(self._schedule_prompt_update, text)
        except RuntimeError:
            return False
        return True

    def _schedule_prompt_update(self, prompt: str) -> None:
        websocket = self._websocket
        if websocket is None:
            return
        asyncio.ensure_future(self._send_prompt_update(websocket, prompt))

    async def _send_prompt_update(self, websocket, prompt: str) -> None:
        if prompt == self._last_prompt_context:
            return
        self._last_prompt_context = prompt
        try:
            await websocket.send(json.dumps({"type": "UpdatePrompt", "prompt": prompt}))
        except Exception:
            return

    async def run(self) -> None:
        """Connect, stream microphone audio, receive agent events, and reconnect."""
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        self._audio_queue = asyncio.Queue()
        try:
            import sounddevice
            import websockets
        except BaseException as exc:
            self.error = exc
            raise

        headers = {"Authorization": f"Token {self.api_key}"}
        audio_started = False
        attempt = 0
        try:
            while not self._stop.is_set():
                try:
                    websocket = await _connect(
                        websockets, self.url, headers, self.websocket_ping_interval, self.websocket_ping_timeout
                    )
                except BaseException as exc:
                    if self._stop.is_set():
                        break
                    if not _is_recoverable_ws_error(exc) or attempt >= self.max_reconnect_attempts:
                        self.error = exc
                        raise
                    attempt += 1
                    delay = min(self.reconnect_max_delay, self.reconnect_base_delay * attempt)
                    self._emit_text("status", f"Reconnecting to Deepgram (attempt {attempt})")
                    if await self._sleep_or_stop(delay):
                        break
                    continue
                try:
                    async with websocket:
                        await websocket.send(json.dumps(self._settings()))
                        if not audio_started:
                            self._start_audio(sounddevice)
                            audio_started = True
                        attempt = 0
                        self._last_prompt_context = self.prompt
                        self._websocket = websocket
                        await asyncio.gather(
                            self._send_audio(websocket),
                            self._receive(websocket),
                            self._send_keep_alive(websocket),
                        )
                except BaseException as exc:
                    if self._stop.is_set():
                        break
                    if not _is_recoverable_ws_error(exc) or attempt >= self.max_reconnect_attempts:
                        self.error = exc
                        raise
                    attempt += 1
                    delay = min(self.reconnect_max_delay, self.reconnect_base_delay * attempt)
                    self._emit_text("status", f"Connection lost, reconnecting (attempt {attempt})")
                    self._drop_pending_input()
                    if await self._sleep_or_stop(delay):
                        break
                    continue
        finally:
            self._websocket = None
            self._close_audio()

    async def _sleep_or_stop(self, delay: float) -> bool:
        """Wait up to ``delay`` seconds; return True if a stop was requested."""
        assert self._stop is not None
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=delay)
        except asyncio.TimeoutError:
            return False
        return True

    def _settings(self) -> dict:
        return {
            "type": "Settings",
            "audio": {
                "input": {"encoding": "linear16", "sample_rate": self.input_sample_rate},
                "output": {"encoding": "linear16", "sample_rate": self.output_sample_rate, "container": "none"},
            },
            "agent": {
                "language": "en",
                "listen": {"provider": {"type": "deepgram", "model": self.listen_model}},
                "think": {
                    "provider": {"type": self.think_provider, "model": self.think_model},
                    "prompt": self.prompt,
                },
                "speak": {"provider": {"type": "deepgram", "model": self.speak_model}},
                "greeting": self.greeting,
            },
        }

    def _start_audio(self, sounddevice) -> None:
        assert self._loop is not None
        assert self._audio_queue is not None
        input_device = _normalize_input_device(self.input_device)
        output_device = _normalize_input_device(self.output_device)
        capture_mode = os.getenv("IRIS_DEEPGRAM_CAPTURE_MODE", "callback").strip().lower()

        if capture_mode in {"record", "rec", "chunks", "record-chunks"}:
            self._output_stream = sounddevice.RawOutputStream(
                samplerate=self.output_sample_rate,
                dtype="int16",
                channels=1,
                device=output_device,
            )
            self._output_stream.start()
            print(_selected_input_device_label(sounddevice, input_device), flush=True)
            print(_selected_output_device_label(sounddevice, output_device), flush=True)
            self._input_stop.clear()
            self._input_thread = threading.Thread(target=self._record_input_loop, args=(sounddevice, input_device), daemon=True)
            self._input_thread.start()
            return

        def callback(indata, frames, timestamp, status) -> None:
            if status:
                status_text = str(status)
                if status_text and status_text != self._last_input_status:
                    self._last_input_status = status_text
                    print(f"Deepgram microphone status: {status_text}", flush=True)
            data = indata.tobytes() if hasattr(indata, "tobytes") else bytes(indata)
            self._handle_input_data(data)

        self._input_stream = sounddevice.InputStream(
            samplerate=self.input_sample_rate,
            blocksize=1024,
            dtype="int16",
            channels=1,
            device=input_device,
            callback=callback,
        )
        self._output_stream = sounddevice.RawOutputStream(
            samplerate=self.output_sample_rate,
            dtype="int16",
            channels=1,
            device=output_device,
        )
        self._input_stream.start()
        self._output_stream.start()
        print(_selected_input_device_label(sounddevice, input_device), flush=True)
        print(_selected_output_device_label(sounddevice, output_device), flush=True)

    def _close_audio(self) -> None:
        self._input_stop.set()
        for stream in (self._input_stream, self._output_stream):
            if stream is not None:
                stream.stop()
                stream.close()
        if self._input_thread is not None:
            self._input_thread.join(timeout=1.0)
            self._input_thread = None

    def _record_input_loop(self, sounddevice, input_device) -> None:
        assert self._loop is not None
        assert self._audio_queue is not None
        chunk_frames = max(512, min(4096, int(self.input_sample_rate * 0.25)))
        while not self._input_stop.is_set():
            try:
                indata = sounddevice.rec(
                    chunk_frames,
                    samplerate=self.input_sample_rate,
                    channels=1,
                    dtype="int16",
                    device=input_device,
                )
                sounddevice.wait()
            except Exception as exc:
                print(f"Deepgram microphone recording stopped: {exc}", flush=True)
                return
            data = indata.tobytes() if hasattr(indata, "tobytes") else bytes(indata)
            if not self._handle_input_data(data):
                return

    def _handle_input_data(self, data: bytes) -> bool:
        self._maybe_report_input_level(data)
        if time.monotonic() < self._input_muted_until:
            return True
        if self._loop is None or self._audio_queue is None or self._loop.is_closed():
            return False
        try:
            self._loop.call_soon_threadsafe(self._audio_queue.put_nowait, data)
        except RuntimeError:
            return False
        return True

    async def _send_audio(self, websocket) -> None:
        assert self._audio_queue is not None
        assert self._stop is not None
        while not self._stop.is_set():
            try:
                data = await asyncio.wait_for(self._audio_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            if time.monotonic() < self._input_muted_until:
                continue
            await websocket.send(data)

    async def _send_keep_alive(self, websocket) -> None:
        assert self._stop is not None
        while not self._stop.is_set():
            await asyncio.sleep(8.0)
            if self._stop.is_set():
                return
            await websocket.send(json.dumps({"type": "KeepAlive"}))

    async def _receive(self, websocket) -> None:
        assert self._stop is not None
        while not self._stop.is_set():
            try:
                message = await asyncio.wait_for(websocket.recv(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            if isinstance(message, bytes):
                if self._write_output_audio(message):
                    self._mute_input_for_output(message)
                    self._drop_pending_input()
                    self._pulse_viseme()
                continue
            await self._handle_json(message, websocket)

    def _write_output_audio(self, audio: bytes) -> bool:
        if self._output_stream is None:
            return False
        try:
            self._output_stream.write(audio)
            return True
        except Exception as exc:
            status_text = f"{exc.__class__.__name__}: {exc}"
            if status_text != self._last_output_status:
                self._last_output_status = status_text
                print(f"Deepgram speaker playback unavailable: {status_text}", flush=True)
            try:
                self._output_stream.stop()
                self._output_stream.close()
            except Exception:
                pass
            self._output_stream = None
            return False

    def _mute_input_for_output(self, audio: bytes) -> None:
        bytes_per_second = max(1, self.output_sample_rate * 2)
        audio_seconds = len(audio) / bytes_per_second
        muted_until = time.monotonic() + audio_seconds + self.echo_guard_seconds
        self._input_muted_until = max(self._input_muted_until, muted_until)

    def _drop_pending_input(self) -> None:
        if self._audio_queue is None:
            return
        while True:
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    async def _handle_json(self, raw: str, websocket) -> None:
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            preview = raw[:120].replace("\n", " ") if isinstance(raw, str) else ""
            print(f"Deepgram JSON parse error: {exc.__class__.__name__}; ignoring frame: {preview!r}")
            return
        message_type = str(message.get("type", ""))
        role = str(message.get("role", "agent"))
        content = message.get("content") or message.get("text") or message.get("transcript")
        if content:
            text = str(content)
            await self._send_prompt_context_if_needed(websocket, message_type, role, text)
            self._emit_text(role, text)
        elif message_type and message_type in {"UserStartedSpeaking", "AgentThinking"}:
            self._emit_text("status", message_type)

    async def _send_prompt_context_if_needed(self, websocket, message_type: str, role: str, text: str) -> None:
        if self.prompt_context is None:
            return
        role_lower = role.lower()
        if role_lower in {"assistant", "agent"}:
            return
        if role_lower not in {"user", "human"} and message_type != "ConversationText":
            return
        try:
            prompt = self.prompt_context(text)
        except Exception as exc:
            self._emit_text("status", f"VisionContextError: {exc.__class__.__name__}")
            return
        if not prompt or prompt == self._last_prompt_context:
            return
        self._last_prompt_context = prompt
        await websocket.send(json.dumps({"type": "UpdatePrompt", "prompt": prompt}))

    def _emit_text(self, role: str, text: str) -> None:
        if self.on_text is None:
            return
        now = time.monotonic()
        if self._last_text_event is not None:
            last_role, last_text, last_at = self._last_text_event
            dedupe_seconds = 0.25 if role == "status" else self.text_dedupe_seconds
            if role == last_role and text == last_text and now - last_at <= dedupe_seconds:
                return
        self._last_text_event = (role, text, now)
        self.on_text(role, text)

    def _pulse_viseme(self) -> None:
        if self.on_viseme is None:
            return
        sequence = ["AA", "EE", "OH", "MM", "FF"]
        now_index = int(time.monotonic() * 12) % len(sequence)
        if now_index == self._viseme_index:
            return
        self._viseme_index = now_index
        self.on_viseme(sequence[now_index], 0.08, 0.8)

    def _maybe_report_input_level(self, data: bytes) -> None:
        if self.input_level_report_seconds <= 0:
            return
        now = time.monotonic()
        if now - self._last_input_level_report_at < self.input_level_report_seconds:
            return
        self._last_input_level_report_at = now
        rms, peak = _int16_audio_stats(data)
        if peak <= 0:
            print("Deepgram mic level: silence", flush=True)
            return
        dbfs = 20.0 * math.log10(max(rms, 1.0) / 32768.0)
        peak_pct = peak / 32768.0 * 100.0
        clipping = " clipping" if peak >= 32600 else ""
        print(f"Deepgram mic level: rms {dbfs:.1f} dBFS, peak {peak_pct:.0f}%{clipping}", flush=True)


async def _connect(websockets, url: str, headers: dict, ping_interval: Optional[float], ping_timeout: Optional[float]):
    kwargs = {"ping_interval": ping_interval, "ping_timeout": ping_timeout}
    try:
        return await websockets.connect(url, extra_headers=headers, **kwargs)
    except TypeError:
        return await websockets.connect(url, additional_headers=headers, **kwargs)


def _is_recoverable_ws_error(exc: BaseException) -> bool:
    """Decide whether a WebSocket failure is worth reconnecting after.

    Transient network drops (connection closed, timeouts, OS/socket errors) are
    recoverable. Deliberate shutdown and authentication/handshake rejections are not.
    """
    if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
        return False
    name = exc.__class__.__name__
    if name in {"InvalidStatus", "InvalidStatusCode", "InvalidHandshake", "InvalidURI", "SecurityError"}:
        return False
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if isinstance(status, int) and status in {401, 403, 404, 426}:
        return False
    return True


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
        return "Deepgram microphone device: system default"
    name = str(info.get("name", "system default"))
    sample_rate = int(float(info.get("default_samplerate", 0.0) or 0.0))
    return f"Deepgram microphone device: {name} (default {sample_rate} Hz)"


def _selected_output_device_label(sounddevice, device) -> str:
    try:
        info = sounddevice.query_devices(device, "output")
    except Exception:
        return "Deepgram speaker device: system default"
    name = str(info.get("name", "system default"))
    sample_rate = int(float(info.get("default_samplerate", 0.0) or 0.0))
    return f"Deepgram speaker device: {name} (default {sample_rate} Hz)"


def _int16_audio_stats(data: bytes) -> tuple[float, int]:
    if not data:
        return 0.0, 0
    samples = array("h")
    samples.frombytes(data)
    if not samples:
        return 0.0, 0
    total = 0.0
    peak = 0
    for sample in samples:
        value = abs(int(sample))
        peak = max(peak, value)
        total += float(sample) * float(sample)
    return math.sqrt(total / len(samples)), peak