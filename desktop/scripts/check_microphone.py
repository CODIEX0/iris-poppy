"""Record a short sample and report microphone level plus optional Vosk text."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.voice import list_input_devices

    model_dir = Path.home() / ".iris" / "models"
    parser = argparse.ArgumentParser(description="Check Iris offline microphone levels and Vosk transcription.")
    parser.add_argument("--list", action="store_true", help="List microphone input devices and exit.")
    parser.add_argument("--device", default="", help="Microphone device index or name.")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--vosk-model", default=str(_default_vosk_model(model_dir)))
    parser.add_argument("--no-transcribe", action="store_true")
    args = parser.parse_args()

    if args.list:
        print(list_input_devices())
        return 0

    try:
        import sounddevice
    except Exception as exc:
        raise RuntimeError(f"sounddevice is unavailable: {exc}") from exc

    device = _normalize_device(args.device)
    print(list_input_devices())
    print()
    print(f"Recording {args.seconds:.1f}s. Say: Iris can hear me clearly.")
    recording = sounddevice.rec(
        int(args.seconds * args.sample_rate),
        samplerate=args.sample_rate,
        channels=1,
        dtype="int16",
        device=device,
    )
    sounddevice.wait()

    samples = recording.reshape(-1).astype(np.float32)
    boosted = np.clip(samples * max(0.05, float(args.gain)), -32768, 32767).astype(np.int16)
    print(_level_report("Raw mic", samples))
    print(_level_report(f"After {args.gain:.2f}x gain", boosted.astype(np.float32)))

    if args.no_transcribe:
        return 0
    model_path = Path(args.vosk_model).expanduser()
    if not model_path.exists():
        raise RuntimeError(f"Vosk model not found: {model_path}")
    import vosk

    recognizer = vosk.KaldiRecognizer(vosk.Model(str(model_path)), args.sample_rate)
    recognizer.AcceptWaveform(boosted.tobytes())
    result = json.loads(recognizer.FinalResult())
    text = " ".join(str(result.get("text", "")).split())
    print(f"Vosk model: {model_path}")
    print(f"Recognized: {text or '(nothing recognized)'}")
    if not text:
        print("Try a different --device, move closer to the microphone, or raise --gain.")
    return 0


def _default_vosk_model(model_dir: Path) -> Path:
    better = model_dir / "vosk-model-en-us-0.22-lgraph"
    if better.exists():
        return better
    return model_dir / "vosk-model-small-en-us-0.15"


def _normalize_device(value: str):
    value = (value or "").strip()
    if not value:
        return None
    if value.lstrip("+-").isdigit():
        return int(value)
    return value


def _level_report(label: str, samples: np.ndarray) -> str:
    if samples.size == 0:
        return f"{label}: no samples"
    absolute = np.abs(samples)
    peak = float(np.max(absolute))
    rms = float(np.sqrt(np.mean(samples * samples)))
    dbfs = 20.0 * math.log10(max(rms, 1.0) / 32768.0)
    clipped = int(np.count_nonzero(absolute >= 32600))
    clip_text = f", clipped samples {clipped}" if clipped else ""
    return f"{label}: rms {dbfs:.1f} dBFS, peak {peak / 32768.0 * 100.0:.0f}%{clip_text}"


if __name__ == "__main__":
    raise SystemExit(main())