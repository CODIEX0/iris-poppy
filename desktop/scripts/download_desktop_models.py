"""Download offline STT, TTS, and object-detection assets for Iris Desktop."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path


VOSK_SMALL_NAME = "vosk-model-small-en-us-0.15"
VOSK_SMALL_URL = f"https://alphacephei.com/vosk/models/{VOSK_SMALL_NAME}.zip"
VOSK_042_NAME = os.getenv("IRIS_VOSK_042_NAME", "vosk-model-en-us-0.42-gigaspeech")
VOSK_042_URL = os.getenv("IRIS_VOSK_042_URL", f"https://alphacephei.com/vosk/models/{VOSK_042_NAME}.zip")
VOSK_BETTER_NAME = "vosk-model-en-us-0.22"
VOSK_BETTER_URL = f"https://alphacephei.com/vosk/models/{VOSK_BETTER_NAME}.zip"
VOSK_LGRAPH_NAME = "vosk-model-en-us-0.22-lgraph"
VOSK_LGRAPH_URL = f"https://alphacephei.com/vosk/models/{VOSK_LGRAPH_NAME}.zip"
WHISPER_MODEL_ID = os.getenv("IRIS_WHISPER_MODEL_ID", "Systran/faster-whisper-small.en")
WHISPER_MODEL_DIRNAME = os.getenv("IRIS_WHISPER_MODEL_DIR", WHISPER_MODEL_ID.rsplit("/", 1)[-1])
KOKORO_MODEL_FILE = os.getenv("IRIS_KOKORO_MODEL_FILE", "kokoro-v1.0.onnx")
KOKORO_MODEL_URL = os.getenv("IRIS_KOKORO_MODEL_URL", "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx")
KOKORO_VOICES_FILE = os.getenv("IRIS_KOKORO_VOICES_FILE", "voices-v1.0.bin")
KOKORO_VOICES_URL = os.getenv("IRIS_KOKORO_VOICES_URL", "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin")
PIPER_VERSION = os.getenv("PIPER_VERSION", "2023.11.14-2")
PIPER_VOICES = (
    (
        "en_US-lessac-high.onnx",
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/high/en_US-lessac-high.onnx",
    ),
    (
        "en_US-amy-medium.onnx",
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx",
    ),
)
MOBILENET_SSD_PROTOTXT = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
MOBILENET_SSD_MODEL = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"
MOBILENET_SSD_SOURCE = "https://github.com/chuanqi305/MobileNet-SSD"
MOBILENET_SSD_LICENSE = "MIT"
YOLO_MODEL_FILE = os.getenv("IRIS_YOLO_MODEL_FILE", "yolo26l.onnx")
YOLO_MODEL_URL = os.getenv("IRIS_YOLO_MODEL_URL", "https://github.com/ultralytics/assets/releases/latest/download/yolo26l.onnx")
YOLO_SOURCE = "https://github.com/ultralytics/assets"
YOLO_LICENSE = "AGPL-3.0"


def main() -> int:
    model_dir = Path(os.getenv("IRIS_DESKTOP_MODEL_DIR", Path.home() / ".iris" / "models")).expanduser()
    model_dir.mkdir(parents=True, exist_ok=True)
    download_whisper(model_dir)
    download_vosk(model_dir)
    download_piper(model_dir)
    download_kokoro(model_dir)
    download_object_detector(model_dir)
    print(f"Models are ready under {model_dir}")
    return 0


def download_whisper(model_dir: Path) -> None:
    if os.getenv("IRIS_DOWNLOAD_WHISPER", "1") == "0":
        return
    whisper_dir = model_dir / "whisper" / _safe_model_dirname(WHISPER_MODEL_DIRNAME)
    sentinel_files = ("model.bin", "config.json", "tokenizer.json")
    if whisper_dir.exists() and any((whisper_dir / name).exists() for name in sentinel_files):
        print(f"Offline Whisper STT ready: {WHISPER_MODEL_ID} at {whisper_dir}")
        write_whisper_notice(whisper_dir)
        return
    whisper_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"Could not download Whisper STT model because huggingface-hub is unavailable: {exc}")
        return
    print(f"Downloading offline Whisper STT model {WHISPER_MODEL_ID}")
    try:
        snapshot_download(
            repo_id=WHISPER_MODEL_ID,
            local_dir=str(whisper_dir),
            local_dir_use_symlinks=False,
            allow_patterns=("*.bin", "*.json", "*.txt", "tokenizer.*", "vocabulary.*", "preprocessor_config.json"),
        )
    except Exception as exc:
        print(f"Could not download optional Whisper STT model {WHISPER_MODEL_ID}: {exc}")
        print("Iris will keep using Vosk unless a faster-whisper model is staged manually.")
        return
    write_whisper_notice(whisper_dir)
    print(f"Offline Whisper STT ready: {WHISPER_MODEL_ID} at {whisper_dir}")


def download_vosk(model_dir: Path) -> None:
    download_vosk_model(model_dir, VOSK_SMALL_NAME, VOSK_SMALL_URL)
    if os.getenv("IRIS_DOWNLOAD_VOSK_042", "1") != "0":
        try:
            download_vosk_model(model_dir, VOSK_042_NAME, VOSK_042_URL)
        except Exception as exc:
            print(f"Could not download optional Vosk 0.42 model {VOSK_042_NAME}: {exc}")
    if os.getenv("IRIS_DOWNLOAD_BETTER_VOSK", "1") != "0":
        download_vosk_model(model_dir, VOSK_BETTER_NAME, VOSK_BETTER_URL)
    if os.getenv("IRIS_DOWNLOAD_VOSK_LGRAPH", "1") != "0":
        download_vosk_model(model_dir, VOSK_LGRAPH_NAME, VOSK_LGRAPH_URL)


def download_vosk_model(model_dir: Path, name: str, url: str) -> None:
    target = model_dir / name
    if target.exists():
        return
    archive = model_dir / f"{name}.zip"
    download(url, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(model_dir)


def download_piper(model_dir: Path) -> None:
    piper_dir = model_dir / "piper"
    piper_dir.mkdir(parents=True, exist_ok=True)
    download_piper_binary(model_dir, piper_dir)
    errors: list[str] = []
    for filename, url in PIPER_VOICES:
        voice = piper_dir / filename
        voice_json = piper_dir / f"{filename}.json"
        try:
            if not voice.exists():
                download(url, voice)
            if not voice_json.exists():
                download(f"{url}.json", voice_json)
        except Exception as exc:
            errors.append(f"{filename}: {exc}")
            for partial in (voice, voice_json):
                if partial.exists() and partial.stat().st_size == 0:
                    partial.unlink(missing_ok=True)
    available = [filename for filename, _url in PIPER_VOICES if (piper_dir / filename).exists()]
    for error in errors:
        print(f"Could not download optional Piper voice: {error}")
    if not available:
        raise RuntimeError("No Piper voices are available for offline TTS.")
    write_voice_model_notice(piper_dir)
    print(f"Offline Piper voices ready: {', '.join(available)}")


def download_kokoro(model_dir: Path) -> None:
    if os.getenv("IRIS_DOWNLOAD_KOKORO", "1") == "0":
        return
    kokoro_dir = model_dir / "kokoro"
    kokoro_dir.mkdir(parents=True, exist_ok=True)
    model = kokoro_dir / KOKORO_MODEL_FILE
    voices = kokoro_dir / KOKORO_VOICES_FILE
    try:
        download(KOKORO_MODEL_URL, model)
        download(KOKORO_VOICES_URL, voices)
    except Exception as exc:
        print(f"Could not download optional Kokoro 82M voice model: {exc}")
        for partial in (model, voices):
            if partial.exists() and partial.stat().st_size == 0:
                partial.unlink(missing_ok=True)
        return
    write_kokoro_notice(kokoro_dir)
    print(f"Offline Kokoro voice ready: {KOKORO_MODEL_FILE} with voice af_bella")


def download_piper_binary(model_dir: Path, piper_dir: Path) -> None:
    system = platform.system().lower()
    machine = platform.machine().lower()
    executable = piper_dir / ("piper.exe" if system == "windows" else "piper")
    if executable.exists():
        return
    asset = None
    if system == "windows" and machine in {"amd64", "x86_64"}:
        asset = "piper_windows_amd64.zip"
    elif system == "linux" and machine in {"aarch64", "arm64"}:
        asset = "piper_linux_aarch64.tar.gz"
    elif system == "linux" and machine in {"x86_64", "amd64"}:
        asset = "piper_linux_x86_64.tar.gz"
    if asset is None:
        print(f"No Piper binary asset for {system}/{machine}; pyttsx3 will be used if Piper is unavailable.")
        return
    archive = model_dir / asset
    url = f"https://github.com/rhasspy/piper/releases/download/{PIPER_VERSION}/{asset}"
    try:
        download(url, archive)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(model_dir)
        else:
            with tarfile.open(archive) as tf:
                tf.extractall(model_dir)
        if not executable.exists():
            for candidate in model_dir.rglob(executable.name):
                if candidate != executable:
                    shutil.move(str(candidate), str(executable))
                    break
    except Exception as exc:
        print(f"Could not download Piper binary: {exc}")
        print("Offline TTS will fall back to pyttsx3 or console if Piper is unavailable.")


def download_object_detector(model_dir: Path) -> None:
    detector_dir = Path(os.getenv("IRIS_OBJECT_MODEL_DIR", model_dir / "object_detection")).expanduser()
    detector_dir.mkdir(parents=True, exist_ok=True)
    yolo_model = detector_dir / YOLO_MODEL_FILE
    try:
        download(YOLO_MODEL_URL, yolo_model)
        print(f"Object recognition model ready: YOLO ONNX ({YOLO_MODEL_FILE}, {YOLO_LICENSE})")
    except Exception as exc:
        print(f"Could not download YOLO ONNX model {YOLO_MODEL_FILE}: {exc}")
        print("Iris will keep using MobileNet SSD unless a YOLO ONNX file is staged manually.")
    prototxt = detector_dir / "MobileNetSSD_deploy.prototxt"
    model = detector_dir / "MobileNetSSD_deploy.caffemodel"
    download(MOBILENET_SSD_PROTOTXT, prototxt)
    download(MOBILENET_SSD_MODEL, model)
    write_object_detector_notice(detector_dir)
    print(f"Object recognition model ready: MobileNet SSD ({MOBILENET_SSD_LICENSE}, open source)")


def write_object_detector_notice(detector_dir: Path) -> None:
    notice = detector_dir / "OPEN_SOURCE_MODELS.txt"
    notice.write_text(
        "Iris object recognition model\n"
        "=============================\n\n"
        f"Preferred model: {YOLO_MODEL_FILE} YOLO ONNX detector trained for COCO classes.\n"
        f"YOLO source: {YOLO_SOURCE}\n"
        f"YOLO license: {YOLO_LICENSE}\n\n"
        "Fallback model: MobileNet SSD Caffe detector trained for VOC object classes.\n"
        f"Source: {MOBILENET_SSD_SOURCE}\n"
        f"License: {MOBILENET_SSD_LICENSE}\n"
        "Runtime: OpenCV DNN, distributed through the open-source OpenCV project.\n\n"
        "Files used by Iris:\n"
        f"- {YOLO_MODEL_FILE}\n"
        "- MobileNetSSD_deploy.prototxt\n"
        "- MobileNetSSD_deploy.caffemodel\n\n"
        "Recognized YOLO classes include person, bottle, chair, car, bicycle, bus, cat, dog, laptop, cup, phone, book, and many other COCO objects.\n",
        encoding="utf-8",
    )


def write_voice_model_notice(piper_dir: Path) -> None:
    notice = piper_dir / "OFFLINE_VOICE_MODELS.txt"
    notice.write_text(
        "Iris offline voice models\n"
        "=========================\n\n"
        "Deepgram nova-3 and aura-2-thalia-en are hosted Deepgram cloud models and cannot be downloaded for offline use.\n"
        "When Deepgram is unavailable, Iris uses local open-source fallback models instead:\n"
        "- faster-whisper large-v3 for the preferred Deepgram-like offline speech recognizer.\n"
        "- faster-whisper small.en as a compact Whisper fallback.\n"
        "- Vosk small, 0.22, 0.22-lgraph, or 0.42-gigaspeech as fallback recognizers when staged locally.\n"
        "- Kokoro 82M with af_bella for the preferred local female voice.\n"
        "- Piper en_US-lessac-high as a high-quality offline fallback voice.\n"
        "- Piper en_US-amy-medium as a smaller fallback voice.\n\n"
        "Set IRIS_PIPER_VOICE to choose a different local Piper .onnx voice.\n",
        encoding="utf-8",
    )


def write_kokoro_notice(kokoro_dir: Path) -> None:
    notice = kokoro_dir / "OFFLINE_KOKORO_MODELS.txt"
    notice.write_text(
        "Iris Kokoro offline voice model\n"
        "================================\n\n"
        "Preferred TTS backend: kokoro-onnx.\n"
        f"Model file: {KOKORO_MODEL_FILE}\n"
        f"Voices file: {KOKORO_VOICES_FILE}\n"
        "Preferred voice: af_bella.\n"
        "Fallback voice stack: Piper en_US-lessac-high, Piper en_US-amy-medium, pyttsx3, console.\n",
        encoding="utf-8",
    )


def write_whisper_notice(whisper_dir: Path) -> None:
    notice = whisper_dir / "OFFLINE_STT_MODEL.txt"
    notice.write_text(
        "Iris offline Whisper STT model\n"
        "================================\n\n"
        "Deepgram nova-3 is a hosted Deepgram model and cannot be downloaded for offline use.\n"
        "Iris uses faster-whisper as the closest practical open-source offline STT substitute.\n"
        f"Model repo: {WHISPER_MODEL_ID}\n"
        "Default runtime: CPU int8 through CTranslate2/faster-whisper.\n"
        "Use --stt-backend whisper to force this recognizer, or --stt-backend auto to prefer it when installed.\n"
        "For stronger recognition after freeing disk space, set IRIS_WHISPER_MODEL_ID=Systran/faster-whisper-large-v3 and rerun the downloader.\n",
        encoding="utf-8",
    )


def _safe_model_dirname(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value.strip())
    return safe.strip("._") or "faster-whisper-model"


def download(url: str, destination: Path) -> None:
    if destination.exists():
        return
    print(f"Downloading {url}")
    partial = destination.with_name(f"{destination.name}.part")
    partial.unlink(missing_ok=True)
    curl = shutil.which("curl") or shutil.which("curl.exe")
    if curl is not None:
        timeout = int(os.getenv("IRIS_DOWNLOAD_TIMEOUT", "1800"))
        command = [curl, "-L", "--fail", "--retry", "2", "--connect-timeout", "20", "--output", str(partial), url]
        if platform.system().lower() == "windows":
            command.insert(2, "--ssl-no-revoke")
        try:
            subprocess.run(command, check=True, timeout=timeout)
            partial.replace(destination)
            return
        except Exception:
            partial.unlink(missing_ok=True)
            raise
    try:
        urllib.request.urlretrieve(url, partial)
        partial.replace(destination)
        return
    except Exception:
        partial.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())