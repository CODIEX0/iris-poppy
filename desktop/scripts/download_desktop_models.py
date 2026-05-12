from __future__ import annotations

import os
import platform
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path


VOSK_SMALL_NAME = "vosk-model-small-en-us-0.15"
VOSK_SMALL_URL = f"https://alphacephei.com/vosk/models/{VOSK_SMALL_NAME}.zip"
VOSK_BETTER_NAME = "vosk-model-en-us-0.22-lgraph"
VOSK_BETTER_URL = f"https://alphacephei.com/vosk/models/{VOSK_BETTER_NAME}.zip"
PIPER_VERSION = os.getenv("PIPER_VERSION", "2023.11.14-2")
PIPER_VOICE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx"
PIPER_VOICE_JSON = PIPER_VOICE + ".json"
MOBILENET_SSD_PROTOTXT = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
MOBILENET_SSD_MODEL = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"
MOBILENET_SSD_SOURCE = "https://github.com/chuanqi305/MobileNet-SSD"
MOBILENET_SSD_LICENSE = "MIT"


def main() -> int:
    model_dir = Path(os.getenv("IRIS_DESKTOP_MODEL_DIR", Path.home() / ".iris" / "models")).expanduser()
    model_dir.mkdir(parents=True, exist_ok=True)
    download_vosk(model_dir)
    download_piper(model_dir)
    download_object_detector(model_dir)
    print(f"Models are ready under {model_dir}")
    return 0


def download_vosk(model_dir: Path) -> None:
    download_vosk_model(model_dir, VOSK_SMALL_NAME, VOSK_SMALL_URL)
    if os.getenv("IRIS_DOWNLOAD_BETTER_VOSK", "1") != "0":
        download_vosk_model(model_dir, VOSK_BETTER_NAME, VOSK_BETTER_URL)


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
    voice = piper_dir / "en_US-amy-medium.onnx"
    voice_json = piper_dir / "en_US-amy-medium.onnx.json"
    if not voice.exists():
        download(PIPER_VOICE, voice)
    if not voice_json.exists():
        download(PIPER_VOICE_JSON, voice_json)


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
        "Model: MobileNet SSD Caffe detector trained for VOC object classes.\n"
        f"Source: {MOBILENET_SSD_SOURCE}\n"
        f"License: {MOBILENET_SSD_LICENSE}\n"
        "Runtime: OpenCV DNN, distributed through the open-source OpenCV project.\n\n"
        "Files used by Iris:\n"
        "- MobileNetSSD_deploy.prototxt\n"
        "- MobileNetSSD_deploy.caffemodel\n\n"
        "Recognized classes include person, bottle, chair, car, bicycle, bus, cat, dog, sofa, train, and TV monitor.\n",
        encoding="utf-8",
    )


def download(url: str, destination: Path) -> None:
    if destination.exists():
        return
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, destination)


if __name__ == "__main__":
    raise SystemExit(main())