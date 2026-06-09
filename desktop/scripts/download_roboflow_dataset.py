"""Download and optionally extract a Roboflow dataset for vision experiments."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


ROBOFLOW_API_URL = "https://api.roboflow.com"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a Roboflow Universe dataset export for Iris vision experiments.")
    parser.add_argument("--workspace", default=os.getenv("IRIS_ROBOFLOW_WORKSPACE", ""))
    parser.add_argument("--project", default=os.getenv("IRIS_ROBOFLOW_PROJECT", ""))
    parser.add_argument("--version", default=os.getenv("IRIS_ROBOFLOW_VERSION", ""))
    parser.add_argument("--format", default=os.getenv("IRIS_ROBOFLOW_FORMAT", "yolov8"))
    parser.add_argument("--api-key", default=os.getenv("IRIS_ROBOFLOW_API_KEY", os.getenv("ROBOFLOW_API_KEY", "")))
    parser.add_argument("--api-url", default=os.getenv("IRIS_ROBOFLOW_REST_API_URL", ROBOFLOW_API_URL))
    parser.add_argument("--output-dir", default=os.getenv("IRIS_ROBOFLOW_DATASET_DIR", str(Path.home() / ".iris" / "datasets" / "roboflow")))
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    missing = [name for name in ("workspace", "project", "version", "api_key") if not getattr(args, name.replace("_", "-"), None) and name != "api_key"]
    if not args.api_key:
        missing.append("api_key")
    if missing:
        raise SystemExit(f"Missing required Roboflow setting(s): {', '.join(missing)}")

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = f"{safe_name(args.workspace)}-{safe_name(args.project)}-v{safe_name(str(args.version))}-{safe_name(args.format)}"
    archive = output_dir / f"{slug}.zip"
    extract_dir = output_dir / slug
    download_url = resolve_download_url(args)
    download_file(download_url, archive)
    if not args.no_extract:
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(extract_dir)
        print(f"Dataset extracted to {extract_dir}")
    print(f"Dataset archive ready: {archive}")
    return 0


def resolve_download_url(args: argparse.Namespace) -> str:
    base_url = args.api_url.rstrip("/")
    path = "/".join(urllib.parse.quote(str(part).strip("/")) for part in (args.workspace, args.project, args.version, args.format))
    url = f"{base_url}/{path}?{urllib.parse.urlencode({'api_key': args.api_key})}"
    request = urllib.request.Request(url, headers={"Accept": "application/json,application/zip,*/*"})
    with urllib.request.urlopen(request, timeout=30) as response:
        content_type = response.headers.get("Content-Type", "")
        raw = response.read()
    if "zip" in content_type.lower() or raw.startswith(b"PK"):
        temp_archive = Path(args.output_dir).expanduser() / "roboflow-download.tmp.zip"
        temp_archive.write_bytes(raw)
        return temp_archive.as_uri()
    payload = json.loads(raw.decode("utf-8"))
    url_from_payload = find_download_url(payload)
    if not url_from_payload:
        raise RuntimeError(f"Roboflow did not return a dataset download URL: {payload}")
    return str(url_from_payload)


def find_download_url(value: Any) -> str:
    if isinstance(value, str) and value.startswith(("http://", "https://", "file://")):
        return value
    if isinstance(value, dict):
        for key in ("download", "download_url", "url", "link", "location"):
            found = find_download_url(value.get(key))
            if found:
                return found
        for child in value.values():
            found = find_download_url(child)
            if found:
                return found
    if isinstance(value, list):
        for child in value:
            found = find_download_url(child)
            if found:
                return found
    return ""


def download_file(url: str, destination: Path) -> None:
    if url.startswith("file://"):
        source = Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path))
        shutil.move(str(source), str(destination))
        return
    print(f"Downloading {url}")
    try:
        urllib.request.urlretrieve(url, destination)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Roboflow dataset download failed with HTTP {exc.code}") from exc


def safe_name(value: str) -> str:
    cleaned = "-".join(str(value).strip().lower().replace("_", "-").split())
    return "".join(character for character in cleaned if character.isalnum() or character in {"-", "."}) or "dataset"


if __name__ == "__main__":
    raise SystemExit(main())