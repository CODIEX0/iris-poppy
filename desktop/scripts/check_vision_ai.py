"""Validate the optional Ollama vision model using a generated test image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Iris's local Ollama AI vision model.")
    parser.add_argument("--model", default="moondream:latest")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.vision_ai import OllamaVisionAnalyzer

    image_jpeg = _make_test_image()
    analyzer = OllamaVisionAnalyzer(
        mode="ollama",
        ollama_url=args.ollama_url,
        model=args.model,
        timeout_sec=args.timeout,
        min_interval_sec=0.0,
    )
    print(analyzer.startup_status())
    result = analyzer.describe(image_jpeg, "What can you see in this test image?", "Synthetic validation image")
    if result.status != "ok" or not result.text:
        raise RuntimeError(f"AI vision check failed: {result.status}")
    print("AI vision response:")
    print(result.text)
    print("AI vision check passed")
    return 0


def _make_test_image() -> bytes:
    image = np.full((240, 360, 3), 255, dtype=np.uint8)
    cv2.circle(image, (95, 120), 45, (0, 0, 255), -1)
    cv2.rectangle(image, (200, 80), (310, 165), (0, 180, 0), -1)
    cv2.putText(image, "RED BALL", (35, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Could not encode test image")
    return bytes(encoded)


if __name__ == "__main__":
    raise SystemExit(main())