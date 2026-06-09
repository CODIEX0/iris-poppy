"""Validate that the configured local Ollama brain can produce a short reply."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Iris's local Ollama brain.")
    parser.add_argument("--model", default="qwen3.7-max")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--num-predict", type=int, default=48)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.brain import OfflineBrain

    brain = OfflineBrain("ollama", args.ollama_url, args.model, args.timeout, args.num_predict)
    print(brain.status)
    if not brain.use_ollama:
        raise RuntimeError(brain.status)
    reply = brain.reply("In one short sentence, say Iris can think offline.")
    if not brain.use_ollama:
        raise RuntimeError(brain.status)
    if not reply.text:
        raise RuntimeError("Local brain returned an empty reply")
    print("Local brain response:")
    print(reply.text)
    print("Local brain check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())