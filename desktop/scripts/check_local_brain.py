from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Iris's local Ollama Llama brain.")
    parser.add_argument("--model", default="llama3.2:1b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "desktop"))
    from iris_desktop.brain import OfflineBrain

    brain = OfflineBrain("ollama", args.ollama_url, args.model)
    print(brain.status)
    if not brain.use_ollama:
        raise RuntimeError(brain.status)
    reply = brain.reply("In one short sentence, explain why local reasoning is useful for a robot.")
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