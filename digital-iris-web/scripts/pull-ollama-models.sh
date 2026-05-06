#!/usr/bin/env sh
set -eu

MODEL_FILE="${1:-models/ollama-core-models.txt}"

if [ ! -f "$MODEL_FILE" ]; then
  echo "Model list not found: $MODEL_FILE" >&2
  exit 1
fi

ollama serve >/tmp/ollama-model-pull.log 2>&1 &
OLLAMA_PID="$!"
trap 'kill "$OLLAMA_PID" >/dev/null 2>&1 || true' EXIT

sleep 3

while IFS= read -r model || [ -n "$model" ]; do
  case "$model" in
    ""|\#*) continue ;;
  esac
  echo "Pulling $model"
  ollama pull "$model"
done < "$MODEL_FILE"