#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: scripts/publish-ollama-models.sh <docker-namespace> [image-name] [tag] [--include-extra]" >&2
  exit 1
fi

DOCKER_NAMESPACE="$1"
IMAGE_NAME="${2:-digital-iris-ollama-models}"
TAG="${3:-latest}"
INCLUDE_EXTRA="${4:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="$DOCKER_NAMESPACE/$IMAGE_NAME:$TAG"

cd "$ROOT"

if [ "$INCLUDE_EXTRA" = "--include-extra" ]; then
  cat models/ollama-core-models.txt models/ollama-extra-models.txt > models/.ollama-selected-models.txt
  cat > Dockerfile.ollama-selected <<'EOF'
FROM ollama/ollama:latest
COPY models/.ollama-selected-models.txt /tmp/ollama-selected-models.txt
COPY scripts/pull-ollama-models.sh /usr/local/bin/pull-ollama-models.sh
RUN chmod +x /usr/local/bin/pull-ollama-models.sh && /usr/local/bin/pull-ollama-models.sh /tmp/ollama-selected-models.txt
EXPOSE 11434
ENTRYPOINT ["/bin/ollama"]
CMD ["serve"]
EOF
  docker build -f Dockerfile.ollama-selected -t "$IMAGE" .
  rm -f Dockerfile.ollama-selected models/.ollama-selected-models.txt
else
  docker build -f Dockerfile.ollama-models -t "$IMAGE" .
fi

docker push "$IMAGE"
echo "Published $IMAGE"