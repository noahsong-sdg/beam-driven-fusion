#!/usr/bin/env bash
# Run IBSimu 3D ion-extraction optics inside OrbStack
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${OPTICS_IMAGE:-beam-fusion-optics:latest}"

exec docker run --rm \
  -v "${ROOT}:/workspace" \
  -w /workspace \
  -e PYTHONPATH=/workspace \
  "${IMAGE}" "$@"
