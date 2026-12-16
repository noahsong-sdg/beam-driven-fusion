#!/usr/bin/env bash
# Run OpenFOAM industrial CFD inside OrbStack
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${CFD_IMAGE:-beam-fusion-cfd:latest}"

exec docker run --rm \
  -v "${ROOT}:/workspace" \
  -w /workspace \
  -e PYTHONPATH=/workspace \
  "${IMAGE}" "$@"
