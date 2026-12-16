#!/usr/bin/env bash
# Run OpenMC 0.16 (DAGMC/Embree) + CadQuery + cad-to-dagmc inside OrbStack
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUCLEAR_DATA="${NUCLEAR_DATA:-/Users/noahs/omega/tokamak-transmutation/nuclear-data}"
IMAGE="${NEUTRONICS_IMAGE:-marathon-neutronics:latest}"

exec docker run --rm \
  -v "${ROOT}:/workspace" \
  -v "${NUCLEAR_DATA}:/nuclear-data:ro" \
  -w /workspace \
  -e PYTHONPATH=/workspace \
  -e OPENMC_NUCLEAR_DATA=/nuclear-data \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
  "${IMAGE}" "$@"
