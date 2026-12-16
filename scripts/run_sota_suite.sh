#!/usr/bin/env bash
# End-to-end reproducible 6-track beam-driven fusion SOTA suite across all 3 OrbStack containers.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

echo "=== [1/4] Phase 1: 3D MC IPR Validation, 3D DAGMC OpenMC + R2S & Medical Anisotropy ==="
./run_neutronics.sh python -m pytest -v tests/
./run_neutronics.sh python -m beam_driven_fusion.cli --track ipr-mc --out runs/phase1
./run_neutronics.sh python -m beam_driven_fusion.cli --track ipr-dagmc --out runs/phase1/ipr_dagmc
./run_neutronics.sh python -m beam_driven_fusion.cli --track medical --out runs/phase1/medical

echo "=== [2/4] Phase 2A: Industrial OpenFOAM CFD (Gas-Jet Thermal Blooming & Liquid-Li VOF) ==="
./run_cfd.sh python3 -m beam_driven_fusion.cli --track gas-jet --out runs/phase2/gas_jet
./run_cfd.sh python3 -m beam_driven_fusion.cli --track liquid-li --out runs/phase2/liquid_li

echo "=== [3/4] Phase 2B: Official JYFL IBSimu C++ Extraction Optics & Perveance V-Curve ==="
./run_optics.sh python3 -m beam_driven_fusion.cli --track ibsimu --out runs/phase2/ibsimu

echo "=== [4/4] Phase 3: SHINE Subcritical Hybrid, Bunker Shielding & 2D Fokker-Planck Bridge ==="
./run_neutronics.sh python -m beam_driven_fusion.cli --track hybrid-bunker --out runs/phase3/hybrid_bunker
./run_neutronics.sh python -m beam_driven_fusion.cli --track plasma-bridge --out runs/phase3/plasma_bridge
./run_neutronics.sh python -u scripts/assemble_sota_report.py

echo "Done! Report at docs/sota_benchmark_report.json and figures at docs/figures/."
