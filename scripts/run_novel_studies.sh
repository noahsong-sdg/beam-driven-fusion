#!/usr/bin/env bash
# End-to-end runner for Novel Studies A-F + report/figure assembly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

echo "=== 0. Ensure portable Linux ARM64 C++17 ZBL-BCA binary (via optics image g++) ==="
./run_optics.sh python3 -c "from beam_driven_fusion.bca_zbl import ensure_bca_binary; print('BCA binary:', ensure_bca_binary())"

echo "=== 1. Novel Study A (6D Medical Optimization) ==="
./run_neutronics.sh python -m beam_driven_fusion.cli --track study-a --out runs/novel/study_a

echo "=== 2. Novel Study B (2-Way OpenFOAM + OpenMC Hybrid Loop) ==="
./run_cfd.sh python3 -m beam_driven_fusion.cli --track study-b-cfd --out runs/novel/study_b
./run_neutronics.sh python -m beam_driven_fusion.cli --track study-b-openmc --out runs/novel/study_b

echo "=== 3. Novel Study C (OpenFOAM rhoPimpleFoam + dsmcFoam Pumping Pareto) ==="
./run_cfd.sh python3 -m beam_driven_fusion.cli --track study-c --out runs/novel/study_c

echo "=== 4. Novel Study D (Low-Activation Target Head R2S) ==="
./run_neutronics.sh python -m beam_driven_fusion.cli --track study-d --out runs/novel/study_d

echo "=== 5. Novel Study E (20 T HTS GDT-VNS Axial OpenMC) ==="
./run_neutronics.sh python -m beam_driven_fusion.cli --track study-e --out runs/novel/study_e

echo "=== 6. Novel Study F (LiT ZBL-BCA, Failure Envelope, OpenMC Ra-226/Nb-92m, QMC Sobol) ==="
./run_neutronics.sh python -m beam_driven_fusion.cli --track study-f --out runs/novel/study_f

echo "=== 7. Assemble docs/novel_studies_report.json & 8 Figures ==="
./run_neutronics.sh python scripts/assemble_novel_studies.py
