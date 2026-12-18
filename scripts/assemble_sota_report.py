#!/usr/bin/env python3
"""Assemble the 6-track SOTA benchmark report and render all publication figures.

Can either aggregate already-completed Phase 1-3 runs in `runs/` (default) or
re-run the neutronics/plasma tracks fresh inside `marathon-neutronics:latest`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from beam_driven_fusion.flux_frontier import run_track6_flux_frontier
from beam_driven_fusion.ipr_neutronics import run_ipr_dagmc_neutronics
from beam_driven_fusion.medical_targets import run_medical_anisotropy_study
from beam_driven_fusion.plotting import (
    plot_track1_ipr_and_r2s,
    plot_track2_gas_jet_blooming,
    plot_track3_liquid_li_boiling,
    plot_track4_ibsimu_optics,
    plot_track5_medical_hybrid_bunker,
    plot_track6_plasma_bridge,
)
from beam_driven_fusion.tit_kinetics import validate_ipr_benchmarks


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble SOTA beam-driven fusion report & figures")
    parser.add_argument("--refresh-track1", action="store_true", help="Re-run Track 1A & 1B fresh")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    runs = root / "runs"
    docs = root / "docs"
    figs = docs / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # Track 1A (fast 3D MC)
    t1a_path = runs / "phase1" / "ipr_mc_report.json"
    if args.refresh_track1 or not t1a_path.exists():
        t1a = validate_ipr_benchmarks(n_ions=6_000, seed=42)
        t1a_path.parent.mkdir(parents=True, exist_ok=True)
        t1a_path.write_text(json.dumps(t1a, indent=2))
    else:
        t1a = json.loads(t1a_path.read_text())

    # Track 1B (IPR 3D DAGMC OpenMC + R2S)
    t1b_path = runs / "phase1" / "ipr_dagmc" / "ipr_neutronics_report.json"
    if args.refresh_track1 or not t1b_path.exists():
        t1b = run_ipr_dagmc_neutronics(runs / "phase1" / "ipr_dagmc", batches=20, particles=40_000)
    else:
        t1b = json.loads(t1b_path.read_text())

    # Track 2 (OpenFOAM supersonic T2 gas-jet thermal blooming)
    t2 = json.loads((runs / "phase2" / "gas_jet" / "gas_jet_blooming_report.json").read_text())

    # Track 3 (OpenFOAM interFoam liquid-Li VOF jet + boiling cliff)
    t3 = json.loads((runs / "phase2" / "liquid_li" / "liquid_li_cfd_report.json").read_text())

    # Track 4 (Official JYFL IBSimu extraction & perveance V-curve)
    t4 = json.loads((runs / "phase2" / "ibsimu" / "ibsimu_optics_report.json").read_text())

    # Track 5A (Marathon medical targets 6D anisotropy)
    t5a_path = runs / "phase1" / "medical" / "medical_anisotropy_report.json"
    if not t5a_path.exists():
        t5a = run_medical_anisotropy_study(runs / "phase1" / "medical")
    else:
        t5a = json.loads(t5a_path.read_text())

    # Track 5B (SHINE subcritical hybrid + bunker ICRP-116 shielding)
    t5b = json.loads((runs / "phase3" / "hybrid_bunker" / "hybrid_bunker_report.json").read_text())

    # Track 6 (Maximum 14-MeV Neutron Flux Frontier + OpenMC JENDL-5 Spectrum Shootout + 2D FP)
    t6_path = runs / "phase3" / "plasma_bridge" / "flux_frontier_report.json"
    if not t6_path.exists():
        t6 = run_track6_flux_frontier(runs / "phase3" / "plasma_bridge")
    else:
        t6 = json.loads(t6_path.read_text())

    # Render all 6 publication figures
    plot_track1_ipr_and_r2s(t1a, t1b, figs / "fig1_ipr_validation_and_r2s.png")
    plot_track2_gas_jet_blooming(t2, figs / "fig2_openfoam_gas_jet_blooming.png")
    plot_track3_liquid_li_boiling(t3, figs / "fig3_openfoam_liquid_li_boiling.png")
    plot_track4_ibsimu_optics(t4, runs / "phase2" / "ibsimu", figs / "fig4_ibsimu_perveance_vcurve.png")
    plot_track5_medical_hybrid_bunker(t5a, t5b, figs / "fig5_openmc_medical_hybrid_bunker.png")
    plot_track6_plasma_bridge(t6, figs / "fig6_cold_to_plasma_q_bridge.png")

    # Unified machine-readable benchmark report
    report = {
        "track1a_ipr_mc_and_tit_kinetics": t1a,
        "track1b_ipr_dagmc_openmc_and_r2s": t1b,
        "track2_openfoam_supersonic_gas_jet": t2,
        "track3_openfoam_liquid_li_vof": t3,
        "track4_ibsimu_ecris_optics": t4,
        "track5a_medical_targets_anisotropy": t5a,
        "track5b_shine_hybrid_and_bunker": t5b,
        "track6_fokker_planck_plasma_bridge": t6,
    }
    out_json = docs / "sota_benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_json} and 6 figures in {figs}")


if __name__ == "__main__":
    main()
