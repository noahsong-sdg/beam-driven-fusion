"""Unified CLI for the 6-track beam-driven fusion multiphysics suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Beam-Driven D-T Fusion Multiphysics Suite")
    parser.add_argument(
        "--track",
        required=True,
        choices=[
            "ipr-mc",
            "ipr-dagmc",
            "gas-jet",
            "liquid-li",
            "ibsimu",
            "medical",
            "hybrid-bunker",
            "plasma-bridge",
            "study-a",
            "study-b-cfd",
            "study-b-openmc",
            "study-c",
            "study-d",
            "study-e",
            "study-f",
        ],
        help="Physics track or novel study to execute (run inside the matching OrbStack container).",
    )
    parser.add_argument("--out", default="runs/cli_run", help="Output directory")
    args = parser.parse_args()
    out_dir = Path(args.out)

    if args.track == "ipr-mc":
        from .tit_kinetics import validate_ipr_benchmarks

        out_dir.mkdir(parents=True, exist_ok=True)
        res = validate_ipr_benchmarks()
        (out_dir / "ipr_mc_report.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res["mape"], indent=2))
    elif args.track == "ipr-dagmc":
        from .ipr_neutronics import run_ipr_dagmc_neutronics

        res = run_ipr_dagmc_neutronics(out_dir)
        print(json.dumps(res["hardware_attenuation_summary"], indent=2))
    elif args.track == "gas-jet":
        from .gas_jet_cfd import run_supersonic_gas_jet_blooming

        res = run_supersonic_gas_jet_blooming(out_dir)
        print(f"Completed {len(res['power_sweep'])} OpenFOAM 2-way coupled blooming cases.")
    elif args.track == "liquid-li":
        from .liquid_li_cfd import run_liquid_li_jet_cfd

        res = run_liquid_li_jet_cfd(out_dir)
        print(f"Completed {len(res['velocity_sweep'])} OpenFOAM interFoam liquid-Li VOF cases.")
    elif args.track == "ibsimu":
        from .ion_optics import run_ibsimu_perveance_study

        res = run_ibsimu_perveance_study(out_dir)
        print(json.dumps(res["optimal_match"], indent=2))
    elif args.track == "medical":
        from .medical_targets import run_medical_anisotropy_study

        res = run_medical_anisotropy_study(out_dir)
        print(json.dumps({k: v["deltas_vs_isotropic"] for k, v in res.items() if isinstance(v, dict) and "deltas_vs_isotropic" in v}, indent=2))
    elif args.track == "hybrid-bunker":
        from .hybrid_bunker import run_shine_hybrid_and_bunker

        res = run_shine_hybrid_and_bunker(out_dir)
        print(json.dumps(res["shine_subcritical_hybrid"], indent=2))
    elif args.track == "plasma-bridge":
        from .flux_frontier import run_track6_flux_frontier

        res = run_track6_flux_frontier(out_dir)
        print(json.dumps(res["summary"], indent=2))
    elif args.track == "study-a":
        from .novel_a_medical_6d_opt import run_study_a_medical_6d_opt

        res = run_study_a_medical_6d_opt(out_dir)
        print(json.dumps(res["summary"], indent=2))
    elif args.track == "study-b-cfd":
        from .novel_b_blooming_hybrid_loop import step1_cfd_export_sources

        res = step1_cfd_export_sources(out_dir)
        print(f"Exported {len(res['scenarios'])} OpenFOAM 6D HDF5 sources.")
    elif args.track == "study-b-openmc":
        from .novel_b_blooming_hybrid_loop import step2_openmc_shine_eval

        res = step2_openmc_shine_eval(out_dir)
        print(json.dumps(res["lever_recovery_summary"], indent=2))
    elif args.track == "study-c":
        from .novel_c_dsmc_pumping_pareto import run_study_c_dsmc_pumping_pareto

        res = run_study_c_dsmc_pumping_pareto(out_dir)
        print(f"Completed {len(res['dsmc_aperture_sweep'])} OpenFOAM dsmcFoam runs.")
    elif args.track == "study-d":
        from .novel_d_low_activation_head import run_study_d_low_activation_head

        res = run_study_d_low_activation_head(out_dir)
        print(json.dumps({"best": res["best_weekly_throughput_key"], "gain": res["weekly_throughput_gain_vs_baseline"]}, indent=2))
    elif args.track == "study-e":
        from .novel_e_gdt_vns_axial_openmc import run_study_e_gdt_vns_axial_openmc

        res = run_study_e_gdt_vns_axial_openmc(out_dir)
        print(json.dumps(res["openmc_vns_blanket_comparison"], indent=2))
    elif args.track == "study-f":
        from .novel_f_lit_frontier import run_study_f_lit_frontier

        res = run_study_f_lit_frontier(out_dir)
        print(json.dumps(res["lit_coupled_failure_envelope"]["max_feasible_cw_summary"], indent=2))


if __name__ == "__main__":
    main()
