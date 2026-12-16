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
        ],
        help="Physics track to execute (run inside the matching OrbStack container).",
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
        print(json.dumps({k: v["deltas_vs_isotropic"] for k, v in res.items()}, indent=2))
    elif args.track == "hybrid-bunker":
        from .hybrid_bunker import run_shine_hybrid_and_bunker

        res = run_shine_hybrid_and_bunker(out_dir)
        print(json.dumps(res["shine_subcritical_hybrid"], indent=2))
    elif args.track == "plasma-bridge":
        from .plasma_bridge import run_cold_to_plasma_q_bridge

        res = run_cold_to_plasma_q_bridge(out_dir)
        print(json.dumps(res["breakeven_thresholds_kev"], indent=2))


if __name__ == "__main__":
    main()
