#!/usr/bin/env python3
"""Assemble Novel Studies A-F into docs/novel_studies_report.json and render 8 figures."""

from __future__ import annotations

import json
from pathlib import Path

from beam_driven_fusion.novel_plotting import (
    plot_master_throughput_levers,
    plot_novel_a_medical_6d,
    plot_novel_b_blooming_hybrid,
    plot_novel_c_dsmc_pareto,
    plot_novel_d_low_activation,
    plot_novel_e_gdt_vns,
    plot_novel_f_lit_envelope,
    plot_novel_f_radiopharma_sobol,
)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    novel = root / "runs" / "novel"
    docs = root / "docs"
    figs = docs / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    sa = json.loads((novel / "study_a" / "study_a_report.json").read_text())
    sb = json.loads((novel / "study_b" / "study_b_report.json").read_text())
    sc = json.loads((novel / "study_c" / "study_c_report.json").read_text())
    sd = json.loads((novel / "study_d" / "study_d_report.json").read_text())
    se = json.loads((novel / "study_e" / "study_e_report.json").read_text())
    sf_path = novel / "study_f" / "study_f_report.json"
    sf = json.loads(sf_path.read_text()) if sf_path.exists() else None
    base_rep = json.loads((docs / "sota_benchmark_report.json").read_text())
    t6 = base_rep["track6_fokker_planck_plasma_bridge"]

    plot_novel_a_medical_6d(sa, figs / "novel_a_medical_6d_levers.png")
    plot_novel_b_blooming_hybrid(sb, figs / "novel_b_blooming_hybrid_loop.png")
    plot_novel_c_dsmc_pareto(sc, figs / "novel_c_dsmc_pumping_pareto.png")
    plot_novel_d_low_activation(sd, figs / "novel_d_low_activation_head.png")
    plot_novel_e_gdt_vns(se, figs / "novel_e_gdt_vns_vs_tokamak.png")
    plot_master_throughput_levers(sa, sb, sd, se, t6, figs / "novel_synthesis_throughput_levers.png")
    if sf is not None:
        plot_novel_f_lit_envelope(sf, figs / "novel_f_lit_envelope_and_bca.png")
        plot_novel_f_radiopharma_sobol(sf, figs / "novel_f_radiopharma_purity_and_sobol.png")

    combined = {
        "study_a_medical_6d_optimization": sa,
        "study_b_openfoam_openmc_hybrid_loop": sb,
        "study_c_dsmc_pumping_pareto": sc,
        "study_d_low_activation_target_head": sd,
        "study_e_gdt_vns_axial_openmc": se,
    }
    if sf is not None:
        combined["study_f_lit_regen_radiopharma_frontier"] = sf
    out_json = docs / "novel_studies_report.json"
    out_json.write_text(json.dumps(combined, indent=2))
    n_figs = 8 if sf is not None else 6
    print(f"Wrote {out_json} and {n_figs} novel study figures in {figs}")


if __name__ == "__main__":
    main()
