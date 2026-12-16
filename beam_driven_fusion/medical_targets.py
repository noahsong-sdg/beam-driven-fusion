"""Track 5A: Marathon arXiv:2609.19166 compact medical targets under REAL 6D beam-target sources.

Quantifies the exact error of the standard monoenergetic 14.1 MeV isotropic-disc
approximation versus:
  1. Unpolarized 300 keV D+ -> TiT relativistic 6D beam-target source (15.2 MeV forward)
  2. Spin-polarized (P_D = P_T = 0.85, B perp beam -> cos^2/sin^2 forward-peaked) 6D source
across the 3 published compact medical targets (S = 2e14 n/s, 10 cm^2 disc):
  - `th232_20cm`: 20 cm x R=30 cm Th-232 metal -> Pa-231 -> U-232 / Th-228
  - `th230_27pct_20cm`: 20 cm 27 at% Th-230 mill residue -> Th-229 -> Ac-225
  - `np237_1kg`: 1 kg Np-237 metal -> Np-236m -> Pu-236 (with 100 MW/m^3 peak heating check)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np

from .beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_tit_target,
    simulate_beam_target_mc,
)
from .constants import AVOGADRO, SECONDS_PER_YEAR
from .ipr_neutronics import resolve_cross_sections_path

# Effective Np-237(n,2n) -> Pu-236 branch (0.74 isomer * 0.525 beta- = 0.3885)
NP237_TO_PU236_BRANCH = 0.74 * 0.525
TH229_CI_PER_G = 0.20
AC225_DOSES_PER_YR_PER_CI = 2.4e4
DT_ENERGY_PER_NEUTRON_J = 17.589248e6 * 1.602176634e-19


def _run_single_medical_case(
    target_kind: str,
    source_mode: str,
    run_dir: Path,
    source_rate_n_s: float = 2.0e14,
    library: str = "endfb80",
    batches: int = 20,
    particles: int = 40_000,
) -> Dict[str, Any]:
    import openmc

    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.reset_auto_ids()

    # Build target slab sitting downstream (+z) of the 10 cm^2 (r = 1.784 cm) D-T source at z = 0
    if target_kind == "th232_20cm":
        mat = openmc.Material(name="th232_metal")
        mat.set_density("g/cm3", 11.72)
        mat.add_nuclide("Th232", 1.0, "ao")
        r_cm, h_cm = 30.0, 20.0
        target_nuclide = "Th232"
    elif target_kind == "th230_27pct_20cm":
        mat = openmc.Material(name="th230_residue")
        mat.set_density("g/cm3", 11.72)
        mat.add_nuclide("Th230", 0.27, "ao")
        mat.add_nuclide("Th232", 0.73, "ao")
        r_cm, h_cm = 30.0, 20.0
        target_nuclide = "Th230"
    elif target_kind == "np237_1kg":
        mat = openmc.Material(name="np237_metal")
        mat.set_density("g/cm3", 20.25)
        mat.add_nuclide("Np237", 1.0, "ao")
        # 1 kg sphere-equivalent cylinder: V = 1000/20.25 = 49.38 cm^3 -> r=2.5 cm, h=2.515 cm
        r_cm, h_cm = 2.5, 2.515
        target_nuclide = "Np237"
    else:
        raise ValueError(f"Unknown medical target: {target_kind}")

    vol_cm3 = math.pi * r_cm * r_cm * h_cm
    mat.volume = vol_cm3
    mats = openmc.Materials([mat])
    mats.cross_sections = str(xs_path)

    # Target sits from z = 0.2 cm to z = 0.2 + h_cm cm (2 mm Cu/vacuum standoff from beam spot at z = 0)
    z0 = openmc.ZPlane(z0=0.2)
    z1 = openmc.ZPlane(z0=0.2 + h_cm)
    cyl = openmc.ZCylinder(r=r_cm)
    s_out = openmc.Sphere(r=max(80.0, 2.5 * r_cm), boundary_type="vacuum")

    c_target = openmc.Cell(name="target", fill=mat, region=-cyl & +z0 & -z1)
    c_void = openmc.Cell(name="void", region=-s_out & ~(-cyl & +z0 & -z1))
    geom = openmc.Geometry([c_target, c_void])

    # Build source according to source_mode
    src_meta: Dict[str, Any] = {"source_mode": source_mode}
    if source_mode == "isotropic_14_1mev":
        r_disc = math.sqrt(10.0 / math.pi)
        src = openmc.IndependentSource()
        src.space = openmc.stats.CylindricalIndependent(
            r=openmc.stats.PowerLaw(0.0, r_disc, 1.0),
            phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
            z=openmc.stats.Discrete([0.0], [1.0]),
        )
        src.angle = openmc.stats.Isotropic()
        src.energy = openmc.stats.Discrete([14.1e6], [1.0])
        src_meta["mean_en_forward_mev"] = 14.1
    elif source_mode in ("relativistic_300kev", "spin_polarized_300kev"):
        pol = 0.85 if source_mode == "spin_polarized_300kev" else 0.0
        # For maximum forward beaming into the downstream +z target, align B perpendicular to +z (along +x)
        # so equatorial sin^2(theta_B) peaks along the y-z plane (including +z forward into target!)
        b_axis = (1.0, 0.0, 0.0) if pol > 0.0 else (0.0, 0.0, 1.0)
        beam = BeamSpec(
            energy_kev=300.0,
            current_ma=50.0,
            sigma_x_m=0.0085,
            sigma_y_m=0.0085,
            pol_d=pol,
            pol_t=pol,
            b_field_axis=b_axis,
        )
        tit = make_tit_target(tritium_ratio=1.5, thickness_um=3.0, dead_layer_um=0.1)
        batch = simulate_beam_target_mc(
            beam,
            tit,
            n_ions=8_000,
            n_neutrons_export=60_000,
            seed=202 if pol == 0 else 203,
            target_origin_cm=(0.0, 0.0, 0.0),
        )
        src_h5 = export_openmc_file_source(batch, run_dir / f"{source_mode}_source.h5")
        src = openmc.FileSource(str(src_h5))
        src_meta["mean_en_forward_mev"] = batch.mean_en_forward_mev
        src_meta["mean_en_backward_mev"] = batch.mean_en_backward_mev
        src_meta["spin_xsec_boost"] = 1.0 + 0.5 * pol * pol
    else:
        raise ValueError(f"Unknown source_mode: {source_mode}")

    # Tallies: (n,2n), (n,gamma), fission, heating, and front-slice peak heating
    t_rxn = openmc.Tally(name="target_rxn")
    t_rxn.filters = [openmc.CellFilter([c_target]), openmc.ParticleFilter(["neutron"])]
    t_rxn.nuclides = [target_nuclide]
    t_rxn.scores = ["(n,2n)", "(n,gamma)", "fission"]

    t_heat = openmc.Tally(name="target_heat")
    t_heat.filters = [openmc.CellFilter([c_target])]
    t_heat.scores = ["heating", "flux"]

    # Front-face heating mesh (10 axial slices) to capture real peak MW/m^3
    ax_mesh = openmc.RegularMesh()
    ax_mesh.lower_left = [-r_cm, -r_cm, 0.2]
    ax_mesh.upper_right = [r_cm, r_cm, 0.2 + h_cm]
    ax_mesh.dimension = [1, 1, 10]
    t_ax = openmc.Tally(name="axial_heating")
    t_ax.filters = [openmc.MeshFilter(ax_mesh)]
    t_ax.scores = ["heating"]

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = batches
    settings.particles = particles
    settings.source = src

    model = openmc.Model(
        geometry=geom,
        materials=mats,
        settings=settings,
        tallies=openmc.Tallies([t_rxn, t_heat, t_ax]),
    )
    sp_path = model.run(cwd=str(run_dir), output=False)

    with openmc.StatePoint(sp_path) as sp:
        rxn_df = sp.get_tally(name="target_rxn").get_pandas_dataframe()
        heat_df = sp.get_tally(name="target_heat").get_pandas_dataframe()
        ax_heat = sp.get_tally(name="axial_heating").mean.ravel()

    n2n_per_n = float(rxn_df[rxn_df["score"] == "(n,2n)"]["mean"].sum())
    n2n_sd = float(rxn_df[rxn_df["score"] == "(n,2n)"]["std. dev."].sum())
    ng_per_n = float(rxn_df[rxn_df["score"] == "(n,gamma)"]["mean"].sum())
    fiss_per_n = float(rxn_df[rxn_df["score"] == "fission"]["mean"].sum())
    heat_ev_per_n = float(heat_df[heat_df["score"] == "heating"]["mean"].sum())

    # Convert to physical power & production metrics at source_rate_n_s
    # Note: for spin-polarized source at fixed beam current, total source_rate scales by (1 + 0.5 P_D P_T),
    # so we report BOTH per-source-neutron efficiency AND fixed-beam-power yield!
    eff_source_rate = source_rate_n_s * src_meta.get("spin_xsec_boost", 1.0)
    heat_w = heat_ev_per_n * 1.602176634e-19 * source_rate_n_s
    avg_heat_mw_m3 = (heat_w / (vol_cm3 * 1e-6)) * 1e-6
    slice_vol_m3 = (vol_cm3 / 10.0) * 1e-6
    peak_heat_mw_m3 = float(np.max(ax_heat) * 1.602176634e-19 * source_rate_n_s / slice_vol_m3) * 1e-6

    out: Dict[str, Any] = {
        **src_meta,
        "target_kind": target_kind,
        "n2n_per_source_n": n2n_per_n,
        "n2n_per_source_n_sd": n2n_sd,
        "ng_per_source_n": ng_per_n,
        "fission_per_source_n": fiss_per_n,
        "avg_heating_mw_m3_at_2e14": avg_heat_mw_m3,
        "peak_axial_heating_mw_m3_at_2e14": peak_heat_mw_m3,
    }

    if target_kind == "th232_20cm":
        # kg Pa-231 per MW-yr DT
        n_per_mw_dt = 1.0e6 / DT_ENERGY_PER_NEUTRON_J
        kg_per_mw_yr = (n2n_per_n * n_per_mw_dt * SECONDS_PER_YEAR / AVOGADRO) * 0.231036
        out["pa231_kg_per_mw_yr_dt"] = kg_per_mw_yr
    elif target_kind == "th230_27pct_20cm":
        # Ci Th-229 in 6 months at 10 MW DT (matching arXiv:2609.19166)
        n_10mw = 10.0e6 / DT_ENERGY_PER_NEUTRON_J
        g_th229 = (n2n_per_n * n_10mw * (0.5 * SECONDS_PER_YEAR) / AVOGADRO) * 229.0318
        ci_th229 = g_th229 * TH229_CI_PER_G
        out["th229_ci_6mo_10mw"] = ci_th229
        out["ac225_doses_per_yr_millions"] = ci_th229 * AC225_DOSES_PER_YR_PER_CI * 1e-6
    elif target_kind == "np237_1kg":
        pu236_atoms_per_n = n2n_per_n * NP237_TO_PU236_BRANCH
        g_pu236_yr_at_2e14 = (pu236_atoms_per_n * eff_source_rate * SECONDS_PER_YEAR / AVOGADRO) * 236.046
        out["pu236_atoms_per_n"] = pu236_atoms_per_n
        out["pu236_g_per_yr_fixed_beam"] = g_pu236_yr_at_2e14
        out["within_100_mw_m3_limit"] = peak_heat_mw_m3 <= 100.0

    return out


def run_medical_anisotropy_study(
    run_dir: Path,
    library: str = "endfb80",
    batches: int = 20,
    particles: int = 35_000,
) -> Dict[str, Any]:
    """Compare isotropic 14.1 MeV disc vs real 300 keV relativistic & spin-polarized 6D sources."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    targets = ("th232_20cm", "th230_27pct_20cm", "np237_1kg")
    modes = ("isotropic_14_1mev", "relativistic_300kev", "spin_polarized_300kev")

    results: Dict[str, Dict[str, Any]] = {}
    for tk in targets:
        results[tk] = {}
        for mode in modes:
            sub = run_dir / f"{tk}_{mode}"
            results[tk][mode] = _run_single_medical_case(
                tk, mode, sub, library=library, batches=batches, particles=particles
            )
        iso = results[tk]["isotropic_14_1mev"]["n2n_per_source_n"]
        rel = results[tk]["relativistic_300kev"]["n2n_per_source_n"]
        pol = results[tk]["spin_polarized_300kev"]["n2n_per_source_n"]
        pol_boost = results[tk]["spin_polarized_300kev"]["spin_xsec_boost"]
        results[tk]["deltas_vs_isotropic"] = {
            "relativistic_n2n_pct": 100.0 * (rel - iso) / max(iso, 1e-30),
            "spin_polarized_per_n_pct": 100.0 * (pol - iso) / max(iso, 1e-30),
            "spin_polarized_fixed_beam_pct": 100.0 * (pol * pol_boost - iso) / max(iso, 1e-30),
        }

    (run_dir / "medical_anisotropy_report.json").write_text(json.dumps(results, indent=2))
    return results
