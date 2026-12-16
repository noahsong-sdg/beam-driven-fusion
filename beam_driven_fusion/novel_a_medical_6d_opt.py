"""Novel Study A: 6D Anisotropic & Spin-Polarized Target-Geometry Optimization for High-Throughput Medical Isotopes.

Directly extends Marathon arXiv:2609.19166 by sweeping the 3 primary throughput levers
for beam-target (n,2n) actinide transmutation (Th-232 -> Pa-231, Th-230 -> Ac-225, Np-237 -> Pu-236/Pb-212):
  1. Target polar geometry:
       - `forward_0deg`: downstream 20 cm slab (0 deg, receives 15.2 MeV boosted neutrons)
       - `equatorial_90deg`: cylindrical annular sleeve wrapping the beam axis (90 deg, ~14.1 MeV, high solid angle)
       - `backward_180deg`: upstream annular slab around beam pipe (180 deg, receives 13.1-13.5 MeV right on (n,2n) peak)
  2. Beam energy: 140, 220, 300, 400 keV (trading thick-target neutrons/W vs kinematic energy shift)
  3. Nuclear spin polarization (P_D = P_T = 0.85) & guide-field orientation:
       - `unpol` (isotropic CM)
       - `spin_B_parallel` (B || beam -> sin^2(theta) focuses +50% cross-section gain equatorially into 90 deg sleeve!)
       - `spin_B_perp` (B perp beam -> focuses into forward/backward y-z plane)

Scores both reactions per source neutron AND true economic throughput: (n,2n) reactions per kW of beam power,
plus radiochemical purity = (n,2n) / [(n,2n) + fission + (n,gamma)] and thermal-headroom reactions/J-heat.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_tit_target,
    simulate_beam_target_mc,
)
from .constants import AVOGADRO, SECONDS_PER_YEAR
from .ipr_neutronics import resolve_cross_sections_path

TH229_CI_PER_G = 0.20
AC225_DOSES_PER_YR_PER_CI = 2.4e4
NP237_TO_PU236_BRANCH = 0.74 * 0.525


def _build_medical_geometry(geom_kind: str, mat, target_kind: str):
    """Create one of 3 realistic target-placement geometries around a source at (0, 0, 0).

    Np-237 metal has a ~60 kg bare fast critical mass, so Np-237 geometries use a
    strictly subcritical 1.5 cm thick shell (matching arXiv:2609.19166 criticality constraints).
    """
    import openmc

    thick = 1.5 if target_kind == "np237" else 20.0
    r_slab = 8.0 if target_kind == "np237" else 25.0
    z_eq_half = 8.0 if target_kind == "np237" else 20.0

    if geom_kind == "forward_0deg":
        z0 = openmc.ZPlane(z0=0.5)
        z1 = openmc.ZPlane(z0=0.5 + thick)
        cyl = openmc.ZCylinder(r=r_slab)
        reg = -cyl & +z0 & -z1
        vol_cm3 = math.pi * (r_slab**2) * thick
    elif geom_kind == "equatorial_90deg":
        r_in = openmc.ZCylinder(r=3.5)
        r_out = openmc.ZCylinder(r=3.5 + thick)
        z0 = openmc.ZPlane(z0=-z_eq_half)
        z1 = openmc.ZPlane(z0=+z_eq_half)
        reg = +r_in & -r_out & +z0 & -z1
        vol_cm3 = math.pi * ((3.5 + thick) ** 2 - 3.5**2) * (2.0 * z_eq_half)
    elif geom_kind == "backward_180deg":
        r_in = openmc.ZCylinder(r=3.5)
        r_out = openmc.ZCylinder(r=max(r_slab, 8.5))
        z0 = openmc.ZPlane(z0=-0.5 - thick)
        z1 = openmc.ZPlane(z0=-0.5)
        reg = +r_in & -r_out & +z0 & -z1
        vol_cm3 = math.pi * (max(r_slab, 8.5) ** 2 - 3.5**2) * thick
    else:
        raise ValueError(f"Unknown geom_kind: {geom_kind}")

    s_out = openmc.Sphere(r=70.0, boundary_type="vacuum")
    c_target = openmc.Cell(name="target", fill=mat, region=reg)
    c_void = openmc.Cell(name="void", region=-s_out & ~reg)
    return openmc.Geometry([c_target, c_void]), c_target, vol_cm3


def _run_case(
    target_kind: str,
    geom_kind: str,
    energy_kev: float,
    spin_mode: str,
    run_dir: Path,
    xs_path: Path,
    batches: int = 12,
    particles: int = 25_000,
) -> Dict[str, Any]:
    import openmc

    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()

    if spin_mode == "unpol":
        pol = 0.0
        b_axis = (0.0, 0.0, 1.0)
    elif spin_mode == "spin_B_parallel":
        pol = 0.85
        b_axis = (0.0, 0.0, 1.0)  # sin^2(theta_B) beams equatorially (90 deg)!
    elif spin_mode == "spin_B_perp":
        pol = 0.85
        b_axis = (1.0, 0.0, 0.0)  # sin^2(theta_B) beams into y-z plane (0 & 180 deg)!
    else:
        raise ValueError(f"Unknown spin_mode: {spin_mode}")

    # Normalize beam to 10 kW CW (I_mA = 10,000 / E_keV) to compare true throughput per kW beam power!
    beam_power_kw = 10.0
    current_ma = (beam_power_kw * 1e3) / energy_kev
    beam = BeamSpec(
        energy_kev=energy_kev,
        current_ma=current_ma,
        sigma_x_m=0.005,
        sigma_y_m=0.005,
        pol_d=pol,
        pol_t=pol,
        b_field_axis=b_axis,
    )
    # Thick TiT (5 um) so 400 keV ions still fully stop inside active layer
    tit = make_tit_target(tritium_ratio=1.5, thickness_um=5.5, dead_layer_um=0.10)
    batch = simulate_beam_target_mc(
        beam,
        tit,
        n_ions=4_000,
        n_neutrons_export=35_000,
        seed=601 + int(energy_kev),
        target_origin_cm=(0.0, 0.0, 0.0),
    )
    src_h5 = export_openmc_file_source(batch, run_dir / "src_6d.h5")

    if target_kind == "th230_27pct":
        mat = openmc.Material(name="th230_residue")
        mat.set_density("g/cm3", 11.72)
        mat.add_nuclide("Th230", 0.27, "ao")
        mat.add_nuclide("Th232", 0.73, "ao")
        nuc = "Th230"
    elif target_kind == "th232":
        mat = openmc.Material(name="th232_metal")
        mat.set_density("g/cm3", 11.72)
        mat.add_nuclide("Th232", 1.0, "ao")
        nuc = "Th232"
    elif target_kind == "np237":
        mat = openmc.Material(name="np237_metal")
        mat.set_density("g/cm3", 20.25)
        mat.add_nuclide("Np237", 1.0, "ao")
        nuc = "Np237"
    else:
        raise ValueError(f"Unknown target_kind: {target_kind}")

    mats = openmc.Materials([mat])
    mats.cross_sections = str(xs_path)
    geom, c_target, vol_cm3 = _build_medical_geometry(geom_kind, mat, target_kind)

    t_rxn = openmc.Tally(name="rxn")
    t_rxn.filters = [openmc.CellFilter([c_target]), openmc.ParticleFilter(["neutron"])]
    t_rxn.nuclides = [nuc]
    t_rxn.scores = ["(n,2n)", "(n,gamma)", "fission", "(n,3n)"]

    t_heat = openmc.Tally(name="heat")
    t_heat.filters = [openmc.CellFilter([c_target])]
    t_heat.scores = ["heating", "flux"]

    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.batches = batches
    st.particles = particles
    st.source = openmc.FileSource(str(src_h5))

    sp_path = openmc.Model(
        geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies([t_rxn, t_heat])
    ).run(cwd=str(run_dir), output=False)

    with openmc.StatePoint(sp_path) as sp:
        df_r = sp.get_tally(name="rxn").get_pandas_dataframe()
        df_h = sp.get_tally(name="heat").get_pandas_dataframe()

    def _sc(df, name: str) -> float:
        sub = df[df["score"] == name]
        return float(sub["mean"].sum()) if len(sub) else 0.0

    n2n = _sc(df_r, "(n,2n)")
    n3n = _sc(df_r, "(n,3n)")
    ng = _sc(df_r, "(n,gamma)")
    fiss = _sc(df_r, "fission")
    heat_ev = _sc(df_h, "heating")

    # Throughput per kW of incident deuteron beam power [reactions / (s * kW_beam)]
    neutrons_per_kw_s = batch.total_yield_n_s / beam_power_kw
    n2n_per_kw_s = n2n * neutrons_per_kw_s
    # Radiochemical selectivity: desired (n,2n) fraction of all transmutation/fission channels
    purity = n2n / max(n2n + fiss + ng + n3n, 1e-30)
    # Reactions per Joule of nuclear target heating (higher = more throughput before thermal wall!)
    heat_j_per_n = max(heat_ev * 1.602176634e-19, 1e-30)
    n2n_per_mj_heat = (n2n / heat_j_per_n) * 1e6

    # Medical dose throughput per MW of beam power [million Ac-225 doses/yr/MW_beam for Th-230]
    res: Dict[str, Any] = {
        "target_kind": target_kind,
        "geom_kind": geom_kind,
        "energy_kev": energy_kev,
        "spin_mode": spin_mode,
        "neutrons_per_kw_beam_s": neutrons_per_kw_s,
        "n2n_per_source_n": n2n,
        "fission_per_source_n": fiss,
        "ng_per_source_n": ng,
        "n3n_per_source_n": n3n,
        "n2n_per_kw_beam_s": n2n_per_kw_s,
        "purity_fraction": purity,
        "n2n_per_mj_heat": n2n_per_mj_heat,
        "mean_en_forward_mev": batch.mean_en_forward_mev,
        "mean_en_backward_mev": batch.mean_en_backward_mev,
        "target_vol_cm3": vol_cm3,
    }
    if target_kind == "th230_27pct":
        g_th229_yr_per_mw = (n2n_per_kw_s * 1e3 * SECONDS_PER_YEAR / AVOGADRO) * 229.0318
        res["th229_ci_yr_per_mw_beam"] = g_th229_yr_per_mw * TH229_CI_PER_G
        res["ac225_k_doses_yr_per_mw_beam"] = g_th229_yr_per_mw * TH229_CI_PER_G * AC225_DOSES_PER_YR_PER_CI * 1e-3
    elif target_kind == "th232":
        res["pa231_g_yr_per_mw_beam"] = (n2n_per_kw_s * 1e3 * SECONDS_PER_YEAR / AVOGADRO) * 231.036
    elif target_kind == "np237":
        res["pu236_g_yr_per_mw_beam"] = (
            n2n_per_kw_s * NP237_TO_PU236_BRANCH * 1e3 * SECONDS_PER_YEAR / AVOGADRO
        ) * 236.046
    return res


def run_study_a_medical_6d_opt(
    run_dir: Path,
    library: str = "endfb80",
) -> Dict[str, Any]:
    """Run Novel Study A across polar geometry, beam energy, and spin-axis orientation."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

    # 1. Geometry x Spin Orientation matrix at 300 keV on Th-230 (Ac-225), Th-232 (Pa-231), Np-237 (Pu-236)
    geom_spin_rows: List[Dict[str, Any]] = []
    for target_kind in ("th230_27pct", "th232", "np237"):
        for geom_kind in ("forward_0deg", "equatorial_90deg", "backward_180deg"):
            for spin_mode in ("unpol", "spin_B_parallel", "spin_B_perp"):
                sub = run_dir / f"gs_{target_kind}_{geom_kind}_{spin_mode}"
                geom_spin_rows.append(
                    _run_case(target_kind, geom_kind, 300.0, spin_mode, sub, xs_path)
                )

    # 2. Beam Energy sweep (140, 220, 300, 400 keV) on Th-230 comparing forward_0deg vs equatorial_90deg (spin B||)
    energy_rows: List[Dict[str, Any]] = []
    for e_kev in (140.0, 220.0, 300.0, 400.0):
        for geom_kind, spin_mode in (
            ("forward_0deg", "unpol"),
            ("backward_180deg", "unpol"),
            ("equatorial_90deg", "spin_B_parallel"),
        ):
            sub = run_dir / f"en_{int(e_kev)}_{geom_kind}_{spin_mode}"
            energy_rows.append(_run_case("th230_27pct", geom_kind, e_kev, spin_mode, sub, xs_path))

    # Extract headline gain of optimal (equatorial_90deg + spin_B_parallel) vs baseline (forward_0deg + unpol)
    summary = {}
    for tk in ("th230_27pct", "th232", "np237"):
        base = [r for r in geom_spin_rows if r["target_kind"] == tk and r["geom_kind"] == "forward_0deg" and r["spin_mode"] == "unpol"][0]
        best = max(
            [r for r in geom_spin_rows if r["target_kind"] == tk],
            key=lambda r: r["n2n_per_kw_beam_s"],
        )
        bwd_unpol = [r for r in geom_spin_rows if r["target_kind"] == tk and r["geom_kind"] == "backward_180deg" and r["spin_mode"] == "unpol"][0]
        summary[tk] = {
            "baseline_forward_unpol_n2n_per_kw_s": base["n2n_per_kw_beam_s"],
            "baseline_purity": base["purity_fraction"],
            "backward_unpol_purity": bwd_unpol["purity_fraction"],
            "optimal_config": f"{best['geom_kind']} + {best['spin_mode']}",
            "optimal_n2n_per_kw_s": best["n2n_per_kw_beam_s"],
            "optimal_purity": best["purity_fraction"],
            "throughput_multiplier_vs_baseline": best["n2n_per_kw_beam_s"] / max(base["n2n_per_kw_beam_s"], 1e-30),
        }

    # Optimal beam energy on equatorial_90deg + spin_B_parallel
    eq_en = [r for r in energy_rows if r["geom_kind"] == "equatorial_90deg"]
    best_en = max(eq_en, key=lambda r: r["n2n_per_kw_beam_s"])

    report = {
        "summary": summary,
        "optimal_beam_energy_kev_for_throughput_per_kw": best_en["energy_kev"],
        "geom_spin_matrix_300kev": geom_spin_rows,
        "energy_sweep_th230": energy_rows,
    }
    (run_dir / "study_a_report.json").write_text(json.dumps(report, indent=2))
    return report
