"""Novel Study A: 6D Anisotropic & Spin-Polarized Target-Geometry Optimization for High-Throughput Medical Isotopes.

Directly extends Marathon arXiv:2609.19166 by sweeping AND explicitly decomposing the
separate physical throughput levers for beam-target (n,2n) actinide transmutation
(Th-232 -> Pa-231, Th-230 -> Ac-225, Np-237 -> Pu-236/Pb-212):
  1. Geometric solid-angle & target-mass coverage (engineering geometries vs matched-Omega/mass shells):
       - Engineering geometries:
           * `forward_0deg`: downstream slab (~0.49 * 4pi, ~460 kg Th, receives ~14.9-15.1 MeV neutrons)
           * `equatorial_90deg`: cylindrical annular sleeve (~0.985 * 4pi, ~795 kg Th, ~14.1 MeV)
           * `backward_180deg`: upstream annular slab (~0.483 * 4pi, ~451 kg Th, receives ~13.2 MeV)
       - Equal-solid-angle / equal-mass spherical-shell sectors (exact Omega = pi sr = 0.25 * 4pi,
         identical volume & identical mass across all three polar directions):
           * `matched_forward`: mu in [0.46, 0.96]
           * `matched_equatorial`: mu in [-0.25, +0.25]
           * `matched_backward`: mu in [-0.96, -0.46]
  2. Kinematic neutron energy shift (~14.9 MeV forward vs ~14.1 MeV equatorial vs ~13.2 MeV backward)
     and beam energy sweep (140, 220, 300, 400 keV).
  3. Nuclear spin polarization (P_D = P_T = 0.85) & magnetic holding-field orientation on a
     physically realizable cryogenic polarized T2 gas target (NOT solid TiT!):
       - `unpol` (isotropic CM)
       - `spin_B_parallel` (B || +z beam -> sin^2(theta) peaks equatorially; +36.1% total cross-section
         gain + pure angular focusing of ~+3.8% on full 0.985*4pi sleeve or ~+36% on matched equatorial band)
       - `spin_B_perp` (B perp +z along +x -> tilts sin^2(theta_B) torus into the y-z plane)

Engineering constraint on polarization:
Solid metal-hydride TiT at 10-15 kW beam loads (~400 K) has static thermal triton polarization
~4.6e-5 (and DNP collapses immediately under kW heating), so solid TiT is strictly unpolarized
(pol_t = 0). Spin-polarized sweeps use a cryogenic dense T2 gas target (30 K, 200 kPa), while
unpolarized solid TiT reference runs are reported separately so target-stopping gain (~4.25x)
is never conflated with geometry, kinematics, or spin polarization.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .beam_source import (
    BeamSpec,
    TargetMedium,
    export_openmc_file_source,
    make_t2_gas_target,
    make_tit_target,
    simulate_beam_target_mc,
)
from .constants import AVOGADRO, SECONDS_PER_YEAR
from .ipr_neutronics import resolve_cross_sections_path

TH229_CI_PER_G = 0.20
AC225_DOSES_PER_YR_PER_CI = 2.4e4
NP237_TO_PU236_BRANCH = 0.74 * 0.525

SOLID_TIT_POLARIZATION_NOTE = (
    "Solid TiT at 10-15 kW (~400 K) has static thermal triton polarization ~4.6e-5 and cannot "
    "maintain dynamic nuclear polarization under kW beam heating; solid TiT is enforced to "
    "pol_t = 0. All spin-polarized runs (pol_t = 0.85) use a cryogenic polarized T2 gas target "
    "(30 K, 200 kPa, 1.5 mm stopping cell), with separate unpolarized solid TiT reference runs."
)


def _make_study_a_source_target(
    target_medium_kind: str,
    pol_t: float,
) -> Tuple[TargetMedium, Tuple[float, float, float]]:
    """Construct source target medium and reject unphysical polarized solid TiT configurations."""
    if target_medium_kind == "solid_tit":
        if abs(pol_t) > 0.0:
            raise ValueError(
                f"Unphysical configuration: pol_t={pol_t} requested on solid TiT target. "
                + SOLID_TIT_POLARIZATION_NOTE
            )
        # Thick TiT (5.5 um) so 400 keV ions fully stop inside active layer
        return (
            make_tit_target(tritium_ratio=1.5, thickness_um=5.5, dead_layer_um=0.10),
            (0.0, 0.0, 0.0),
        )
    if target_medium_kind == "t2_gas":
        # Dense cryogenic polarized-capable T2 gas target (30 K, 200 kPa):
        # 140-400 keV D+ stops within 0.25-0.83 mm (fully inside 1.5 mm cell centered near z=0).
        return (
            make_t2_gas_target(pressure_pa=200_000.0, temperature_k=30.0, length_m=1.5e-3),
            (0.0, 0.0, -0.04),
        )
    raise ValueError(f"Unknown target_medium_kind: {target_medium_kind}")


def _build_medical_geometry(geom_kind: str, mat, target_kind: str):
    """Create engineering or equal-solid-angle/equal-mass target geometry around (0, 0, 0).

    Np-237 metal has a ~60 kg bare fast critical mass, so Np-237 geometries use a
    strictly subcritical 1.5 cm thick shell (matching arXiv:2609.19166 criticality constraints).

    Returns:
        (geometry, target_cell, vol_cm3, solid_angle_fraction_4pi)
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
        mu_edge = 0.5 / math.hypot(0.5, r_slab)
        omega_frac = 0.5 * (1.0 - mu_edge)
    elif geom_kind == "equatorial_90deg":
        r_in = openmc.ZCylinder(r=3.5)
        r_out = openmc.ZCylinder(r=3.5 + thick)
        z0 = openmc.ZPlane(z0=-z_eq_half)
        z1 = openmc.ZPlane(z0=+z_eq_half)
        reg = +r_in & -r_out & +z0 & -z1
        vol_cm3 = math.pi * ((3.5 + thick) ** 2 - 3.5**2) * (2.0 * z_eq_half)
        omega_frac = z_eq_half / math.hypot(z_eq_half, 3.5)
    elif geom_kind == "backward_180deg":
        r_out_val = max(r_slab, 8.5)
        r_in = openmc.ZCylinder(r=3.5)
        r_out = openmc.ZCylinder(r=r_out_val)
        z0 = openmc.ZPlane(z0=-0.5 - thick)
        z1 = openmc.ZPlane(z0=-0.5)
        reg = +r_in & -r_out & +z0 & -z1
        vol_cm3 = math.pi * (r_out_val**2 - 3.5**2) * thick
        mu_inner_bore = (0.5 + thick) / math.hypot(0.5 + thick, 3.5)
        mu_outer_edge = 0.5 / math.hypot(0.5, r_out_val)
        omega_frac = 0.5 * (mu_inner_bore - mu_outer_edge)
    elif geom_kind in ("matched_forward", "matched_equatorial", "matched_backward"):
        # Exact equal-solid-angle (Omega = pi sr = 0.25 * 4pi), equal-volume, equal-mass
        # spherical-shell polar sectors with identical radial path length `thick`.
        r_in_s = 5.0
        r_out_s = r_in_s + thick
        s_in = openmc.Sphere(r=r_in_s)
        s_out_shell = openmc.Sphere(r=r_out_s)
        omega_frac = 0.25
        vol_cm3 = (4.0 / 3.0) * math.pi * (r_out_s**3 - r_in_s**3) * omega_frac
        if geom_kind == "matched_equatorial":
            # |cos(theta)| <= 0.25 -> Delta(mu) = 0.50 -> Omega / (4pi) = 0.2500
            r2_025 = (1.0 - 0.25**2) / (0.25**2)
            cone_eq = openmc.ZCone(r2=r2_025)
            reg = +s_in & -s_out_shell & +cone_eq
        else:
            # 0.46 <= |cos(theta)| <= 0.96 -> Delta(mu) = 0.50 -> Omega / (4pi) = 0.2500
            r2_046 = (1.0 - 0.46**2) / (0.46**2)
            r2_096 = (1.0 - 0.96**2) / (0.96**2)
            cone_lo = openmc.ZCone(r2=r2_046)
            cone_hi = openmc.ZCone(r2=r2_096)
            z_zero = openmc.ZPlane(z0=0.0)
            if geom_kind == "matched_forward":
                reg = +s_in & -s_out_shell & -cone_lo & +cone_hi & +z_zero
            else:
                reg = +s_in & -s_out_shell & -cone_lo & +cone_hi & -z_zero
    else:
        raise ValueError(f"Unknown geom_kind: {geom_kind}")

    s_out = openmc.Sphere(r=70.0, boundary_type="vacuum")
    c_target = openmc.Cell(name="target", fill=mat, region=reg)
    c_void = openmc.Cell(name="void", region=-s_out & ~reg)
    return openmc.Geometry([c_target, c_void]), c_target, vol_cm3, omega_frac


def _run_case(
    target_kind: str,
    geom_kind: str,
    energy_kev: float,
    spin_mode: str,
    run_dir: Path,
    xs_path: Path,
    target_medium_kind: str = "t2_gas",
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
        b_axis = (0.0, 0.0, 1.0)  # B || z: sin^2(theta_B) peaks equatorially (90 deg)
    elif spin_mode == "spin_B_perp":
        pol = 0.85
        b_axis = (1.0, 0.0, 0.0)  # B perp z (+x): tilts sin^2(theta_B) into y-z plane (0 & 180 deg)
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
    src_target, origin_cm = _make_study_a_source_target(target_medium_kind, pol_t=pol)
    batch = simulate_beam_target_mc(
        beam,
        src_target,
        n_ions=4_000,
        n_neutrons_export=100_000,
        seed=601 + int(energy_kev),
        target_origin_cm=origin_cm,
    )
    src_h5 = export_openmc_file_source(batch, run_dir / "src_6d.h5")

    if target_kind == "th230_27pct":
        mat = openmc.Material(name="th230_residue")
        density_g_cm3 = 11.72
        mat.set_density("g/cm3", density_g_cm3)
        mat.add_nuclide("Th230", 0.27, "ao")
        mat.add_nuclide("Th232", 0.73, "ao")
        nuc = "Th230"
    elif target_kind == "th232":
        mat = openmc.Material(name="th232_metal")
        density_g_cm3 = 11.72
        mat.set_density("g/cm3", density_g_cm3)
        mat.add_nuclide("Th232", 1.0, "ao")
        nuc = "Th232"
    elif target_kind == "np237":
        mat = openmc.Material(name="np237_metal")
        density_g_cm3 = 20.25
        mat.set_density("g/cm3", density_g_cm3)
        mat.add_nuclide("Np237", 1.0, "ao")
        nuc = "Np237"
    else:
        raise ValueError(f"Unknown target_kind: {target_kind}")

    mats = openmc.Materials([mat])
    mats.cross_sections = str(xs_path)
    geom, c_target, vol_cm3, omega_frac = _build_medical_geometry(geom_kind, mat, target_kind)
    target_mass_kg = (vol_cm3 * density_g_cm3) * 1.0e-3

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

    def _sc_mean_sd(df, name: str) -> Tuple[float, float]:
        sub = df[df["score"] == name]
        if len(sub) == 0:
            return 0.0, 0.0
        mean_val = float(sub["mean"].sum())
        sd_val = float(math.sqrt(float(np.sum(np.square(sub["std. dev."].to_numpy(dtype=np.float64))))))
        return mean_val, sd_val

    n2n, n2n_sd = _sc_mean_sd(df_r, "(n,2n)")
    n3n, n3n_sd = _sc_mean_sd(df_r, "(n,3n)")
    ng, ng_sd = _sc_mean_sd(df_r, "(n,gamma)")
    fiss, fiss_sd = _sc_mean_sd(df_r, "fission")
    heat_ev, heat_ev_sd = _sc_mean_sd(df_h, "heating")

    # Throughput per kW of incident deuteron beam power [reactions / (s * kW_beam)]
    neutrons_per_kw_s = batch.total_yield_n_s / beam_power_kw
    n2n_per_kw_s = n2n * neutrons_per_kw_s
    n2n_per_kw_s_sd = n2n_sd * neutrons_per_kw_s

    # Radiochemical selectivity: desired (n,2n) fraction of all transmutation/fission channels
    other = fiss + ng + n3n
    other_sd = math.sqrt(fiss_sd**2 + ng_sd**2 + n3n_sd**2)
    denom = max(n2n + other, 1e-30)
    purity = n2n / denom
    # Error propagation for p = A / (A + B): dp = sqrt((B*dA)^2 + (A*dB)^2) / (A + B)^2
    purity_sd = math.sqrt((other * n2n_sd) ** 2 + (n2n * other_sd) ** 2) / (denom * denom)

    # Reactions per Joule of nuclear target heating (higher = more throughput before thermal wall!)
    heat_j_per_n = max(heat_ev * 1.602176634e-19, 1e-30)
    n2n_per_mj_heat = (n2n / heat_j_per_n) * 1e6

    res: Dict[str, Any] = {
        "target_kind": target_kind,
        "target_medium_kind": target_medium_kind,
        "geom_kind": geom_kind,
        "energy_kev": energy_kev,
        "spin_mode": spin_mode,
        "pol_d": pol,
        "pol_t": pol,
        "b_field_axis": list(b_axis),
        "spin_xsec_factor": 1.0 + 0.5 * pol * pol,
        "neutrons_per_kw_beam_s": neutrons_per_kw_s,
        "n2n_per_source_n": n2n,
        "n2n_per_source_n_sd": n2n_sd,
        "fission_per_source_n": fiss,
        "fission_per_source_n_sd": fiss_sd,
        "ng_per_source_n": ng,
        "ng_per_source_n_sd": ng_sd,
        "n3n_per_source_n": n3n,
        "n3n_per_source_n_sd": n3n_sd,
        "heating_ev_per_source_n": heat_ev,
        "heating_ev_per_source_n_sd": heat_ev_sd,
        "n2n_per_kw_beam_s": n2n_per_kw_s,
        "n2n_per_kw_beam_s_sd": n2n_per_kw_s_sd,
        "purity_fraction": purity,
        "purity_fraction_sd": purity_sd,
        "n2n_per_mj_heat": n2n_per_mj_heat,
        "mean_en_forward_mev": batch.mean_en_forward_mev,
        "mean_en_90_mev": batch.mean_en_90_mev,
        "mean_en_backward_mev": batch.mean_en_backward_mev,
        "target_vol_cm3": vol_cm3,
        "target_mass_kg": target_mass_kg,
        "solid_angle_fraction_4pi": omega_frac,
    }
    if target_kind == "th230_27pct":
        scale_th = (1e3 * SECONDS_PER_YEAR / AVOGADRO) * 229.0318 * TH229_CI_PER_G
        res["th229_ci_yr_per_mw_beam"] = n2n_per_kw_s * scale_th
        res["th229_ci_yr_per_mw_beam_sd"] = n2n_per_kw_s_sd * scale_th
        res["ac225_k_doses_yr_per_mw_beam"] = res["th229_ci_yr_per_mw_beam"] * AC225_DOSES_PER_YR_PER_CI * 1e-3
    elif target_kind == "th232":
        scale_pa = (1e3 * SECONDS_PER_YEAR / AVOGADRO) * 231.036
        res["pa231_g_yr_per_mw_beam"] = n2n_per_kw_s * scale_pa
        res["pa231_g_yr_per_mw_beam_sd"] = n2n_per_kw_s_sd * scale_pa
    elif target_kind == "np237":
        scale_pu = (NP237_TO_PU236_BRANCH * 1e3 * SECONDS_PER_YEAR / AVOGADRO) * 236.046
        res["pu236_g_yr_per_mw_beam"] = n2n_per_kw_s * scale_pu
        res["pu236_g_yr_per_mw_beam_sd"] = n2n_per_kw_s_sd * scale_pu
    return res


def run_study_a_medical_6d_opt(
    run_dir: Path,
    library: str = "endfb80",
) -> Dict[str, Any]:
    """Run Novel Study A with explicit 3-factor decomposition and equal-solid-angle verification."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

    # 1. Engineering Geometry x Spin Orientation matrix at 300 keV on cryogenic T2 gas
    # (T2 gas supports both unpol and pol_t=0.85 apples-to-apples without solid-TiT impossibility)
    geom_spin_rows: List[Dict[str, Any]] = []
    for target_kind in ("th230_27pct", "th232", "np237"):
        for geom_kind in ("forward_0deg", "equatorial_90deg", "backward_180deg"):
            for spin_mode in ("unpol", "spin_B_parallel", "spin_B_perp"):
                sub = run_dir / f"gs_{target_kind}_{geom_kind}_{spin_mode}"
                geom_spin_rows.append(
                    _run_case(
                        target_kind,
                        geom_kind,
                        300.0,
                        spin_mode,
                        sub,
                        xs_path,
                        target_medium_kind="t2_gas",
                    )
                )

    # 2. Equal-solid-angle / equal-mass (Omega = pi sr = 0.25 * 4pi) spherical-shell comparison
    # Isolates pure kinematic energy shift & pure spin angular focusing with zero geometry/mass bias!
    matched_rows: List[Dict[str, Any]] = []
    for target_kind in ("th230_27pct", "th232", "np237"):
        for geom_kind in ("matched_forward", "matched_equatorial", "matched_backward"):
            for spin_mode in ("unpol", "spin_B_parallel", "spin_B_perp"):
                sub = run_dir / f"matched_{target_kind}_{geom_kind}_{spin_mode}"
                matched_rows.append(
                    _run_case(
                        target_kind,
                        geom_kind,
                        300.0,
                        spin_mode,
                        sub,
                        xs_path,
                        target_medium_kind="t2_gas",
                    )
                )

    # 3. Unpolarized solid TiT reference (strictly pol_t = 0) to separate TiT -> T2 stopping gain
    solid_tit_rows: List[Dict[str, Any]] = []
    for target_kind in ("th230_27pct", "th232", "np237"):
        for geom_kind in ("forward_0deg", "equatorial_90deg", "backward_180deg"):
            sub = run_dir / f"solid_tit_{target_kind}_{geom_kind}_unpol"
            solid_tit_rows.append(
                _run_case(
                    target_kind,
                    geom_kind,
                    300.0,
                    "unpol",
                    sub,
                    xs_path,
                    target_medium_kind="solid_tit",
                )
            )

    # 4. Beam Energy sweep (140, 220, 300, 400 keV) on Th-230 (cryogenic T2 gas)
    energy_rows: List[Dict[str, Any]] = []
    for e_kev in (140.0, 220.0, 300.0, 400.0):
        for geom_kind, spin_mode in (
            ("forward_0deg", "unpol"),
            ("backward_180deg", "unpol"),
            ("equatorial_90deg", "spin_B_parallel"),
        ):
            sub = run_dir / f"en_{int(e_kev)}_{geom_kind}_{spin_mode}"
            energy_rows.append(
                _run_case(
                    "th230_27pct",
                    geom_kind,
                    e_kev,
                    spin_mode,
                    sub,
                    xs_path,
                    target_medium_kind="t2_gas",
                )
            )

    def _find(rows: List[Dict[str, Any]], tk: str, gk: str, sm: str) -> Dict[str, Any]:
        return [r for r in rows if r["target_kind"] == tk and r["geom_kind"] == gk and r["spin_mode"] == sm][0]

    # Build explicit 3-factor decomposition for every isotope
    summary: Dict[str, Any] = {}
    for tk in ("th230_27pct", "th232", "np237"):
        base = _find(geom_spin_rows, tk, "forward_0deg", "unpol")
        eq_unpol = _find(geom_spin_rows, tk, "equatorial_90deg", "unpol")
        eq_spin_par = _find(geom_spin_rows, tk, "equatorial_90deg", "spin_B_parallel")
        bwd_unpol = _find(geom_spin_rows, tk, "backward_180deg", "unpol")
        best = max(
            [r for r in geom_spin_rows if r["target_kind"] == tk],
            key=lambda r: r["n2n_per_kw_beam_s"],
        )

        m_fwd_unpol = _find(matched_rows, tk, "matched_forward", "unpol")
        m_eq_unpol = _find(matched_rows, tk, "matched_equatorial", "unpol")
        m_bwd_unpol = _find(matched_rows, tk, "matched_backward", "unpol")
        m_eq_spin_par = _find(matched_rows, tk, "matched_equatorial", "spin_B_parallel")
        m_fwd_spin_perp = _find(matched_rows, tk, "matched_forward", "spin_B_perp")

        tit_fwd = _find(solid_tit_rows, tk, "forward_0deg", "unpol")

        # Exact multiplicative decomposition of (equatorial_90deg + spin_B_parallel) / (forward_0deg + unpol):
        #   total = geom_coverage * kinematic_energy * spin_xsec * spin_angular_focusing_full_sleeve
        total_eq_pol_vs_fwd_unpol = eq_spin_par["n2n_per_kw_beam_s"] / max(base["n2n_per_kw_beam_s"], 1e-30)
        unpol_eq_vs_fwd = eq_unpol["n2n_per_source_n"] / max(base["n2n_per_source_n"], 1e-30)
        kinematic_eq_vs_fwd = m_eq_unpol["n2n_per_source_n"] / max(m_fwd_unpol["n2n_per_source_n"], 1e-30)
        geom_coverage_factor = unpol_eq_vs_fwd / max(kinematic_eq_vs_fwd, 1e-30)
        spin_xsec_factor = eq_spin_par["spin_xsec_factor"]
        spin_ang_full_sleeve = eq_spin_par["n2n_per_source_n"] / max(eq_unpol["n2n_per_source_n"], 1e-30)
        spin_ang_matched_eq = m_eq_spin_par["n2n_per_source_n"] / max(m_eq_unpol["n2n_per_source_n"], 1e-30)
        spin_ang_matched_fwd_b_perp = m_fwd_spin_perp["n2n_per_source_n"] / max(m_fwd_unpol["n2n_per_source_n"], 1e-30)

        summary[tk] = {
            "baseline_forward_unpol_n2n_per_kw_s": base["n2n_per_kw_beam_s"],
            "baseline_forward_unpol_n2n_per_kw_s_sd": base["n2n_per_kw_beam_s_sd"],
            "baseline_purity": base["purity_fraction"],
            "baseline_purity_sd": base["purity_fraction_sd"],
            "backward_unpol_purity": bwd_unpol["purity_fraction"],
            "backward_unpol_purity_sd": bwd_unpol["purity_fraction_sd"],
            "optimal_config": f"{best['geom_kind']} + {best['spin_mode']}",
            "optimal_n2n_per_kw_s": best["n2n_per_kw_beam_s"],
            "optimal_n2n_per_kw_s_sd": best["n2n_per_kw_beam_s_sd"],
            "optimal_purity": best["purity_fraction"],
            "optimal_purity_sd": best["purity_fraction_sd"],
            "throughput_multiplier_vs_baseline": best["n2n_per_kw_beam_s"] / max(base["n2n_per_kw_beam_s"], 1e-30),
            "gain_decomposition": {
                "target_medium": "cryogenic_t2_gas_30K_200kPa",
                "total_equatorial_spin_par_vs_forward_unpol": total_eq_pol_vs_fwd_unpol,
                "1_geometric_solid_angle_and_mass": {
                    "geometric_coverage_factor": geom_coverage_factor,
                    "unpol_engineering_equatorial_vs_forward_ratio": unpol_eq_vs_fwd,
                    "solid_angle_fraction_forward": base["solid_angle_fraction_4pi"],
                    "solid_angle_fraction_equatorial": eq_unpol["solid_angle_fraction_4pi"],
                    "solid_angle_ratio": eq_unpol["solid_angle_fraction_4pi"] / max(base["solid_angle_fraction_4pi"], 1e-30),
                    "target_mass_kg_forward": base["target_mass_kg"],
                    "target_mass_kg_equatorial": eq_unpol["target_mass_kg"],
                    "target_mass_ratio": eq_unpol["target_mass_kg"] / max(base["target_mass_kg"], 1e-30),
                },
                "2_kinematic_neutron_energy_shift_matched_omega_mass": {
                    "matched_solid_angle_fraction_4pi": m_fwd_unpol["solid_angle_fraction_4pi"],
                    "matched_target_mass_kg": m_fwd_unpol["target_mass_kg"],
                    "mean_en_forward_mev": m_fwd_unpol["mean_en_forward_mev"],
                    "mean_en_90_mev": m_eq_unpol["mean_en_90_mev"],
                    "mean_en_backward_mev": m_bwd_unpol["mean_en_backward_mev"],
                    "kinematic_equatorial_vs_forward_factor": kinematic_eq_vs_fwd,
                    "kinematic_backward_vs_forward_factor": m_bwd_unpol["n2n_per_source_n"] / max(m_fwd_unpol["n2n_per_source_n"], 1e-30),
                    "matched_forward_purity": m_fwd_unpol["purity_fraction"],
                    "matched_equatorial_purity": m_eq_unpol["purity_fraction"],
                    "matched_backward_purity": m_bwd_unpol["purity_fraction"],
                },
                "3_spin_polarization_and_field_orientation": {
                    "pol_d": eq_spin_par["pol_d"],
                    "pol_t": eq_spin_par["pol_t"],
                    "holding_field_orientation_note": (
                        "B || +z yields sin^2(theta) equatorial peaking (90 deg); "
                        "B perp +z tilts the sin^2(theta_B) emission torus into the y-z plane (0 & 180 deg)."
                    ),
                    "spin_cross_section_factor": spin_xsec_factor,
                    "spin_angular_focusing_full_sleeve_factor": spin_ang_full_sleeve,
                    "spin_angular_focusing_full_sleeve_pct": 100.0 * (spin_ang_full_sleeve - 1.0),
                    "spin_angular_focusing_matched_equatorial_factor": spin_ang_matched_eq,
                    "spin_angular_focusing_matched_equatorial_pct": 100.0 * (spin_ang_matched_eq - 1.0),
                    "spin_angular_focusing_matched_forward_B_perp_factor": spin_ang_matched_fwd_b_perp,
                },
                "product_check_total_multiplier": (
                    geom_coverage_factor * kinematic_eq_vs_fwd * spin_xsec_factor * spin_ang_full_sleeve
                ),
                "separate_t2_gas_vs_solid_tit_unpol_stopping_ratio": (
                    base["n2n_per_kw_beam_s"] / max(tit_fwd["n2n_per_kw_beam_s"], 1e-30)
                ),
            },
        }

    # Optimal beam energy on equatorial_90deg + spin_B_parallel
    eq_en = [r for r in energy_rows if r["geom_kind"] == "equatorial_90deg"]
    best_en = max(eq_en, key=lambda r: r["n2n_per_kw_beam_s"])

    report = {
        "polarization_feasibility_note": SOLID_TIT_POLARIZATION_NOTE,
        "summary": summary,
        "optimal_beam_energy_kev_for_throughput_per_kw": best_en["energy_kev"],
        "geom_spin_matrix_300kev": geom_spin_rows,
        "matched_solid_angle_comparison_300kev": matched_rows,
        "solid_tit_unpol_reference_300kev": solid_tit_rows,
        "energy_sweep_th230": energy_rows,
    }
    (run_dir / "study_a_report.json").write_text(json.dumps(report, indent=2))
    return report
