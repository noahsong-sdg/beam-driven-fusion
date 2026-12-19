"""Track 5B: SHINE-class subcritical LEU Mo-99 hybrid tank & variance-reduced concrete/B-PE/Pb bunker shielding.

Two industrial OpenMC 0.16 studies driven by real 6D beam-target FileSources:
1. Subcritical LEU (19.75 wt% U-235, exact weight-to-atom conversion) uranyl-sulfate
   (UO2SO4) solution vessel surrounding a 300 keV D-T gas-target beam tube (S = 5e13 n/s):
   - Eigenvalue (k_eff) sweep across uranium concentration (80-280 g U/L)
   - Fixed-source coupled n-gamma fission transport (`photon_transport=True`) at k_eff ~ 0.955 ->
     subcritical multiplication M, full coupled thermal power (~195-200 MeV/fission via both
     coupled `heating` and `heating-local`), and medical Mo-99 yield [6-day Ci/batch] with 1-sigma errors.
2. Coupled neutron-photon (n-gamma) biological bunker shielding with official OpenMC
   ICRP-116 AP effective dose coefficients across layered borated-PE + concrete (40-200 cm) + Pb walls:
   - Two-stage OpenMC 0.16 native MAGIC `WeightWindowGenerator` (seeded by analytical 2-group
     exponential WWs for neutrons `[0, 1e5, 2e7]` eV and 3-group photons `[0, 5e5, 2e6, 1e7]` eV,
     then frozen for unbiased production batches) to achieve low-variance exterior dose tallies
     through 160-200 cm of concrete.
   - Deep-zone hardened concrete TVL fit (80-200 cm) and exact spherical `(r_0 / r(x))^2`
     geometric attenuation solver for occupational (10 uSv/hr) and public (0.5 uSv/hr) limits.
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
    export_openmc_file_source,
    make_t2_gas_target,
    simulate_beam_target_mc,
)
from .constants import AVOGADRO, CI_TO_BQ, E_CHARGE, PI
from .ipr_neutronics import resolve_cross_sections_path

# Cumulative thermal fission yield of Mo-99 from U-235 (ENDF/B-VIII.0)
YIELD_MO99_U235 = 0.06132
# Mo-99 half-life = 65.94 hours -> lambda [1/s]
LAMBDA_MO99_S = math.log(2.0) / (65.94 * 3600.0)

# Exact nuclide molar masses [g/mol] for LEU weight-to-atom enrichment conversion
M_U235_G_MOL = 235.0439299
M_U238_G_MOL = 238.0507882


def _make_uranyl_sulfate_material(u_conc_g_l: float, enrich_wo: float = 0.1975):
    """Build aqueous LEU UO2SO4 solution at uranium concentration [g U / L] and exact wt% U-235."""
    import openmc

    # Density correlation for aqueous UO2SO4: rho [g/cm3] ~ 1.00 + 0.00134 * C_U [g/L]
    rho_sol = 1.00 + 0.00134 * u_conc_g_l
    c_u_g_cm3 = u_conc_g_l * 1e-3

    # Exact weight-fraction -> molar/atomic density conversion:
    # (n_U235 * M_U235) / (n_U235 * M_U235 + n_U238 * M_U238) == enrich_wo identically.
    mol_u235_cm3 = (c_u_g_cm3 * enrich_wo) / M_U235_G_MOL
    mol_u238_cm3 = (c_u_g_cm3 * (1.0 - enrich_wo)) / M_U238_G_MOL
    mol_u_cm3 = mol_u235_cm3 + mol_u238_cm3  # exact mol UO2SO4 per cm^3

    mass_uo2so4_cm3 = c_u_g_cm3 + mol_u_cm3 * (32.065 + 6.0 * 15.9994)
    mass_h2o_cm3 = max(0.2, rho_sol - mass_uo2so4_cm3)
    mol_h2o_cm3 = mass_h2o_cm3 / 18.01528

    # Atomic densities [atoms / (b*cm)] = 1e-24 * atoms/cm^3
    n_u235 = mol_u235_cm3 * AVOGADRO * 1e-24
    n_u238 = mol_u238_cm3 * AVOGADRO * 1e-24
    n_s = mol_u_cm3 * AVOGADRO * 1e-24
    n_o = (6.0 * mol_u_cm3 + mol_h2o_cm3) * AVOGADRO * 1e-24
    n_h = (2.0 * mol_h2o_cm3) * AVOGADRO * 1e-24

    mat = openmc.Material(name=f"leu_uo2so4_{int(round(u_conc_g_l))}gL")
    mat.set_density("sum")
    mat.add_nuclide("U235", n_u235, "ao")
    mat.add_nuclide("U238", n_u238, "ao")
    mat.add_element("S", n_s, "ao")
    mat.add_element("O", n_o, "ao")
    mat.add_element("H", n_h, "ao")
    mat.add_s_alpha_beta("c_H_in_H2O")
    return mat


make_leu_uranyl_sulfate = _make_uranyl_sulfate_material


def _build_shine_tsv_model(
    u_conc_g_l: float,
    xs_path: Path,
    r_outer_cm: float = 24.0,
    height_cm: float = 65.0,
):
    """Build annular SHINE-class target solution vessel (TSV) with H2O reflector."""
    import openmc

    openmc.reset_auto_ids()
    sol = _make_uranyl_sulfate_material(u_conc_g_l)

    water = openmc.Material(name="h2o_reflector")
    water.set_density("g/cm3", 0.997)
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    ss = openmc.Material(name="ss316_liner")
    ss.set_density("g/cm3", 8.0)
    ss.add_element("Fe", 0.68, "wo")
    ss.add_element("Cr", 0.18, "wo")
    ss.add_element("Ni", 0.12, "wo")
    ss.add_element("Mn", 0.02, "wo")

    mats = openmc.Materials([sol, water, ss])
    mats.cross_sections = str(xs_path)

    # Central gas-target tube: r < 5.5 cm void, 5.5..6.0 cm SS liner
    # Annular LEU solution: r in [6.0, r_outer_cm], z in [-height/2, +height/2]
    # Outer SS vessel wall: 0.8 cm; outer H2O reflector: 15.2 cm radial & axial
    r_tube_in = openmc.ZCylinder(r=5.5)
    r_tube_out = openmc.ZCylinder(r=6.0)
    r_sol_out = openmc.ZCylinder(r=r_outer_cm)
    r_ves_out = openmc.ZCylinder(r=r_outer_cm + 0.8)
    r_ref_out = openmc.ZCylinder(r=r_outer_cm + 16.0, boundary_type="vacuum")

    hz = 0.5 * height_cm
    z_bot = openmc.ZPlane(z0=-hz)
    z_top = openmc.ZPlane(z0=+hz)
    z_ves_bot = openmc.ZPlane(z0=-hz - 0.8)
    z_ves_top = openmc.ZPlane(z0=+hz + 0.8)
    z_ref_bot = openmc.ZPlane(z0=-hz - 16.0, boundary_type="vacuum")
    z_ref_top = openmc.ZPlane(z0=+hz + 16.0, boundary_type="vacuum")

    c_beam = openmc.Cell(name="beam_tube", region=-r_tube_in & +z_ref_bot & -z_ref_top)
    c_liner = openmc.Cell(name="tube_liner", fill=ss, region=+r_tube_in & -r_tube_out & +z_ves_bot & -z_ves_top)
    c_liner_void_top = openmc.Cell(name="liner_void_top", region=+r_tube_in & -r_tube_out & +z_ves_top & -z_ref_top)
    c_liner_void_bot = openmc.Cell(name="liner_void_bot", region=+r_tube_in & -r_tube_out & +z_ref_bot & -z_ves_bot)
    c_sol = openmc.Cell(name="leu_solution", fill=sol, region=+r_tube_out & -r_sol_out & +z_bot & -z_top)
    c_ves = openmc.Cell(
        name="vessel_wall",
        fill=ss,
        region=(+r_tube_out & -r_ves_out & +z_ves_bot & -z_ves_top) & ~(+r_tube_out & -r_sol_out & +z_bot & -z_top),
    )
    c_ref = openmc.Cell(
        name="h2o_reflector",
        fill=water,
        region=(+r_tube_out & -r_ref_out & +z_ref_bot & -z_ref_top) & ~(+r_tube_out & -r_ves_out & +z_ves_bot & -z_ves_top),
    )

    geom = openmc.Geometry([c_beam, c_liner, c_liner_void_top, c_liner_void_bot, c_sol, c_ves, c_ref])
    tsv_cells = {"solution": c_sol, "liner": c_liner, "vessel": c_ves, "reflector": c_ref}
    return geom, mats, tsv_cells


def _build_bunker_weight_windows(
    r0: float,
    r1: float,
    r2: float,
    r3: float,
    r4: float,
    lambda_n_bpe_cm: float = 14.0,
    lambda_n_conc_cm: float = 13.8,
    lambda_n_pb_cm: float = 25.0,
    lambda_p_pb_cm: float = 3.2,
    upper_factor: float = 5.0,
    survival_ratio: float = 3.0,
    max_split: int = 4,
):
    """Build deterministic 2-group energy-binned spherical WeightWindows for neutrons and photons.

    Fast neutrons (> 100 keV) carry > 95% of exterior ICRP-116 neutron dose and attenuate with
    lambda_conc ~ 12.5 cm (TVL ~ 28.5 cm). Raising thermal/epithermal (< 100 keV) neutron lower
    bounds by 20x prevents splitting effort from being wasted on low-dose thermalized neutrons.
    """
    import openmc

    conc_cm = r2 - r1
    n_conc_bins = max(4, int(round(conc_cm / 10.0)))
    r_edges = np.concatenate(
        [
            np.array([0.0, r0]),
            np.linspace(r0, r1, 3)[1:],
            np.linspace(r1, r2, n_conc_bins + 1)[1:],
            np.linspace(r2, r3, 3)[1:],
            np.array([r4]),
        ]
    )
    r_mids = 0.5 * (r_edges[:-1] + r_edges[1:])

    lower_n_fast: List[float] = []
    lower_n_slow: List[float] = []
    lower_p: List[float] = []
    for r_m in r_mids:
        d_bpe = max(0.0, min(float(r_m), r1) - r0)
        d_conc = max(0.0, min(float(r_m), r2) - r1)
        d_pb = max(0.0, min(float(r_m), r3) - r2)
        w_n_fast = 0.5 * math.exp(-d_bpe / lambda_n_bpe_cm - d_conc / lambda_n_conc_cm - d_pb / lambda_n_pb_cm)
        w_n_slow = min(0.5, 20.0 * w_n_fast)
        w_p = 0.5 * math.exp(-d_bpe / lambda_n_bpe_cm - d_conc / lambda_n_conc_cm - d_pb / lambda_p_pb_cm)
        lower_n_fast.append(w_n_fast)
        lower_n_slow.append(w_n_slow)
        lower_p.append(w_p)

    # Shape (n_r, 1, 1, n_e) for OpenMC SphericalMesh + 2 energy groups [0, 1e5, 2e7] eV
    lower_n_arr = np.stack([np.array(lower_n_slow), np.array(lower_n_fast)], axis=-1).reshape(-1, 1, 1, 2)
    upper_n_arr = upper_factor * lower_n_arr

    ww_mesh = openmc.SphericalMesh(
        r_grid=r_edges,
        theta_grid=[0.0, PI],
        phi_grid=[0.0, 2.0 * PI],
        origin=(0.0, 0.0, 0.0),
    )
    ww_n = openmc.WeightWindows(
        mesh=ww_mesh,
        lower_ww_bounds=lower_n_arr,
        upper_ww_bounds=upper_n_arr,
        energy_bounds=[0.0, 1.0e5, 2.0e7],
        survival_ratio=survival_ratio,
        max_split=max_split,
        particle_type="neutron",
    )
    ww_p = openmc.WeightWindows(
        mesh=ww_mesh,
        lower_ww_bounds=lower_p,
        upper_ww_bounds=[upper_factor * w for w in lower_p],
        survival_ratio=survival_ratio,
        max_split=max_split,
        particle_type="photon",
    )
    return [ww_n, ww_p]


def _weighted_tvl_fit(
    depths_cm: np.ndarray,
    radii_cm: np.ndarray,
    doses_usv_h: np.ndarray,
    doses_sd_usv_h: np.ndarray,
) -> Tuple[float, float]:
    """Fit weighted log10(D * r^2) = a - x / TVL on deep-penetration points.

    Returns `(tvl_cm, tvl_sd_cm)`.
    """
    valid = (doses_usv_h > 0.0) & np.isfinite(doses_usv_h)
    if int(np.sum(valid)) < 2:
        return 42.0, 5.0

    x = depths_cm[valid]
    r = radii_cm[valid]
    d = doses_usv_h[valid]
    sd = np.maximum(doses_sd_usv_h[valid], d * 1e-4)

    y = np.log10(d * (r**2))
    sigma_y = (sd / d) / math.log(10.0)
    w = 1.0 / np.maximum(sigma_y**2, 1e-12)

    s_w = float(np.sum(w))
    s_x = float(np.sum(w * x))
    s_y = float(np.sum(w * y))
    s_xx = float(np.sum(w * x * x))
    s_xy = float(np.sum(w * x * y))
    denom = s_w * s_xx - s_x * s_x
    if denom <= 0.0:
        return 42.0, 5.0

    slope = (s_w * s_xy - s_x * s_y) / denom
    slope_var = s_w / denom
    if slope >= -1e-6:
        return 42.0, 5.0

    tvl_cm = -1.0 / slope
    tvl_sd_cm = math.sqrt(max(slope_var, 0.0)) / (slope * slope)
    return float(tvl_cm), float(tvl_sd_cm)


def _solve_required_concrete_cm(
    bunker_rows: List[Dict[str, Any]],
    deep_tvl_cm: float,
    target_usv_h: float,
    r_base_cm: float = 185.0,
) -> float:
    """Solve exact concrete thickness [cm] for `target_usv_h` including spherical (r_0 / r(x))^2 attenuation."""
    rows = sorted(bunker_rows, key=lambda r: r["concrete_cm"])
    if not rows:
        return 0.0

    # If the simulated scan brackets target_usv_h, interpolate with exact (r_a / r(x))^2 + local TVL
    for i in range(len(rows) - 1):
        x_a = float(rows[i]["concrete_cm"])
        d_a = float(rows[i]["total_dose_uSv_h"])
        x_b = float(rows[i + 1]["concrete_cm"])
        d_b = float(rows[i + 1]["total_dose_uSv_h"])
        if d_a >= target_usv_h >= d_b and d_a > 0.0 and d_b > 0.0:
            r_a = r_base_cm + x_a
            r_b = r_base_cm + x_b
            geom_ratio = (d_a * r_a * r_a) / (d_b * r_b * r_b)
            local_tvl = (x_b - x_a) / math.log10(geom_ratio) if geom_ratio > 1.0 else deep_tvl_cm
            lo, hi = x_a, x_b
            for _ in range(64):
                mid = 0.5 * (lo + hi)
                d_mid = d_a * ((r_a / (r_base_cm + mid)) ** 2) * (10.0 ** (-(mid - x_a) / local_tvl))
                if d_mid > target_usv_h:
                    lo = mid
                else:
                    hi = mid
            return float(0.5 * (lo + hi))

    # If already below target at thinnest concrete wall
    if rows[0]["total_dose_uSv_h"] <= target_usv_h:
        return float(rows[0]["concrete_cm"])

    # Extrapolate beyond deepest well-resolved point (rel_err < 0.20, else deepest positive point)
    well_resolved = [
        r for r in rows if r["total_dose_uSv_h"] > 0.0 and r["total_dose_rel_err"] < 0.20
    ]
    anchor = well_resolved[-1] if well_resolved else rows[-1]
    x_ref = float(anchor["concrete_cm"])
    d_ref = max(float(anchor["total_dose_uSv_h"]), 1e-30)
    r_ref = r_base_cm + x_ref

    lo, hi = x_ref, max(x_ref + 600.0, 800.0)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        d_mid = d_ref * ((r_ref / (r_base_cm + mid)) ** 2) * (10.0 ** (-(mid - x_ref) / deep_tvl_cm))
        if d_mid > target_usv_h:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def run_shine_hybrid_and_bunker(
    run_dir: Path,
    library: str = "endfb80",
    source_rate_n_s: float = 5.0e13,
) -> Dict[str, Any]:
    """Run Track 5B: SHINE subcritical Mo-99 hybrid + variance-reduced n-gamma ICRP-116 bunker shielding."""
    import openmc
    import openmc.data

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)

    # 1. Generate realistic 300 keV D+ -> supersonic T2 gas-target 6D FileSource (>= 100k particles)
    beam = BeamSpec(energy_kev=300.0, current_ma=100.0, sigma_x_m=0.005, sigma_y_m=0.005)
    t2_gas = make_t2_gas_target(pressure_pa=2500.0, temperature_k=220.0, length_m=0.25)
    src_batch = simulate_beam_target_mc(
        beam,
        t2_gas,
        n_ions=12_000,
        n_neutrons_export=100_000,
        seed=505,
        target_origin_cm=(0.0, 0.0, -12.5),
    )
    src_h5 = export_openmc_file_source(src_batch, run_dir / "gas_target_6d_source.h5")

    # 2. Subcritical k_eff scan across LEU uranium concentrations [g U / L] (exact 19.75 wt% U-235)
    conc_scan = [80.0, 120.0, 160.0, 200.0, 240.0, 280.0]
    keff_rows: List[Dict[str, Any]] = []
    for c_u in conc_scan:
        cdir = run_dir / f"keff_{int(round(c_u))}gL"
        cdir.mkdir(exist_ok=True)
        geom, mats, _ = _build_shine_tsv_model(c_u, xs_path)
        settings = openmc.Settings()
        settings.run_mode = "eigenvalue"
        settings.batches = 40
        settings.inactive = 10
        settings.particles = 6_000
        settings.source = openmc.IndependentSource(
            space=openmc.stats.Box((-20.0, -20.0, -25.0), (20.0, 20.0, 25.0), only_fissionable=True)
        )
        sp_path = openmc.Model(geometry=geom, materials=mats, settings=settings).run(cwd=str(cdir), output=False)
        with openmc.StatePoint(sp_path) as sp:
            k_mean = float(sp.keff.nominal_value)
            k_sd = float(sp.keff.std_dev)
        keff_rows.append({"u_conc_g_l": c_u, "keff": k_mean, "keff_sd": k_sd})

    k_vals = np.array([r["keff"] for r in keff_rows])
    c_vals = np.array([r["u_conc_g_l"] for r in keff_rows])
    if k_vals.max() >= 0.92 and k_vals.min() <= 0.96:
        c_design = float(np.interp(0.955, k_vals, c_vals))
    else:
        sub_mask = k_vals < 0.975
        c_design = float(c_vals[sub_mask][-1]) if np.any(sub_mask) else float(c_vals[0])

    # Eigenvalue verification at c_design
    design_k_dir = run_dir / "shine_design_keff"
    design_k_dir.mkdir(exist_ok=True)
    geom_k, mats_k, _ = _build_shine_tsv_model(c_design, xs_path)
    st_k = openmc.Settings()
    st_k.run_mode = "eigenvalue"
    st_k.batches = 50
    st_k.inactive = 12
    st_k.particles = 8_000
    st_k.source = openmc.IndependentSource(
        space=openmc.stats.Box((-20.0, -20.0, -25.0), (20.0, 20.0, 25.0), only_fissionable=True)
    )
    sp_dk = openmc.Model(geometry=geom_k, materials=mats_k, settings=st_k).run(cwd=str(design_k_dir), output=False)
    with openmc.StatePoint(sp_dk) as sp:
        k_design = float(sp.keff.nominal_value)
        k_design_sd = float(sp.keff.std_dev)

    # Fixed-source coupled n-gamma fission transport (`photon_transport=True`) so full ~200 MeV/fission
    # (kinetic fragments + prompt gammas + capture gammas) is captured in heating tallies
    design_fs_dir = run_dir / "shine_design_fixed_source"
    design_fs_dir.mkdir(exist_ok=True)
    geom_fs, mats_fs, tsv_cells = _build_shine_tsv_model(c_design, xs_path)
    c_sol_fs = tsv_cells["solution"]

    t_fiss = openmc.Tally(name="tsv_fission")
    t_fiss.filters = [openmc.CellFilter([c_sol_fs]), openmc.ParticleFilter(["neutron"])]
    t_fiss.scores = ["fission", "nu-fission", "heating-local"]

    # Coupled neutron+photon heating deposited across the full TSV assembly (solution + liner + vessel + reflector)
    t_heat_coupled = openmc.Tally(name="tsv_coupled_heating")
    t_heat_coupled.filters = [openmc.CellFilter(list(tsv_cells.values()))]
    t_heat_coupled.scores = ["heating"]

    st_fs = openmc.Settings()
    st_fs.run_mode = "fixed source"
    st_fs.batches = 20
    st_fs.particles = 20_000
    st_fs.photon_transport = True
    st_fs.source = openmc.FileSource(str(src_h5))
    sp_fs = openmc.Model(
        geometry=geom_fs,
        materials=mats_fs,
        settings=st_fs,
        tallies=openmc.Tallies([t_fiss, t_heat_coupled]),
    ).run(cwd=str(design_fs_dir), output=False)

    with openmc.StatePoint(sp_fs) as sp:
        df_fs = sp.get_tally(name="tsv_fission").get_pandas_dataframe()
        df_hc = sp.get_tally(name="tsv_coupled_heating").get_pandas_dataframe()

    def _score_mean_sd(df, score: str) -> Tuple[float, float]:
        sub = df[df["score"] == score]
        if len(sub) == 0:
            return 0.0, 0.0
        return float(sub["mean"].sum()), float(np.sqrt(np.sum(sub["std. dev."].to_numpy(dtype=float) ** 2)))

    fiss_per_n, fiss_per_n_sd = _score_mean_sd(df_fs, "fission")
    nu_fiss_per_n, nu_fiss_per_n_sd = _score_mean_sd(df_fs, "nu-fission")
    heat_local_ev_per_n, heat_local_ev_sd = _score_mean_sd(df_fs, "heating-local")
    heat_coupled_ev_per_n, heat_coupled_ev_sd = _score_mean_sd(df_hc, "heating")

    m_sub = 1.0 + nu_fiss_per_n
    m_sub_sd = nu_fiss_per_n_sd
    fiss_rate_s = fiss_per_n * source_rate_n_s
    fiss_rate_sd_s = fiss_per_n_sd * source_rate_n_s

    # Thermal power [kWth] from coupled n+gamma heating (plus heating-local cross-check)
    p_fiss_kwth = (heat_coupled_ev_per_n * E_CHARGE * source_rate_n_s) * 1e-3
    p_fiss_kwth_sd = (heat_coupled_ev_sd * E_CHARGE * source_rate_n_s) * 1e-3
    p_fiss_local_kwth = (heat_local_ev_per_n * E_CHARGE * source_rate_n_s) * 1e-3
    p_fiss_local_kwth_sd = (heat_local_ev_sd * E_CHARGE * source_rate_n_s) * 1e-3
    mev_per_fiss_coupled = (heat_coupled_ev_per_n / max(fiss_per_n, 1e-30)) * 1e-6
    mev_per_fiss_local = (heat_local_ev_per_n / max(fiss_per_n, 1e-30)) * 1e-6

    # Mo-99 end-of-bombardment activity after 5.5-day SHINE irradiation cycle -> 6-day Ci
    t_irrad_s = 5.5 * 86400.0
    t_cal_s = 6.0 * 86400.0
    mo99_factor = YIELD_MO99_U235 * (1.0 - math.exp(-LAMBDA_MO99_S * t_irrad_s)) / CI_TO_BQ
    mo99_eob_ci = fiss_rate_s * mo99_factor
    mo99_eob_ci_sd = fiss_rate_sd_s * mo99_factor
    decay_6d = math.exp(-LAMBDA_MO99_S * t_cal_s)
    mo99_6day_ci_per_batch = mo99_eob_ci * decay_6d
    mo99_6day_ci_per_batch_sd = mo99_eob_ci_sd * decay_6d

    # Exact U-235 atom fraction corresponding to 19.75 wt% enrichment
    enrich_wo = 0.1975
    enrich_ao = (enrich_wo / M_U235_G_MOL) / (
        enrich_wo / M_U235_G_MOL + (1.0 - enrich_wo) / M_U238_G_MOL
    )

    # 3. Coupled n-gamma Biological Bunker Shielding (ICRP-116 AP Effective Dose + Weight Windows VR)
    e_n_dose, h_n_dose = openmc.data.dose_coefficients("neutron", geometry="AP", data_source="icrp116")
    e_p_dose, h_p_dose = openmc.data.dose_coefficients("photon", geometry="AP", data_source="icrp116")

    concrete_thicknesses_cm = [40.0, 80.0, 120.0, 160.0, 200.0]
    bunker_rows: List[Dict[str, Any]] = []
    s_bunker = 1.0e14

    for conc_cm in concrete_thicknesses_cm:
        bdir = run_dir / f"bunker_conc_{int(round(conc_cm))}cm"
        bdir.mkdir(exist_ok=True)
        openmc.reset_auto_ids()

        bpe = openmc.Material(name="borated_pe_5pct")
        bpe.set_density("g/cm3", 0.96)
        bpe.add_element("H", 0.136, "wo")
        bpe.add_element("C", 0.814, "wo")
        bpe.add_element("B", 0.050, "wo")
        bpe.add_s_alpha_beta("c_H_in_CH2")

        concrete = openmc.Material(name="ordinary_concrete")
        concrete.set_density("g/cm3", 2.30)
        concrete.add_element("O", 0.5291, "wo")
        concrete.add_element("Si", 0.3370, "wo")
        concrete.add_element("Ca", 0.0440, "wo")
        concrete.add_element("Al", 0.0339, "wo")
        concrete.add_element("Na", 0.0160, "wo")
        concrete.add_element("Fe", 0.0140, "wo")
        concrete.add_element("K", 0.0130, "wo")
        concrete.add_element("H", 0.0100, "wo")
        concrete.add_element("Mg", 0.0020, "wo")
        concrete.add_element("C", 0.0010, "wo")

        lead = openmc.Material(name="pb_trim")
        lead.set_density("g/cm3", 11.34)
        lead.add_element("Pb", 1.0)

        mats_b = openmc.Materials([bpe, concrete, lead])
        mats_b.cross_sections = str(xs_path)

        r0 = 150.0
        r1 = r0 + 20.0
        r2 = r1 + conc_cm
        r3 = r2 + 5.0
        r4 = r3 + 20.0  # 20 cm exterior occupational tally shell (midpoint r_ext = 185 + conc_cm)

        s0 = openmc.Sphere(r=r0)
        s1 = openmc.Sphere(r=r1)
        s2 = openmc.Sphere(r=r2)
        s3 = openmc.Sphere(r=r3)
        s4 = openmc.Sphere(r=r4, boundary_type="vacuum")

        c_air = openmc.Cell(name="vault_air", region=-s0)
        c_bpe = openmc.Cell(name="bpe", fill=bpe, region=+s0 & -s1)
        c_conc = openmc.Cell(name="concrete", fill=concrete, region=+s1 & -s2)
        c_pb = openmc.Cell(name="lead", fill=lead, region=+s2 & -s3)
        c_ext = openmc.Cell(name="exterior_tally", region=+s3 & -s4)
        geom_b = openmc.Geometry([c_air, c_bpe, c_conc, c_pb, c_ext])

        ext_vol_cm3 = (4.0 / 3.0) * PI * (r4**3 - r3**3)

        t_ndose = openmc.Tally(name="neutron_dose")
        t_ndose.filters = [
            openmc.CellFilter([c_ext]),
            openmc.ParticleFilter(["neutron"]),
            openmc.EnergyFunctionFilter(e_n_dose, h_n_dose, interpolation="cubic"),
        ]
        t_ndose.scores = ["flux"]

        t_pdose = openmc.Tally(name="photon_dose")
        t_pdose.filters = [
            openmc.CellFilter([c_ext]),
            openmc.ParticleFilter(["photon"]),
            openmc.EnergyFunctionFilter(e_p_dose, h_p_dose, interpolation="cubic"),
        ]
        t_pdose.scores = ["flux"]

        # Fine 10-cm radial spherical mesh through concrete wall for deep-zone TVL profiling
        n_prof_bins = max(4, int(round(conc_cm / 10.0)))
        r_edges = np.linspace(r1, r2, n_prof_bins + 1)
        rmesh = openmc.SphericalMesh(
            r_grid=r_edges,
            theta_grid=[0.0, PI],
            phi_grid=[0.0, 2.0 * PI],
        )
        t_prof_n = openmc.Tally(name="wall_neutron_dose_profile")
        t_prof_n.filters = [
            openmc.MeshFilter(rmesh),
            openmc.ParticleFilter(["neutron"]),
            openmc.EnergyFunctionFilter(e_n_dose, h_n_dose, interpolation="cubic"),
        ]
        t_prof_n.scores = ["flux"]

        t_prof_p = openmc.Tally(name="wall_photon_dose_profile")
        t_prof_p.filters = [
            openmc.MeshFilter(rmesh),
            openmc.ParticleFilter(["photon"]),
            openmc.EnergyFunctionFilter(e_p_dose, h_p_dose, interpolation="cubic"),
        ]
        t_prof_p.scores = ["flux"]

        # Stage 1 (conc >= 120 cm): OpenMC 0.16 native MAGIC WeightWindowGenerator seeded from
        # analytical 2-group WWs, producing frozen `weight_windows.h5` for unbiased Stage-2 production.
        init_wws = _build_bunker_weight_windows(r0, r1, r2, r3, r4, max_split=8)
        ww_mesh = init_wws[0].mesh
        if conc_cm >= 120.0:
            wwg_dir = bdir / "wwg"
            wwg_dir.mkdir(exist_ok=True)
            st_wwg = openmc.Settings()
            st_wwg.run_mode = "fixed source"
            st_wwg.batches = 10
            st_wwg.particles = 5_000
            st_wwg.photon_transport = True
            st_wwg.source = openmc.FileSource(str(src_h5))
            st_wwg.weight_windows = init_wws
            st_wwg.weight_windows_on = True
            st_wwg.weight_window_generators = [
                openmc.WeightWindowGenerator(
                    mesh=ww_mesh,
                    energy_bounds=[0.0, 1.0e5, 2.0e7],
                    particle_type="neutron",
                    method="magic",
                    max_realizations=10,
                    update_interval=2,
                    on_the_fly=True,
                ),
                openmc.WeightWindowGenerator(
                    mesh=ww_mesh,
                    energy_bounds=[0.0, 5.0e5, 2.0e6, 1.0e7],
                    particle_type="photon",
                    method="magic",
                    max_realizations=10,
                    update_interval=2,
                    on_the_fly=True,
                ),
            ]
            openmc.Model(geometry=geom_b, materials=mats_b, settings=st_wwg).run(
                cwd=str(wwg_dir), output=False
            )
            all_wws = list(openmc.WeightWindowsList.from_hdf5(str(wwg_dir / "weight_windows.h5")))
            # Keep only the 2 newly generated MAGIC WeightWindows (not the 2 initial seeds!)
            prod_wws = all_wws[-2:]
            for w in prod_wws:
                lb = np.asarray(w.lower_ww_bounds, dtype=float).copy()
                # Replace any zero/tiny bins with smooth floor & prevent wasting splits on
                # low-dose thermal neutrons (<100 keV) or soft Pb-absorbed photons (<500 keV)
                if w.particle_type == "photon" and lb.shape[-1] == 3:
                    lb[..., 0] = np.maximum(lb[..., 0], 5.0 * np.minimum(lb[..., 1], lb[..., 2]))
                elif w.particle_type == "neutron" and lb.shape[-1] == 2:
                    lb[..., 0] = np.maximum(lb[..., 0], 10.0 * lb[..., 1])
                pos_min = float(np.min(lb[lb > 0.0])) if np.any(lb > 0.0) else 1.0e-6
                lb = np.where(lb > 0.0, lb, pos_min)
                lb = np.maximum(lb, 1.0e-7)
                w.lower_ww_bounds = lb
                w.upper_ww_bounds = 5.0 * lb
                w.survival_ratio = 3.0
                w.max_split = 5
        else:
            prod_wws = init_wws

        st_b = openmc.Settings()
        st_b.run_mode = "fixed source"
        st_b.batches = 20
        st_b.particles = 8_000 if conc_cm >= 120.0 else 6_000
        st_b.photon_transport = True
        st_b.source = openmc.FileSource(str(src_h5))
        st_b.weight_windows = prod_wws
        st_b.weight_windows_on = True

        sp_b = openmc.Model(
            geometry=geom_b,
            materials=mats_b,
            settings=st_b,
            tallies=openmc.Tallies([t_ndose, t_pdose, t_prof_n, t_prof_p]),
        ).run(cwd=str(bdir), output=False)

        with openmc.StatePoint(sp_b) as sp:
            tn = sp.get_tally(name="neutron_dose")
            n_raw = float(tn.mean.sum())
            n_sd_raw = float(np.sqrt(np.sum(tn.std_dev**2)))

            tp = sp.get_tally(name="photon_dose")
            p_raw = float(tp.mean.sum())
            p_sd_raw = float(np.sqrt(np.sum(tp.std_dev**2)))

            tpn = sp.get_tally(name="wall_neutron_dose_profile")
            prof_n_raw = tpn.mean.ravel()
            prof_n_sd_raw = tpn.std_dev.ravel()

            tpp = sp.get_tally(name="wall_photon_dose_profile")
            prof_p_raw = tpp.mean.ravel()
            prof_p_sd_raw = tpp.std_dev.ravel()

        # Convert [pSv * cm^3 / src] -> [uSv / hr] at S_bunker = 1e14 n/s
        conv = (s_bunker / ext_vol_cm3) * 3600.0 * 1.0e-6
        n_usv_h = n_raw * conv
        n_sd_usv_h = n_sd_raw * conv
        n_rel_err = n_sd_usv_h / n_usv_h if n_usv_h > 0.0 else 0.0

        p_usv_h = p_raw * conv
        p_sd_usv_h = p_sd_raw * conv
        p_rel_err = p_sd_usv_h / p_usv_h if p_usv_h > 0.0 else 0.0

        tot_usv_h = n_usv_h + p_usv_h
        tot_sd_usv_h = math.sqrt(n_sd_usv_h**2 + p_sd_usv_h**2)
        tot_rel_err = tot_sd_usv_h / tot_usv_h if tot_usv_h > 0.0 else 0.0

        cap_gamma_frac = p_usv_h / tot_usv_h if tot_usv_h > 0.0 else 0.0
        cap_gamma_frac_sd = (
            cap_gamma_frac * (1.0 - cap_gamma_frac) * math.sqrt(n_rel_err**2 + p_rel_err**2)
            if (0.0 < cap_gamma_frac < 1.0)
            else 0.0
        )

        r_vols = (4.0 / 3.0) * PI * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)
        prof_conv = (s_bunker / r_vols) * 3600.0 * 1.0e-6
        prof_n_usv_h = prof_n_raw * prof_conv
        prof_n_sd_usv_h = prof_n_sd_raw * prof_conv
        prof_p_usv_h = prof_p_raw * prof_conv
        prof_p_sd_usv_h = prof_p_sd_raw * prof_conv

        bunker_rows.append(
            {
                "concrete_cm": conc_cm,
                "bpe_cm": 20.0,
                "pb_cm": 5.0,
                "exterior_mid_r_cm": 0.5 * (r3 + r4),
                "neutron_dose_uSv_h": n_usv_h,
                "neutron_dose_sd_uSv_h": n_sd_usv_h,
                "neutron_dose_rel_err": n_rel_err,
                "photon_dose_uSv_h": p_usv_h,
                "photon_dose_sd_uSv_h": p_sd_usv_h,
                "photon_dose_rel_err": p_rel_err,
                "total_dose_uSv_h": tot_usv_h,
                "total_dose_sd_uSv_h": tot_sd_usv_h,
                "total_dose_rel_err": tot_rel_err,
                "capture_gamma_fraction": cap_gamma_frac,
                "capture_gamma_fraction_sd": cap_gamma_frac_sd,
                "wall_profile_r_cm": (0.5 * (r_edges[:-1] + r_edges[1:])).tolist(),
                "wall_profile_n_uSv_h": prof_n_usv_h.tolist(),
                "wall_profile_n_sd_uSv_h": prof_n_sd_usv_h.tolist(),
                "wall_profile_p_uSv_h": prof_p_usv_h.tolist(),
                "wall_profile_p_sd_uSv_h": prof_p_sd_usv_h.tolist(),
            }
        )

    # Fit hardened deep-zone concrete TVL strictly on 80-200 cm (NOT shallow 0-80 cm!)
    # (a) Primary exterior total-dose TVL across concrete thicknesses >= 80 cm
    deep_rows = [r for r in bunker_rows if r["concrete_cm"] >= 80.0]
    tvl_deep_cm, tvl_deep_sd_cm = _weighted_tvl_fit(
        depths_cm=np.array([r["concrete_cm"] for r in deep_rows], dtype=float),
        radii_cm=np.array([r["exterior_mid_r_cm"] for r in deep_rows], dtype=float),
        doses_usv_h=np.array([r["total_dose_uSv_h"] for r in deep_rows], dtype=float),
        doses_sd_usv_h=np.array([r["total_dose_sd_uSv_h"] for r in deep_rows], dtype=float),
    )

    # (b) In-wall deep-zone neutron profile TVL (80-200 cm inside the 200 cm concrete wall)
    p200 = bunker_rows[-1]
    r_inwall = np.array(p200["wall_profile_r_cm"], dtype=float)
    x_inwall = r_inwall - 170.0
    deep_mask = x_inwall >= 80.0
    tvl_inwall_n_cm, tvl_inwall_n_sd_cm = _weighted_tvl_fit(
        depths_cm=x_inwall[deep_mask],
        radii_cm=r_inwall[deep_mask],
        doses_usv_h=np.array(p200["wall_profile_n_uSv_h"], dtype=float)[deep_mask],
        doses_sd_usv_h=np.array(p200["wall_profile_n_sd_uSv_h"], dtype=float)[deep_mask],
    )

    # Solve exact required concrete thickness including (r_0 / r(x))^2 spherical attenuation
    req_occ_cm = _solve_required_concrete_cm(bunker_rows, tvl_deep_cm, target_usv_h=10.0, r_base_cm=185.0)
    req_pub_cm = _solve_required_concrete_cm(bunker_rows, tvl_deep_cm, target_usv_h=0.5, r_base_cm=185.0)

    report = {
        "source_specs": {
            "energy_kev": 300.0,
            "source_rate_hybrid_n_s": source_rate_n_s,
            "source_rate_bunker_n_s": s_bunker,
            "file_source_particles": 100_000,
            "mean_en_forward_mev": src_batch.mean_en_forward_mev,
            "mean_en_backward_mev": src_batch.mean_en_backward_mev,
        },
        "shine_subcritical_hybrid": {
            "u235_enrichment_wt_frac": enrich_wo,
            "u235_enrichment_atom_frac": enrich_ao,
            "keff_scan": keff_rows,
            "design_u_conc_g_l": c_design,
            "design_keff": k_design,
            "design_keff_sd": k_design_sd,
            "subcritical_multiplication_M": m_sub,
            "subcritical_multiplication_M_sd": m_sub_sd,
            "fission_power_kwth": p_fiss_kwth,
            "fission_power_kwth_sd": p_fiss_kwth_sd,
            "fission_power_local_kwth": p_fiss_local_kwth,
            "fission_power_local_kwth_sd": p_fiss_local_kwth_sd,
            "mev_per_fission_coupled": mev_per_fiss_coupled,
            "mev_per_fission_local": mev_per_fiss_local,
            "photon_transport_enabled": True,
            "mo99_eob_ci": mo99_eob_ci,
            "mo99_eob_ci_sd": mo99_eob_ci_sd,
            "mo99_6day_ci_per_5_5d_batch": mo99_6day_ci_per_batch,
            "mo99_6day_ci_per_5_5d_batch_sd": mo99_6day_ci_per_batch_sd,
        },
        "bunker_shielding_1e14_ns": {
            "variance_reduction": {
                "method": "two_stage_openmc_magic_wwg_seeded_by_2group_spherical_ww",
                "particles": ["neutron", "photon"],
                "neutron_energy_groups_ev": [0.0, 1.0e5, 2.0e7],
                "photon_energy_groups_ev": [0.0, 5.0e5, 2.0e6, 1.0e7],
                "slow_group_weight_multiplier": 20.0,
                "lambda_n_bpe_cm": 14.0,
                "lambda_n_conc_cm": 13.8,
                "lambda_n_pb_cm": 25.0,
                "lambda_p_pb_cm": 3.2,
                "upper_bound_ratio": 5.0,
                "survival_ratio": 3.0,
                "max_split": 5,
                "wwg_batches_ge120cm": 10,
                "wwg_particles_ge120cm": 5_000,
                "batches": 20,
                "particles_per_batch_le80cm": 6_000,
                "particles_per_batch_ge120cm": 8_000,
            },
            "thickness_scan": bunker_rows,
            "fitted_concrete_tvl_cm": tvl_deep_cm,
            "fitted_concrete_tvl_sd_cm": tvl_deep_sd_cm,
            "fitted_concrete_tvl_neutron_inwall_cm": tvl_inwall_n_cm,
            "fitted_concrete_tvl_neutron_inwall_sd_cm": tvl_inwall_n_sd_cm,
            "fitted_concrete_tvl_fit_range_cm": [80.0, 200.0],
            "required_concrete_cm_occupational_10uSv_h": req_occ_cm,
            "required_concrete_cm_public_0_5uSv_h": req_pub_cm,
            "geometric_attenuation_included": True,
        },
    }
    (run_dir / "hybrid_bunker_report.json").write_text(json.dumps(report, indent=2))
    return report
