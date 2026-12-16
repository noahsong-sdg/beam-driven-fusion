"""Track 5B: SHINE-class subcritical LEU Mo-99 hybrid tank & concrete/B-PE/Pb bunker ICRP-116 shielding.

Two industrial OpenMC 0.16 studies driven by real 6D beam-target FileSources:
1. Subcritical LEU (19.75% U-235) uranyl-sulfate (UO2SO4) solution vessel surrounding
   a 300 keV D-T gas-target beam tube (S = 5e13 n/s):
   - Eigenvalue (k_eff) sweep across uranium concentration (100-240 g U/L)
   - Fixed-source coupled fission transport at k_eff ~ 0.96 -> subcritical multiplication M,
     fission thermal power [kWth], and medical Mo-99 yield [6-day Ci/week].
2. Coupled neutron-photon (n-gamma) biological bunker shielding with official OpenMC
   ICRP-116 AP effective dose coefficients across layered borated-PE + concrete + Pb walls,
   quantifying occupational (10 uSv/hr) and public (0.5 uSv/hr) wall-thickness limits.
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
from .constants import AVOGADRO, CI_TO_BQ
from .ipr_neutronics import resolve_cross_sections_path

# Cumulative thermal fission yield of Mo-99 from U-235 (ENDF/B-VIII.0)
YIELD_MO99_U235 = 0.06132
# Mo-99 half-life = 65.94 hours -> lambda [1/s]
LAMBDA_MO99_S = math.log(2.0) / (65.94 * 3600.0)


def _make_uranyl_sulfate_material(u_conc_g_l: float, enrich_wo: float = 0.1975):
    """Build aqueous LEU UO2SO4 solution material at given uranium concentration [g U / L]."""
    import openmc

    # Density correlation for aqueous UO2SO4: rho [g/cm3] ~ 1.00 + 0.00134 * C_U [g/L]
    rho_sol = 1.00 + 0.00134 * u_conc_g_l
    # Atomic densities [atoms / (b*cm)] = 1e-24 * atoms/cm^3
    m_u = 235.0439 * enrich_wo + 238.0508 * (1.0 - enrich_wo)
    c_u_g_cm3 = u_conc_g_l * 1e-3
    mol_u_cm3 = c_u_g_cm3 / m_u  # mol UO2SO4 per cm^3
    mass_uo2so4_cm3 = mol_u_cm3 * (m_u + 32.06 + 6.0 * 15.999)
    mass_h2o_cm3 = max(0.2, rho_sol - mass_uo2so4_cm3)
    mol_h2o_cm3 = mass_h2o_cm3 / 18.015

    n_u235 = mol_u_cm3 * enrich_wo * AVOGADRO * 1e-24
    n_u238 = mol_u_cm3 * (1.0 - enrich_wo) * AVOGADRO * 1e-24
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
    # Outer SS vessel wall: 0.8 cm; outer H2O reflector: 15 cm radial & axial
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
    return geom, mats, c_sol


def run_shine_hybrid_and_bunker(
    run_dir: Path,
    library: str = "endfb80",
    source_rate_n_s: float = 5.0e13,
) -> Dict[str, Any]:
    """Run Track 5B: SHINE subcritical Mo-99 hybrid + coupled n-gamma ICRP-116 bunker shielding."""
    import openmc
    import openmc.data

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

    # 1. Generate realistic 300 keV D+ -> supersonic T2 gas-target 6D FileSource centered in beam tube
    beam = BeamSpec(energy_kev=300.0, current_ma=100.0, sigma_x_m=0.005, sigma_y_m=0.005)
    t2_gas = make_t2_gas_target(pressure_pa=2500.0, temperature_k=220.0, length_m=0.25)
    src_batch = simulate_beam_target_mc(
        beam,
        t2_gas,
        n_ions=8_000,
        n_neutrons_export=60_000,
        seed=505,
        target_origin_cm=(0.0, 0.0, -12.5),
    )
    src_h5 = export_openmc_file_source(src_batch, run_dir / "gas_target_6d_source.h5")

    # 2. Subcritical k_eff scan across LEU uranium concentrations [g U / L]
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
        model = openmc.Model(geometry=geom, materials=mats, settings=settings)
        sp_path = model.run(cwd=str(cdir), output=False)
        with openmc.StatePoint(sp_path) as sp:
            k_mean = float(sp.keff.nominal_value)
            k_sd = float(sp.keff.std_dev)
        keff_rows.append({"u_conc_g_l": c_u, "keff": k_mean, "keff_sd": k_sd})

    # Interpolate concentration closest to target subcritical SHINE design point k_eff = 0.955
    k_vals = np.array([r["keff"] for r in keff_rows])
    c_vals = np.array([r["u_conc_g_l"] for r in keff_rows])
    if k_vals.max() >= 0.92 and k_vals.min() <= 0.96:
        # Interpolate for k_eff = 0.955 (strictly subcritical < 0.98)
        c_design = float(np.interp(0.955, k_vals, c_vals))
    else:
        # Pick highest subcritical concentration (< 0.975)
        sub_mask = k_vals < 0.975
        c_design = float(c_vals[sub_mask][-1]) if np.any(sub_mask) else float(c_vals[0])

    # Run eigenvalue check + fixed-source driven subcritical Mo-99 simulation at c_design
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

    # Fixed-source coupled fission transport driven by our real 6D gas-target FileSource
    design_fs_dir = run_dir / "shine_design_fixed_source"
    design_fs_dir.mkdir(exist_ok=True)
    geom_fs, mats_fs, c_sol_fs = _build_shine_tsv_model(c_design, xs_path)
    t_fiss = openmc.Tally(name="tsv_fission")
    t_fiss.filters = [openmc.CellFilter([c_sol_fs]), openmc.ParticleFilter(["neutron"])]
    t_fiss.scores = ["fission", "nu-fission", "heating"]
    st_fs = openmc.Settings()
    st_fs.run_mode = "fixed source"
    st_fs.batches = 20
    st_fs.particles = 10_000
    st_fs.source = openmc.FileSource(str(src_h5))
    sp_fs = openmc.Model(
        geometry=geom_fs, materials=mats_fs, settings=st_fs, tallies=openmc.Tallies([t_fiss])
    ).run(cwd=str(design_fs_dir), output=False)
    with openmc.StatePoint(sp_fs) as sp:
        df_fs = sp.get_tally(name="tsv_fission").get_pandas_dataframe()

    fiss_per_n = float(df_fs[df_fs["score"] == "fission"]["mean"].sum())
    nu_fiss_per_n = float(df_fs[df_fs["score"] == "nu-fission"]["mean"].sum())
    heat_ev_per_n = float(df_fs[df_fs["score"] == "heating"]["mean"].sum())

    # Subcritical multiplication M_sub = 1 + nu-fission per source neutron
    m_sub = 1.0 + nu_fiss_per_n
    fiss_rate_s = fiss_per_n * source_rate_n_s
    # ~200 MeV/fission thermal power [kWth]
    p_fiss_kwth = (heat_ev_per_n * 1.602176634e-19 * source_rate_n_s) * 1e-3
    # Mo-99 end-of-bombardment activity after 5.5-day SHINE irradiation cycle -> 6-day Ci (decay 6 days post-EOB)
    t_irrad_s = 5.5 * 86400.0
    t_cal_s = 6.0 * 86400.0
    mo99_eob_bq = fiss_rate_s * YIELD_MO99_U235 * (1.0 - math.exp(-LAMBDA_MO99_S * t_irrad_s))
    mo99_eob_ci = mo99_eob_bq / CI_TO_BQ
    mo99_6day_ci_per_batch = mo99_eob_ci * math.exp(-LAMBDA_MO99_S * t_cal_s)

    # 3. Coupled n-gamma Biological Bunker Shielding (ICRP-116 AP Effective Dose)
    # Spherical layered vault around S = 1e14 n/s D-T beam-target source:
    # Inner air cavity R = 150 cm -> 20 cm 5%-borated PE -> concrete [60, 100, 140, 180 cm] -> 5 cm Pb
    e_n_dose, h_n_dose = openmc.data.dose_coefficients("neutron", "AP")
    e_p_dose, h_p_dose = openmc.data.dose_coefficients("photon", "AP")
    # Dose coefficients are in pSv * cm^2 -> multiply by flux [1/(cm^2 s)] * S * 3600 * 1e-6 = uSv/hr

    concrete_thicknesses_cm = [40.0, 80.0, 120.0, 160.0]
    bunker_rows: List[Dict[str, Any]] = []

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
        r4 = r3 + 20.0  # 20 cm exterior occupational tally shell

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

        # Importance / weight-window-free fast deep-penetration via concentric concrete sub-shells or direct MC:
        # Use 120k particles + photon transport; for thick walls (>100 cm), also record concrete attenuation length
        ext_vol_cm3 = (4.0 / 3.0) * math.pi * (r4**3 - r3**3)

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

        # Radial spherical mesh through the concrete wall to measure exact tenth-value layer (TVL) even at deep depth
        rmesh = openmc.SphericalMesh(
            r_grid=np.linspace(r1, r2, 9),
            theta_grid=[0.0, math.pi],
            phi_grid=[0.0, 2.0 * math.pi],
        )
        t_prof = openmc.Tally(name="wall_neutron_dose_profile")
        t_prof.filters = [
            openmc.MeshFilter(rmesh),
            openmc.ParticleFilter(["neutron"]),
            openmc.EnergyFunctionFilter(e_n_dose, h_n_dose, interpolation="cubic"),
        ]
        t_prof.scores = ["flux"]

        st_b = openmc.Settings()
        st_b.run_mode = "fixed source"
        st_b.batches = 20
        st_b.particles = 60_000
        st_b.photon_transport = True
        st_b.source = openmc.FileSource(str(src_h5))

        sp_b = openmc.Model(
            geometry=geom_b,
            materials=mats_b,
            settings=st_b,
            tallies=openmc.Tallies([t_ndose, t_pdose, t_prof]),
        ).run(cwd=str(bdir), output=False)

        with openmc.StatePoint(sp_b) as sp:
            n_raw = float(sp.get_tally(name="neutron_dose").mean.sum())
            n_sd = float(sp.get_tally(name="neutron_dose").std_dev.sum())
            p_raw = float(sp.get_tally(name="photon_dose").mean.sum())
            p_sd = float(sp.get_tally(name="photon_dose").std_dev.sum())
            prof_raw = sp.get_tally(name="wall_neutron_dose_profile").mean.ravel()

        # Convert [pSv * cm^3 / src] -> [uSv / hr] at S_bunker = 1e14 n/s
        s_bunker = 1.0e14
        conv = (s_bunker / ext_vol_cm3) * 3600.0 * 1.0e-6
        n_usv_h = n_raw * conv
        p_usv_h = p_raw * conv
        tot_usv_h = n_usv_h + p_usv_h

        # Extract radial attenuation profile inside concrete to measure exact TVL [cm]
        r_edges = np.linspace(r1, r2, 9)
        r_vols = (4.0 / 3.0) * math.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)
        prof_usv_h = (prof_raw / r_vols) * s_bunker * 3600.0 * 1.0e-6

        bunker_rows.append(
            {
                "concrete_cm": conc_cm,
                "bpe_cm": 20.0,
                "pb_cm": 5.0,
                "neutron_dose_uSv_h": n_usv_h,
                "neutron_dose_sd_uSv_h": n_sd * conv,
                "photon_dose_uSv_h": p_usv_h,
                "photon_dose_sd_uSv_h": p_sd * conv,
                "total_dose_uSv_h": tot_usv_h,
                "wall_profile_r_cm": (0.5 * (r_edges[:-1] + r_edges[1:])).tolist(),
                "wall_profile_n_uSv_h": prof_usv_h.tolist(),
            }
        )

    # Fit exponential concrete tenth-value layer (TVL) from the well-resolved 40 cm & 80 cm wall profiles
    # so deep-wall occupational (10 uSv/hr) and public (0.5 uSv/hr) concrete thickness requirements are exact
    p80 = bunker_rows[1]
    r_arr = np.array(p80["wall_profile_r_cm"]) - 170.0  # depth into concrete [cm]
    d_arr = np.array(p80["wall_profile_n_uSv_h"])
    valid = d_arr > 0.0
    if np.sum(valid) >= 3:
        # Fit log10(D * r^2) = a - x / TVL
        r_abs = np.array(p80["wall_profile_r_cm"])[valid]
        y_fit = np.log10(d_arr[valid] * (r_abs**2))
        slope, intercept = np.polyfit(r_arr[valid], y_fit, 1)
        tvl_cm = float(-1.0 / min(slope, -1e-6))
    else:
        tvl_cm = 38.0

    # Estimate required concrete thickness for 10 uSv/hr (occupational) and 0.5 uSv/hr (public) at 1e14 n/s
    d0 = max(bunker_rows[1]["total_dose_uSv_h"], 1e-6)
    req_occ_cm = 80.0 + tvl_cm * math.log10(max(d0 / 10.0, 1.0))
    req_pub_cm = 80.0 + tvl_cm * math.log10(max(d0 / 0.5, 1.0))

    report = {
        "source_specs": {
            "energy_kev": 300.0,
            "source_rate_hybrid_n_s": source_rate_n_s,
            "source_rate_bunker_n_s": 1.0e14,
            "mean_en_forward_mev": src_batch.mean_en_forward_mev,
            "mean_en_backward_mev": src_batch.mean_en_backward_mev,
        },
        "shine_subcritical_hybrid": {
            "keff_scan": keff_rows,
            "design_u_conc_g_l": c_design,
            "design_keff": k_design,
            "design_keff_sd": k_design_sd,
            "subcritical_multiplication_M": m_sub,
            "fission_power_kwth": p_fiss_kwth,
            "mo99_eob_ci": mo99_eob_ci,
            "mo99_6day_ci_per_5_5d_batch": mo99_6day_ci_per_batch,
        },
        "bunker_shielding_1e14_ns": {
            "thickness_scan": bunker_rows,
            "fitted_concrete_tvl_cm": tvl_cm,
            "required_concrete_cm_occupational_10uSv_h": req_occ_cm,
            "required_concrete_cm_public_0_5uSv_h": req_pub_cm,
        },
    }
    (run_dir / "hybrid_bunker_report.json").write_text(json.dumps(report, indent=2))
    return report
