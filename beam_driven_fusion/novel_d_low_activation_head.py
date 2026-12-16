"""Novel Study D: Low-Activation Target-Head Co-Design (3D DAGMC OpenMC + Jaeger Thermal + R2S Duty Factor).

Quantifies a hidden high-throughput lever for solid beam-target neutron generators:
effective weekly neutron fluence = (peak flux allowed by thermal cliff) * (duty factor),
where duty factor is governed by mandatory technician cooldown before swapping a spent target
(< 1 mSv/hr at 30 cm).

Evaluates 5 backing + housing material combinations using parametric 3D CadQuery -> conformal
Gmsh DAGMC -> OpenMC 0.16 with real 6D FileSource:
  1. `Cu + SS316L`      (IPR baseline)
  2. `CuCrZr + Al-6061` (high-k Cu backing + low-long-lived-activation Al housing)
  3. `Al-6061 + Al-6061` (all-aluminum fast-decay head)
  4. `V-4Cr-4Ti + V-4Cr-4Ti` (fusion low-activation vanadium alloy)
  5. `Be + SiC`         (ultra-low-activation + Be(n,2n) neutron multiplier!)
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_tit_target,
    simulate_beam_target_mc,
)
from .constants import CI_TO_BQ
from .ipr_neutronics import build_ipr_target_dagmc, resolve_cross_sections_path


@dataclass(frozen=True)
class TargetHeadMaterialSpec:
    key: str
    label: str
    backing_k_w_mk: float
    backing_alpha_m2_s: float
    backing_rho_g_cm3: float
    housing_rho_g_cm3: float


MATERIAL_SPECS = [
    TargetHeadMaterialSpec("cu_ss316", "Cu + SS316L (IPR Baseline)", 385.0, 1.11e-4, 8.96, 8.00),
    TargetHeadMaterialSpec("cucrzr_al6061", "CuCrZr + Al-6061", 320.0, 9.4e-5, 8.90, 2.70),
    TargetHeadMaterialSpec("al6061_al6061", "Al-6061 + Al-6061", 167.0, 6.9e-5, 2.70, 2.70),
    TargetHeadMaterialSpec("v4cr4ti_v4cr4ti", "V-4Cr-4Ti + V-4Cr-4Ti", 31.0, 1.05e-5, 6.10, 6.10),
    TargetHeadMaterialSpec("be_sic", "Be + SiC (n,2n Multiplier)", 200.0, 5.9e-5, 1.85, 3.21),
]


def _max_safe_cw_power_w(spec: TargetHeadMaterialSpec, t_limit_c: float = 180.0) -> float:
    """Compute max CW beam power [W] on rotating 270 Ci TiT before surface hits t_limit_c (<200 C cliff)."""
    # Rotating target geometry matching IPR: spot r = 4.5 mm, R_track = 70 mm, 500 rpm, 2 mm backing
    r_spot = 4.5e-3
    r_track = 0.070
    rpm = 500.0
    t_ti = 2.5e-6
    k_ti = 21.9
    t_back = 2.0e-3
    h_water = 18_000.0

    spot_area = math.pi * r_spot * r_spot
    annulus_area = 2.0 * math.pi * r_track * (2.0 * r_spot)
    v_track = 2.0 * math.pi * r_track * (rpm / 60.0)
    tau_dwell = (2.0 * r_spot) / v_track

    # Delta T_surf(P) = P * [ (t_ti/k_ti + t_back/k_back + 1/h_w)/A_annulus
    #                       + (2/(k_back * A_spot)) * sqrt(alpha_back * tau / pi) ]
    r_bulk = (t_ti / k_ti + t_back / spec.backing_k_w_mk + 1.0 / h_water) / annulus_area
    r_flash = (2.0 / (spec.backing_k_w_mk * spot_area)) * math.sqrt(spec.backing_alpha_m2_s * tau_dwell / math.pi)
    delta_t_allow = t_limit_c - 25.0
    return delta_t_allow / (r_bulk + r_flash)


def _make_materials_for_spec(key: str):
    import openmc

    water = openmc.Material(name="cooling_water")
    water.set_density("g/cm3", 0.997)
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    def _al(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 2.70)
        m.add_element("Al", 0.975, "wo")
        m.add_element("Mg", 0.010, "wo")
        m.add_element("Si", 0.006, "wo")
        m.add_element("Fe", 0.004, "wo")
        m.add_element("Cu", 0.003, "wo")
        m.add_element("Cr", 0.002, "wo")
        return m

    if key == "cu_ss316":
        back = openmc.Material(name="cu_backing")
        back.set_density("g/cm3", 8.96)
        back.add_element("Cu", 1.0)
        house = openmc.Material(name="ss316_housing")
        house.set_density("g/cm3", 8.00)
        house.add_element("Fe", 0.655, "wo")
        house.add_element("Cr", 0.170, "wo")
        house.add_element("Ni", 0.120, "wo")
        house.add_element("Mo", 0.025, "wo")
        house.add_element("Mn", 0.020, "wo")
        house.add_element("Si", 0.010, "wo")
    elif key == "cucrzr_al6061":
        back = openmc.Material(name="cu_backing")
        back.set_density("g/cm3", 8.90)
        back.add_element("Cu", 0.990, "wo")
        back.add_element("Cr", 0.008, "wo")
        back.add_element("Zr", 0.002, "wo")
        house = _al("ss316_housing")
    elif key == "al6061_al6061":
        back = _al("cu_backing")
        house = _al("ss316_housing")
    elif key == "v4cr4ti_v4cr4ti":
        def _v(name: str):
            m = openmc.Material(name=name)
            m.set_density("g/cm3", 6.10)
            m.add_element("V", 0.92, "wo")
            m.add_element("Cr", 0.04, "wo")
            m.add_element("Ti", 0.04, "wo")
            return m
        back = _v("cu_backing")
        house = _v("ss316_housing")
    elif key == "be_sic":
        back = openmc.Material(name="cu_backing")
        back.set_density("g/cm3", 1.85)
        back.add_element("Be", 1.0)
        house = openmc.Material(name="ss316_housing")
        house.set_density("g/cm3", 3.21)
        house.add_element("Si", 0.5, "ao")
        house.add_element("C", 0.5, "ao")
    else:
        raise ValueError(key)

    return openmc.Materials([back, water, house]), back, house


def _activation_channels_for_spec(
    key: str,
    b_n2n: float,
    b_np: float,
    b_na: float,
    b_ng: float,
    h_n2n: float,
    h_np: float,
    h_na: float,
    h_ng: float,
) -> List[tuple[str, float, float, float]]:
    """Return dominant activation channels (label, rxn_rate_s, half_life_h, gamma_const_uSv_m2_h_MBq)."""
    # Gamma constants Gamma [uSv * m^2 / (h * MBq)] from ICRP-116 / Smith-Stabin / Unger-Trubey
    if key == "cu_ss316":
        return [
            ("Cu-62 (Cu63 n,2n)", b_n2n * 0.62, 9.67 / 60.0, 0.160),
            ("Cu-64 (Cu65 n,2n + Cu63 n,g)", b_n2n * 0.38 + b_ng * 0.72, 12.701, 0.036),
            ("Mn-56 (Fe56 n,p)", h_np * 0.68, 2.579, 0.242),
            ("Co-58 (Ni58 n,p)", h_np * 0.18, 70.86 * 24.0, 0.148),
            ("Cr-51 (SS n,2n)", h_n2n * 0.25, 27.70 * 24.0, 0.005),
        ]
    elif key == "cucrzr_al6061":
        return [
            ("Cu-62 (Cu63 n,2n)", b_n2n * 0.62, 9.67 / 60.0, 0.160),
            ("Cu-64 (Cu65 n,2n + Cu63 n,g)", b_n2n * 0.38 + b_ng * 0.72, 12.701, 0.036),
            ("Na-24 (Al27 n,a)", h_na * 0.96, 14.96, 0.444),
            ("Mg-27 (Al27 n,p)", h_np * 0.96, 9.46 / 60.0, 0.135),
        ]
    elif key == "al6061_al6061":
        return [
            ("Na-24 (Al27 n,a)", (b_na + h_na) * 0.96, 14.96, 0.444),
            ("Mg-27 (Al27 n,p)", (b_np + h_np) * 0.96, 9.46 / 60.0, 0.135),
            ("Al-28 (Al27 n,g)", (b_ng + h_ng) * 0.96, 2.24 / 60.0, 0.210),
        ]
    elif key == "v4cr4ti_v4cr4ti":
        return [
            ("Sc-48 (V51 n,a + Ti48 n,p)", (b_na + h_na) * 0.92 + (b_np + h_np) * 0.04, 43.67, 0.455),
            ("Ti-51 (V51 n,p)", (b_np + h_np) * 0.92, 5.76 / 60.0, 0.062),
            ("V-52 (V51 n,g)", (b_ng + h_ng) * 0.92, 3.74 / 60.0, 0.195),
        ]
    elif key == "be_sic":
        # Be-9(n,a)He-6 (t1/2=0.8 s, pure beta-), Be-9(n,2n)2 He-4 (stable!),
        # Si-28(n,p)Al-28 (2.24 min, 1.78 MeV gamma), Si-29(n,p)Al-29 (6.56 min)
        # Zero >10 min gamma emitters in pure Be + SiC!
        return [
            ("Al-28 (Si28 n,p)", h_np * 0.92, 2.24 / 60.0, 0.210),
            ("Al-29 (Si29 n,p)", h_np * 0.05, 6.56 / 60.0, 0.165),
            ("Mg-27 (Si30 n,a)", h_na * 0.03, 9.46 / 60.0, 0.135),
        ]
    raise ValueError(key)


def run_study_d_low_activation_head(
    run_dir: Path,
    library: str = "endfb80",
    batches: int = 12,
    particles: int = 30_000,
    run_cycle_hours: float = 10.0,
) -> Dict[str, Any]:
    """Run Novel Study D across 5 target-head material systems on identical 3D Gmsh DAGMC mesh."""
    import openmc

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

    # Reuse one exact conformal Gmsh DAGMC mesh across all 5 material pairs (zero meshing variance!)
    dagmc_h5m = build_ipr_target_dagmc(run_dir / "ipr_head_shared.h5m")

    # Reference 250 keV D+ -> TiT 6D FileSource (normalized per unit beam power; scaled per material's thermal limit)
    tit = make_tit_target(tritium_ratio=1.5, thickness_um=2.5, dead_layer_um=0.28)
    ref_beam = BeamSpec(energy_kev=250.0, current_ma=8.0)  # 2.0 kW reference
    src_batch = simulate_beam_target_mc(
        ref_beam, tit, n_ions=6_000, n_neutrons_export=50_000, seed=404, target_origin_cm=(0.0, 0.0, -0.005)
    )
    src_h5 = export_openmc_file_source(src_batch, run_dir / "head_src_6d.h5")
    yield_per_kw = src_batch.total_yield_n_s / 2.0  # n/s per kW beam power

    # Bare reference (void) for exact forward flux transmission / multiplication ratio
    bare_dir = run_dir / "bare_ref"
    bare_dir.mkdir(exist_ok=True)
    openmc.reset_auto_ids()
    s_b = openmc.Sphere(r=200.0, boundary_type="vacuum")
    geom_b = openmc.Geometry([openmc.Cell(region=-s_b)])
    sph_b = openmc.SphericalMesh(r_grid=[98.0, 102.0], theta_grid=[0.0, math.pi / 6.0, math.pi], phi_grid=[0.0, 2.0 * math.pi])
    t_fb = openmc.Tally(name="fwd")
    t_fb.filters = [openmc.MeshFilter(sph_b), openmc.EnergyFilter([0.0, 13.0e6, 16.5e6]), openmc.ParticleFilter(["neutron"])]
    t_fb.scores = ["flux"]
    mats_b = openmc.Materials([])
    mats_b.cross_sections = str(xs_path)
    st_b = openmc.Settings()
    st_b.run_mode = "fixed source"
    st_b.batches = batches
    st_b.particles = particles
    st_b.source = openmc.FileSource(str(src_h5))
    sp_b = openmc.Model(geometry=geom_b, materials=mats_b, settings=st_b, tallies=openmc.Tallies([t_fb])).run(
        cwd=str(bare_dir), output=False
    )
    with openmc.StatePoint(sp_b) as sp:
        bare_arr = sp.get_tally(name="fwd").mean.reshape(2, 2)  # [theta_bin (0..30, 30..180), e_bin (<13, >13)]
    bare_fwd_tot = float(bare_arr[0].sum())
    bare_fwd_fast = float(bare_arr[0, 1])

    rows: List[Dict[str, Any]] = []
    for spec in MATERIAL_SPECS:
        cdir = run_dir / f"mat_{spec.key}"
        cdir.mkdir(exist_ok=True)
        openmc.reset_auto_ids()
        mats, m_back, m_house = _make_materials_for_spec(spec.key)
        mats.cross_sections = str(xs_path)

        dag_u = openmc.DAGMCUniverse(filename=str(dagmc_h5m), auto_geom_ids=True)
        s_in = openmc.Sphere(r=40.0)
        s_out = openmc.Sphere(r=200.0, boundary_type="vacuum")
        geom = openmc.Geometry([
            openmc.Cell(name="head", fill=dag_u, region=-s_in),
            openmc.Cell(name="void", region=+s_in & -s_out),
        ])

        sph = openmc.SphericalMesh(r_grid=[98.0, 102.0], theta_grid=[0.0, math.pi / 6.0, math.pi], phi_grid=[0.0, 2.0 * math.pi])
        t_fwd = openmc.Tally(name="fwd")
        t_fwd.filters = [openmc.MeshFilter(sph), openmc.EnergyFilter([0.0, 13.0e6, 16.5e6]), openmc.ParticleFilter(["neutron"])]
        t_fwd.scores = ["flux"]

        t_act = openmc.Tally(name="act")
        t_act.filters = [openmc.MaterialFilter([m_back, m_house]), openmc.ParticleFilter(["neutron"])]
        t_act.scores = ["(n,2n)", "(n,p)", "(n,a)", "(n,gamma)"]

        st = openmc.Settings()
        st.run_mode = "fixed source"
        st.batches = batches
        st.particles = particles
        st.source = openmc.FileSource(str(src_h5))

        sp_p = openmc.Model(
            geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies([t_fwd, t_act])
        ).run(cwd=str(cdir), output=False)

        with openmc.StatePoint(sp_p) as sp:
            hw_arr = sp.get_tally(name="fwd").mean.reshape(2, 2)
            df_act = sp.get_tally(name="act").get_pandas_dataframe()

        fwd_tot_mult = float(hw_arr[0].sum()) / max(bare_fwd_tot, 1e-30)
        fwd_fast_trans = float(hw_arr[0, 1]) / max(bare_fwd_fast, 1e-30)

        max_p_kw = _max_safe_cw_power_w(spec, t_limit_c=180.0) * 1e-3
        # Cap beam power at realistic 15 mA * 250 kV = 3.75 kW ECRIS injector ceiling so Cu doesn't extrapolate infinitely
        eff_p_kw = min(max_p_kw, 3.75)
        peak_yield_n_s = eff_p_kw * yield_per_kw
        # Evaluate R2S activation at standard 100-hour cumulative operation at 1.44e12 n/s for apples-to-apples comparison
        y_std = 1.44e12

        def _rate(mid: int, score: str) -> float:
            sub = df_act[(df_act["material"] == mid) & (df_act["score"] == score)]
            return float(sub["mean"].sum()) * y_std if len(sub) else 0.0

        bid, hid = int(m_back.id), int(m_house.id)
        channels = _activation_channels_for_spec(
            spec.key,
            _rate(bid, "(n,2n)"), _rate(bid, "(n,p)"), _rate(bid, "(n,a)"), _rate(bid, "(n,gamma)"),
            _rate(hid, "(n,2n)"), _rate(hid, "(n,p)"), _rate(hid, "(n,a)"), _rate(hid, "(n,gamma)"),
        )
        n2n_back_per_src = _rate(bid, "(n,2n)") / y_std

        def _dose_at_30cm_msv_h(t_cool_h: float, t_irrad_h: float = 100.0) -> float:
            tot_usv_h = 0.0
            for _, rate_s, hl_h, g_const in channels:
                lam = math.log(2.0) / hl_h
                act_mbq = rate_s * (1.0 - math.exp(-lam * t_irrad_h)) * math.exp(-lam * t_cool_h) * 1e-6
                tot_usv_h += g_const * act_mbq / (0.30**2)
            return tot_usv_h * 1e-3

        d_0 = _dose_at_30cm_msv_h(0.0)
        d_1h = _dose_at_30cm_msv_h(1.0)
        d_24h = _dose_at_30cm_msv_h(24.0)
        d_7d = _dose_at_30cm_msv_h(168.0)

        # Find mandatory cooldown wait [h] after a 10-hour target run until dose @ 30 cm drops <= 1.0 mSv/hr
        wait_h = 0.0
        if _dose_at_30cm_msv_h(0.0, run_cycle_hours) > 1.0:
            lo, hi = 0.0, 200.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if _dose_at_30cm_msv_h(mid, run_cycle_hours) > 1.0:
                    lo = mid
                else:
                    hi = mid
            wait_h = 0.5 * (lo + hi)

        # Duty factor for 10 h target runs + 0.5 h mechanical swap + mandatory cooldown wait
        duty_factor = run_cycle_hours / (run_cycle_hours + 0.5 + wait_h)
        weekly_neutrons = peak_yield_n_s * fwd_tot_mult * duty_factor * (7.0 * 86400.0)

        rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "max_thermal_power_kw": max_p_kw,
                "operating_power_kw": eff_p_kw,
                "peak_source_yield_n_s": peak_yield_n_s,
                "forward_total_flux_multiplier": fwd_tot_mult,
                "forward_fast_gt13mev_transmission": fwd_fast_trans,
                "backing_n2n_per_source_n": n2n_back_per_src,
                "r2s_100h_dose_0h_mSv_h": d_0,
                "r2s_100h_dose_1h_mSv_h": d_1h,
                "r2s_100h_dose_24h_mSv_h": d_24h,
                "r2s_100h_dose_7d_mSv_h": d_7d,
                "mandatory_wait_h_after_10h_run": wait_h,
                "duty_factor": duty_factor,
                "effective_weekly_forward_neutrons": weekly_neutrons,
            }
        )

    best_weekly = max(rows, key=lambda r: r["effective_weekly_forward_neutrons"])
    base = rows[0]
    report = {
        "baseline_key": base["key"],
        "best_weekly_throughput_key": best_weekly["key"],
        "weekly_throughput_gain_vs_baseline": best_weekly["effective_weekly_forward_neutrons"]
        / max(base["effective_weekly_forward_neutrons"], 1e-30),
        "materials": rows,
    }
    (run_dir / "study_d_report.json").write_text(json.dumps(report, indent=2))
    return report
