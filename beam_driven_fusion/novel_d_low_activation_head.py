"""Novel Study D: Low-Activation Target-Head Co-Design (3D DAGMC OpenMC + Jaeger Thermal + Genuine R2S).

Quantifies the throughput-cooldown trade-off for solid beam-target neutron generators:
effective weekly neutron fluence = (peak flux allowed by thermal cliff) * (duty factor),
where duty factor is governed by mandatory technician cooldown before hands-on target swap
(< 0.1 mSv/hr at 30 cm, with < 1.0 mSv/hr controlled swap also reported).

Uses the genuine OpenMC 0.16 Rigorous-2-Step (R2S) activation and self-shielded 3D
decay-photon transport pipeline (`get_microxs_and_flux` + `IndependentOperator` +
`get_decay_photon_energy` + `photon_transport=True` + ICRP-116 AP dose coefficients)
across 5 reactor-grade backing + housing material combinations (plus a pure Be+SiC
impurity-sensitivity benchmark) on an identical watertight 3D Gmsh DAGMC mesh:
  1. `Cu + SS316L`       (IPR baseline, nuclear-grade 500 wppm Co SS316L)
  2. `CuCrZr + Al-6061`  (high-k Cu backing + Al-6061 housing)
  3. `Al-6061 + Al-6061` (all-aluminum head; exposes 15 h Na-24 trap)
  4. `V-4Cr-4Ti`         (fusion-grade vanadium alloy with realistic trace Fe/Si/Al)
  5. `Be + SiC`          (reactor-grade S-65C Be + nuclear-grade CVD SiC with realistic
                          Fe/Al/Si/Mg/Ti/Co impurities + Be(n,2n) & Be(n,Xt) tritium tally)
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_tit_target,
    simulate_beam_target_mc,
)
from .constants import PI
from .ipr_neutronics import (
    DEFAULT_R2S_COOLDOWN_HOURS,
    IPR_HEAD_COMPONENTS,
    build_ipr_target_dagmc,
    build_target_head_geometry,
    integrate_r2s_depletion_schedule,
    make_cooling_water_material,
    make_tit_film_material,
    resolve_cross_sections_path,
    resolve_depletion_chain_path,
    run_r2s_step1_microxs,
    run_r2s_step2_photon_transport,
)

REFERENCE_NORMALIZED_YIELD_N_S = 1.0e12
HANDS_ON_LIMIT_MSV_H = 0.1
CONTROLLED_SWAP_LIMIT_MSV_H = 1.0


@dataclass(frozen=True)
class TargetHeadMaterialSpec:
    key: str
    label: str
    backing_k_w_mk: float
    backing_alpha_m2_s: float
    backing_rho_g_cm3: float
    housing_rho_g_cm3: float
    impurity_grade: str


MATERIAL_SPECS = [
    TargetHeadMaterialSpec(
        "cu_ss316",
        "Cu + SS316L (IPR Baseline, 500 wppm Co)",
        385.0,
        1.11e-4,
        8.96,
        8.00,
        "OFHC Cu + nuclear-grade SS316L (0.05 wt% Co)",
    ),
    TargetHeadMaterialSpec(
        "cucrzr_al6061",
        "CuCrZr + Al-6061",
        320.0,
        9.4e-5,
        8.90,
        2.70,
        "Cu-0.8Cr-0.2Zr + AA6061 (Fe/Cu/Cr/Mg/Si)",
    ),
    TargetHeadMaterialSpec(
        "al6061_al6061",
        "Al-6061 + Al-6061",
        167.0,
        6.9e-5,
        2.70,
        2.70,
        "AA6061 (0.4% Fe, 0.3% Cu, 0.2% Cr, 1.0% Mg, 0.6% Si)",
    ),
    TargetHeadMaterialSpec(
        "v4cr4ti_v4cr4ti",
        "V-4Cr-4Ti + V-4Cr-4Ti",
        31.0,
        1.05e-5,
        6.10,
        6.10,
        "Fusion-grade V-4Cr-4Ti (200 wppm Fe, 200 wppm Si, 100 wppm Al)",
    ),
    TargetHeadMaterialSpec(
        "be_sic",
        "S-65C Be + CVD SiC (Reactor-Grade)",
        200.0,
        5.9e-5,
        1.85,
        3.21,
        "S-65C Be (0.08% Fe, 0.04% Al, 0.04% Si, 0.01% Mg, 0.001% Co) + "
        "CVD SiC (50 wppm Fe, 50 wppm Al, 30 wppm Ti, 10 wppm Cr, 1 wppm Co)",
    ),
]

BE_SIC_PURE_SPEC = TargetHeadMaterialSpec(
    "be_sic_pure",
    "Idealized Pure Be + Pure SiC (Impurity Reference)",
    200.0,
    5.9e-5,
    1.85,
    3.21,
    "100% pure Be + 100% stoichiometric SiC (zero impurities; sensitivity reference only)",
)

ENGINEERING_CAVEATS: Dict[str, Any] = {
    "beryllium_toxicity": (
        "Beryllium dust and BeO particulates cause chronic beryllium disease (CBD, OSHA PEL "
        "0.2 ug/m^3). Machining, brazing, target-swap handling, and end-of-life disposal require "
        "HEPA-filtered enclosures, swipe monitoring, and dedicated radiological+beryllium waste streams."
    ),
    "beryllium_hd_blistering": (
        "Hydrogen/deuterium solubility in Be is extremely low; any 250 keV D+ ions penetrating "
        "through TiT film pinholes/thin spots—together with 9Be(n,2n)2He4, 9Be(n,a)6He, and "
        "9Be(n,t)7Li gas production—precipitate as subsurface gas bubbles/blisters that spall the "
        "TiT layer unless a diffusion barrier/refractory interlayer (e.g. Mo or Ti) is bonded onto Be."
    ),
    "beryllium_water_corrosion_cladding": (
        "Bare Be corrodes rapidly in radiolyzed/oxygenated light-water coolant (Be + 2H2O -> "
        "Be(OH)2 + H2). A practical Be backing requires a thin corrosion-resistant cladding "
        "(e.g. Al, Ti, or CVD SiC/DLC barrier) on the water-facing side and vacuum-HIP/brazed "
        "cladding beneath the TiT film, adding modest thermal resistance and activation."
    ),
    "sic_structural_joining": (
        "Monolithic CVD SiC is brittle in tension; vacuum flange sealing and beamline mating "
        "require compliant metal seals (Helicoflex/elastomer) and controlled compressive preload."
    ),
    "impurity_activation_sensitivity": (
        "Even trace ppm-level Fe, Al, Ti, and Co impurities in S-65C Be and nuclear-grade CVD SiC "
        "produce Mn-56, Na-24, Sc-46, and long-lived Co-60 gamma tails that are absent in idealized "
        "pure Be+SiC calculations. See `be_sic_impurity_impact` for quantitative pure vs reactor-grade ratios."
    ),
}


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

    spot_area = PI * r_spot * r_spot
    annulus_area = 2.0 * PI * r_track * (2.0 * r_spot)
    v_track = 2.0 * PI * r_track * (rpm / 60.0)
    tau_dwell = (2.0 * r_spot) / v_track

    r_bulk = (t_ti / k_ti + t_back / spec.backing_k_w_mk + 1.0 / h_water) / annulus_area
    r_flash = (2.0 / (spec.backing_k_w_mk * spot_area)) * math.sqrt(spec.backing_alpha_m2_s * tau_dwell / PI)
    delta_t_allow = t_limit_c - 25.0
    return delta_t_allow / (r_bulk + r_flash)


def _make_materials_for_spec(key: str, depletable: bool = True) -> Tuple[Any, Dict[str, Any]]:
    """Build all 6 target-head materials (TiT, backing, water, 3 housing solids) for `key`."""
    import openmc

    tit = make_tit_film_material(depletable=depletable)
    water = make_cooling_water_material(depletable=depletable)

    def _al6061(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 2.70)
        m.add_element("Al", 0.975, "wo")
        m.add_element("Mg", 0.010, "wo")
        m.add_element("Si", 0.006, "wo")
        m.add_element("Fe", 0.004, "wo")
        m.add_element("Cu", 0.003, "wo")
        m.add_element("Cr", 0.002, "wo")
        m.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
        m.depletable = depletable
        return m

    def _ss316(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 8.00)
        m.add_element("Fe", 0.6545, "wo")
        m.add_element("Cr", 0.1700, "wo")
        m.add_element("Ni", 0.1200, "wo")
        m.add_element("Mo", 0.0250, "wo")
        m.add_element("Mn", 0.0200, "wo")
        m.add_element("Si", 0.0100, "wo")
        m.add_element("Co", 0.0005, "wo")
        m.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
        m.depletable = depletable
        return m

    def _v4cr4ti(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 6.10)
        # Fusion-grade V-4Cr-4Ti with realistic trace Fe/Si/Al impurities
        m.add_element("V", 0.9195, "wo")
        m.add_element("Cr", 0.0400, "wo")
        m.add_element("Ti", 0.0400, "wo")
        m.add_element("Fe", 0.0002, "wo")
        m.add_element("Si", 0.0002, "wo")
        m.add_element("Al", 0.0001, "wo")
        m.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
        m.depletable = depletable
        return m

    def _be_s65c(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 1.85)
        # Reactor-grade S-65C Be: 0.08 wt% Fe, 0.04 wt% Al, 0.04 wt% Si, 0.01 wt% Mg, 0.001 wt% Co
        w_imp = 0.0008 + 0.0004 + 0.0004 + 0.0001 + 0.00001
        m.add_element("Be", 1.0 - w_imp, "wo")
        m.add_element("Fe", 0.0008, "wo")
        m.add_element("Al", 0.0004, "wo")
        m.add_element("Si", 0.0004, "wo")
        m.add_element("Mg", 0.0001, "wo")
        m.add_element("Co", 0.00001, "wo")
        m.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
        m.depletable = depletable
        return m

    def _sic_cvd(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 3.21)
        # Nuclear-grade CVD SiC: stoichiometric SiC + trace Fe/Al/Ti/Cr/Co impurities (141 wppm total)
        w_fe, w_al, w_ti, w_cr, w_co = 5.0e-5, 5.0e-5, 3.0e-5, 1.0e-5, 1.0e-6
        w_base = 1.0 - (w_fe + w_al + w_ti + w_cr + w_co)
        w_si_stoich = 28.0855 / (28.0855 + 12.011)
        w_c_stoich = 1.0 - w_si_stoich
        m.add_element("Si", w_base * w_si_stoich, "wo")
        m.add_element("C", w_base * w_c_stoich, "wo")
        m.add_element("Fe", w_fe, "wo")
        m.add_element("Al", w_al, "wo")
        m.add_element("Ti", w_ti, "wo")
        m.add_element("Cr", w_cr, "wo")
        m.add_element("Co", w_co, "wo")
        m.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
        m.depletable = depletable
        return m

    def _be_pure(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 1.85)
        m.add_element("Be", 1.0, "wo")
        m.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
        m.depletable = depletable
        return m

    def _sic_pure(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 3.21)
        m.add_element("Si", 0.5, "ao")
        m.add_element("C", 0.5, "ao")
        m.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
        m.depletable = depletable
        return m

    housing_names = ("ss_backplate", "ss_collar", "ss_beampipe")

    if key == "cu_ss316":
        back = openmc.Material(name="cu_backing")
        back.set_density("g/cm3", 8.96)
        back.add_element("Cu", 1.0)
        back.volume = IPR_HEAD_COMPONENTS["cu_backing"]["volume_cm3"]
        back.depletable = depletable
        houses = {n: _ss316(n) for n in housing_names}
    elif key == "cucrzr_al6061":
        back = openmc.Material(name="cu_backing")
        back.set_density("g/cm3", 8.90)
        back.add_element("Cu", 0.990, "wo")
        back.add_element("Cr", 0.008, "wo")
        back.add_element("Zr", 0.002, "wo")
        back.volume = IPR_HEAD_COMPONENTS["cu_backing"]["volume_cm3"]
        back.depletable = depletable
        houses = {n: _al6061(n) for n in housing_names}
    elif key == "al6061_al6061":
        back = _al6061("cu_backing")
        houses = {n: _al6061(n) for n in housing_names}
    elif key == "v4cr4ti_v4cr4ti":
        back = _v4cr4ti("cu_backing")
        houses = {n: _v4cr4ti(n) for n in housing_names}
    elif key == "be_sic":
        back = _be_s65c("cu_backing")
        houses = {n: _sic_cvd(n) for n in housing_names}
    elif key == "be_sic_pure":
        back = _be_pure("cu_backing")
        houses = {n: _sic_pure(n) for n in housing_names}
    else:
        raise ValueError(f"Unknown target-head material key: {key!r}")

    mat_map = {
        "tit_film": tit,
        "cu_backing": back,
        "cooling_water": water,
        "ss_backplate": houses["ss_backplate"],
        "ss_collar": houses["ss_collar"],
        "ss_beampipe": houses["ss_beampipe"],
    }
    return openmc.Materials(list(mat_map.values())), mat_map


def _interpolate_wait_time_h(r2s_curve: List[Dict[str, Any]], threshold_msv_h: float) -> Tuple[float, bool]:
    """Find cooldown time [h] where R2S 30-cm dose drops to `threshold_msv_h` via exponential interpolation.

    Returns `(wait_h, exceeds_max_window)` where `exceeds_max_window` is True if the dose
    is still above `threshold_msv_h` at the end of the simulated cooling window (720 h = 30 d).
    """
    if not r2s_curve:
        return 0.0, False
    if r2s_curve[0]["dose_at_30cm_mSv_h"] <= threshold_msv_h:
        return 0.0, False

    for i in range(len(r2s_curve) - 1):
        t_a = float(r2s_curve[i]["cooldown_h"])
        d_a = float(r2s_curve[i]["dose_at_30cm_mSv_h"])
        t_b = float(r2s_curve[i + 1]["cooldown_h"])
        d_b = float(r2s_curve[i + 1]["dose_at_30cm_mSv_h"])
        if d_a > threshold_msv_h >= d_b:
            if d_b > 0.0 and d_a > d_b:
                frac = math.log(d_a / threshold_msv_h) / math.log(d_a / d_b)
                return t_a + frac * (t_b - t_a), False
            return t_a + 0.5 * (t_b - t_a), False

    return float(r2s_curve[-1]["cooldown_h"]), True


def _evaluate_single_head(
    spec: TargetHeadMaterialSpec,
    run_dir: Path,
    dagmc_h5m: Path,
    src_h5: Path,
    xs_path: Path,
    chain_path: Path,
    bare_fwd_tot: float,
    bare_fwd_tot_sd: float,
    bare_fwd_fast: float,
    bare_fwd_fast_sd: float,
    yield_per_kw: float,
    batches: int,
    particles: int,
    run_cycle_hours: float,
    photon_batches: int,
    photon_particles: int,
) -> Dict[str, Any]:
    """Run forward neutron flux/multiplication + genuine OpenMC R2S across all schedules for one head."""
    import openmc

    cdir = run_dir / f"mat_{spec.key}"
    cdir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()

    def _factory(depletable: bool):
        return _make_materials_for_spec(spec.key, depletable=depletable)

    mats, mat_map = _factory(False)
    mats.cross_sections = str(xs_path)
    geom, _ = build_target_head_geometry(
        dagmc_h5m=dagmc_h5m,
        tit_mat=mat_map["tit_film"],
        r_dag_bound=40.0,
        r_outer=200.0,
    )

    sph = openmc.SphericalMesh(
        r_grid=[98.0, 102.0],
        theta_grid=[0.0, PI / 6.0, PI],
        phi_grid=[0.0, 2.0 * PI],
    )
    t_fwd = openmc.Tally(name="fwd")
    t_fwd.filters = [
        openmc.MeshFilter(sph),
        openmc.EnergyFilter([0.0, 13.0e6, 16.5e6]),
        openmc.ParticleFilter(["neutron"]),
    ]
    t_fwd.scores = ["flux"]

    t_back = openmc.Tally(name="backing_rxns")
    t_back.filters = [
        openmc.MaterialFilter([mat_map["cu_backing"]]),
        openmc.ParticleFilter(["neutron"]),
    ]
    t_back.scores = ["(n,2n)", "(n,Xt)", "(n,t)", "(n,a)"]

    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.batches = batches
    st.particles = particles
    st.source = openmc.FileSource(str(src_h5))
    st.photon_transport = False

    sp_p = openmc.Model(
        geometry=geom,
        materials=mats,
        settings=st,
        tallies=openmc.Tallies([t_fwd, t_back]),
    ).run(cwd=str(cdir), output=False)

    with openmc.StatePoint(sp_p) as sp:
        tf = sp.get_tally(name="fwd")
        hw_arr = tf.mean.reshape(2, 2)
        hw_sd = tf.std_dev.reshape(2, 2)
        df_back = sp.get_tally(name="backing_rxns").get_pandas_dataframe()

    hw_fwd_tot = float(hw_arr[0].sum())
    hw_fwd_tot_sd = float(math.sqrt(hw_sd[0, 0] ** 2 + hw_sd[0, 1] ** 2))
    hw_fwd_fast = float(hw_arr[0, 1])
    hw_fwd_fast_sd = float(hw_sd[0, 1])

    fwd_tot_mult = hw_fwd_tot / max(bare_fwd_tot, 1e-30)
    fwd_tot_mult_sd = fwd_tot_mult * math.sqrt(
        (hw_fwd_tot_sd / max(hw_fwd_tot, 1e-30)) ** 2
        + (bare_fwd_tot_sd / max(bare_fwd_tot, 1e-30)) ** 2
    )
    fwd_fast_trans = hw_fwd_fast / max(bare_fwd_fast, 1e-30)
    fwd_fast_trans_sd = fwd_fast_trans * math.sqrt(
        (hw_fwd_fast_sd / max(hw_fwd_fast, 1e-30)) ** 2
        + (bare_fwd_fast_sd / max(bare_fwd_fast, 1e-30)) ** 2
    )

    def _back_score(score: str) -> Tuple[float, float]:
        sub = df_back[df_back["score"] == score]
        if len(sub) == 0:
            return 0.0, 0.0
        return float(sub["mean"].sum()), float(np.sqrt(np.sum(sub["std. dev."].to_numpy(dtype=float) ** 2)))

    n2n_back, n2n_back_sd = _back_score("(n,2n)")
    nxt_back, nxt_back_sd = _back_score("(n,Xt)")
    nt_back, nt_back_sd = _back_score("(n,t)")
    na_back, na_back_sd = _back_score("(n,a)")

    # Thermal ceiling & operating yield (capped at realistic 15 mA * 250 kV = 3.75 kW ECRIS injector ceiling)
    max_p_kw = _max_safe_cw_power_w(spec, t_limit_c=180.0) * 1e-3
    eff_p_kw = min(max_p_kw, 3.75)
    peak_yield_n_s = eff_p_kw * yield_per_kw

    # Genuine OpenMC R2S Step 1A (single neutron transport solve per head -> microXS & flux for all 6 parts)
    r2s_dir = cdir / "r2s"
    step1_data = run_r2s_step1_microxs(
        dagmc_h5m=dagmc_h5m,
        mat_factory=_factory,
        src_h5=src_h5,
        xs_path=xs_path,
        chain_path=chain_path,
        step1_dir=r2s_dir / "step1_microxs",
        batches=batches,
        particles=particles,
    )

    # Schedule A: 10 h cycle at head's OWN maximum operating yield (fair operating-point wait time!)
    snaps_own_10h = integrate_r2s_depletion_schedule(
        step1_data=step1_data,
        irrad_hours=run_cycle_hours,
        source_rate_n_s=peak_yield_n_s,
        cooldown_hours=DEFAULT_R2S_COOLDOWN_HOURS,
        dep_dir=r2s_dir / "dep_10h_own_yield",
        xs_path=xs_path,
    )
    curve_own_10h = run_r2s_step2_photon_transport(
        dagmc_h5m=dagmc_h5m,
        mat_factory=_factory,
        xs_path=xs_path,
        snapshots=snaps_own_10h,
        step2_dir=r2s_dir / "photons_10h_own_yield",
        photon_batches=photon_batches,
        photon_particles=photon_particles,
    )

    # Schedule B: 10 h cycle at normalized reference yield (1e12 n/s) for apples-to-apples material ranking
    snaps_ref_10h = integrate_r2s_depletion_schedule(
        step1_data=step1_data,
        irrad_hours=run_cycle_hours,
        source_rate_n_s=REFERENCE_NORMALIZED_YIELD_N_S,
        cooldown_hours=DEFAULT_R2S_COOLDOWN_HOURS,
        dep_dir=r2s_dir / "dep_10h_ref_1e12",
        xs_path=xs_path,
    )
    curve_ref_10h = run_r2s_step2_photon_transport(
        dagmc_h5m=dagmc_h5m,
        mat_factory=_factory,
        xs_path=xs_path,
        snapshots=snaps_ref_10h,
        step2_dir=r2s_dir / "photons_10h_ref_1e12",
        photon_batches=photon_batches,
        photon_particles=photon_particles,
    )

    # Schedule C: 100 h cumulative operation at normalized 1e12 n/s (0 h, 1 h, 24 h, 7 d, 30 d)
    cool_100h = (0.0, 1.0, 24.0, 168.0, 720.0)
    snaps_ref_100h = integrate_r2s_depletion_schedule(
        step1_data=step1_data,
        irrad_hours=100.0,
        source_rate_n_s=REFERENCE_NORMALIZED_YIELD_N_S,
        cooldown_hours=cool_100h,
        dep_dir=r2s_dir / "dep_100h_ref_1e12",
        xs_path=xs_path,
    )
    curve_ref_100h = run_r2s_step2_photon_transport(
        dagmc_h5m=dagmc_h5m,
        mat_factory=_factory,
        xs_path=xs_path,
        snapshots=snaps_ref_100h,
        step2_dir=r2s_dir / "photons_100h_ref_1e12",
        photon_batches=photon_batches,
        photon_particles=photon_particles,
    )

    # Fair cooldown wait times at BOTH hands-on (0.1 mSv/h) and controlled (1.0 mSv/h) limits,
    # and at BOTH the head's own max operating yield and the normalized 1e12 n/s reference yield.
    wait_own_0_1, wait_own_0_1_gt30d = _interpolate_wait_time_h(curve_own_10h, HANDS_ON_LIMIT_MSV_H)
    wait_ref_0_1, wait_ref_0_1_gt30d = _interpolate_wait_time_h(curve_ref_10h, HANDS_ON_LIMIT_MSV_H)
    wait_own_1_0, wait_own_1_0_gt30d = _interpolate_wait_time_h(curve_own_10h, CONTROLLED_SWAP_LIMIT_MSV_H)
    wait_ref_1_0, wait_ref_1_0_gt30d = _interpolate_wait_time_h(curve_ref_10h, CONTROLLED_SWAP_LIMIT_MSV_H)

    # Primary duty factor uses head's OWN operating yield and 0.1 mSv/h hands-on limit
    duty_own_0_1 = run_cycle_hours / (run_cycle_hours + 0.5 + wait_own_0_1)
    duty_ref_0_1 = run_cycle_hours / (run_cycle_hours + 0.5 + wait_ref_0_1)
    duty_own_1_0 = run_cycle_hours / (run_cycle_hours + 0.5 + wait_own_1_0)
    duty_ref_1_0 = run_cycle_hours / (run_cycle_hours + 0.5 + wait_ref_1_0)

    weekly_neutrons = peak_yield_n_s * fwd_tot_mult * duty_own_0_1 * (7.0 * 86400.0)
    weekly_neutrons_sd = peak_yield_n_s * fwd_tot_mult_sd * duty_own_0_1 * (7.0 * 86400.0)
    weekly_neutrons_1_0 = peak_yield_n_s * fwd_tot_mult * duty_own_1_0 * (7.0 * 86400.0)

    c100 = {round(r["cooldown_h"], 3): r for r in curve_ref_100h}
    row: Dict[str, Any] = {
        "key": spec.key,
        "label": spec.label,
        "impurity_grade": spec.impurity_grade,
        "max_thermal_power_kw": max_p_kw,
        "operating_power_kw": eff_p_kw,
        "peak_source_yield_n_s": peak_yield_n_s,
        "forward_total_flux_multiplier": fwd_tot_mult,
        "forward_total_flux_multiplier_sd": fwd_tot_mult_sd,
        "forward_fast_gt13mev_transmission": fwd_fast_trans,
        "forward_fast_gt13mev_transmission_sd": fwd_fast_trans_sd,
        "backing_n2n_per_source_n": n2n_back,
        "backing_n2n_per_source_n_sd": n2n_back_sd,
        "r2s_method": "openmc_r2s_independent_operator_icrp116_ap",
        "r2s_reference_yield_n_s": REFERENCE_NORMALIZED_YIELD_N_S,
        "r2s_100h_dose_0h_mSv_h": c100[0.0]["dose_at_30cm_mSv_h"],
        "r2s_100h_dose_0h_mSv_h_sd": c100[0.0]["dose_at_30cm_mSv_h_sd"],
        "r2s_100h_dose_1h_mSv_h": c100[1.0]["dose_at_30cm_mSv_h"],
        "r2s_100h_dose_1h_mSv_h_sd": c100[1.0]["dose_at_30cm_mSv_h_sd"],
        "r2s_100h_dose_24h_mSv_h": c100[24.0]["dose_at_30cm_mSv_h"],
        "r2s_100h_dose_24h_mSv_h_sd": c100[24.0]["dose_at_30cm_mSv_h_sd"],
        "r2s_100h_dose_7d_mSv_h": c100[168.0]["dose_at_30cm_mSv_h"],
        "r2s_100h_dose_7d_mSv_h_sd": c100[168.0]["dose_at_30cm_mSv_h_sd"],
        "r2s_100h_dose_30d_mSv_h": c100[720.0]["dose_at_30cm_mSv_h"],
        "r2s_100h_dose_30d_mSv_h_sd": c100[720.0]["dose_at_30cm_mSv_h_sd"],
        "mandatory_wait_h_after_10h_run": wait_own_0_1,
        "mandatory_wait_h_own_yield_0_1mSv_h": wait_own_0_1,
        "mandatory_wait_h_own_yield_0_1mSv_h_exceeds_30d": wait_own_0_1_gt30d,
        "mandatory_wait_h_ref_1e12_0_1mSv_h": wait_ref_0_1,
        "mandatory_wait_h_ref_1e12_0_1mSv_h_exceeds_30d": wait_ref_0_1_gt30d,
        "mandatory_wait_h_own_yield_1_0mSv_h": wait_own_1_0,
        "mandatory_wait_h_own_yield_1_0mSv_h_exceeds_30d": wait_own_1_0_gt30d,
        "mandatory_wait_h_ref_1e12_1_0mSv_h": wait_ref_1_0,
        "mandatory_wait_h_ref_1e12_1_0mSv_h_exceeds_30d": wait_ref_1_0_gt30d,
        "duty_factor": duty_own_0_1,
        "duty_factor_ref_1e12_0_1mSv_h": duty_ref_0_1,
        "duty_factor_own_yield_1_0mSv_h": duty_own_1_0,
        "duty_factor_ref_1e12_1_0mSv_h": duty_ref_1_0,
        "effective_weekly_forward_neutrons": weekly_neutrons,
        "effective_weekly_forward_neutrons_sd": weekly_neutrons_sd,
        "effective_weekly_forward_neutrons_1_0mSv_h": weekly_neutrons_1_0,
        "r2s_10h_own_yield_curve": curve_own_10h,
        "r2s_10h_ref_1e12_curve": curve_ref_10h,
        "r2s_100h_ref_1e12_curve": curve_ref_100h,
    }

    if spec.key in ("be_sic", "be_sic_pure"):
        # Direct tally-integrated H-3 production: A(t) = R_nt * (1 - exp(-lambda_H3 * t)) [Bq]
        # (OpenMC chain_endfb80_fast.xml omits light-ejectile H-3 product links on 9Be(n,t)7Li,
        # so the forward (n,Xt) tally gives the exact direct tritium breeding activity.)
        lam_h3 = math.log(2.0) / (12.32 * 365.25 * 86400.0)
        h3_10h_own_bq = (peak_yield_n_s * nxt_back) * (-math.expm1(-lam_h3 * run_cycle_hours * 3600.0))
        h3_100h_ref_bq = (REFERENCE_NORMALIZED_YIELD_N_S * nxt_back) * (-math.expm1(-lam_h3 * 100.0 * 3600.0))
        row["be_tritium_breeding"] = {
            "backing_n_xt_per_source_n": nxt_back,
            "backing_n_xt_per_source_n_sd": nxt_back_sd,
            "backing_nt_per_source_n": nt_back,
            "backing_nt_per_source_n_sd": nt_back_sd,
            "backing_na_per_source_n": na_back,
            "backing_na_per_source_n_sd": na_back_sd,
            "h3_inventory_10h_own_yield_bq": float(h3_10h_own_bq),
            "h3_inventory_100h_ref_1e12_bq": float(h3_100h_ref_bq),
            "method": "direct_openmc_n_Xt_tally_bateman_integral",
            "pathways": "9Be(n,t)7Li direct tally (chain_endfb80_fast omits light-ejectile H-3 links; pure beta emitter does not affect gamma R2S dose)",
        }
    return row


def run_study_d_low_activation_head(
    run_dir: Path,
    library: str = "endfb80",
    batches: int = 12,
    particles: int = 30_000,
    run_cycle_hours: float = 10.0,
    photon_batches: int = 10,
    photon_particles: int = 20_000,
) -> Dict[str, Any]:
    """Run Novel Study D across 5 reactor-grade target-head systems + pure Be+SiC sensitivity."""
    import openmc

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    chain_path = resolve_depletion_chain_path()
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)
    openmc.config["chain_file"] = str(chain_path)

    # Reuse one exact conformal Gmsh DAGMC mesh across all material pairs (zero meshing variance)
    dagmc_h5m = build_ipr_target_dagmc(run_dir / "ipr_head_shared.h5m")

    # Reference 250 keV D+ -> TiT 6D FileSource (>= 100,000 exported particles)
    tit = make_tit_target(tritium_ratio=1.5, thickness_um=2.5, dead_layer_um=0.28)
    ref_beam = BeamSpec(energy_kev=250.0, current_ma=8.0)  # 2.0 kW reference
    n_export = max(120_000, int(particles * 3))
    src_batch = simulate_beam_target_mc(
        ref_beam,
        tit,
        n_ions=15_000,
        n_neutrons_export=n_export,
        seed=404,
        target_origin_cm=(0.0, 0.0, IPR_HEAD_COMPONENTS["tit_film"]["z_lo"]),
    )
    src_h5 = export_openmc_file_source(src_batch, run_dir / "head_src_6d.h5")
    yield_per_kw = src_batch.total_yield_n_s / 2.0  # n/s per kW beam power

    # Bare reference (void) for exact forward flux transmission / multiplication ratio
    bare_dir = run_dir / "bare_ref"
    bare_dir.mkdir(exist_ok=True)
    openmc.reset_auto_ids()
    s_b = openmc.Sphere(r=200.0, boundary_type="vacuum")
    geom_b = openmc.Geometry([openmc.Cell(region=-s_b)])
    sph_b = openmc.SphericalMesh(
        r_grid=[98.0, 102.0],
        theta_grid=[0.0, PI / 6.0, PI],
        phi_grid=[0.0, 2.0 * PI],
    )
    t_fb = openmc.Tally(name="fwd")
    t_fb.filters = [
        openmc.MeshFilter(sph_b),
        openmc.EnergyFilter([0.0, 13.0e6, 16.5e6]),
        openmc.ParticleFilter(["neutron"]),
    ]
    t_fb.scores = ["flux"]
    mats_b = openmc.Materials([])
    mats_b.cross_sections = str(xs_path)
    st_b = openmc.Settings()
    st_b.run_mode = "fixed source"
    st_b.batches = batches
    st_b.particles = particles
    st_b.source = openmc.FileSource(str(src_h5))
    sp_b = openmc.Model(
        geometry=geom_b,
        materials=mats_b,
        settings=st_b,
        tallies=openmc.Tallies([t_fb]),
    ).run(cwd=str(bare_dir), output=False)
    with openmc.StatePoint(sp_b) as sp:
        tb = sp.get_tally(name="fwd")
        bare_arr = tb.mean.reshape(2, 2)
        bare_sd = tb.std_dev.reshape(2, 2)
    bare_fwd_tot = float(bare_arr[0].sum())
    bare_fwd_tot_sd = float(math.sqrt(bare_sd[0, 0] ** 2 + bare_sd[0, 1] ** 2))
    bare_fwd_fast = float(bare_arr[0, 1])
    bare_fwd_fast_sd = float(bare_sd[0, 1])

    common_kwargs = dict(
        run_dir=run_dir,
        dagmc_h5m=dagmc_h5m,
        src_h5=src_h5,
        xs_path=xs_path,
        chain_path=chain_path,
        bare_fwd_tot=bare_fwd_tot,
        bare_fwd_tot_sd=bare_fwd_tot_sd,
        bare_fwd_fast=bare_fwd_fast,
        bare_fwd_fast_sd=bare_fwd_fast_sd,
        yield_per_kw=yield_per_kw,
        batches=batches,
        particles=particles,
        run_cycle_hours=run_cycle_hours,
        photon_batches=photon_batches,
        photon_particles=photon_particles,
    )

    rows: List[Dict[str, Any]] = [
        _evaluate_single_head(spec=spec, **common_kwargs) for spec in MATERIAL_SPECS
    ]

    # Impurity-sensitivity benchmark: idealized 100% pure Be + SiC vs reactor-grade S-65C Be + CVD SiC
    pure_row = _evaluate_single_head(spec=BE_SIC_PURE_SPEC, **common_kwargs)
    rg_row = next(r for r in rows if r["key"] == "be_sic")

    impurity_dose_comparison = []
    for r_rg, r_pu in zip(rg_row["r2s_10h_ref_1e12_curve"], pure_row["r2s_10h_ref_1e12_curve"]):
        d_rg = r_rg["dose_at_30cm_mSv_h"]
        d_pu = r_pu["dose_at_30cm_mSv_h"]
        impurity_dose_comparison.append(
            {
                "cooldown_h": r_rg["cooldown_h"],
                "reactor_grade_mSv_h": d_rg,
                "reactor_grade_mSv_h_sd": r_rg["dose_at_30cm_mSv_h_sd"],
                "pure_mSv_h": d_pu,
                "pure_mSv_h_sd": r_pu["dose_at_30cm_mSv_h_sd"],
                "reactor_grade_to_pure_ratio": (d_rg / d_pu) if d_pu > 0.0 else None,
            }
        )

    best_weekly = max(rows, key=lambda r: r["effective_weekly_forward_neutrons"])
    base = rows[0]
    report = {
        "r2s_methodology": {
            "pipeline": "openmc_r2s_independent_operator_icrp116_ap",
            "cross_sections_library": library,
            "depletion_chain": chain_path.name,
            "run_cycle_hours": run_cycle_hours,
            "hands_on_threshold_mSv_h": HANDS_ON_LIMIT_MSV_H,
            "controlled_swap_threshold_mSv_h": CONTROLLED_SWAP_LIMIT_MSV_H,
            "reference_normalized_yield_n_s": REFERENCE_NORMALIZED_YIELD_N_S,
            "fair_wait_time_note": (
                "Each head's mandatory cooldown wait time is evaluated at BOTH the normalized "
                "reference yield (1e12 n/s) and its OWN maximum operating yield (`peak_source_yield_n_s`). "
                "Primary `duty_factor` and `effective_weekly_forward_neutrons` use each head's own "
                "operating yield against the 0.1 mSv/h hands-on maintenance limit."
            ),
        },
        "baseline_key": base["key"],
        "best_weekly_throughput_key": best_weekly["key"],
        "weekly_throughput_gain_vs_baseline": best_weekly["effective_weekly_forward_neutrons"]
        / max(base["effective_weekly_forward_neutrons"], 1e-30),
        "materials": rows,
        "be_sic_impurity_impact": {
            "reactor_grade_spec": rg_row["impurity_grade"],
            "pure_spec": pure_row["impurity_grade"],
            "wait_h_10h_own_yield_0_1mSv_h_reactor_grade": rg_row["mandatory_wait_h_own_yield_0_1mSv_h"],
            "wait_h_10h_own_yield_0_1mSv_h_pure": pure_row["mandatory_wait_h_own_yield_0_1mSv_h"],
            "wait_h_10h_ref_1e12_0_1mSv_h_reactor_grade": rg_row["mandatory_wait_h_ref_1e12_0_1mSv_h"],
            "wait_h_10h_ref_1e12_0_1mSv_h_pure": pure_row["mandatory_wait_h_ref_1e12_0_1mSv_h"],
            "dose_10h_ref_1e12_comparison": impurity_dose_comparison,
            "pure_be_sic_full_result": pure_row,
        },
        "engineering_caveats": ENGINEERING_CAVEATS,
    }
    (run_dir / "study_d_report.json").write_text(json.dumps(report, indent=2))
    return report
