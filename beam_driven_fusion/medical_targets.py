"""Track 5A: Marathon arXiv:2609.19166 compact medical targets under REAL 6D beam-target sources.

Quantifies the exact error of the standard monoenergetic 14.1 MeV isotropic-disc
approximation versus physically consistent 300 keV (15 kW CW) 6D beam-target sources:
  1. `relativistic_300kev`: Unpolarized 300 keV D+ -> solid TiT_1.5 (pol_d = pol_t = 0)
  2. `unpolarized_t2_gas_300kev`: Unpolarized 300 keV D+ -> cryogenic T2 gas (pol_d = pol_t = 0)
  3. `spin_polarized_300kev`: Spin-polarized (P_D = P_T = 0.85, B perp beam) 300 keV D+ ->
     cryogenic polarized T2 gas target (NOT solid TiT!)

Engineering constraint on nuclear spin polarization:
At 10-15 kW beam loads (~400 K), static thermal triton polarization in solid metal-hydride
TiT is ~4.6e-5 (and dynamic nuclear polarization collapses immediately under kW beam heating).
Therefore solid TiT is strictly enforced to `pol_t = 0.0`; all polarized beam-target runs
require a cryogenic polarized T2 gas/jet target (or warm polarized plasma).

All yields report OpenMC +/- 1-sigma Monte Carlo uncertainties and consistent fixed-beam-power
(15 kW CW) normalization separating TiT-to-T2 stopping gain from pure spin cross-section and
angular-focusing gains.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Tuple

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

# Effective Np-237(n,2n) -> Pu-236 branch (0.74 isomer * 0.525 beta- = 0.3885)
NP237_TO_PU236_BRANCH = 0.74 * 0.525
TH229_CI_PER_G = 0.20
AC225_DOSES_PER_YR_PER_CI = 2.4e4
DT_ENERGY_PER_NEUTRON_J = 17.589248e6 * 1.602176634e-19
FIXED_BEAM_ENERGY_KEV = 300.0
FIXED_BEAM_CURRENT_MA = 50.0  # 15.0 kW CW across all beam-target comparisons
FIXED_BEAM_POWER_KW = (FIXED_BEAM_ENERGY_KEV * FIXED_BEAM_CURRENT_MA) * 1.0e-3

SOLID_TIT_POLARIZATION_NOTE = (
    "Solid TiT metal hydride at 10-15 kW beam power (~400 K) has static thermal triton "
    "polarization ~4.6e-5 and cannot sustain dynamic nuclear polarization under kW heating; "
    "solid TiT is strictly unpolarized (pol_t = 0). Spin-polarized runs (pol_t = 0.85) use "
    "a cryogenic dense polarized T2 gas target (30 K, 200 kPa, 1.5 mm stopping length)."
)


def _make_medical_source_target(
    target_medium_kind: str,
    pol_t: float,
) -> Tuple[TargetMedium, Tuple[float, float, float]]:
    """Build a physically valid D-T neutron source target and enforce polarization feasibility."""
    if target_medium_kind == "solid_tit":
        if abs(pol_t) > 0.0:
            raise ValueError(
                f"Unphysical configuration: pol_t={pol_t} requested on solid TiT target. "
                + SOLID_TIT_POLARIZATION_NOTE
            )
        return (
            make_tit_target(tritium_ratio=1.5, thickness_um=3.0, dead_layer_um=0.1),
            (0.0, 0.0, 0.0),
        )
    if target_medium_kind == "t2_gas":
        # Dense cryogenic T2 gas cell/jet (30 K, 200 kPa): 300 keV D+ stops in ~0.59 mm,
        # cleanly upstream of the z = +0.2 cm actinide target face when origin z = -0.04 cm.
        return (
            make_t2_gas_target(pressure_pa=200_000.0, temperature_k=30.0, length_m=1.5e-3),
            (0.0, 0.0, -0.04),
        )
    raise ValueError(f"Unknown target_medium_kind: {target_medium_kind}")


def _ratio_with_sd(a: float, a_sd: float, b: float, b_sd: float) -> Tuple[float, float]:
    """Propagate independent 1-sigma uncertainties for ratio a / b."""
    b_safe = max(abs(b), 1e-30)
    r = a / b_safe
    rel2 = (a_sd / max(abs(a), 1e-30)) ** 2 + (b_sd / b_safe) ** 2
    return r, abs(r) * math.sqrt(rel2)


def _pct_delta_with_sd(a: float, a_sd: float, b: float, b_sd: float) -> Tuple[float, float]:
    """Propagate independent 1-sigma uncertainties for 100 * (a - b) / b."""
    r, r_sd = _ratio_with_sd(a, a_sd, b, b_sd)
    return 100.0 * (r - 1.0), 100.0 * r_sd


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
    batch = None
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
        src_meta["target_medium"] = "idealized_isotropic_disc"
        src_meta["pol_d"] = 0.0
        src_meta["pol_t"] = 0.0
        src_meta["spin_xsec_boost"] = 1.0
        src_meta["mean_en_forward_mev"] = 14.1
        src_meta["mean_en_90_mev"] = 14.1
        src_meta["mean_en_backward_mev"] = 14.1
    elif source_mode in ("relativistic_300kev", "unpolarized_t2_gas_300kev", "spin_polarized_300kev"):
        if source_mode == "relativistic_300kev":
            pol = 0.0
            medium_kind = "solid_tit"
            b_axis = (0.0, 0.0, 1.0)
            seed = 202
        elif source_mode == "unpolarized_t2_gas_300kev":
            pol = 0.0
            medium_kind = "t2_gas"
            b_axis = (0.0, 0.0, 1.0)
            seed = 204
        else:
            pol = 0.85
            medium_kind = "t2_gas"
            # B perpendicular to beam (+x) tilts equatorial sin^2(theta_B) emission into y-z plane
            # (boosting both +z forward into slab and -z backward)
            b_axis = (1.0, 0.0, 0.0)
            seed = 203

        beam = BeamSpec(
            energy_kev=FIXED_BEAM_ENERGY_KEV,
            current_ma=FIXED_BEAM_CURRENT_MA,
            sigma_x_m=0.0085,
            sigma_y_m=0.0085,
            pol_d=pol,
            pol_t=pol,
            b_field_axis=b_axis,
        )
        src_target, origin_cm = _make_medical_source_target(medium_kind, pol_t=pol)
        batch = simulate_beam_target_mc(
            beam,
            src_target,
            n_ions=8_000,
            n_neutrons_export=100_000,
            seed=seed,
            target_origin_cm=origin_cm,
        )
        src_h5 = export_openmc_file_source(batch, run_dir / f"{source_mode}_source.h5")
        src = openmc.FileSource(str(src_h5))
        src_meta["target_medium"] = medium_kind
        src_meta["pol_d"] = pol
        src_meta["pol_t"] = pol
        src_meta["b_field_axis"] = list(b_axis)
        src_meta["beam_energy_kev"] = FIXED_BEAM_ENERGY_KEV
        src_meta["beam_power_kw"] = FIXED_BEAM_POWER_KW
        src_meta["total_yield_15kw_n_s"] = batch.total_yield_n_s
        src_meta["neutrons_per_kw_beam_s"] = batch.total_yield_n_s / FIXED_BEAM_POWER_KW
        src_meta["mean_en_forward_mev"] = batch.mean_en_forward_mev
        src_meta["mean_en_90_mev"] = batch.mean_en_90_mev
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
        t_ax_res = sp.get_tally(name="axial_heating")
        ax_heat = t_ax_res.mean.ravel()
        ax_heat_sd = t_ax_res.std_dev.ravel()

    def _score_mean_sd(df, score_name: str) -> Tuple[float, float]:
        sub = df[df["score"] == score_name]
        if len(sub) == 0:
            return 0.0, 0.0
        mean_val = float(sub["mean"].sum())
        sd_val = float(math.sqrt(float(np.sum(np.square(sub["std. dev."].to_numpy(dtype=np.float64))))))
        return mean_val, sd_val

    n2n_per_n, n2n_sd = _score_mean_sd(rxn_df, "(n,2n)")
    ng_per_n, ng_sd = _score_mean_sd(rxn_df, "(n,gamma)")
    fiss_per_n, fiss_sd = _score_mean_sd(rxn_df, "fission")
    heat_ev_per_n, heat_ev_sd = _score_mean_sd(heat_df, "heating")

    # Convert to physical power & production metrics at fixed source_rate_n_s (2e14 n/s)
    # AND at consistent fixed beam power (15 kW CW) for all beam-target source modes.
    ev_to_j = 1.602176634e-19
    vol_m3 = vol_cm3 * 1e-6
    slice_vol_m3 = (vol_cm3 / 10.0) * 1e-6

    heat_w = heat_ev_per_n * ev_to_j * source_rate_n_s
    heat_w_sd = heat_ev_sd * ev_to_j * source_rate_n_s
    avg_heat_mw_m3 = (heat_w / vol_m3) * 1e-6
    avg_heat_mw_m3_sd = (heat_w_sd / vol_m3) * 1e-6

    peak_idx = int(np.argmax(ax_heat))
    peak_heat_mw_m3 = float(ax_heat[peak_idx] * ev_to_j * source_rate_n_s / slice_vol_m3) * 1e-6
    peak_heat_mw_m3_sd = float(ax_heat_sd[peak_idx] * ev_to_j * source_rate_n_s / slice_vol_m3) * 1e-6

    out: Dict[str, Any] = {
        **src_meta,
        "target_kind": target_kind,
        "n2n_per_source_n": n2n_per_n,
        "n2n_per_source_n_sd": n2n_sd,
        "ng_per_source_n": ng_per_n,
        "ng_per_source_n_sd": ng_sd,
        "fission_per_source_n": fiss_per_n,
        "fission_per_source_n_sd": fiss_sd,
        "heating_ev_per_source_n": heat_ev_per_n,
        "heating_ev_per_source_n_sd": heat_ev_sd,
        "avg_heating_mw_m3_at_2e14": avg_heat_mw_m3,
        "avg_heating_mw_m3_at_2e14_sd": avg_heat_mw_m3_sd,
        "peak_axial_heating_mw_m3_at_2e14": peak_heat_mw_m3,
        "peak_axial_heating_mw_m3_at_2e14_sd": peak_heat_mw_m3_sd,
    }

    if batch is not None:
        n_per_kw = batch.total_yield_n_s / FIXED_BEAM_POWER_KW
        out["n2n_per_kw_beam_s"] = n2n_per_n * n_per_kw
        out["n2n_per_kw_beam_s_sd"] = n2n_sd * n_per_kw

    if target_kind == "th232_20cm":
        # kg Pa-231 per MW-yr DT (fixed fusion power)
        n_per_mw_dt = 1.0e6 / DT_ENERGY_PER_NEUTRON_J
        scale_pa = (n_per_mw_dt * SECONDS_PER_YEAR / AVOGADRO) * 0.231036
        out["pa231_kg_per_mw_yr_dt"] = n2n_per_n * scale_pa
        out["pa231_kg_per_mw_yr_dt_sd"] = n2n_sd * scale_pa
        if batch is not None:
            g_yr_mw_beam = (out["n2n_per_kw_beam_s"] * 1e3 * SECONDS_PER_YEAR / AVOGADRO) * 231.036
            g_yr_mw_beam_sd = (out["n2n_per_kw_beam_s_sd"] * 1e3 * SECONDS_PER_YEAR / AVOGADRO) * 231.036
            out["pa231_g_per_yr_per_mw_beam"] = g_yr_mw_beam
            out["pa231_g_per_yr_per_mw_beam_sd"] = g_yr_mw_beam_sd
    elif target_kind == "th230_27pct_20cm":
        # Ci Th-229 in 6 months at 10 MW DT (matching arXiv:2609.19166)
        n_10mw = 10.0e6 / DT_ENERGY_PER_NEUTRON_J
        scale_ci = (n_10mw * (0.5 * SECONDS_PER_YEAR) / AVOGADRO) * 229.0318 * TH229_CI_PER_G
        ci_th229 = n2n_per_n * scale_ci
        ci_th229_sd = n2n_sd * scale_ci
        out["th229_ci_6mo_10mw"] = ci_th229
        out["th229_ci_6mo_10mw_sd"] = ci_th229_sd
        out["ac225_doses_per_yr_millions"] = ci_th229 * AC225_DOSES_PER_YR_PER_CI * 1e-6
        out["ac225_doses_per_yr_millions_sd"] = ci_th229_sd * AC225_DOSES_PER_YR_PER_CI * 1e-6
        if batch is not None:
            scale_beam_ci = (1e3 * SECONDS_PER_YEAR / AVOGADRO) * 229.0318 * TH229_CI_PER_G
            out["th229_ci_per_yr_per_mw_beam"] = out["n2n_per_kw_beam_s"] * scale_beam_ci
            out["th229_ci_per_yr_per_mw_beam_sd"] = out["n2n_per_kw_beam_s_sd"] * scale_beam_ci
    elif target_kind == "np237_1kg":
        pu236_atoms_per_n = n2n_per_n * NP237_TO_PU236_BRANCH
        pu236_atoms_per_n_sd = n2n_sd * NP237_TO_PU236_BRANCH
        scale_2e14 = (source_rate_n_s * SECONDS_PER_YEAR / AVOGADRO) * 236.046
        out["pu236_atoms_per_n"] = pu236_atoms_per_n
        out["pu236_atoms_per_n_sd"] = pu236_atoms_per_n_sd
        out["pu236_g_per_yr_at_2e14"] = pu236_atoms_per_n * scale_2e14
        out["pu236_g_per_yr_at_2e14_sd"] = pu236_atoms_per_n_sd * scale_2e14
        if batch is not None:
            scale_15kw = (batch.total_yield_n_s * SECONDS_PER_YEAR / AVOGADRO) * 236.046
            out["pu236_g_per_yr_fixed_beam"] = pu236_atoms_per_n * scale_15kw
            out["pu236_g_per_yr_fixed_beam_sd"] = pu236_atoms_per_n_sd * scale_15kw
            out["pu236_g_per_yr_per_mw_beam"] = out["pu236_g_per_yr_fixed_beam"] * (1000.0 / FIXED_BEAM_POWER_KW)
            out["pu236_g_per_yr_per_mw_beam_sd"] = out["pu236_g_per_yr_fixed_beam_sd"] * (1000.0 / FIXED_BEAM_POWER_KW)
        else:
            out["pu236_g_per_yr_fixed_beam"] = out["pu236_g_per_yr_at_2e14"]
            out["pu236_g_per_yr_fixed_beam_sd"] = out["pu236_g_per_yr_at_2e14_sd"]
        out["within_100_mw_m3_limit"] = peak_heat_mw_m3 <= 100.0

    return out


def run_medical_anisotropy_study(
    run_dir: Path,
    library: str = "endfb80",
    batches: int = 20,
    particles: int = 35_000,
) -> Dict[str, Any]:
    """Compare isotropic 14.1 MeV disc vs real 300 keV solid TiT, unpolarized T2 gas, and polarized T2 gas."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    targets = ("th232_20cm", "th230_27pct_20cm", "np237_1kg")
    modes = (
        "isotropic_14_1mev",
        "relativistic_300kev",
        "unpolarized_t2_gas_300kev",
        "spin_polarized_300kev",
    )

    results: Dict[str, Any] = {
        "polarization_feasibility_note": SOLID_TIT_POLARIZATION_NOTE,
        "fixed_beam_power_kw": FIXED_BEAM_POWER_KW,
    }
    for tk in targets:
        results[tk] = {}
        for mode in modes:
            sub = run_dir / f"{tk}_{mode}"
            results[tk][mode] = _run_single_medical_case(
                tk, mode, sub, library=library, batches=batches, particles=particles
            )
        r_iso = results[tk]["isotropic_14_1mev"]
        r_tit = results[tk]["relativistic_300kev"]
        r_gas = results[tk]["unpolarized_t2_gas_300kev"]
        r_pol = results[tk]["spin_polarized_300kev"]

        rel_pct, rel_pct_sd = _pct_delta_with_sd(
            r_tit["n2n_per_source_n"], r_tit["n2n_per_source_n_sd"],
            r_iso["n2n_per_source_n"], r_iso["n2n_per_source_n_sd"],
        )
        gas_per_n_pct, gas_per_n_pct_sd = _pct_delta_with_sd(
            r_gas["n2n_per_source_n"], r_gas["n2n_per_source_n_sd"],
            r_iso["n2n_per_source_n"], r_iso["n2n_per_source_n_sd"],
        )
        pol_per_n_pct, pol_per_n_pct_sd = _pct_delta_with_sd(
            r_pol["n2n_per_source_n"], r_pol["n2n_per_source_n_sd"],
            r_iso["n2n_per_source_n"], r_iso["n2n_per_source_n_sd"],
        )
        pol_boost = r_pol["spin_xsec_boost"]
        # Apples-to-apples spin-only fixed-beam delta vs isotropic (xsec boost * angular focusing,
        # without conflating the TiT -> T2 stopping jump)
        pol_fb_vs_iso_pct, pol_fb_vs_iso_pct_sd = _pct_delta_with_sd(
            r_pol["n2n_per_source_n"] * pol_boost, r_pol["n2n_per_source_n_sd"] * pol_boost,
            r_iso["n2n_per_source_n"], r_iso["n2n_per_source_n_sd"],
        )
        # Pure spin angular focusing on the same cryogenic T2 gas target (fixed neutron rate)
        spin_ang_t2_pct, spin_ang_t2_pct_sd = _pct_delta_with_sd(
            r_pol["n2n_per_source_n"], r_pol["n2n_per_source_n_sd"],
            r_gas["n2n_per_source_n"], r_gas["n2n_per_source_n_sd"],
        )
        # Pure spin (xsec + angular) gain on the same cryogenic T2 gas target at fixed 15 kW beam
        spin_fb_t2_pct, spin_fb_t2_pct_sd = _pct_delta_with_sd(
            r_pol["n2n_per_kw_beam_s"], r_pol["n2n_per_kw_beam_s_sd"],
            r_gas["n2n_per_kw_beam_s"], r_gas["n2n_per_kw_beam_s_sd"],
        )
        # Pure target-medium stopping gain: unpolarized T2 gas vs unpolarized solid TiT at fixed 15 kW
        gas_vs_tit_ratio, gas_vs_tit_ratio_sd = _ratio_with_sd(
            r_gas["n2n_per_kw_beam_s"], r_gas["n2n_per_kw_beam_s_sd"],
            r_tit["n2n_per_kw_beam_s"], r_tit["n2n_per_kw_beam_s_sd"],
        )
        # Combined polarized T2 gas vs unpolarized solid TiT at fixed 15 kW beam power
        pol_vs_tit_ratio, pol_vs_tit_ratio_sd = _ratio_with_sd(
            r_pol["n2n_per_kw_beam_s"], r_pol["n2n_per_kw_beam_s_sd"],
            r_tit["n2n_per_kw_beam_s"], r_tit["n2n_per_kw_beam_s_sd"],
        )

        results[tk]["deltas_vs_isotropic"] = {
            "relativistic_n2n_pct": rel_pct,
            "relativistic_n2n_pct_sd": rel_pct_sd,
            "unpolarized_t2_gas_per_n_pct": gas_per_n_pct,
            "unpolarized_t2_gas_per_n_pct_sd": gas_per_n_pct_sd,
            "spin_polarized_per_n_pct": pol_per_n_pct,
            "spin_polarized_per_n_pct_sd": pol_per_n_pct_sd,
            "spin_polarized_fixed_beam_pct": pol_fb_vs_iso_pct,
            "spin_polarized_fixed_beam_pct_sd": pol_fb_vs_iso_pct_sd,
            "spin_polarized_vs_unpol_t2_gas_per_n_pct": spin_ang_t2_pct,
            "spin_polarized_vs_unpol_t2_gas_per_n_pct_sd": spin_ang_t2_pct_sd,
            "spin_polarized_vs_unpol_t2_gas_fixed_beam_pct": spin_fb_t2_pct,
            "spin_polarized_vs_unpol_t2_gas_fixed_beam_pct_sd": spin_fb_t2_pct_sd,
            "t2_gas_vs_solid_tit_fixed_beam_ratio": gas_vs_tit_ratio,
            "t2_gas_vs_solid_tit_fixed_beam_ratio_sd": gas_vs_tit_ratio_sd,
            "spin_polarized_t2_gas_vs_solid_tit_fixed_beam_ratio": pol_vs_tit_ratio,
            "spin_polarized_t2_gas_vs_solid_tit_fixed_beam_ratio_sd": pol_vs_tit_ratio_sd,
        }

    (run_dir / "medical_anisotropy_report.json").write_text(json.dumps(results, indent=2))
    return results
