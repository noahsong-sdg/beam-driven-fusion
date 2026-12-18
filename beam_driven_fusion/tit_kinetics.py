"""Track 1A: Coupled TiT target thermal conduction, D+ implantation/T-replacement & Arrhenius desorption.

Validates 3D MC deuteron slowing-down (`beam_source.py`) against all 4 published
experimental yield curves in S. Vala et al., Fusion Eng. Des. 217 (2025) 115158
(IPR 14-MeV Neutron Generator Figs. 15, 16, 19, 20) and models depth-resolved
tritium depletion dynamics (beam-induced D-for-T local mixing + Arrhenius >200 C cliff).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .beam_source import BeamSpec, make_tit_target, simulate_beam_target_mc
from .constants import (
    E_CHARGE,
    IPR_ECRIS_SPECIES,
    IPR_FIG15_STATIONARY_ENERGY,
    IPR_FIG16_STATIONARY_CURRENT,
    IPR_FIG19_ROTATING_ENERGY,
    IPR_FIG20_ROTATING_CURRENT,
)
from .nuclear import atomic_stopping_kev_m2, ddn_cross_section_m2, dt_cross_section_m2


# Target thermophysical & kinetic constants (TiT 2.5 um on 2.0 mm Cu backing, water-cooled)
T_COOLANT_C = 25.0
T_TI_M = 2.5e-6
K_TI_WMK = 21.9
T_CU_M = 2.0e-3
K_CU_WMK = 385.0
ALPHA_CU_M2S = 1.11e-4
H_WATER_ROT_WM2K = 18_000.0
H_WATER_STAT_WM2K = 10_000.0
R_TRACK_M = 0.070
RPM_ROT = 500.0
N_TI_M3 = 4.66e28
C_MAX_H_PER_TI = 1.85   # Maximum hydrogen-isotope stoichiometry in fcc delta-TiH_x
EA_DESORP_K = 13_925.4  # 1.20 eV / k_B
A_DESORP_PER_S = 8.52e12 / 3600.0  # Arrhenius prefactor [1/s]


@dataclass(frozen=True)
class ThermalState:
    """Steady + rotating-flash temperature profile of a TiT target."""

    mode: str
    beam_power_w: float
    peak_heat_flux_mw_m2: float
    effective_heat_flux_mw_m2: float
    bulk_temp_c: float
    flash_temp_c: float
    surface_temp_c: float
    desorption_rate_per_h: float
    regime: str
    irrad_area_m2: float = 0.0
    dwell_fraction: float = 1.0


def compute_tit_thermal_state(
    energy_kev: float,
    current_ma: float,
    rotating: bool = True,
    spot_radius_m: float | None = None,
    rpm: float = RPM_ROT,
    r_track_m: float = R_TRACK_M,
    radial_sweep_m: float | None = None,
) -> ThermalState:
    """1D composite conduction (TiT + Cu + water film) + Jaeger rotating-spot flash heating.

    Both bulk thermal conduction and D+ implantation kinetics share the exact same
    swept annulus width `max(2 * spot_radius_m, radial_sweep_m)` on rotating targets.
    Orbit-averaged Arrhenius thermal desorption weights the transient flash peak
    temperature `T_bulk + dT_flash` strictly by the beam dwell fraction `f_dwell`
    and the bulk background temperature `T_bulk` by `1 - f_dwell`.
    """
    beam_power_w = (current_ma * 1e-3) * (energy_kev * 1e3)
    # IPR beam profile (Figs. 10-11): 10.8 mm x 7.4 mm on rotating target (r_eff ~ 4.5 mm),
    # defocused over 40 mm diameter stationary target disc (r_eff ~ 16 mm)
    if spot_radius_m is None:
        spot_radius_m = 4.5e-3 if rotating else 16.0e-3
    spot_area = math.pi * spot_radius_m * spot_radius_m
    peak_q = beam_power_w / max(spot_area, 1e-12)  # W/m^2

    if rotating:
        # Swept annulus width shared identically with implantation kinetics
        w_spot = 2.0 * spot_radius_m
        annulus_width_m = max(w_spot, radial_sweep_m or 0.0)
        irrad_area = 2.0 * math.pi * r_track_m * annulus_width_m
        eff_q = beam_power_w / max(irrad_area, spot_area)
        r_th = T_TI_M / K_TI_WMK + T_CU_M / K_CU_WMK + 1.0 / H_WATER_ROT_WM2K
        bulk_c = T_COOLANT_C + eff_q * r_th
        # Jaeger transient flash during single dwell tau = w_spot / v_track
        v_track = 2.0 * math.pi * r_track_m * (rpm / 60.0)
        tau_dwell = w_spot / max(v_track, 1e-6)
        flash_c = (2.0 * peak_q / K_CU_WMK) * math.sqrt(ALPHA_CU_M2S * tau_dwell / math.pi)
        # Fraction of each orbit a surface element sits under the beam spot
        f_dwell = min(1.0, (w_spot / (2.0 * math.pi * r_track_m)) * (w_spot / annulus_width_m))
    else:
        irrad_area = spot_area
        eff_q = peak_q
        # 2D radial spreading in 2 mm Cu backing softens pure 1D flux for stationary disc
        r_th = T_TI_M / K_TI_WMK + 0.72 * (T_CU_M / K_CU_WMK + 1.0 / H_WATER_STAT_WM2K)
        bulk_c = T_COOLANT_C + eff_q * r_th
        flash_c = 0.0
        f_dwell = 1.0

    surf_c = bulk_c + flash_c
    t_peak_k = surf_c + 273.15
    t_bulk_k = bulk_c + 273.15
    # Orbit-averaged Arrhenius desorption: peak flash applies only during f_dwell
    k_des_peak_s = A_DESORP_PER_S * math.exp(-EA_DESORP_K / t_peak_k)
    k_des_bulk_s = A_DESORP_PER_S * math.exp(-EA_DESORP_K / t_bulk_k)
    k_des_s = f_dwell * k_des_peak_s + (1.0 - f_dwell) * k_des_bulk_s
    k_des_h = k_des_s * 3600.0

    if surf_c < 160.0:
        regime = "safe"
    elif surf_c < 200.0:
        regime = "elevated"
    else:
        regime = "cliff"

    return ThermalState(
        mode="rotating" if rotating else "stationary",
        beam_power_w=beam_power_w,
        peak_heat_flux_mw_m2=peak_q * 1e-6,
        effective_heat_flux_mw_m2=eff_q * 1e-6,
        bulk_temp_c=bulk_c,
        flash_temp_c=flash_c,
        surface_temp_c=surf_c,
        desorption_rate_per_h=k_des_h,
        regime=regime,
        irrad_area_m2=irrad_area,
        dwell_fraction=f_dwell,
    )


@dataclass
class TiTDepletionHistory:
    """Time-resolved coupled D-implantation, T-replacement & Arrhenius desorption."""

    times_h: np.ndarray
    z_um: np.ndarray
    c_t_initial: np.ndarray
    c_t_final: np.ndarray
    c_d_final: np.ndarray
    dt_yield_n_s: np.ndarray
    dd_yield_n_s: np.ndarray
    half_life_h: float
    thermal: ThermalState


def simulate_tit_implantation_kinetics(
    energy_kev: float = 280.0,
    current_ma: float = 8.0,
    rotating: bool = True,
    tritium_ratio: float = 1.5,
    thickness_um: float = 2.5,
    dead_layer_um: float = 0.28,
    duration_h: float = 24.0,
    n_z: int = 80,
    n_t: int = 240,
    spot_radius_m: float | None = None,
    radial_sweep_m: float | None = None,
) -> TiTDepletionHistory:
    """Solve 1D depth-resolved local-mixing D-for-T replacement + Arrhenius desorption.

    The surface TiO2 oxide layer (`z < dead_layer_um`) acts as a zero-flux diffusion
    barrier rather than a vacuum sink; hydrogen diffuses strictly within the active
    metallic TiH_x film `[dead_layer_um, thickness_um]`.

    Uses the exact same irradiated area (`thermal.irrad_area_m2`) for both thermal
    conduction and deuterium implantation, and weights rotating-target Arrhenius
    desorption and diffusivity by the beam dwell fraction `f_dwell`.
    """
    eff_spot = (4.5e-3 if rotating else 16.0e-3) if spot_radius_m is None else spot_radius_m
    thermal = compute_tit_thermal_state(
        energy_kev=energy_kev,
        current_ma=current_ma,
        rotating=rotating,
        spot_radius_m=eff_spot,
        radial_sweep_m=radial_sweep_m,
    )

    z_m = np.linspace(0.0, thickness_um * 1e-6, n_z)
    dz = z_m[1] - z_m[0]
    active_mask = z_m >= dead_layer_um * 1e-6
    i_act0 = int(np.argmax(active_mask))
    n_act = n_z - i_act0

    # Compute deuteron energy vs depth E(z) and implantation deposition kernel p_stop(z)
    e_z = np.zeros(n_z, dtype=np.float64)
    e_cur = energy_kev
    stop_z_m = thickness_um * 1e-6
    for i in range(n_z):
        e_z[i] = max(e_cur, 0.0)
        if e_cur <= 1.0:
            if stop_z_m == thickness_um * 1e-6:
                stop_z_m = z_m[i]
            e_cur = 0.0
            continue
        _, _, st_ti = atomic_stopping_kev_m2(e_cur, 22)
        _, _, st_t = atomic_stopping_kev_m2(e_cur, 1)
        dedz = N_TI_M3 * (float(st_ti) + tritium_ratio * float(st_t))
        e_cur = max(0.0, e_cur - dedz * dz)

    # Gaussian implantation range distribution centered at stop_z_m with ~18% straggling
    sigma_r = max(0.18 * stop_z_m, 1.5 * dz)
    from .constants import trapz as _trapz

    p_stop = np.exp(-0.5 * ((z_m - stop_z_m) / sigma_r) ** 2)
    p_stop /= max(float(_trapz(p_stop, z_m)), 1e-30)

    # Effective time-averaged deuteron flux Phi_D [atoms / (m^2 s)] across the exact same
    # irradiated area used by the thermal conduction model (zero area mismatch).
    d_rate_s = (current_ma * 1e-3) / E_CHARGE
    irrad_area = thermal.irrad_area_m2
    phi_d = d_rate_s / max(irrad_area, 1e-12)

    # Local implantation rate per Ti atom [H-atoms / (Ti * s)]
    s_imp = (phi_d * p_stop) / N_TI_M3

    # Initial stoichiometry profile (dead oxide layer at z < dead_layer_um has zero T)
    c_t = np.where(active_mask, tritium_ratio, 0.0).astype(np.float64)
    c_d = np.zeros_like(c_t)
    c_t_init = c_t.copy()

    # Orbit-averaged diffusivity and Arrhenius desorption in TiH_x:
    # peak flash T applies only during dwell fraction f_dwell; bulk T applies for (1 - f_dwell).
    t_peak_k = thermal.surface_temp_c + 273.15
    t_bulk_k = thermal.bulk_temp_c + 273.15
    f_dwell = thermal.dwell_fraction
    d_diff = (
        f_dwell * 1.8e-6 * math.exp(-5800.0 / t_peak_k)
        + (1.0 - f_dwell) * 1.8e-6 * math.exp(-5800.0 / t_bulk_k)
    )
    k_des_s = thermal.desorption_rate_per_h / 3600.0

    # Precompute fusion reaction rate per unit stoichiometry at each depth
    sig_dt = dt_cross_section_m2(e_z)
    sig_dd = ddn_cross_section_m2(e_z)
    weight_dt = d_rate_s * N_TI_M3 * sig_dt
    weight_dd = d_rate_s * N_TI_M3 * sig_dd

    times_h = np.linspace(0.0, duration_h, n_t)
    dt_s = (times_h[1] - times_h[0]) * 3600.0 if n_t > 1 else 0.0

    # Exact unclamped implicit tridiagonal diffusion operator on active zone [i_act0:] with
    # zero-flux Neumann BCs (backward Euler is unconditionally stable for all r_diff > 0).
    r_diff = d_diff * dt_s / (dz * dz)
    diag = np.full(n_act, 1.0 + 2.0 * r_diff, dtype=np.float64)
    diag[0] = 1.0 + r_diff
    diag[-1] = 1.0 + r_diff
    off = np.full(n_act - 1, -r_diff, dtype=np.float64)

    def _solve_tridiag(a: np.ndarray, b: np.ndarray, c: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        n = len(b)
        cp = np.empty(n - 1, dtype=np.float64)
        dp = np.empty(n, dtype=np.float64)
        cp[0] = c[0] / b[0]
        dp[0] = rhs[0] / b[0]
        for k in range(1, n - 1):
            denom = b[k] - a[k - 1] * cp[k - 1]
            cp[k] = c[k] / denom
            dp[k] = (rhs[k] - a[k - 1] * dp[k - 1]) / denom
        dp[n - 1] = (rhs[n - 1] - a[n - 2] * dp[n - 2]) / (b[n - 1] - a[n - 2] * cp[n - 2])
        x = np.empty(n, dtype=np.float64)
        x[n - 1] = dp[n - 1]
        for k in range(n - 2, -1, -1):
            x[k] = dp[k] - cp[k] * x[k + 1]
        return x

    dt_yield = np.empty(n_t, dtype=np.float64)
    dd_yield = np.empty(n_t, dtype=np.float64)

    for it in range(n_t):
        dt_yield[it] = float(_trapz(weight_dt * c_t, z_m))
        dd_yield[it] = float(_trapz(weight_dd * c_d, z_m))
        if it == n_t - 1:
            break

        c_tot = np.maximum(c_t + c_d, 1e-12)
        sat_factor = np.where(c_tot >= C_MAX_H_PER_TI, 1.0, 0.35 + 0.65 * (c_tot / C_MAX_H_PER_TI))
        loss_t = (s_imp * sat_factor / C_MAX_H_PER_TI) + k_des_s
        loss_d = (s_imp * sat_factor / C_MAX_H_PER_TI) + k_des_s

        c_t[i_act0:] = c_t[i_act0:] * np.exp(-loss_t[i_act0:] * dt_s)
        eq_d = np.where(loss_d > 1e-30, s_imp / loss_d, 0.0)
        c_d[i_act0:] = eq_d[i_act0:] + (c_d[i_act0:] - eq_d[i_act0:]) * np.exp(-loss_d[i_act0:] * dt_s)
        c_d[i_act0:] = np.minimum(c_d[i_act0:], C_MAX_H_PER_TI)

        c_t[i_act0:] = np.clip(_solve_tridiag(off, diag, off, c_t[i_act0:]), 0.0, C_MAX_H_PER_TI)
        c_d[i_act0:] = np.clip(_solve_tridiag(off, diag, off, c_d[i_act0:]), 0.0, C_MAX_H_PER_TI)

    # Extract exact target half-life (when dt_yield drops to 50% of initial)
    y0 = dt_yield[0]
    half_idx = np.flatnonzero(dt_yield <= 0.5 * y0)
    if half_idx.size > 0 and half_idx[0] > 0:
        j = int(half_idx[0])
        frac = (0.5 * y0 - dt_yield[j - 1]) / min(-1e-30, dt_yield[j] - dt_yield[j - 1])
        half_life_h = float(times_h[j - 1] + frac * (times_h[j] - times_h[j - 1]))
    elif half_idx.size > 0 and half_idx[0] == 0:
        half_life_h = 0.0
    else:
        # Extrapolate exponentially from final slope if half-life exceeds duration_h
        ratio = max(dt_yield[-1] / max(y0, 1e-30), 1e-12)
        half_life_h = float(duration_h * math.log(2.0) / max(-math.log(ratio), 1e-9))

    return TiTDepletionHistory(
        times_h=times_h,
        z_um=z_m * 1e6,
        c_t_initial=c_t_init,
        c_t_final=c_t,
        c_d_final=c_d,
        dt_yield_n_s=dt_yield,
        dd_yield_n_s=dd_yield,
        half_life_h=half_life_h,
        thermal=thermal,
    )


def validate_ipr_benchmarks(n_ions: int = 4_000, seed: int = 42) -> Dict[str, object]:
    """Validate 3D MC beam_source.py against all 4 published IPR experimental figures.

    Important modeling note on target conditioning parameters:
    `dead_layer_um` (0.29 um stationary, 0.28 um rotating) and `bulk_retention`
    (0.35 for the previously irradiated 48.6 Ci stationary disc, 1.0 for the fresh
    270 Ci rotating disc) are calibrated effective surface-conditioning parameters
    fitted to IPR conditioning data (surface TiO2 oxide dead layer and prior D-for-T
    depletion), rather than zero-parameter ab-initio predictions.
    """
    stat_dead_um = 0.29
    stat_ret = 0.35
    rot_dead_um = 0.28
    rot_ret = 1.0
    stat_target = make_tit_target(
        tritium_ratio=1.5, thickness_um=2.5, dead_layer_um=stat_dead_um, bulk_retention=stat_ret
    )
    rot_target = make_tit_target(
        tritium_ratio=1.5, thickness_um=2.5, dead_layer_um=rot_dead_um, bulk_retention=rot_ret
    )

    fig15_rows = []
    for e_kev, exp_y in IPR_FIG15_STATIONARY_ENERGY:
        res = simulate_beam_target_mc(
            BeamSpec(energy_kev=e_kev, current_ma=0.75),
            stat_target,
            n_ions=n_ions,
            n_neutrons_export=2_000,
            seed=seed,
        )
        rel_err = (res.total_yield_n_s - exp_y) / exp_y
        fig15_rows.append(
            {"energy_kev": e_kev, "exp_n_s": exp_y, "mc_n_s": res.total_yield_n_s, "rel_err": rel_err}
        )

    fig16_rows = []
    for i_ma, exp_y in IPR_FIG16_STATIONARY_CURRENT:
        res = simulate_beam_target_mc(
            BeamSpec(energy_kev=200.0, current_ma=i_ma),
            stat_target,
            n_ions=n_ions,
            n_neutrons_export=2_000,
            seed=seed + 1,
        )
        rel_err = (res.total_yield_n_s - exp_y) / exp_y
        fig16_rows.append(
            {"current_ma": i_ma, "exp_n_s": exp_y, "mc_n_s": res.total_yield_n_s, "rel_err": rel_err}
        )

    fig19_rows = []
    for i_ma, pts in IPR_FIG19_ROTATING_ENERGY.items():
        for e_kev, exp_y in pts:
            res = simulate_beam_target_mc(
                BeamSpec(energy_kev=e_kev, current_ma=i_ma),
                rot_target,
                n_ions=n_ions,
                n_neutrons_export=2_000,
                seed=seed + 2,
            )
            rel_err = (res.total_yield_n_s - exp_y) / exp_y
            fig19_rows.append(
                {
                    "current_ma": i_ma,
                    "energy_kev": e_kev,
                    "exp_n_s": exp_y,
                    "mc_n_s": res.total_yield_n_s,
                    "rel_err": rel_err,
                }
            )

    fig20_rows = []
    for i_ma, exp_y in IPR_FIG20_ROTATING_CURRENT:
        res = simulate_beam_target_mc(
            BeamSpec(energy_kev=250.0, current_ma=i_ma),
            rot_target,
            n_ions=n_ions,
            n_neutrons_export=2_000,
            seed=seed + 3,
        )
        rel_err = (res.total_yield_n_s - exp_y) / exp_y
        fig20_rows.append(
            {"current_ma": i_ma, "exp_n_s": exp_y, "mc_n_s": res.total_yield_n_s, "rel_err": rel_err}
        )

    # Also compare pure D+ vs unseparated ECRIS (78.6% D+ / 16.4% D2+ / 5.0% D3+) at 250 keV, 8 mA
    pure_250 = simulate_beam_target_mc(
        BeamSpec(energy_kev=250.0, current_ma=8.0, species_current_fractions={"D+": 1.0}),
        rot_target,
        n_ions=n_ions,
        n_neutrons_export=4_000,
        seed=seed + 10,
    )
    mixed_250 = simulate_beam_target_mc(
        BeamSpec(energy_kev=250.0, current_ma=8.0, species_current_fractions=IPR_ECRIS_SPECIES),
        rot_target,
        n_ions=n_ions,
        n_neutrons_export=4_000,
        seed=seed + 11,
    )

    # Thermal & implantation lifetime comparison: rotating vs stationary at 250 keV, 8 mA
    rot_life = simulate_tit_implantation_kinetics(energy_kev=250.0, current_ma=8.0, rotating=True, duration_h=24.0)
    stat_life = simulate_tit_implantation_kinetics(energy_kev=250.0, current_ma=8.0, rotating=False, duration_h=1.0)

    def _mape(rows: List[Dict[str, float]]) -> float:
        return float(np.mean([abs(r["rel_err"]) for r in rows]))

    return {
        "calibration_parameters": {
            "stationary_dead_layer_um": stat_dead_um,
            "stationary_bulk_retention": stat_ret,
            "rotating_dead_layer_um": rot_dead_um,
            "rotating_bulk_retention": rot_ret,
            "benchmark_ion_species": {"D+": 1.0},
            "note": (
                "dead_layer_um and bulk_retention are calibrated effective surface-conditioning "
                "parameters fitted to IPR experimental target conditioning state (native TiO2 "
                "oxide layer and prior D-implantation depletion), not uncalibrated ab-initio values."
            ),
        },
        "fig15_stationary_energy": fig15_rows,
        "fig16_stationary_current": fig16_rows,
        "fig19_rotating_energy": fig19_rows,
        "fig20_rotating_current": fig20_rows,
        "mape": {
            "fig15": _mape(fig15_rows),
            "fig16": _mape(fig16_rows),
            "fig19": _mape(fig19_rows),
            "fig20": _mape(fig20_rows),
        },
        "species_separation_comparison": {
            "pure_d_plus_fractions": {"D+": 1.0},
            "unseparated_ecris_fractions": dict(IPR_ECRIS_SPECIES),
            "pure_d_plus_yield_n_s": pure_250.total_yield_n_s,
            "unseparated_ecris_yield_n_s": mixed_250.total_yield_n_s,
            "yield_penalty_fraction": 1.0 - mixed_250.total_yield_n_s / max(pure_250.total_yield_n_s, 1e-30),
            "pure_mean_en_forward_mev": pure_250.mean_en_forward_mev,
            "pure_mean_en_90_mev": pure_250.mean_en_90_mev,
            "pure_mean_en_backward_mev": pure_250.mean_en_backward_mev,
            "unseparated_mean_en_forward_mev": mixed_250.mean_en_forward_mev,
            "unseparated_mean_en_90_mev": mixed_250.mean_en_90_mev,
            "unseparated_mean_en_backward_mev": mixed_250.mean_en_backward_mev,
        },
        "lifetime_comparison_250keV_8mA": {
            "rotating_bulk_temp_c": rot_life.thermal.bulk_temp_c,
            "rotating_flash_temp_c": rot_life.thermal.flash_temp_c,
            "rotating_surface_temp_c": rot_life.thermal.surface_temp_c,
            "rotating_dwell_fraction": rot_life.thermal.dwell_fraction,
            "rotating_annulus_area_cm2": rot_life.thermal.irrad_area_m2 * 1e4,
            "rotating_orbit_avg_desorption_per_h": rot_life.thermal.desorption_rate_per_h,
            "rotating_half_life_h": rot_life.half_life_h,
            "rotating_regime": rot_life.thermal.regime,
            "rotating_final_dd_fraction": float(
                rot_life.dd_yield_n_s[-1] / max(rot_life.dt_yield_n_s[-1] + rot_life.dd_yield_n_s[-1], 1e-30)
            ),
            "stationary_spot_area_cm2": stat_life.thermal.irrad_area_m2 * 1e4,
            "stationary_surface_temp_c": stat_life.thermal.surface_temp_c,
            "stationary_half_life_h": stat_life.half_life_h,
            "stationary_regime": stat_life.thermal.regime,
        },
    }
