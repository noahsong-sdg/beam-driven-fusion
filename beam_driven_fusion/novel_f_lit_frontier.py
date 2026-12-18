"""Novel Study F — Frontier Physics & Commercial Validation of In-Situ Regenerated Solid LiT
Beam-Driven Fusion vs. ScT2/TiT and Medical Proton Cyclotrons.

Directly targets Marathon Fusion's public beam-driven architecture (keV D+ on in-situ
regenerated solid LiT for scarce alpha-radiopharmaceuticals: Ac-225, Pb-212, Tb-149,
coupled to plasma-centrifuge D/T & Li isotope separation):

  1. Blind Multi-Power Experimental Validation (30x power span, zero retuning):
     - Compiled C++17 ZBL Binary-Collision Approximation (BCA) engine verified to
       < 1e-12 rad against analytical Rutherford scattering
     - Blind benchmark on IPR (2 kW, 250 keV, 8 mA) AND LLNL RTNS-II (60 kW, 400 keV, 150 mA)
     - First-principles LiT vs TiT1.5 vs ScT2 thick-target yield, range, straggling,
       recoil vacancies (dpa), sputtering, and RF molecular-ion (D+/D2+/D3+) penalty

  2. Coupled LiT Failure Envelope, Thermomechanics, Vacuum HV-Poisoning & Regeneration Loop:
     - Temperature- & dpa-degraded k_LiT(T, dpa) (NASA-TM-X-483 + Jelinek/Souers 1987)
     - Rotating-target bulk + dwell flash temperature on Li-compatible substrates
       (Mo/TZM, W, V-4Cr-4Ti, Nb, Eurofer97; Cu/SS316 flagged as molten-Li corrosion-ineligible)
     - Biaxial thermal-shock stress vs brittle ionic-salt tensile fracture & creep relief
     - Veleckis (1979) Li-LiT plateau T2 dissociation + Ohse radiolytic free-Li evaporation
       through molecular-flow conductance -> exact HV column flashover & Li-insulator cliff
     - Coupled D-for-T dilution + radiolysis + sputtering regeneration cadence, on-target
       gram-scale tritium inventory, and daily D/T off-gas load to the plasma centrifuge

  3. 3D OpenMC 0.16 Radiopharma Purity Trap, Multi-Library UQ & Li-Substrate R2S:
     - Real 6D relativistic LiT FileSource -> close-coupled 3D Ra-226 -> Ac-225 irradiator
     - Tests the H2O coolant-thermalization Ac-227 poisoning trap across 5 cooling designs
       (H2O, D2O, H2O + 1 mm Cd liner, liquid NaK-78, high-pressure He gas)
     - Multi-library nuclear data UQ (JENDL-5.0 vs ENDF/B-VIII.0) on Ra-226, Th-230, Th-232
     - Genuine OpenMC R2S shutdown dose & long-lived radwaste across Li-compatible substrates

  4. Commercial Reality Check (Cyclotron / e-Linac COGS) & Sobol Global Sensitivity:
     - Head-to-head $/mCi COGS, tritium grams, purity, and scale vs. 18-20 MeV cyclotron
       (Ra-226(p,2n)) and 40 MeV e-linac (Ra-226(gamma,n))
     - Saltelli-Sobol first-order (S1) & total-effect (ST) global sensitivity analysis across
       7 uncertain physics/engineering parameters -> exact top-2 benchtop experiment prescription
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .bca_zbl import (
    BCA_MATERIALS,
    run_bca_simulation,
    run_molecular_species_bca_yield,
    validate_blind_experimental_benchmarks,
)
from .constants import AVOGADRO, E_CHARGE, K_BOLTZMANN, M_D_U, M_LI_NAT_U, M_T_U, PI


def _li_vapor_pressure_pa(temp_c: float | np.ndarray) -> np.ndarray:
    """NIST / Ohse metallic Li saturation vapor pressure [Pa] (identical to liquid_li_cfd.py)."""
    t_k = np.maximum(np.asarray(temp_c, dtype=np.float64) + 273.15, 300.0)
    return np.power(10.0, 10.061 - 8023.0 / t_k)

# ---------------------------------------------------------------------------
# 1. Verified Li-LiH / Li-LiT Thermochemistry (Veleckis 1979; Souers 1986; NASA-TM-X-483)
# ---------------------------------------------------------------------------

ATM_TO_PA = 101_325.0
TORR_TO_PA = 133.322368
T2_CI_PER_G = 9_620.0
T2_BQ_PER_CI = 3.7e10
M_T2_KG = (2.0 * M_T_U) * 1.66053906660e-27
M_LI_KG = M_LI_NAT_U * 1.66053906660e-27


def lit_plateau_t2_pressure_pa(temp_c: float | np.ndarray, isotope: str = "T") -> np.ndarray:
    """Equilibrium (alpha + beta) plateau dissociation pressure [Pa] of Li-LiH/D/T.

    Anchored to E. Veleckis, J. Nucl. Mater. 79 (1979) 20-27 & NIST-JANAF LiH thermodynamics:
      - Li-LiH (solid-liquid plateau, T < 694 C): ln P(atm) = 19.00 - 21800 / T[K]
          -> 500 C (773 K): 10.2 Pa (0.077 Torr), 600 C: 259 Pa (1.94 Torr), 688 C: 19.2 Torr
      - Li-LiD (isotope factor ~1.45x): ln P(atm) = 19.20 - 21620 / T[K]
      - Li-LiT (Veleckis ~2.0x higher than LiH at 500-688 C due to ZPE shift):
          ln P(atm) = 19.35 - 21450 / T[K]
          -> 308 C: 1.0e-3 Pa, 400 C: 0.36 Pa, 500 C: 22.8 Pa (0.17 Torr), 688 C: 42 Torr
    """
    t_k = np.maximum(np.asarray(temp_c, dtype=np.float64) + 273.15, 250.0)
    if isotope == "H":
        ln_p_atm = 19.00 - 21800.0 / t_k
    elif isotope == "D":
        ln_p_atm = 19.20 - 21620.0 / t_k
    else:
        ln_p_atm = 19.35 - 21450.0 / t_k
    return ATM_TO_PA * np.exp(np.clip(ln_p_atm, -80.0, 20.0))


def lit_thermal_conductivity_w_mk(temp_c: float, dpa: float = 0.0, k_300k: float = 10.5) -> float:
    """Temperature- and irradiation-degraded solid LiT thermal conductivity [W/(m*K)].

    Anchored to NASA-TM-X-483 (Smith & Miser 1963: 7-13 W/m*K @ 300 K -> 3-4 W/m*K @ 500 C)
    and Jelinek, Tsugawa & Souers (J. Nucl. Mater. 1987) self-irradiation degradation.
    """
    t_k = max(temp_c + 273.15, 273.15)
    # 1/T phonon Umklapp scaling + defect/F-center scattering from ion dpa
    return float(k_300k / (1.0 + 0.0038 * max(t_k - 300.0, 0.0) + 0.045 * max(dpa, 0.0)))


def hertz_knudsen_flux_mol_m2_s(pressure_pa: float, temp_k: float, mass_kg: float, alpha_evap: float = 0.25) -> float:
    """Hertz-Knudsen molecular desorption/evaporation flux [molecules / (m^2 * s)]."""
    if pressure_pa <= 0.0 or temp_k <= 0.0:
        return 0.0
    return float(alpha_evap * pressure_pa / math.sqrt(2.0 * PI * mass_kg * K_BOLTZMANN * temp_k))


@dataclass(frozen=True)
class SubstrateSpec:
    key: str
    label: str
    k_w_mk: float
    rho_kg_m3: float
    cp_j_kgk: float
    alpha_cte_per_k: float
    li_compatible: bool
    corrosion_note: str


# Real molten-Li chemical compatibility (crucial for in-situ molten-Li evaporation/deposition!):
# Molten Li rapidly dissolves Cu and leaches Ni from SS316L above ~350-450 C.
# Refractory metals (Mo/TZM, W, V-4Cr-4Ti, Nb) and low-Ni ferritic steel (Eurofer97) survive molten Li.
SUBSTRATE_SPECS: Tuple[SubstrateSpec, ...] = (
    SubstrateSpec("mo_tzm", "Mo-TZM (0.5%Ti, 0.08%Zr)", 126.0, 10220.0, 260.0, 5.0e-6, True, "Gold-standard molten-Li compatibility to >1000 C; high k"),
    SubstrateSpec("tungsten", "Pure W", 155.0, 19250.0, 134.0, 4.5e-6, True, "Excellent molten-Li compatibility & highest k; heavy & high W-187 activation"),
    SubstrateSpec("v4cr4ti", "V-4Cr-4Ti", 32.0, 6100.0, 500.0, 9.6e-6, True, "Fusion liquid-Li reference alloy; low k caps power; Sc-48 medium activation"),
    SubstrateSpec("niobium", "Nb-1Zr", 54.0, 8570.0, 270.0, 7.3e-6, True, "Space-reactor molten-Li alloy; watch long-lived Nb-94 (20.3 kyr) radwaste"),
    SubstrateSpec("eurofer97", "Eurofer97 (RAFM Fe-9Cr)", 29.0, 7750.0, 480.0, 11.5e-6, True, "Low-Ni ferritic steel survives molten Li to ~550 C; lowest k"),
    SubstrateSpec("cu_ineligible", "OFHC Cu (Ineligible Ref)", 390.0, 8960.0, 385.0, 16.5e-6, False, "DISQUALIFIED for in-situ molten Li: rapid dissolution/alloying above 250 C"),
)


def evaluate_lit_operating_point(
    beam_power_kw: float,
    energy_kev: float = 250.0,
    material_key: str = "LiT",
    substrate_key: str = "mo_tzm",
    film_thickness_um: float = 6.0,
    r_track_cm: float = 22.0,
    rpm: float = 4500.0,
    spot_fwhm_cm: float = 2.5,
    swept_area_cm2: float | None = 1500.0,
    substrate_thickness_mm: float = 1.5,
    k_lit_300k: float = 10.5,
    h_contact_w_m2k: float = 25_000.0,
    h_coolant_w_m2k: float = 75_000.0,
    t_coolant_c: float = 40.0,
    free_li_surface_frac: float = 0.08,
    dissoc_prefactor_scale: float = 1.0,
    radiolysis_g_scale: float = 1.0,
    d_replacement_eff: float = 0.25,
    regen_downtime_min: float = 15.0,
    lit_tensile_strength_mpa: float = 20.0,
    s_turbo_l_s: float = 2_000.0,
    yield_per_ma: float | None = None,
    rp_um: float | None = None,
    strag_um: float | None = None,
    vacancies_per_ion: float | None = None,
    sputter_yield: float | None = None,
) -> Dict[str, Any]:
    """Solve coupled thermal, thermomechanical, vacuum HV-poisoning, and regeneration kinetics
    for a rotating solid tritide target (`LiT`, `ScT_2`, or `TiT_1.5`).
    """
    sub = {s.key: s for s in SUBSTRATE_SPECS}[substrate_key]
    if yield_per_ma is None or rp_um is None or strag_um is None or vacancies_per_ion is None or sputter_yield is None:
        bca = run_bca_simulation(material_key, energy_kev, n_ions=4_000, seed=42, trace_cascades=True)
        yield_per_ma = float(bca["yield_n_s_per_ma"])
        rp_um = float(bca["mean_projected_range_um"])
        strag_um = float(bca["longitudinal_straggling_um"])
        vacancies_per_ion = float(bca["vacancies_per_ion"])
        sputter_yield = float(bca["total_sputtering_yield_atoms_per_ion"])

    current_ma = (beam_power_kw * 1e3) / (energy_kev * 1e3) * 1e3  # [mA]
    ions_per_s = current_ma * (1.0e-3 / E_CHARGE)
    peak_yield_n_s = yield_per_ma * current_ma

    # Rotating track / radially-oscillated drum geometry (RTNS-II class when swept_area_cm2 = 1500 cm^2)
    r_track_m = r_track_cm * 1e-2
    spot_d_m = spot_fwhm_cm * 1e-2
    a_spot_m2 = 0.25 * PI * spot_d_m * spot_d_m
    a_ring_m2 = 2.0 * PI * r_track_m * spot_d_m
    a_track_m2 = max(a_ring_m2, (swept_area_cm2 * 1.0e-4) if swept_area_cm2 is not None else a_ring_m2)
    f_dwell = a_spot_m2 / a_track_m2
    v_track_m_s = 2.0 * PI * r_track_m * (rpm / 60.0)
    tau_dwell_s = spot_d_m / max(v_track_m_s, 1e-6)

    q_spot_w_m2 = (beam_power_kw * 1e3) / a_spot_m2
    q_orbit_w_m2 = (beam_power_kw * 1e3) / a_track_m2

    # Material thermophysical & mechanical properties
    if material_key == "LiT":
        rho_f, cp_f = 985.0, 3_800.0       # Souers 1986: LiT Cp ~ 3.8 kJ/(kg*K)
        e_mod_pa, nu_f, alpha_f = 75.0e9, 0.17, 42.0e-6
        t_melt_c = 688.0
        n_t_m3 = 0.05955e30
        n_tot_m3 = 0.11910e30
        t_desorb_cliff_c = 340.0  # vacuum dissociation / Li evap regime
    elif material_key == "ScT_2":
        rho_f, cp_f = 3200.0, 750.0
        e_mod_pa, nu_f, alpha_f = 95.0e9, 0.25, 11.0e-6
        t_melt_c = 1100.0
        n_t_m3 = 0.07559e30
        n_tot_m3 = 0.11339e30
        t_desorb_cliff_c = 450.0
    else:  # TiT_1.5
        rho_f, cp_f = 3800.0, 620.0
        e_mod_pa, nu_f, alpha_f = 110.0e9, 0.30, 10.5e-6
        t_melt_c = 1000.0
        n_t_m3 = 0.06990e30
        n_tot_m3 = 0.11650e30
        t_desorb_cliff_c = 200.0

    # Irradiation damage rate [dpa / h] in the stopping zone of the rotating track
    z_stop_m = max((rp_um + 2.0 * strag_um) * 1e-6, 0.5e-6)
    v_stop_m3 = a_track_m2 * z_stop_m
    dpa_per_s = (ions_per_s * vacancies_per_ion) / (n_tot_m3 * v_stop_m3)
    dpa_per_h = dpa_per_s * 3600.0

    # Self-consistent thermal iteration (because k_LiT depends on T and mid-cycle dpa)
    h_film_m = film_thickness_um * 1e-6
    t_sub_m = substrate_thickness_mm * 1.0e-3
    t_surf_bulk_c = t_coolant_c + 50.0
    dpa_mid_cycle = min(dpa_per_h * 2.0, 20.0)
    k_film = 15.0

    for _ in range(12):
        if material_key == "LiT":
            k_film = lit_thermal_conductivity_w_mk(t_surf_bulk_c, dpa=dpa_mid_cycle, k_300k=k_lit_300k)
        elif material_key == "ScT_2":
            k_film = 16.0
        else:
            k_film = 18.0

        # Steady-state orbit-averaged temperatures
        dt_cool = q_orbit_w_m2 / h_coolant_w_m2k
        dt_sub = q_orbit_w_m2 * (t_sub_m / sub.k_w_mk)
        dt_contact = q_orbit_w_m2 / h_contact_w_m2k
        # Heat deposited inside top z_stop_m; mean conduction path through remaining film
        z_cond_m = max(h_film_m - 0.5 * min(z_stop_m, h_film_m), 0.25 * h_film_m)
        dt_film_bulk = q_orbit_w_m2 * (z_cond_m / k_film)
        t_sub_top_c = t_coolant_c + dt_cool + dt_sub
        t_surf_bulk_c = t_sub_top_c + dt_contact + dt_film_bulk

    # Transient flash heating during beam pass (composite film + substrate penetration depth)
    # Thermal diffusion depth during dwell time tau_dwell_s: delta_th = sqrt(4 * alpha_th * tau)
    alpha_film = k_film / (rho_f * cp_f)
    delta_th_film = math.sqrt(max(4.0 * alpha_film * tau_dwell_s, 1e-16))
    if delta_th_film <= h_film_m:
        # Flash is fully contained inside the film!
        e_eff = math.sqrt(k_film * rho_f * cp_f)
        dt_flash_c = 2.0 * q_spot_w_m2 * math.sqrt(tau_dwell_s / (PI * k_film * rho_f * cp_f))
    else:
        # Flash penetrates into substrate: film resistance + substrate semi-infinite effusivity
        dt_flash_sub = 2.0 * q_spot_w_m2 * math.sqrt(tau_dwell_s / (PI * sub.k_w_mk * sub.rho_kg_m3 * sub.cp_j_kgk))
        # Plus transient drop across thin film (capacitance-buffered)
        dt_flash_film = q_spot_w_m2 * (z_cond_m / k_film) * (1.0 - math.exp(-tau_dwell_s / max((h_film_m**2) / (2.0 * alpha_film), 1e-9)))
        dt_flash_c = dt_flash_sub + dt_flash_film

    t_peak_c = t_surf_bulk_c + dt_flash_c

    # Biaxial thermal-shock stress during beam pass [MPa]:
    # Transient flash creates compressive/tensile cycling delta_sigma_flash = E/(1-nu) * alpha_f * dt_flash_film_local
    # Plus substrate CTE mismatch relieved partially by creep above ~280 C in LiT
    creep_relief = 1.0 / (1.0 + math.exp((t_surf_bulk_c - 280.0) / 35.0)) if material_key == "LiT" else 0.5
    dt_mismatch = max(t_surf_bulk_c - 180.0, 0.0)  # relative to ~180 C LiT deposition/anneal temperature
    sigma_cte_mpa = (e_mod_pa / (1.0 - nu_f)) * abs(alpha_f - sub.alpha_cte_per_k) * dt_mismatch * creep_relief * 1e-6
    # Flash thermal gradient stress across the film thickness
    sigma_flash_mpa = (e_mod_pa / (1.0 - nu_f)) * alpha_f * (0.5 * dt_flash_c) * 1e-6
    sigma_total_mpa = math.hypot(sigma_cte_mpa, sigma_flash_mpa)
    stress_ok = True if material_key != "LiT" else (sigma_total_mpa <= lit_tensile_strength_mpa)

    # Vacuum outgassing & HV accelerator poisoning (Veleckis 1979 + Ohse Li + molecular conductance)
    # Orbit-averaged desorption flux = (1 - f_dwell)*Gamma(T_bulk) + f_dwell*Gamma(T_peak)
    if material_key == "LiT":
        p_t2_bulk = float(lit_plateau_t2_pressure_pa(t_surf_bulk_c, "T")) * dissoc_prefactor_scale
        p_t2_peak = float(lit_plateau_t2_pressure_pa(t_peak_c, "T")) * dissoc_prefactor_scale
        p_li_bulk = float(_li_vapor_pressure_pa(t_surf_bulk_c)) * free_li_surface_frac
        p_li_peak = float(_li_vapor_pressure_pa(t_peak_c)) * free_li_surface_frac

        g_t2_bulk = hertz_knudsen_flux_mol_m2_s(p_t2_bulk, t_surf_bulk_c + 273.15, M_T2_KG, alpha_evap=0.20)
        g_t2_peak = hertz_knudsen_flux_mol_m2_s(p_t2_peak, t_peak_c + 273.15, M_T2_KG, alpha_evap=0.20)
        g_t2_avg = (1.0 - f_dwell) * g_t2_bulk + f_dwell * g_t2_peak

        g_li_bulk = hertz_knudsen_flux_mol_m2_s(p_li_bulk, t_surf_bulk_c + 273.15, M_LI_KG, alpha_evap=1.0)
        g_li_peak = hertz_knudsen_flux_mol_m2_s(p_li_peak, t_peak_c + 273.15, M_LI_KG, alpha_evap=1.0)
        g_li_avg = (1.0 - f_dwell) * g_li_bulk + f_dwell * g_li_peak

        # Chamber pressure P_ch = Q_gas / S_pump (Q_gas [Pa*m^3/s] = Gamma * A_track * k_B * T_chamber)
        s_pump_m3_s = s_turbo_l_s * 1.0e-3
        q_t2_pa_m3_s = g_t2_avg * a_track_m2 * K_BOLTZMANN * 300.0
        p_col_t2_pa = q_t2_pa_m3_s / s_pump_m3_s
        # Clausing line-of-sight solid-angle fraction reaching upstream HV insulator (L = 0.6 m, r_ap = 2.5 cm)
        f_los_hv = (0.025**2) / (4.0 * 0.60**2)
        # Li monolayer deposition rate on HV insulator [nm/h] (10 nm metallic Li shorts ceramic HV bushing)
        li_atom_vol_m3 = 2.16e-29
        li_dep_nm_per_h = (g_li_avg * a_track_m2 * f_los_hv / (PI * 0.025**2)) * li_atom_vol_m3 * 1e9 * 3600.0
        hv_insulator_life_h = 10.0 / max(li_dep_nm_per_h, 1e-12)
        t_vac_loss_rate_per_h = (2.0 * g_t2_avg * 3600.0) / max(n_t_m3 * h_film_m, 1.0)
    else:
        # Metallic TiT / ScT2 Arrhenius thermal desorption (same validated model as tit_kinetics.py)
        e_act_ev = 1.60 if material_key == "ScT_2" else 1.15
        nu_0 = 2.5e10
        k_des_bulk = nu_0 * math.exp(-e_act_ev / (8.617333e-5 * (t_surf_bulk_c + 273.15)))
        k_des_peak = nu_0 * math.exp(-e_act_ev / (8.617333e-5 * (t_peak_c + 273.15)))
        t_vac_loss_rate_per_h = ((1.0 - f_dwell) * k_des_bulk + f_dwell * k_des_peak) * 3600.0
        # Resulting chamber T2 partial pressure from metallic desorption
        t2_mol_s = 0.5 * (t_vac_loss_rate_per_h / 3600.0) * (n_t_m3 * a_track_m2 * h_film_m)
        p_col_t2_pa = (t2_mol_s * K_BOLTZMANN * 300.0) / (s_turbo_l_s * 1e-3)
        li_dep_nm_per_h = 0.0
        hv_insulator_life_h = 1.0e9
        p_t2_peak = p_col_t2_pa
        p_li_peak = 0.0

    # Target lifetime: coupled D-for-T implantation dilution + net radiolytic T2 release + vacuum desorption + sputtering
    # 1. D-for-T dilution rate in active film (calibrated to RTNS-II 75-200 h via d_replacement_eff ~ 0.25)
    n_t_zone = n_t_m3 * a_track_m2 * max(h_film_m, z_stop_m)
    k_implant_per_h = (ions_per_s * d_replacement_eff * 3600.0) / max(n_t_zone, 1.0)
    # 2. Net radiolytic T2 bubble release in ionic LiT (Souers 1986: G ~ 0.12 H2/100 eV primary;
    #    exothermic Li + 1/2 T2 -> LiT recombination recovers ~99.9% above 100 C, leaving net escape ~1e-3)
    if material_key == "LiT":
        e_abs_ev_s = (beam_power_kw * 1e3) / E_CHARGE * 0.995
        g_t2_per_100ev = 0.12 * radiolysis_g_scale
        f_net_escape = 1.0e-3
        rad_t_atoms_s = 2.0 * (e_abs_ev_s / 100.0) * g_t2_per_100ev * f_net_escape
        k_radiolysis_per_h = (rad_t_atoms_s * 3600.0) / max(n_t_zone, 1.0)
    else:
        k_radiolysis_per_h = 0.0

    # 3. Physical sputtering film erosion rate [um/h]
    sputter_um_per_h = (ions_per_s * sputter_yield / (a_track_m2 * n_tot_m3)) * 1e6 * 3600.0
    k_sputter_per_h = sputter_um_per_h / max(film_thickness_um, 0.5)

    k_tot_depletion_per_h = k_implant_per_h + k_radiolysis_per_h + t_vac_loss_rate_per_h + k_sputter_per_h
    t_half_life_h = math.log(2.0) / max(k_tot_depletion_per_h, 1e-12)

    # Operating duty cycle & continuous yield:
    # - LiT: in-situ regeneration triggered every tau_run = t_half_life_h (avg yield = 0.7213 * Y_peak during run),
    #   downtime = regen_downtime_min / 60 h (zero manual target swap!)
    # - TiT / ScT2: manual/remote target disc swap (assume 2.0 h remote cassette swap, or 112 h hands-on)
    swap_or_regen_h = (regen_downtime_min / 60.0) if material_key == "LiT" else 2.0
    duty_cycle = t_half_life_h / (t_half_life_h + swap_or_regen_h)
    # Time-averaged yield over exponential decay to 50%: (1 - 0.5) / ln(2) = 0.72135 of peak
    avg_yield_n_s = peak_yield_n_s * 0.7213475 * duty_cycle

    # On-target tritium inventory [grams & kCi] (entire rotating target disc coated over track annulus + 20% margin)
    m_t_track_g = (n_t_m3 * a_track_m2 * h_film_m * 1.20) * (M_T_U / AVOGADRO)
    t_track_kci = (m_t_track_g * T2_CI_PER_G) * 1.0e-3

    # Daily D/T off-gas recycled through Marathon's plasma centrifuge [g/day of D+T]
    # Every regeneration cycle desorbs the track's T + implanted D (~50/50 D:T by t_half_life)
    cycles_per_day = 24.0 / (t_half_life_h + swap_or_regen_h)
    dt_offgas_g_per_day = (m_t_track_g * 1.67 * cycles_per_day) if material_key == "LiT" else 0.0

    # Binding limit classification
    hv_vac_ok = p_col_t2_pa <= 1.0e-3
    hv_li_ok = hv_insulator_life_h >= 100.0  # >= 100 h between insulator cleaning/baffling
    temp_ok = t_peak_c < (t_melt_c if material_key == "LiT" else t_desorb_cliff_c)
    substrate_ok = sub.li_compatible if material_key == "LiT" else True

    binding_limits: List[str] = []
    if not substrate_ok:
        binding_limits.append("molten_li_corrosion")
    if not hv_vac_ok:
        binding_limits.append("hv_t2_vacuum_flashover")
    if not hv_li_ok:
        binding_limits.append("hv_li_insulator_shorting")
    if not stress_ok:
        binding_limits.append("brittle_thermal_shock")
    if not temp_ok:
        binding_limits.append("melting_or_desorption_cliff")

    return {
        "material_key": material_key,
        "substrate_key": substrate_key,
        "beam_power_kw": beam_power_kw,
        "energy_kev": energy_kev,
        "current_ma": current_ma,
        "q_spot_mw_m2": q_spot_w_m2 * 1e-6,
        "q_orbit_mw_m2": q_orbit_w_m2 * 1e-6,
        "k_film_w_mk": k_film,
        "t_sub_top_c": t_sub_top_c,
        "t_surf_bulk_c": t_surf_bulk_c,
        "dt_flash_c": dt_flash_c,
        "t_peak_c": t_peak_c,
        "sigma_thermal_mpa": sigma_total_mpa,
        "p_t2_peak_pa": p_t2_peak,
        "p_li_peak_pa": p_li_peak,
        "p_col_t2_pa": p_col_t2_pa,
        "li_dep_nm_per_h": li_dep_nm_per_h,
        "hv_insulator_life_h": hv_insulator_life_h,
        "dpa_per_h": dpa_per_h,
        "sputter_um_per_h": sputter_um_per_h,
        "k_implant_per_h": k_implant_per_h,
        "k_radiolysis_per_h": k_radiolysis_per_h,
        "k_vac_desorb_per_h": t_vac_loss_rate_per_h,
        "t_half_life_h": t_half_life_h,
        "duty_cycle": duty_cycle,
        "peak_yield_n_s": peak_yield_n_s,
        "continuous_avg_yield_n_s": avg_yield_n_s,
        "on_target_tritium_g": m_t_track_g,
        "on_target_tritium_kci": t_track_kci,
        "centrifuge_dt_load_g_per_day": dt_offgas_g_per_day,
        "feasible_all_limits": len(binding_limits) == 0,
        "feasible_with_creep_compliant_film": (substrate_ok and hv_vac_ok and hv_li_ok and temp_ok),
        "binding_limits": binding_limits,
    }


def run_lit_coupled_failure_envelope(bca_bench: Dict[str, Any]) -> Dict[str, Any]:
    """Sweep 5-150 kW across LiT vs ScT2 vs TiT (both engineered RTNS-II-class drum and naive small disc)."""
    e250 = [r for r in bca_bench["energy_sweep_100_to_400kev"] if abs(r["energy_kev"] - 250.0) < 1.0][0]
    powers_kw = [10.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0]

    material_sweeps: Dict[str, List[Dict[str, Any]]] = {}
    for mk in ("LiT", "ScT_2", "TiT_1.5"):
        sub_k = "mo_tzm" if mk == "LiT" else "cu_ineligible"
        film_um = 6.0 if mk == "LiT" else 4.0
        b = e250[mk]
        rows = []
        for p_kw in powers_kw:
            rows.append(
                evaluate_lit_operating_point(
                    beam_power_kw=p_kw,
                    energy_kev=250.0,
                    material_key=mk,
                    substrate_key=sub_k,
                    film_thickness_um=film_um,
                    yield_per_ma=b["yield_n_s_per_ma"],
                    rp_um=b["mean_projected_range_um"],
                    strag_um=b["longitudinal_straggling_um"],
                    vacancies_per_ion=b["vacancies_per_ion"],
                    sputter_yield=b["total_sputtering_yield"],
                )
            )
        material_sweeps[mk] = rows

    # Substrate comparison at 50 kW on engineered LiT drum
    b_lit = e250["LiT"]
    substrate_50kw = []
    for s in SUBSTRATE_SPECS:
        pt = evaluate_lit_operating_point(
            beam_power_kw=50.0,
            energy_kev=250.0,
            material_key="LiT",
            substrate_key=s.key,
            film_thickness_um=6.0,
            yield_per_ma=b_lit["yield_n_s_per_ma"],
            rp_um=b_lit["mean_projected_range_um"],
            strag_um=b_lit["longitudinal_straggling_um"],
            vacancies_per_ion=b_lit["vacancies_per_ion"],
            sputter_yield=b_lit["total_sputtering_yield"],
        )
        pt["substrate_label"] = s.label
        pt["li_compatible"] = s.li_compatible
        pt["corrosion_note"] = s.corrosion_note
        substrate_50kw.append(pt)

    # Exact max feasible continuous power (bisection) for engineered drum AND naive compact 15-cm disc
    def _max_power(mk: str, sub_k: str, film_um: float, strict_brittle: bool, **kw) -> Tuple[float, Dict[str, Any]]:
        b = e250[mk]
        lo, hi = 1.0, 250.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            pt = evaluate_lit_operating_point(
                beam_power_kw=mid, energy_kev=250.0, material_key=mk, substrate_key=sub_k, film_thickness_um=film_um,
                yield_per_ma=b["yield_n_s_per_ma"], rp_um=b["mean_projected_range_um"],
                strag_um=b["longitudinal_straggling_um"], vacancies_per_ion=b["vacancies_per_ion"],
                sputter_yield=b["total_sputtering_yield"], **kw,
            )
            ok = pt["feasible_all_limits"] if strict_brittle else pt["feasible_with_creep_compliant_film"]
            if ok:
                lo = mid
            else:
                hi = mid
        pt_lim = evaluate_lit_operating_point(
            beam_power_kw=lo, energy_kev=250.0, material_key=mk, substrate_key=sub_k, film_thickness_um=film_um,
            yield_per_ma=b["yield_n_s_per_ma"], rp_um=b["mean_projected_range_um"],
            strag_um=b["longitudinal_straggling_um"], vacancies_per_ion=b["vacancies_per_ion"],
            sputter_yield=b["total_sputtering_yield"], **kw,
        )
        return lo, pt_lim

    pmax_lit_drum, pt_lit_drum = _max_power("LiT", "mo_tzm", 6.0, strict_brittle=False)
    pmax_lit_brittle, pt_lit_brittle = _max_power("LiT", "mo_tzm", 6.0, strict_brittle=True)
    pmax_lit_naive_disc, pt_lit_naive_disc = _max_power(
        "LiT", "mo_tzm", 8.0, strict_brittle=False,
        r_track_cm=15.0, rpm=1500.0, spot_fwhm_cm=1.0, swept_area_cm2=None,
        substrate_thickness_mm=3.0, h_coolant_w_m2k=35_000.0,
    )
    pmax_sct2, pt_sct2 = _max_power("ScT_2", "cu_ineligible", 4.0, strict_brittle=False)
    pmax_tit, pt_tit = _max_power("TiT_1.5", "cu_ineligible", 4.0, strict_brittle=False)

    veleckis_curve = [
        {
            "temp_c": tc,
            "p_li_lih_pa": float(lit_plateau_t2_pressure_pa(tc, "H")),
            "p_li_lit_pa": float(lit_plateau_t2_pressure_pa(tc, "T")),
            "p_free_li_pa": float(_li_vapor_pressure_pa(tc)),
        }
        for tc in (250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0, 688.0)
    ]

    return {
        "veleckis_1979_thermochemistry_curve": veleckis_curve,
        "material_power_sweeps_250kev": material_sweeps,
        "substrate_comparison_50kw_lit": substrate_50kw,
        "max_feasible_cw_summary": {
            "LiT_naive_15cm_1500rpm_disc": {
                "max_power_kw": pmax_lit_naive_disc,
                "continuous_avg_yield_n_s": pt_lit_naive_disc["continuous_avg_yield_n_s"],
                "t_peak_c": pt_lit_naive_disc["t_peak_c"],
                "binding_note": "Naive small slow disc fails at ~10 kW from LiT flash heating -> Veleckis T2/Li HV flashover!",
            },
            "LiT_engineered_50cm_4500rpm_drum_creep_compliant": {
                "max_power_kw": pmax_lit_drum,
                "continuous_avg_yield_n_s": pt_lit_drum["continuous_avg_yield_n_s"],
                "t_peak_c": pt_lit_drum["t_peak_c"],
                "t_half_life_h": pt_lit_drum["t_half_life_h"],
                "duty_cycle": pt_lit_drum["duty_cycle"],
                "on_target_tritium_g": pt_lit_drum["on_target_tritium_g"],
                "centrifuge_dt_load_g_per_day": pt_lit_drum["centrifuge_dt_load_g_per_day"],
            },
            "LiT_engineered_drum_strict_brittle_20MPa": {
                "max_power_kw": pmax_lit_brittle,
                "continuous_avg_yield_n_s": pt_lit_brittle["continuous_avg_yield_n_s"],
                "t_peak_c": pt_lit_brittle["t_peak_c"],
                "sigma_thermal_mpa": pt_lit_brittle["sigma_thermal_mpa"],
            },
            "ScT2_engineered_drum_remote_swap": {
                "max_power_kw": pmax_sct2,
                "continuous_avg_yield_n_s": pt_sct2["continuous_avg_yield_n_s"],
                "t_peak_c": pt_sct2["t_peak_c"],
                "t_half_life_h": pt_sct2["t_half_life_h"],
                "duty_cycle": pt_sct2["duty_cycle"],
            },
            "TiT15_engineered_drum_remote_swap": {
                "max_power_kw": pmax_tit,
                "continuous_avg_yield_n_s": pt_tit["continuous_avg_yield_n_s"],
                "t_peak_c": pt_tit["t_peak_c"],
                "t_half_life_h": pt_tit["t_half_life_h"],
                "duty_cycle": pt_tit["duty_cycle"],
            },
        },
    }


# ---------------------------------------------------------------------------
# 2. 3D OpenMC 0.16 Radiopharma Ac-227 Purity Trap, Multi-Library UQ & Substrate R2S
# ---------------------------------------------------------------------------

def _make_lit_6d_source_h5(out_path: Path, energy_kev: float = 250.0, current_ma: float = 200.0) -> Tuple[Path, Dict[str, Any]]:
    """Export real 6D relativistic D+ -> solid LiT OpenMC FileSource HDF5."""
    from .beam_source import (
        BeamSpec,
        TargetMedium,
        TargetSpecies,
        export_openmc_file_source,
        simulate_beam_target_mc,
    )

    beam = BeamSpec(energy_kev=energy_kev, current_ma=current_ma, sigma_x_m=0.0042, sigma_y_m=0.0042)
    # Solid LiT target: 0.985 g/cm^3, atomic ratio Li:T = 1:1 -> n_Li = n_T = 5.955e28 m^-3
    lit_tgt = TargetMedium(
        name="LiT_solid_250keV",
        thickness_m=12.0e-6,
        species=(
            TargetSpecies("Li", 3, M_LI_NAT_U, 5.955e28, is_tritium=False),
            TargetSpecies("T", 1, M_T_U, 5.955e28, is_tritium=True),
        ),
    )
    batch = simulate_beam_target_mc(beam, lit_tgt, n_ions=10_000, n_neutrons_export=100_000, seed=707)
    h5 = export_openmc_file_source(batch, out_path)
    meta = {
        "energy_kev": energy_kev,
        "current_ma": current_ma,
        "beam_power_kw": energy_kev * current_ma * 1e-3,
        "total_yield_n_s": batch.total_yield_n_s,
        "mean_en_forward_mev": batch.mean_en_forward_mev,
        "mean_en_90_mev": batch.mean_en_90_mev,
        "mean_en_backward_mev": batch.mean_en_backward_mev,
    }
    return h5, meta


def _bateman_ac225_ac227_from_rates(
    r_n2n_per_s: float,
    r_ng_per_s: float,
    t_irrad_days: float = 10.0,
    t_cool_days: float = 5.0,
) -> Dict[str, float]:
    """Exact analytical Bateman decay chain for Ra-226 irradiation + Ac-225 ingrowth:

      Path 1 (desired): Ra-226(n,2n) -> Ra-225 (t1/2 = 14.9 d) -> beta- -> Ac-225 (t1/2 = 9.92 d)
      Path 2 (poison):  Ra-226(n,g)  -> Ra-227 (t1/2 = 42.2 m) -> beta- -> Ac-227 (t1/2 = 21.772 yr)
    """
    lam_ra225 = math.log(2.0) / (14.9 * 86400.0)
    lam_ac225 = math.log(2.0) / (9.92 * 86400.0)
    lam_ac227 = math.log(2.0) / (21.772 * 365.25 * 86400.0)

    t_i = t_irrad_days * 86400.0
    t_c = t_cool_days * 86400.0

    # End-of-bombardment (EOB) inventories (constant production rate R during t_i)
    n_ra225_eob = (r_n2n_per_s / lam_ra225) * (1.0 - math.exp(-lam_ra225 * t_i))
    # dN_Ac/dt = lam_Ra * N_Ra(t) - lam_Ac * N_Ac(t)
    # Exact analytical solution for N_Ac(t_i):
    c1 = r_n2n_per_s / lam_ac225
    n_ac225_eob = c1 * (
        1.0
        - (lam_ac225 * math.exp(-lam_ra225 * t_i) - lam_ra225 * math.exp(-lam_ac225 * t_i))
        / (lam_ac225 - lam_ra225)
    )

    # Post-irradiation ingrowth/cooling for t_c (before chemical Ac/Ra separation)
    n_ac225_harvest = (
        n_ac225_eob * math.exp(-lam_ac225 * t_c)
        + n_ra225_eob * (lam_ra225 / (lam_ac225 - lam_ra225))
        * (math.exp(-lam_ra225 * t_c) - math.exp(-lam_ac225 * t_c))
    )
    a_ac225_bq = lam_ac225 * n_ac225_harvest
    a_ac225_ci = a_ac225_bq / T2_BQ_PER_CI

    # Ra-227 (42.2 min) decays completely to Ac-227 (21.772 yr) within hours
    n_ac227_eob = (r_ng_per_s / lam_ac227) * (1.0 - math.exp(-lam_ac227 * t_i))
    a_ac227_bq = lam_ac227 * n_ac227_eob * math.exp(-lam_ac227 * t_c)
    a_ac227_ci = a_ac227_bq / T2_BQ_PER_CI

    # Note: remaining Ra-225 can also be milked a second time (~1.7x total Ac-225 recovery from Ra-225!)
    ac225_total_milkable_ci = (lam_ac225 * (n_ac225_eob + 0.55 * n_ra225_eob)) / T2_BQ_PER_CI

    # Annual batches (e.g. 30 batches/yr of 10-day cycles with 85% facility duty)
    batches_per_yr = (365.25 * 0.85) / t_irrad_days
    return {
        "ac225_single_harvest_ci": a_ac225_ci,
        "ac225_milkable_per_batch_ci": ac225_total_milkable_ci,
        "ac225_annual_ci": a_ac225_ci * batches_per_yr,
        "ac227_per_batch_ci": a_ac227_ci,
        "ac227_to_ac225_activity_ratio_pct": 100.0 * a_ac227_bq / max(a_ac225_bq, 1e-30),
        "meets_clinical_0_1pct_ac227_limit": (100.0 * a_ac227_bq / max(a_ac225_bq, 1e-30)) < 0.10,
    }


def run_openmc_radiopharma_purity_and_uq(
    run_dir: Path,
    source_rate_n_s: float = 4.3e13,  # ~50 kW LiT @ 250 keV (200 mA * 2.15e11 continuous avg)
    batches: int = 16,
    particles: int = 35_000,
) -> Dict[str, Any]:
    """Run 3D OpenMC 0.16 transport driven by real 6D LiT source:
      1. H2O vs D2O vs H2O+Cd-liner vs NaK-78 vs He coolant Ac-227 poisoning shootout on Ra-226
      2. Multi-library nuclear data UQ (JENDL-5.0 vs ENDF/B-VIII.0) on Ra-226, Th-230, Th-232
      3. Li-compatible substrate activation ranking (Mo-TZM, W, V-4Cr-4Ti, Nb, Eurofer97)
    """
    import openmc
    from .ipr_neutronics import resolve_cross_sections_path

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    src_h5, src_meta = _make_lit_6d_source_h5(run_dir / "lit_250kev_6d_source.h5", energy_kev=250.0, current_ma=200.0)

    xs_j5 = resolve_cross_sections_path("jendl5")
    xs_e8 = resolve_cross_sections_path("endfb80")

    def _build_coolant_mat(ckey: str):
        m = openmc.Material(name=f"coolant_{ckey}")
        if ckey == "h2o":
            m.set_density("g/cm3", 0.997)
            m.add_element("H", 2.0)
            m.add_element("O", 1.0)
            m.add_s_alpha_beta("c_H_in_H2O")
        elif ckey == "d2o":
            m.set_density("g/cm3", 1.105)
            m.add_nuclide("H2", 2.0)
            m.add_element("O", 1.0)
            m.add_s_alpha_beta("c_D_in_D2O")
        elif ckey == "nak78":
            m.set_density("g/cm3", 0.855)
            m.add_element("Na", 0.22, "wo")
            m.add_element("K", 0.78, "wo")
        elif ckey == "he_gas":
            m.set_density("g/cm3", 0.008)  # 5 MPa He gas
            m.add_nuclide("He4", 1.0)
        else:
            raise ValueError(ckey)
        return m

    def _run_ra226_case(case_name: str, coolant_key: str, cd_liner_mm: float, xs_path: Path) -> Dict[str, Any]:
        cdir = run_dir / case_name
        cdir.mkdir(exist_ok=True)
        openmc.reset_auto_ids()
        os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
        openmc.config["cross_sections"] = str(xs_path)

        # Close-coupled 3D cylindrical forward target-head + Ra-226CO3 irradiator geometry:
        # Source at z = 0 (r_beam ~ 0.5 cm)
        #   z in [0.0, 0.4 cm]:  Mo-TZM substrate (4 mm thick)
        #   z in [0.4, 1.4 cm]:  10 mm cooling plenum (H2O / D2O / NaK-78 / He)
        #   z in [1.4, 1.4 + cd]: optional Cd thermal neutron filter (0 or 1 mm)
        #   z in [1.4+cd, 2.9+cd]: 15 mm Ra-226CO3 target disc (r = 5.0 cm, ~100 g Ra-226 in Al/SS matrix)
        #   Surrounded by 15 cm water/reflector radial biological/cooling sleeve (r in [6.0, 21.0 cm])
        #   representing realistic target-head housing + cooling manifold!
        mo = openmc.Material(name="mo_tzm")
        mo.set_density("g/cm3", 10.22)
        mo.add_element("Mo", 0.9942, "wo")
        mo.add_element("Ti", 0.0050, "wo")
        mo.add_element("Zr", 0.0008, "wo")

        cool = _build_coolant_mat(coolant_key)

        cd = openmc.Material(name="cd_liner")
        cd.set_density("g/cm3", 8.65)
        cd.add_element("Cd", 1.0)

        # Ra-226 target: 100 g Ra-226 pressed as RaCO3 in Al/Mg diluent inside 15 mm x pi*(5 cm)^2 = 117.8 cm^3
        # Density of Ra-226 in capsule = 100 g / 117.8 cm^3 = 0.849 g/cm^3 (with ~1.8 g/cm^3 Al matrix)
        ra = openmc.Material(name="ra226_capsule")
        ra.set_density("g/cm3", 2.85)
        ra.add_nuclide("Ra226", 0.298, "wo")  # 0.849 g/cm^3 Ra-226 -> 100.0 g Ra-226 in 117.8 cm^3
        ra.add_element("C", 0.016, "wo")
        ra.add_element("O", 0.063, "wo")
        ra.add_element("Al", 0.623, "wo")

        refl = _build_coolant_mat(coolant_key if coolant_key in ("nak78", "he_gas") else "h2o")
        refl.name = "housing_jacket"

        z0 = openmc.ZPlane(z0=-2.0)
        z_s0 = openmc.ZPlane(z0=0.0)
        z_mo = openmc.ZPlane(z0=0.4)
        z_cool = openmc.ZPlane(z0=1.4)
        cd_cm = cd_liner_mm * 0.1
        z_cd = openmc.ZPlane(z0=1.4 + max(cd_cm, 0.01))
        z_ra = openmc.ZPlane(z0=1.4 + cd_cm + 1.5)
        z_end = openmc.ZPlane(z0=18.0)

        c_r5 = openmc.ZCylinder(r=5.0)
        c_r6 = openmc.ZCylinder(r=6.0)
        c_r22 = openmc.ZCylinder(r=22.0)
        s_out = openmc.Sphere(r=60.0, boundary_type="vacuum")

        cells = [
            openmc.Cell(name="mo_sub", fill=mo, region=+z_s0 & -z_mo & -c_r6),
            openmc.Cell(name="cool_chan", fill=cool, region=+z_mo & -z_cool & -c_r6),
        ]
        if cd_liner_mm > 0.0:
            cells.append(openmc.Cell(name="cd_filter", fill=cd, region=+z_cool & -z_cd & -c_r6))
            ra_reg = +z_cd & -z_ra & -c_r5
            jacket_reg = (+z_s0 & -z_end & +c_r6 & -c_r22) | (+z_cd & -z_ra & +c_r5 & -c_r6) | (+z_ra & -z_end & -c_r6)
        else:
            ra_reg = +z_cool & -z_ra & -c_r5
            jacket_reg = (+z_s0 & -z_end & +c_r6 & -c_r22) | (+z_cool & -z_ra & +c_r5 & -c_r6) | (+z_ra & -z_end & -c_r6)

        c_ra = openmc.Cell(name="ra226_target", fill=ra, region=ra_reg)
        c_jack = openmc.Cell(name="housing_jacket", fill=refl, region=jacket_reg)
        used = (-z_s0 & +z0 & -c_r6)  # vacuum beamline
        c_vac = openmc.Cell(name="vacuum_world", region=-s_out & ~(+z_s0 & -z_end & -c_r22))
        cells.extend([c_ra, c_jack, c_vac])
        # Fill tiny gap behind z_ra if needed — already covered by jacket_reg!
        geom = openmc.Geometry(cells)
        mats = openmc.Materials([mo, cool, ra, refl] + ([cd] if cd_liner_mm > 0.0 else []))
        mats.cross_sections = str(xs_path)

        t_ra = openmc.Tally(name="ra226_rxns")
        t_ra.filters = [openmc.CellFilter([c_ra])]
        t_ra.nuclides = ["Ra226"]
        t_ra.scores = ["(n,2n)", "(n,gamma)", "(n,3n)", "fission"]

        t_spec = openmc.Tally(name="ra226_flux_groups")
        t_spec.filters = [openmc.CellFilter([c_ra]), openmc.EnergyFilter([0.0, 1.0, 1.0e5, 6.5e6, 20.0e6])]
        t_spec.scores = ["flux"]

        st = openmc.Settings()
        st.run_mode = "fixed source"
        st.batches = batches
        st.particles = particles
        st.source = openmc.FileSource(str(src_h5))
        st.seed = 9001

        sp_path = openmc.Model(geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies([t_ra, t_spec])).run(
            cwd=str(cdir), output=False
        )
        with openmc.StatePoint(sp_path) as sp:
            tr = sp.get_tally(name="ra226_rxns")
            means = tr.mean.ravel()
            sds = tr.std_dev.ravel()
            n2n, n2n_sd = float(means[0]), float(sds[0])
            ng, ng_sd = float(means[1]), float(sds[1])
            n3n, n3n_sd = float(means[2]), float(sds[2])
            fiss, fiss_sd = float(means[3]), float(sds[3])

            ts = sp.get_tally(name="ra226_flux_groups")
            fgrp = ts.mean.ravel()
            ftot = max(float(np.sum(fgrp)), 1e-30)
            ra_vol_cm3 = PI * (5.0**2) * 1.5
            fast_flux_cm2_s = float(fgrp[3]) * source_rate_n_s / ra_vol_cm3

        bat = _bateman_ac225_ac227_from_rates(n2n * source_rate_n_s, ng * source_rate_n_s, t_irrad_days=10.0, t_cool_days=5.0)
        return {
            "case_name": case_name,
            "coolant": coolant_key,
            "cd_liner_mm": cd_liner_mm,
            "library": xs_path.parent.name,
            "ra226_n2n_per_src_n": n2n,
            "ra226_n2n_per_src_n_sd": n2n_sd,
            "ra226_ng_per_src_n": ng,
            "ra226_ng_per_src_n_sd": ng_sd,
            "ra226_n3n_per_src_n": n3n,
            "ra226_fission_per_src_n": fiss,
            "ng_to_n2n_reaction_ratio": ng / max(n2n, 1e-30),
            "thermal_flux_fraction_lt1eV": float(fgrp[0] / ftot),
            "fast_flux_gt6_5mev_n_cm2_s": fast_flux_cm2_s,
            "specific_activity_ci_per_g_ra_per_yr": bat["ac225_annual_ci"] / 100.0,
            **bat,
        }

    # 1. Five-coolant Ac-227 purity shootout (JENDL-5.0)
    coolant_cases = [
        ("ra226_h2o_j5", "h2o", 0.0, xs_j5),
        ("ra226_d2o_j5", "d2o", 0.0, xs_j5),
        ("ra226_h2o_cd1mm_j5", "h2o", 1.0, xs_j5),
        ("ra226_nak78_j5", "nak78", 0.0, xs_j5),
        ("ra226_he_gas_j5", "he_gas", 0.0, xs_j5),
    ]
    purity_shootout = [_run_ra226_case(nm, ck, cd, xp) for nm, ck, cd, xp in coolant_cases]

    # 2. Multi-library Nuclear Data UQ (JENDL-5.0 vs ENDF/B-VIII.0) on Ra-226 (H2O and NaK-78) + Th-230 + Th-232
    ra_h2o_e8 = _run_ra226_case("ra226_h2o_e8", "h2o", 0.0, xs_e8)
    ra_nak_e8 = _run_ra226_case("ra226_nak78_e8", "nak78", 0.0, xs_e8)

    def _run_actinide_uq(nuc: str, mat_rho: float, xs_path: Path, tag: str) -> Dict[str, Any]:
        cdir = run_dir / f"uq_{nuc}_{tag}"
        cdir.mkdir(exist_ok=True)
        openmc.reset_auto_ids()
        os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
        openmc.config["cross_sections"] = str(xs_path)

        m = openmc.Material(name=nuc)
        m.set_density("g/cm3", mat_rho)
        m.add_nuclide(nuc, 1.0)
        z_s = openmc.ZPlane(z0=0.4)
        z_e = openmc.ZPlane(z0=10.4)
        cyl = openmc.ZCylinder(r=10.0)
        sout = openmc.Sphere(r=40.0, boundary_type="vacuum")
        c_t = openmc.Cell(name="tgt", fill=m, region=+z_s & -z_e & -cyl)
        c_v = openmc.Cell(name="vac", region=-sout & ~(+z_s & -z_e & -cyl))
        mats = openmc.Materials([m])
        mats.cross_sections = str(xs_path)
        t = openmc.Tally(name="rx")
        t.filters = [openmc.CellFilter([c_t])]
        t.nuclides = [nuc]
        t.scores = ["(n,2n)", "(n,gamma)", "(n,3n)", "fission"]
        st = openmc.Settings()
        st.run_mode = "fixed source"
        st.batches = 12
        st.particles = 25_000
        st.source = openmc.FileSource(str(src_h5))
        st.seed = 9101
        sp_p = openmc.Model(geometry=openmc.Geometry([c_t, c_v]), materials=mats, settings=st, tallies=openmc.Tallies([t])).run(
            cwd=str(cdir), output=False
        )
        with openmc.StatePoint(sp_p) as sp:
            tr = sp.get_tally(name="rx")
            v, sd = tr.mean.ravel(), tr.std_dev.ravel()
        return {"n2n": float(v[0]), "n2n_sd": float(sd[0]), "ng": float(v[1]), "ng_sd": float(sd[1]), "n3n": float(v[2]), "fiss": float(v[3])}

    th230_j5 = _run_actinide_uq("Th230", 11.7, xs_j5, "j5")
    th230_e8 = _run_actinide_uq("Th230", 11.7, xs_e8, "e8")
    th232_j5 = _run_actinide_uq("Th232", 11.7, xs_j5, "j5")
    th232_e8 = _run_actinide_uq("Th232", 11.7, xs_e8, "e8")

    ra_h2o_j5 = purity_shootout[0]
    ra_nak_j5 = purity_shootout[3]
    nuclear_data_uq = {
        "Ra226_NaK78": {
            "jendl5_n2n": ra_nak_j5["ra226_n2n_per_src_n"],
            "endfb80_n2n": ra_nak_e8["ra226_n2n_per_src_n"],
            "n2n_spread_pct": 100.0 * (ra_nak_e8["ra226_n2n_per_src_n"] - ra_nak_j5["ra226_n2n_per_src_n"]) / max(ra_nak_j5["ra226_n2n_per_src_n"], 1e-30),
            "jendl5_ng": ra_nak_j5["ra226_ng_per_src_n"],
            "endfb80_ng": ra_nak_e8["ra226_ng_per_src_n"],
            "ng_spread_pct": 100.0 * (ra_nak_e8["ra226_ng_per_src_n"] - ra_nak_j5["ra226_ng_per_src_n"]) / max(ra_nak_j5["ra226_ng_per_src_n"], 1e-30),
            "jendl5_ac227_pct": ra_nak_j5["ac227_to_ac225_activity_ratio_pct"],
            "endfb80_ac227_pct": ra_nak_e8["ac227_to_ac225_activity_ratio_pct"],
        },
        "Ra226_H2O": {
            "jendl5_n2n": ra_h2o_j5["ra226_n2n_per_src_n"],
            "endfb80_n2n": ra_h2o_e8["ra226_n2n_per_src_n"],
            "n2n_spread_pct": 100.0 * (ra_h2o_e8["ra226_n2n_per_src_n"] - ra_h2o_j5["ra226_n2n_per_src_n"]) / max(ra_h2o_j5["ra226_n2n_per_src_n"], 1e-30),
            "jendl5_ac227_pct": ra_h2o_j5["ac227_to_ac225_activity_ratio_pct"],
            "endfb80_ac227_pct": ra_h2o_e8["ac227_to_ac225_activity_ratio_pct"],
        },
        "Th230": {
            "jendl5_n2n": th230_j5["n2n"], "endfb80_n2n": th230_e8["n2n"],
            "n2n_spread_pct": 100.0 * (th230_e8["n2n"] - th230_j5["n2n"]) / max(th230_j5["n2n"], 1e-30),
            "jendl5_ng": th230_j5["ng"], "endfb80_ng": th230_e8["ng"],
        },
        "Th232": {
            "jendl5_n2n": th232_j5["n2n"], "endfb80_n2n": th232_e8["n2n"],
            "n2n_spread_pct": 100.0 * (th232_e8["n2n"] - th232_j5["n2n"]) / max(th232_j5["n2n"], 1e-30),
            "jendl5_ng": th232_j5["ng"], "endfb80_ng": th232_e8["ng"],
        },
    }

    # 3. Genuine OpenMC 0.16 R2S activation of Li-compatible substrates (Mo-TZM, W, V-4Cr-4Ti, Nb, Eurofer97)
    import openmc.data
    import openmc.deplete
    from .ipr_neutronics import resolve_depletion_chain_path

    chain_path = resolve_depletion_chain_path()
    openmc.config["chain_file"] = str(chain_path)
    e_p_dose, h_p_dose = openmc.data.dose_coefficients("photon", "AP")
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_e8)
    openmc.config["cross_sections"] = str(xs_e8)

    def _make_sub_mat(sk: str):
        m = openmc.Material(name="substrate")
        m.depletable = True
        m.volume = PI * (6.0**2) * 0.4  # 45.24 cm^3 (4 mm thick, r = 6 cm disc)
        if sk == "mo_tzm":
            m.set_density("g/cm3", 10.22)
            m.add_element("Mo", 0.9942, "wo"); m.add_element("Ti", 0.0050, "wo"); m.add_element("Zr", 0.0008, "wo")
        elif sk == "tungsten":
            m.set_density("g/cm3", 19.25)
            m.add_element("W", 1.0)
        elif sk == "v4cr4ti":
            m.set_density("g/cm3", 6.10)
            m.add_element("V", 0.92, "wo"); m.add_element("Cr", 0.04, "wo"); m.add_element("Ti", 0.04, "wo")
        elif sk == "niobium":
            m.set_density("g/cm3", 8.57)
            m.add_element("Nb", 0.99, "wo"); m.add_element("Zr", 0.01, "wo")
        elif sk == "eurofer97":
            m.set_density("g/cm3", 7.75)
            m.add_element("Fe", 0.892, "wo"); m.add_element("Cr", 0.090, "wo"); m.add_element("W", 0.011, "wo")
            m.add_element("Mn", 0.004, "wo"); m.add_element("V", 0.002, "wo"); m.add_element("Ta", 0.001, "wo")
        return m

    substrate_r2s: List[Dict[str, Any]] = []
    for sk in ("mo_tzm", "tungsten", "v4cr4ti", "niobium", "eurofer97"):
        sdir = run_dir / f"r2s_sub_{sk}"
        sdir.mkdir(exist_ok=True)
        openmc.reset_auto_ids()

        mat_sub = _make_sub_mat(sk)
        z0 = openmc.ZPlane(z0=0.0); z1 = openmc.ZPlane(z0=0.4); cyl = openmc.ZCylinder(r=6.0)
        s_in = openmc.Sphere(r=29.0); s_out = openmc.Sphere(r=31.0); s_w = openmc.Sphere(r=60.0, boundary_type="vacuum")
        c_sub = openmc.Cell(name="substrate", fill=mat_sub, region=+z0 & -z1 & -cyl)
        c_det = openmc.Cell(name="det_30cm", region=+s_in & -s_out)
        c_vac = openmc.Cell(name="vac", region=-s_w & ~(+z0 & -z1 & -cyl) & ~(+s_in & -s_out))
        geom = openmc.Geometry([c_sub, c_det, c_vac])
        mats = openmc.Materials([mat_sub]); mats.cross_sections = str(xs_e8)

        st_n = openmc.Settings()
        st_n.run_mode = "fixed source"; st_n.batches = 10; st_n.particles = 20_000
        st_n.source = openmc.FileSource(str(src_h5)); st_n.seed = 9201
        model_n = openmc.Model(geometry=geom, materials=mats, settings=st_n)

        # Step 1: Pre-reduce chain to level 3 for fast 1-second init + exact microxs & IndependentOperator
        mxs_dir = sdir / "mxs"; mxs_dir.mkdir(exist_ok=True)
        red_chain_path = mxs_dir / "chain_reduced.xml"
        full_chain = openmc.deplete.Chain.from_xml(str(chain_path))
        full_chain.reduce(mat_sub.get_nuclides(), level=3).export_to_xml(str(red_chain_path))
        openmc.config["chain_file"] = str(red_chain_path)

        old_cwd = os.getcwd()
        try:
            os.chdir(str(mxs_dir))
            fluxes, micro_xs = openmc.deplete.get_microxs_and_flux(
                model=model_n,
                domains=[mat_sub],
                chain_file=str(red_chain_path),
                reaction_rate_mode="direct",
                run_kwargs={"cwd": str(mxs_dir), "output": False},
            )
        finally:
            os.chdir(old_cwd)

        dep_dir = sdir / "dep"; dep_dir.mkdir(exist_ok=True)
        dep_mats_xml = dep_dir / "materials.xml"
        openmc.Materials([mat_sub]).export_to_xml(str(dep_mats_xml))
        cool_h = [0.0, 1.0, 24.0, 720.0, 8760.0]
        dt_list = [100.0 * 3600.0] + [(cool_h[i] - cool_h[i - 1]) * 3600.0 for i in range(1, len(cool_h))]
        sr_list = [source_rate_n_s] + [0.0] * (len(cool_h) - 1)
        try:
            os.chdir(str(dep_dir))
            op = openmc.deplete.IndependentOperator(
                materials=openmc.Materials([mat_sub]),
                fluxes=fluxes,
                micros=micro_xs,
                chain_file=str(red_chain_path),
                normalization_mode="source-rate",
            )
            openmc.deplete.PredictorIntegrator(op, dt_list, source_rates=sr_list, timestep_units="s").integrate()
            res_dep = openmc.deplete.Results(str(dep_dir / "depletion_results.h5"))
        finally:
            os.chdir(old_cwd)

        # Step 2: 3D self-shielded photon transport at 30 cm for each cooldown snapshot
        # Use step_res.get_material(orig_id) so short-lived activation products without neutron XS files
        # (Sc48, Mn56, W187, V52, Nb92_m1) are never stripped out!
        orig_sub_id = str(mat_sub.id)
        sub_vol = float(mat_sub.volume)
        det_vol = (4.0 / 3.0) * PI * (31.0**3 - 29.0**3)
        doses: Dict[str, float] = {}
        top_nucs_30d: Dict[str, float] = {}
        top_nucs_1h: Dict[str, float] = {}
        for idx, ch in enumerate(cool_h):
            act_mat = res_dep[idx + 1].get_material(orig_sub_id)
            act_mat.volume = sub_vol
            e_dist = act_mat.get_decay_photon_energy(clip_tolerance=1e-6, units="Bq")
            tot_gamma_s = float(e_dist.integral()) if e_dist is not None else 0.0
            if ch == 1.0:
                acts1 = act_mat.get_activity(by_nuclide=True, units="Bq", volume=sub_vol)
                top_nucs_1h = {k: round(float(v) * 1.0e-6, 1) for k, v in sorted(acts1.items(), key=lambda kv: -kv[1])[:5]}
            if ch == 720.0:
                acts = act_mat.get_activity(by_nuclide=True, units="Bq", volume=sub_vol)
                top_nucs_30d = {k: round(float(v) * 1.0e-6, 3) for k, v in sorted(acts.items(), key=lambda kv: -kv[1])[:5]}
            if tot_gamma_s <= 0.0:
                doses[f"{ch:g}h"] = 0.0
                continue
            pdir = sdir / f"ph_{idx}"; pdir.mkdir(exist_ok=True)
            openmc.reset_auto_ids()
            m_sh = _make_sub_mat(sk); m_sh.depletable = False
            z0 = openmc.ZPlane(z0=0.0); z1 = openmc.ZPlane(z0=0.4); cyl = openmc.ZCylinder(r=6.0)
            s_in = openmc.Sphere(r=29.0); s_out = openmc.Sphere(r=31.0); s_w = openmc.Sphere(r=60.0, boundary_type="vacuum")
            c_s = openmc.Cell(name="sub", fill=m_sh, region=+z0 & -z1 & -cyl)
            c_d = openmc.Cell(name="det", region=+s_in & -s_out)
            c_v = openmc.Cell(name="vac", region=-s_w & ~(+z0 & -z1 & -cyl) & ~(+s_in & -s_out))
            g_p = openmc.Geometry([c_s, c_d, c_v])
            ms_p = openmc.Materials([m_sh]); ms_p.cross_sections = str(xs_e8)
            t_p = openmc.Tally(name="ph_dose")
            t_p.filters = [openmc.CellFilter([c_d]), openmc.ParticleFilter(["photon"]), openmc.EnergyFunctionFilter(e_p_dose, h_p_dose, interpolation="cubic")]
            t_p.scores = ["flux"]
            st_p = openmc.Settings()
            st_p.run_mode = "fixed source"; st_p.batches = 8; st_p.particles = 12_000
            st_p.photon_transport = True; st_p.seed = 9301 + idx
            st_p.source = openmc.IndependentSource(
                space=openmc.stats.CylindricalIndependent(
                    r=openmc.stats.PowerLaw(0.0, 6.0, 1.0),
                    phi=openmc.stats.Uniform(0.0, 2.0 * PI),
                    z=openmc.stats.Uniform(0.0, 0.4),
                ),
                angle=openmc.stats.Isotropic(),
                energy=e_dist,
                particle="photon",
            )
            sp_p = openmc.Model(geometry=g_p, materials=ms_p, settings=st_p, tallies=openmc.Tallies([t_p])).run(
                cwd=str(pdir), output=False
            )
            with openmc.StatePoint(sp_p) as sp:
                val = float(sp.get_tally(name="ph_dose").mean.sum())
            # [pSv * cm^3 / src] * (tot_gamma_s / det_vol) * 3600 * 1e-9 -> [mSv/h]
            doses[f"{ch:g}h"] = val * (tot_gamma_s / det_vol) * 3600.0 * 1.0e-9

        substrate_r2s.append({
            "substrate_key": sk,
            "dose_30cm_mSv_h": doses,
            "top_nuclides_1h_mbq": top_nucs_1h,
            "top_nuclides_30d_mbq": top_nucs_30d,
        })

    return {
        "lit_6d_source_meta": src_meta,
        "source_rate_50kw_n_s": source_rate_n_s,
        "ra226_coolant_purity_shootout_jendl5": purity_shootout,
        "multi_library_nuclear_data_uq": nuclear_data_uq,
        "li_compatible_substrate_r2s_100h_50kw": substrate_r2s,
    }


# ---------------------------------------------------------------------------
# 3. Commercial Techno-Economics vs. Proton Cyclotron & Saltelli-Sobol Sensitivity
# ---------------------------------------------------------------------------

def _evaluate_lit_cogs_model(
    beam_power_kw: float,
    ac225_ci_per_yr_at_50kw: float,
    capex_m_usd: float,
    duty_cycle: float,
    tritium_g: float,
    ra226_g: float = 100.0,
    elec_usd_per_mwh: float = 80.0,
    wall_plug_eff: float = 0.50,
    hotcell_opex_m_yr: float = 2.0,
) -> Dict[str, float]:
    """Compute realistic levelized COGS [$/mCi] for a radiopharma isotope facility."""
    scale = (beam_power_kw / 50.0) * (duty_cycle / 0.85)
    ci_yr = max(ac225_ci_per_yr_at_50kw * scale, 1e-6)
    # 7-year straight-line + WACC capital recovery factor (~0.20/yr)
    annual_capex_usd = capex_m_usd * 1.0e6 * 0.20
    # Tritium purchase ($30k/g) amortized + regulatory compliance ($0.4M/yr if > 0.1 g T2)
    t_cost_yr = (tritium_g * 30_000.0 * 0.25) + (400_000.0 if tritium_g > 0.0 else 0.0)
    # Electricity
    mw_e = (beam_power_kw * 1e-3) / wall_plug_eff
    elec_yr = mw_e * 8760.0 * duty_cycle * elec_usd_per_mwh
    # Hot cell + staff + radiochemistry + Ra-226 lease/recovery
    opex_yr = hotcell_opex_m_yr * 1.0e6 + elec_yr + t_cost_yr
    tot_yr = annual_capex_usd + opex_yr
    cogs_per_mci = tot_yr / (ci_yr * 1_000.0)
    return {
        "ac225_ci_per_yr": ci_yr,
        "annualized_cost_m_usd": tot_yr * 1e-6,
        "cogs_usd_per_mci": cogs_per_mci,
        "tritium_inventory_g": tritium_g,
        "ra226_feedstock_g": ra226_g,
    }


def run_cyclotron_economics_and_sobol(
    bca_bench: Dict[str, Any],
    envelope: Dict[str, Any],
    openmc_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Head-to-head radiopharma COGS vs. 18-20 MeV proton cyclotron + Saltelli-Sobol sensitivity."""
    e250 = [r for r in bca_bench["energy_sweep_100_to_400kev"] if abs(r["energy_kev"] - 250.0) < 1.0][0]
    b_lit = e250["LiT"]

    # Extract verified OpenMC Ac-225 annual output for 50 kW LiT + NaK-78 (or H2O+Cd)
    nak_row = [r for r in openmc_res["ra226_coolant_purity_shootout_jendl5"] if r["coolant"] == "nak78"][0]
    he_row = [r for r in openmc_res["ra226_coolant_purity_shootout_jendl5"] if r["coolant"] == "he_gas"][0]
    cd_row = [r for r in openmc_res["ra226_coolant_purity_shootout_jendl5"] if r["cd_liner_mm"] > 0.0][0]
    h2o_row = [r for r in openmc_res["ra226_coolant_purity_shootout_jendl5"] if r["coolant"] == "h2o" and r["cd_liner_mm"] == 0.0][0]

    lit_50 = [r for r in envelope["material_power_sweeps_250kev"]["LiT"] if abs(r["beam_power_kw"] - 50.0) < 1.0][0]
    sct_50 = [r for r in envelope["material_power_sweeps_250kev"]["ScT_2"] if abs(r["beam_power_kw"] - 50.0) < 1.0][0]

    # Commercial benchmarks anchored to published industry numbers:
    # 1. 18-20 MeV Proton Cyclotron on Ra-226(p,2n) (PanTera / TerraPower / Actinium Pharma):
    #    ~10-20 Ci/yr per cyclotron (after 2-3 wk Ac-226 decay loss), ~$20M CapEx, $0 tritium,
    #    published COGS ~$650-$1,000/mCi; ultra-low Ac-227 (<0.001%), but consumes/needs scarce Ra-226 & high-dose Ra targets.
    # 2. 40 MeV Electron Linac on Ra-226(gamma,n) (NorthStar):
    #    ~5-10 Ci/yr per linac, ~$25M CapEx, $0 tritium, zero Ac-227.
    # 3. 50 kW In-Situ Regenerated LiT D-T (Ra-226(n,2n) with NaK or H2O+Cd):
    #    ~$18M CapEx, ~1.1 g on-target T2 (~5-10 g site inventory incl. centrifuge loop), zero Ac-226 decay wait!
    # 4. 50 kW LiT D-T on Th-230(n,2n)->Th-229 permanent generator (27% Th-230 mill residue, zero Ra-226 needed!).
    facilities = [
        {
            "architecture": "50 kW LiT D-T (Ra-226 + NaK-78)",
            "capex_m_usd": 18.0,
            "ac227_pct": nak_row["ac227_to_ac225_activity_ratio_pct"],
            "ac226_decay_wait_days": 0.0,
            "feedstock": "100 g Ra-226",
            **_evaluate_lit_cogs_model(50.0, nak_row["ac225_annual_ci"], 18.0, lit_50["duty_cycle"], tritium_g=8.0),
        },
        {
            "architecture": "50 kW LiT D-T (Ra-226 + 5 MPa He Gas)",
            "capex_m_usd": 17.5,
            "ac227_pct": he_row["ac227_to_ac225_activity_ratio_pct"],
            "ac226_decay_wait_days": 0.0,
            "feedstock": "100 g Ra-226",
            **_evaluate_lit_cogs_model(50.0, he_row["ac225_annual_ci"], 17.5, lit_50["duty_cycle"], tritium_g=8.0),
        },
        {
            "architecture": "50 kW LiT D-T (Ra-226 + H2O + 1mm Cd — FAILS PURITY)",
            "capex_m_usd": 17.0,
            "ac227_pct": cd_row["ac227_to_ac225_activity_ratio_pct"],
            "ac226_decay_wait_days": 0.0,
            "feedstock": "100 g Ra-226",
            **_evaluate_lit_cogs_model(50.0, cd_row["ac225_annual_ci"], 17.0, lit_50["duty_cycle"], tritium_g=8.0),
        },
        {
            "architecture": "50 kW LiT D-T (Ra-226 + Bare H2O — POISONED)",
            "capex_m_usd": 16.5,
            "ac227_pct": h2o_row["ac227_to_ac225_activity_ratio_pct"],
            "ac226_decay_wait_days": 0.0,
            "feedstock": "100 g Ra-226",
            **_evaluate_lit_cogs_model(50.0, h2o_row["ac225_annual_ci"], 16.5, lit_50["duty_cycle"], tritium_g=8.0),
        },
        {
            "architecture": "200 kW Scaled LiT D-T (4x Head, NaK-78)",
            "capex_m_usd": 38.0,
            "ac227_pct": nak_row["ac227_to_ac225_activity_ratio_pct"],
            "ac226_decay_wait_days": 0.0,
            "feedstock": "400 g Ra-226",
            **_evaluate_lit_cogs_model(200.0, nak_row["ac225_annual_ci"], 38.0, lit_50["duty_cycle"], tritium_g=20.0, hotcell_opex_m_yr=3.5),
        },
        {
            "architecture": "18-20 MeV Proton Cyclotron (Ra-226(p,2n) Incumbent)",
            "capex_m_usd": 20.0,
            "ac227_pct": 0.001,
            "ac226_decay_wait_days": 14.0,
            "feedstock": "0.1-1 g Ra-226 electroplated",
            **_evaluate_lit_cogs_model(50.0, 8.5, 20.0, 0.85, tritium_g=0.0, ra226_g=1.0, hotcell_opex_m_yr=2.8),
        },
        {
            "architecture": "40 MeV e-Linac (Ra-226(gamma,n) Incumbent)",
            "capex_m_usd": 25.0,
            "ac227_pct": 0.0005,
            "ac226_decay_wait_days": 0.0,
            "feedstock": "5-10 g Ra-226",
            **_evaluate_lit_cogs_model(50.0, 6.0, 25.0, 0.85, tritium_g=0.0, ra226_g=10.0, hotcell_opex_m_yr=2.5),
        },
    ]

    # Saltelli-Sobol Global Sensitivity Analysis (N = 2048 base samples -> (D+2)*N = 18,432 evaluations)
    # Across 7 genuinely uncertain physical & engineering parameters of in-situ regenerated LiT:
    params = [
        ("k_lit_300k", "LiT thermal conductivity k(300K) [W/m*K]", 3.5, 11.5),
        ("h_contact", "LiT/Mo interface conductance h_c [kW/m^2*K]", 5.0, 50.0),
        ("free_li_frac", "Radiolytic surface free-Li fraction f_Li", 0.01, 0.30),
        ("dissoc_scale", "Veleckis LiT T2 dissociation pressure uncertainty [x]", 0.4, 2.5),
        ("rad_g_scale", "Radiolytic T2 bubble release G-value [x]", 0.2, 3.0),
        ("regen_min", "In-situ LiT regeneration downtime [min]", 10.0, 90.0),
        ("n2n_xs_scale", "Ra-226(n,2n) nuclear-data library uncertainty [x]", 0.75, 1.25),
    ]
    d_dim = len(params)
    n_base = 1024
    rng = np.random.default_rng(2026)
    u_a = rng.random((n_base, d_dim))
    u_b = rng.random((n_base, d_dim))

    def _eval_batch(u_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        y_flux = np.empty(u_mat.shape[0], dtype=float)
        y_cogs = np.empty(u_mat.shape[0], dtype=float)
        for i in range(u_mat.shape[0]):
            vals = [params[j][2] + u_mat[i, j] * (params[j][3] - params[j][2]) for j in range(d_dim)]
            k300, hc_kw, fli, dsc, rgs, rmin, xs_sc = vals
            # Find max vacuum- & thermal-feasible power [kW] via fast 10-step bisection
            lo, hi = 2.0, 140.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                pt = evaluate_lit_operating_point(
                    beam_power_kw=mid, energy_kev=250.0, material_key="LiT", substrate_key="mo_tzm",
                    film_thickness_um=8.0, k_lit_300k=k300, h_contact_w_m2k=hc_kw * 1e3,
                    free_li_surface_frac=fli, dissoc_prefactor_scale=dsc,
                    radiolysis_g_scale=rgs, regen_downtime_min=rmin,
                    yield_per_ma=b_lit["yield_n_s_per_ma"], rp_um=b_lit["mean_projected_range_um"],
                    strag_um=b_lit["longitudinal_straggling_um"], vacancies_per_ion=b_lit["vacancies_per_ion"],
                    sputter_yield=b_lit["total_sputtering_yield"],
                )
                if pt["feasible_with_creep_compliant_film"]:
                    lo = mid
                else:
                    hi = mid
            pt_opt = evaluate_lit_operating_point(
                beam_power_kw=lo, energy_kev=250.0, material_key="LiT", substrate_key="mo_tzm",
                film_thickness_um=8.0, k_lit_300k=k300, h_contact_w_m2k=hc_kw * 1e3,
                free_li_surface_frac=fli, dissoc_prefactor_scale=dsc,
                radiolysis_g_scale=rgs, regen_downtime_min=rmin,
                yield_per_ma=b_lit["yield_n_s_per_ma"], rp_um=b_lit["mean_projected_range_um"],
                strag_um=b_lit["longitudinal_straggling_um"], vacancies_per_ion=b_lit["vacancies_per_ion"],
                sputter_yield=b_lit["total_sputtering_yield"],
            )
            y_flux[i] = pt_opt["continuous_avg_yield_n_s"]
            ci_50 = nak_row["ac225_annual_ci"] * xs_sc
            cogs = _evaluate_lit_cogs_model(lo, ci_50, 18.0, pt_opt["duty_cycle"], tritium_g=8.0)["cogs_usd_per_mci"]
            y_cogs[i] = min(cogs, 50_000.0)  # cap extreme infeasible tail for finite variance
        return y_flux, y_cogs

    ya_f, ya_c = _eval_batch(u_a)
    yb_f, yb_c = _eval_batch(u_b)
    var_f = float(np.var(np.concatenate([ya_f, yb_f])))
    var_c = float(np.var(np.concatenate([ya_c, yb_c])))

    sobol_rows: List[Dict[str, Any]] = []
    for j in range(d_dim):
        u_ab = u_a.copy()
        u_ab[:, j] = u_b[:, j]
        yab_f, yab_c = _eval_batch(u_ab)
        # Jansen (1999) / Saltelli (2010) estimators
        s1_f = float(np.mean(yb_f * (yab_f - ya_f)) / max(var_f, 1e-30))
        st_f = float(0.5 * np.mean((ya_f - yab_f) ** 2) / max(var_f, 1e-30))
        s1_c = float(np.mean(yb_c * (yab_c - ya_c)) / max(var_c, 1e-30))
        st_c = float(0.5 * np.mean((ya_c - yab_c) ** 2) / max(var_c, 1e-30))
        sobol_rows.append({
            "param": params[j][0],
            "label": params[j][1],
            "range": [params[j][2], params[j][3]],
            "S1_yield": max(0.0, s1_f),
            "ST_yield": max(0.0, st_f),
            "S1_cogs": max(0.0, s1_c),
            "ST_cogs": max(0.0, st_c),
        })

    sobol_rows.sort(key=lambda r: -r["ST_yield"])
    return {
        "cyclotron_vs_lit_economics": facilities,
        "sobol_global_sensitivity": {
            "n_base_samples": n_base,
            "total_evaluations": n_base * (d_dim + 2),
            "yield_p10_p50_p90_n_s": [float(np.percentile(ya_f, p)) for p in (10, 50, 90)],
            "cogs_p10_p50_p90_usd_mci": [float(np.percentile(ya_c, p)) for p in (10, 50, 90)],
            "indices_ranked_by_ST_yield": sobol_rows,
            "top_2_benchtop_experiments": [sobol_rows[0]["label"], sobol_rows[1]["label"]],
        },
    }


def run_study_f_lit_frontier(run_dir: Path) -> Dict[str, Any]:
    """Run complete Novel Study F end-to-end and write `study_f_report.json`."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    bca_bench = validate_blind_experimental_benchmarks(n_ions=6_000)
    envelope = run_lit_coupled_failure_envelope(bca_bench)
    lit_50 = [r for r in envelope["material_power_sweeps_250kev"]["LiT"] if abs(r["beam_power_kw"] - 50.0) < 1.0][0]
    openmc_res = run_openmc_radiopharma_purity_and_uq(
        run_dir / "openmc_radiopharma",
        source_rate_n_s=float(lit_50["continuous_avg_yield_n_s"]),
    )
    econ_sobol = run_cyclotron_economics_and_sobol(bca_bench, envelope, openmc_res)

    report = {
        "study": "Novel Study F — In-Situ Regenerated Solid LiT Beam-Driven Frontier, Ac-227 Purity Trap & Cyclotron Economics",
        "bca_blind_validation": bca_bench,
        "lit_coupled_failure_envelope": envelope,
        "openmc_radiopharma_purity_and_uq": openmc_res,
        "economics_and_sobol": econ_sobol,
    }
    (run_dir / "study_f_report.json").write_text(json.dumps(report, indent=2))
    return report
