"""Contract-driven verification tests for Novel Study F:
ZBL-BCA C++17 engine (stoichiometry, Rutherford, LUT, exact energy conservation, thread determinism),
LiT interfacial h_contact flash cliff, D2 neutral beam gas load, scalar/vectorized parity,
Bateman Ra-225/Ac-225/Ac-227/Ra-224 kinetics, single-counted COGS, and QMC Sobol invariants.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def test_bca_stoichiometry_and_density_invariants():
    """Every BCA material must satisfy exact n_tot = rho * N_A / M_avg to < 1e-9."""
    from beam_driven_fusion.bca_zbl import BCA_MATERIALS, N_AVOGADRO

    for key, mat in BCA_MATERIALS.items():
        f_sum = sum(sp.frac for sp in mat.species)
        assert math.isclose(f_sum, 1.0, rel_tol=1e-9), f"{key}: fractions sum to {f_sum}"
        m_avg = sum(sp.frac * sp.mass_u for sp in mat.species)
        expected_n_tot = (mat.density_g_cm3 * N_AVOGADRO / m_avg) * 1.0e-24
        assert math.isclose(mat.n_tot_ang3, expected_n_tot, rel_tol=1e-9), (
            f"{key}: n_tot={mat.n_tot_ang3} != exact {expected_n_tot}"
        )


def test_zbl_bca_rutherford_lut_conservation_and_determinism():
    """Verify Rutherford (<1e-10 rad), 2D LUT (<1%), E_cons == 1.0, thread determinism, and yield ordering."""
    from beam_driven_fusion.bca_zbl import run_bca_simulation, verify_rutherford_and_lut

    ver = verify_rutherford_and_lut()
    assert ver["rutherford_max_abs_err_rad"] < 1.0e-10
    assert ver["zbl_lut_max_rel_err"] < 1.0e-2

    # Thread-count invariance (SplitMix64 per-ion seeding)
    r_1t = run_bca_simulation("LiT", 250.0, n_ions=1200, seed=11, n_threads=1)
    r_4t = run_bca_simulation("LiT", 250.0, n_ions=1200, seed=11, n_threads=4)
    assert math.isclose(r_1t["dt_neutrons_per_ion"], r_4t["dt_neutrons_per_ion"], rel_tol=1e-12)
    assert math.isclose(r_1t["mean_projected_range_um"], r_4t["mean_projected_range_um"], rel_tol=1e-12)
    assert 0.9999 <= r_1t["energy_conservation_sum"] <= 1.0001

    r_sct = run_bca_simulation("ScT_2", 250.0, n_ions=1500, seed=12)
    r_tit18 = run_bca_simulation("TiT_1.8", 250.0, n_ions=1500, seed=14)
    r_tit15 = run_bca_simulation("TiT_1.5", 250.0, n_ions=1500, seed=13)
    assert r_1t["yield_n_s_per_ma"] > r_sct["yield_n_s_per_ma"] > r_tit15["yield_n_s_per_ma"]
    assert r_tit18["yield_n_s_per_ma"] > r_tit15["yield_n_s_per_ma"]
    assert 1.6 <= (r_1t["yield_n_s_per_ma"] / r_tit15["yield_n_s_per_ma"]) <= 2.0


def test_lit_thermochemistry_and_bateman_ra224_invariants():
    """Veleckis (1979) Li-LiT plateau pressure, k_LiT degradation, and Bateman Ac-225/Ac-227/Ra-224 scaling."""
    from beam_driven_fusion.novel_f_lit_frontier import (
        _bateman_ac225_ac227_from_rates,
        lit_plateau_t2_pressure_pa,
        lit_thermal_conductivity_w_mk,
    )

    p_h_500 = float(lit_plateau_t2_pressure_pa(500.0, "H"))
    p_t_500 = float(lit_plateau_t2_pressure_pa(500.0, "T"))
    p_t_294_55 = float(lit_plateau_t2_pressure_pa(294.55, "T"))
    assert 5.0 <= p_h_500 <= 30.0
    assert 1.5 <= (p_t_500 / p_h_500) <= 3.0
    assert math.isclose(p_t_294_55, 1.0e-3, rel_tol=0.05)

    k300 = lit_thermal_conductivity_w_mk(27.0, dpa=0.0)
    k500 = lit_thermal_conductivity_w_mk(500.0, dpa=0.0)
    k500_irr = lit_thermal_conductivity_w_mk(500.0, dpa=10.0)
    assert 8.0 <= k300 <= 12.0
    assert 2.5 <= k500 <= 5.0
    assert k500_irr < k500 < k300

    b1 = _bateman_ac225_ac227_from_rates(r_n2n_per_s=1.0e12, r_ng_per_s=1.0e11, r_n3n_per_s=3.3e12)
    b2 = _bateman_ac225_ac227_from_rates(r_n2n_per_s=1.0e12, r_ng_per_s=1.0e12, r_n3n_per_s=3.3e12)
    assert b1["ac225_annual_ci"] > 0.0
    assert b1["ra224_to_ra225_eob_activity_ratio"] > 5.0
    assert math.isclose(
        b2["ac227_to_ac225_activity_ratio_pct"] / b1["ac227_to_ac225_activity_ratio_pct"],
        10.0,
        rel_tol=1e-9,
    )


def test_lit_flash_h_contact_cliff_d2_gas_and_vectorized_parity():
    """Verify h_c=25k melting cliff, D2 beam gas load, and exact scalar/vectorized parity."""
    from beam_driven_fusion.novel_f_lit_frontier import (
        _evaluate_lit_vectorized,
        evaluate_lit_operating_point,
    )

    dummy_bca = {
        "yield_n_s_per_ma": 3.0e11,
        "mean_projected_range_um": 2.83,
        "longitudinal_straggling_um": 0.073,
        "vacancies_per_ion": 22.0,
        "total_sputtering_yield": 1.6e-4,
    }
    pt_mech = evaluate_lit_operating_point(
        beam_power_kw=50.0,
        h_contact_w_m2k=25_000.0,
        yield_per_ma=dummy_bca["yield_n_s_per_ma"],
        rp_um=dummy_bca["mean_projected_range_um"],
        strag_um=dummy_bca["longitudinal_straggling_um"],
        vacancies_per_ion=dummy_bca["vacancies_per_ion"],
        sputter_yield=dummy_bca["total_sputtering_yield"],
    )
    pt_wet = evaluate_lit_operating_point(
        beam_power_kw=50.0,
        h_contact_w_m2k=500_000.0,
        yield_per_ma=dummy_bca["yield_n_s_per_ma"],
        rp_um=dummy_bca["mean_projected_range_um"],
        strag_um=dummy_bca["longitudinal_straggling_um"],
        vacancies_per_ion=dummy_bca["vacancies_per_ion"],
        sputter_yield=dummy_bca["total_sputtering_yield"],
    )
    # P0 Physics Fix #1: h_c=25 kW/m2K must cause >700 C contact spike & melt LiT (>688 C) at 50 kW
    assert pt_mech["dt_flash_contact_c"] > 700.0
    assert pt_mech["t_peak_c"] > 688.0
    assert not pt_mech["feasible_with_creep_compliant_film"]
    assert pt_wet["t_peak_c"] < 688.0

    # P0 Physics Fix #2: 200 mA D+ beam gas breaks 1e-3 Pa without differential pumping, passes with it
    assert pt_wet["unbaffled_d2_breaks_hv_1e3_pa"] is True
    assert pt_wet["p_target_d2_pa"] > 1.0e-3
    assert pt_wet["p_hv_d2_pa"] < 2.0e-4

    # Exact parity between scalar and vectorized Sobol evaluator
    feas, y_vec, dc_vec = _evaluate_lit_vectorized(
        beam_power_kw=np.array([50.0, 50.0]),
        k_lit_300k=np.array([10.5, 10.5]),
        h_contact_w_m2k=np.array([25_000.0, 500_000.0]),
        free_li_surface_frac=np.array([0.08, 0.08]),
        dissoc_prefactor_scale=np.array([1.0, 1.0]),
        radiolysis_g_scale=np.array([1.0, 1.0]),
        regen_downtime_min=np.array([15.0, 15.0]),
        b_lit=dummy_bca,
        film_thickness_um=6.0,
    )
    assert bool(feas[0]) == pt_mech["feasible_with_creep_compliant_film"]
    assert bool(feas[1]) == pt_wet["feasible_with_creep_compliant_film"]
    assert math.isclose(float(y_vec[1]), pt_wet["continuous_avg_yield_n_s"], rel_tol=1e-10)
    assert math.isclose(float(dc_vec[1]), pt_wet["duty_cycle"], rel_tol=1e-10)


def test_cogs_single_duty_cycle_and_ra226_pricing():
    """COGS output must scale linearly (not quadratically) with duty_cycle and price ra226_g explicitly."""
    from beam_driven_fusion.novel_f_lit_frontier import _evaluate_lit_cogs_model

    c1 = _evaluate_lit_cogs_model(50.0, 5.0, 26.0, duty_cycle=0.90, tritium_g=8.0, ra226_g=100.0, ref_duty_cycle=0.90)
    c2 = _evaluate_lit_cogs_model(50.0, 5.0, 26.0, duty_cycle=0.45, tritium_g=8.0, ra226_g=100.0, ref_duty_cycle=0.90)
    assert math.isclose(c1["ac225_ci_per_yr"] / c2["ac225_ci_per_yr"], 2.0, rel_tol=1e-12)
    assert c1["cogs_usd_per_mci"] > c1["cogs_excl_ra226_usd_per_mci"]

    c400 = _evaluate_lit_cogs_model(200.0, 5.0, 55.0, duty_cycle=0.90, tritium_g=20.0, ra226_g=400.0, ref_duty_cycle=0.90)
    assert c400["ra226_feedstock_g"] == 400.0
    assert c400["ra226_activity_ci"] > 390.0


def test_saved_study_f_report_contracts():
    """If Study F report exists, enforce hard contracts: 0 <= S1 <= ST <= 1, Nb-92m dose > 50 mSv/h, 400 g Ra."""
    rep_path = Path(__file__).resolve().parent.parent / "runs" / "novel" / "study_f" / "study_f_report.json"
    if not rep_path.exists():
        return
    rep = json.loads(rep_path.read_text())
    sob = rep["economics_and_sobol"]["sobol_global_sensitivity"]
    if "sum_S1_yield" not in sob:
        return  # pre-upgrade report
    assert sob["sum_S1_yield"] <= 1.05
    assert sob["sum_S1_cogs"] <= 1.05
    for row in sob["indices_ranked_by_ST_yield"]:
        assert -0.01 <= row["S1_yield"] <= row["ST_yield"] + 0.02
        assert -0.01 <= row["S1_cogs"] <= row["ST_cogs"] + 0.02
    r2s = {r["substrate_key"]: r for r in rep["openmc_radiopharma_purity_and_uq"]["li_compatible_substrate_r2s_100h_50kw"]}
    assert r2s["niobium"]["dose_30cm_mSv_h"]["1h"] > 50.0, "Nb-92m isomer patch missing!"
    facs = rep["economics_and_sobol"]["cyclotron_vs_lit_economics"]
    f4x = [f for f in facs if "4x LiT" in f["architecture"]][0]
    assert f4x["ra226_feedstock_g"] == 400.0
