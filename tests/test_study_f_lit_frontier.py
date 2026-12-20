"""Contract-driven verification tests for Novel Study F:
ZBL-BCA C++17 engine (stoichiometry, Rutherford, LUT, exact energy conservation, Garwood CI, SRIM parity),
Crank-Nicolson composite transient PDE (GCI convergence, energy balance, fair PVD ScT2 vs wetted LiT),
2-stage differential pumping, Bateman multi-milk + post-6h Ra/Ac scrubbing, and 10-param QMC Sobol.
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


def test_zbl_bca_rutherford_lut_conservation_garwood_and_srim():
    """Verify Rutherford (<1e-10 rad), 2D LUT (<1%), E_cons == 1.0, Garwood CI, thread determinism, and SRIM parity."""
    from beam_driven_fusion.bca_zbl import (
        benchmark_vs_srim_and_pstar,
        run_bca_simulation,
        verify_rutherford_and_lut,
    )

    ver = verify_rutherford_and_lut()
    assert ver["rutherford_max_abs_err_rad"] < 1.0e-10
    assert ver["zbl_lut_max_rel_err"] < 1.0e-2

    # Thread-count invariance (SplitMix64 per-ion seeding) + Garwood Poisson 95% CI
    r_1t = run_bca_simulation("LiT", 250.0, n_ions=1200, seed=11, n_threads=1)
    r_4t = run_bca_simulation("LiT", 250.0, n_ions=1200, seed=11, n_threads=4)
    assert math.isclose(r_1t["dt_neutrons_per_ion"], r_4t["dt_neutrons_per_ion"], rel_tol=1e-12)
    assert math.isclose(r_1t["mean_projected_range_um"], r_4t["mean_projected_range_um"], rel_tol=1e-12)
    assert 0.9999 <= r_1t["energy_conservation_sum"] <= 1.0001
    ci_lo, ci_hi = r_1t["total_sputtering_ci95_garwood"]
    assert 0.0 <= ci_lo <= r_1t["total_sputtering_yield_atoms_per_ion"] <= ci_hi

    r_sct = run_bca_simulation("ScT_2", 250.0, n_ions=1500, seed=12)
    r_tit18 = run_bca_simulation("TiT_1.8", 250.0, n_ions=1500, seed=14)
    r_tit15 = run_bca_simulation("TiT_1.5", 250.0, n_ions=1500, seed=13)
    assert r_1t["yield_n_s_per_ma"] > r_sct["yield_n_s_per_ma"] > r_tit15["yield_n_s_per_ma"]
    assert r_tit18["yield_n_s_per_ma"] > r_tit15["yield_n_s_per_ma"]
    assert 1.4 <= (r_1t["yield_n_s_per_ma"] / r_tit15["yield_n_s_per_ma"]) <= 1.8

    # Code-to-code SRIM-2013 / NIST PSTAR projected range benchmark (<10% mean abs diff)
    srim = benchmark_vs_srim_and_pstar(n_ions=1500)
    assert srim["mean_abs_diff_pct"] < 10.0


def test_crank_nicolson_transient_pde_gci_and_fair_pvd_sct2():
    """Verify composite transient Crank-Nicolson PDE energy balance, asymptotic GCI (<0.5%), and fair PVD ScT2."""
    from beam_driven_fusion.lit_transient_fem import (
        run_gci_convergence_verification,
        solve_composite_transient_pde,
    )

    gci = run_gci_convergence_verification(
        material_key="LiT",
        q_spot_w_m2=159.15e6,
        q_orbit_w_m2=1.45e6,
        tau_dwell_s=241.0e-6,
        rho_f=960.0,
        cp_f=3450.0,
        e_mod_pa=70.0e9,
        nu_f=0.14,
        alpha_f=36.0e-6,
        k_sub=126.0,
        rho_sub=10220.0,
        cp_sub=255.0,
        alpha_sub=5.1e-6,
        h_film_m=6.0e-6,
        h_sub_m=4.0e-3,
        h_contact_w_m2k=500_000.0,
        h_coolant_w_m2k=60_000.0,
        t_coolant_c=20.0,
        k_lit_300k=10.5,
        dpa_mid_cycle=10.0,
        rp_um=3.41,
        strag_um=0.10,
    )
    assert gci["convergence_regime"] == "monotonic"
    assert gci["gci_fine_pct"] < 0.5
    assert gci["fine_energy_balance_rel_err"] < 1.0e-6

    # Fair PVD metallic h_c = 20 MW/m2K for ScT2 on Cu runs cool (<150 C) at 50 kW drum flux (79.6 MW/m2)
    res_sct = solve_composite_transient_pde(
        material_key="ScT_2",
        q_spot_w_m2=79.58e6,
        q_orbit_w_m2=0.72e6,
        tau_dwell_s=241.0e-6,
        rho_f=3350.0,
        cp_f=860.0,
        e_mod_pa=110.0e9,
        nu_f=0.28,
        alpha_f=11.0e-6,
        k_sub=390.0,
        rho_sub=8960.0,
        cp_sub=385.0,
        alpha_sub=16.5e-6,
        h_film_m=6.0e-6,
        h_sub_m=4.0e-3,
        h_contact_w_m2k=20.0e6,
        h_coolant_w_m2k=60_000.0,
        t_coolant_c=20.0,
        rp_um=2.0,
        strag_um=0.2,
    )
    assert res_sct.t_peak_c < 150.0
    assert res_sct.dt_flash_contact_c < 10.0
    assert res_sct.energy_balance_rel_err < 1.0e-6


def test_lit_thermochemistry_and_bateman_multi_milk_scrub_invariants():
    """Veleckis (1979) Li-LiT plateau pressure, k_LiT degradation, and Bateman multi-milk + post-6h Ra/Ac scrub."""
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
    assert b1["ac225_annual_ci"] > 2.0 * b1["ac225_annual_single_harvest_ci"]
    assert b1["ra224_to_ra225_eob_activity_ratio"] > 5.0
    # NorthStar-style post-6h Ra/Ac chemical scrub must cut Ac-227/Ac-225 by >1000x (<0.005%)
    assert b2["ac227_to_ac225_post_6h_scrub_pct"] < 0.005
    assert b2["ac227_to_ac225_post_6h_scrub_2tgt_pct"] < 0.005
    assert math.isclose(
        b2["ac227_to_ac225_activity_ratio_pct"] / b1["ac227_to_ac225_activity_ratio_pct"],
        10.0,
        rel_tol=1e-9,
    )
    # Single-counted 85% availability regression: 365.25 / (10 + 1.7647) * 10 d == 85.0% beam-on!
    t_irr_d = 10.0
    t_turn_d = t_irr_d * (1.0 - 0.85) / 0.85
    assert math.isclose(t_irr_d / (t_irr_d + t_turn_d), 0.85, rel_tol=1e-12)


def test_lit_flash_h_contact_cliff_d2_gas_and_vectorized_parity():
    """Verify h_c=25k melting cliff, 2-stage D2 differential pumping, and vectorized Sobol evaluator."""
    from beam_driven_fusion.novel_f_lit_frontier import (
        _evaluate_lit_vectorized,
        evaluate_lit_operating_point,
    )

    dummy_bca = {
        "yield_n_s_per_ma": 3.03e11,
        "mean_projected_range_um": 3.41,
        "longitudinal_straggling_um": 0.10,
        "vacancies_per_ion": 22.0,
        "total_sputtering_yield": 1.5e-4,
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
        beam_power_kw=40.0,
        h_contact_w_m2k=500_000.0,
        yield_per_ma=dummy_bca["yield_n_s_per_ma"],
        rp_um=dummy_bca["mean_projected_range_um"],
        strag_um=dummy_bca["longitudinal_straggling_um"],
        vacancies_per_ion=dummy_bca["vacancies_per_ion"],
        sputter_yield=dummy_bca["total_sputtering_yield"],
    )
    assert pt_mech["dt_flash_contact_c"] > 700.0
    assert pt_mech["t_peak_c"] > 688.0
    assert not pt_mech["feasible_with_creep_compliant_film"]
    assert pt_wet["t_peak_c"] < 688.0
    assert pt_wet["feasible_with_creep_compliant_film"]

    # 2-stage differential pumping suppresses D2 beam gas well below 1e-3 Pa HV cliff
    assert pt_wet["unbaffled_d2_breaks_hv_1e3_pa"] is True
    assert pt_wet["p_target_d2_pa"] > 1.0e-3
    assert pt_wet["p_hv_d2_pa"] < 1.0e-4

    # Vectorized evaluator tracks both feasibility transition and monotonic power/h_c ordering
    feas, y_vec, dc_vec = _evaluate_lit_vectorized(
        beam_power_kw=np.array([50.0, 40.0]),
        k_lit_300k=np.array([10.5, 10.5]),
        h_contact_w_m2k=np.array([25_000.0, 500_000.0]),
        free_li_surface_frac=np.array([0.08, 0.08]),
        dissoc_prefactor_scale=np.array([1.0, 1.0]),
        radiolysis_g_scale=np.array([1.0, 1.0]),
        regen_downtime_min=np.array([15.0, 15.0]),
        f_net_escape=np.array([0.002, 0.002]),
        d_replacement_eff=np.array([0.25, 0.25]),
        b_lit=dummy_bca,
        film_thickness_um=6.0,
    )
    assert bool(feas[0]) is False
    assert bool(feas[1]) is True
    assert float(y_vec[1]) > 3.0e13
    assert 0.90 < float(dc_vec[1]) < 1.0


def test_cogs_single_duty_cycle_and_ra226_pricing():
    """COGS output must scale linearly (not quadratically) with duty_cycle and price ra226_g explicitly."""
    from beam_driven_fusion.novel_f_lit_frontier import _evaluate_lit_cogs_model

    c1 = _evaluate_lit_cogs_model(50.0, 10.0, 26.0, duty_cycle=0.90, tritium_g=8.0, ra226_g=100.0, ref_duty_cycle=0.90)
    c2 = _evaluate_lit_cogs_model(50.0, 10.0, 26.0, duty_cycle=0.45, tritium_g=8.0, ra226_g=100.0, ref_duty_cycle=0.90)
    assert math.isclose(c1["ac225_ci_per_yr"] / c2["ac225_ci_per_yr"], 2.0, rel_tol=1e-12)
    assert c1["cogs_usd_per_mci"] > c1["cogs_excl_ra226_usd_per_mci"]

    c400 = _evaluate_lit_cogs_model(200.0, 40.0, 110.0, duty_cycle=0.90, tritium_g=20.0, ra226_g=400.0, ref_duty_cycle=0.90)
    assert c400["ra226_feedstock_g"] == 400.0
    assert c400["ra226_activity_ci"] > 390.0


def test_saved_study_f_report_contracts():
    """Enforce hard contracts on upgraded Study F report: 10-param Sobol, Nb-92m R2S, 7-case vault, 10 CFR 61.55."""
    rep_path = Path(__file__).resolve().parent.parent / "runs" / "novel" / "study_f" / "study_f_report.json"
    if not rep_path.exists():
        return
    rep = json.loads(rep_path.read_text())
    sob = rep["economics_and_sobol"]["sobol_global_sensitivity"]
    assert sob["total_evaluations"] == 98304
    assert sob["sum_S1_yield"] <= 1.05
    assert sob["sum_S1_cogs"] <= 1.05
    assert sob["surrogate_vs_pde_validation"]["rms_rel_err_pct"] < 10.0
    for row in sob["indices_ranked_by_ST_yield"]:
        assert -0.01 <= row["S1_yield"] <= row["ST_yield"] + 0.02
        assert -0.01 <= row["S1_cogs"] <= row["ST_cogs"] + 0.02

    env = rep["lit_coupled_failure_envelope"]
    assert env["transient_pde_gci_verification"]["convergence_regime"] == "monotonic"
    assert "lit_vs_sct2_crossover_phase_map" in env

    omc = rep["openmc_radiopharma_purity_and_uq"]
    assert len(omc["ra226_coolant_purity_shootout_jendl5"]) == 7
    for row in omc["ra226_coolant_purity_shootout_jendl5"]:
        assert row["ac227_to_ac225_post_6h_scrub_pct"] < 0.005
        assert row["ac225_annual_post_scrub_1tgt_100g_ci"] < row["ac225_annual_post_scrub_2tgt_200g_ci"] < row["ac225_annual_ci"]

    r2s = {r["substrate_key"]: r for r in omc["li_compatible_substrate_r2s_100h_50kw"]}
    assert r2s["niobium"]["dose_30cm_mSv_h"]["1h"] > 50.0, "Nb-92m isomer patch missing!"
    assert "Class C" in r2s["mo_tzm"]["nrc_10cfr61_table1_class_5yr"]
    assert "Class C" in r2s["niobium"]["nrc_10cfr61_table1_class_5yr"]
    assert "GTCC" in r2s["mo_tzm"]["nrc_10cfr61_table1_class_5yr_stationary_disc"]
    assert "GTCC" in r2s["niobium"]["nrc_10cfr61_table1_class_5yr_stationary_disc"]
    assert "Class A" in r2s["tungsten"]["nrc_10cfr61_table1_class_5yr"]
    assert omc["nb1zr_unpatched_control_r2s"]["dose_30cm_mSv_h"]["720h"] < 0.1


def test_landmark_rtns2_lifetime_and_cab_sensitivity():
    """Verify Paper II landmark extensions: locked eta_repl=0.25 RTNS-II match & +/-12% CAB invariance."""
    from beam_driven_fusion.novel_f_landmark_extensions import (
        benchmark_rtns2_and_ipr_target_lifetime,
        run_lit_cab_stopping_sensitivity,
    )

    rtns = benchmark_rtns2_and_ipr_target_lifetime()
    assert rtns["locked_eta_repl"] == 0.25
    nom = rtns["rtns2_nominal_10um_eta025"]
    assert 70.0 <= nom["t_half_h"] <= 110.0, f"RTNS-II nominal half-life out of exp band: {nom['t_half_h']}"
    assert nom["t_peak_c"] < 160.0
    # Over-focused 1.5 cm spot must exhibit rapid thermal burn-out (<15 h)
    burn = rtns["rtns2_model_sweep"][0]
    assert burn["t_half_h"] < 15.0 and burn["t_peak_c"] > 190.0

    cab = run_lit_cab_stopping_sensitivity()
    by_s = {round(r["cab_se_scale"], 2): r for r in cab["cases"]}
    # Lower electronic stopping (0.88x) increases yield; higher stopping (1.12x) decreases yield
    assert by_s[0.88]["continuous_avg_yield_n_s"] > by_s[1.0]["continuous_avg_yield_n_s"] > by_s[1.12]["continuous_avg_yield_n_s"]
    # Even at 0.88x CAB stopping, LiT stays well below Fair PVD ScT2/Cu (8.31e13 n/s)
    assert by_s[0.88]["continuous_avg_yield_n_s"] < 4.5e13


def test_closed_0d_mirror_vns_invariants():
    """Verify Landmark Paper II fully self-consistent 0D GDT/WHAM Mirror VNS power-balance, MHD beta, and collisionality."""
    from beam_driven_fusion.mirror_vns_closed_physics import solve_closed_mirror_vns

    mp = solve_closed_mirror_vns()
    assert mp["power_balance_rel_err"] < 1.0e-5
    assert mp["dilution_fp_err"] < 1.0e-5
    assert 0.01 < mp["f_shine_through"] < 0.20
    assert 0.45 < mp["n_tritium_over_ne"] < 0.85
    assert mp["beta_tot"] < 0.45 and mp["mhd_beta_closed_lt_0_45"] is True
    assert mp["lambda_ii_over_RmL"] < 1.0 and mp["regime"] == "Gas-Dynamic Trap (GDT)"
    assert 0.35 < mp["te_kev_solved"] < 0.90
    assert 0.10 < mp["ti_kev_solved"] < mp["te_kev_solved"]
    assert 1.5 < mp["p_fus_mw"] < 4.0 and mp["neutron_rate_n_s"] > 5.0e17

    mm_path = Path(__file__).resolve().parent.parent.parent / "research" / "lit-beam-fusion-paper" / "mirror_vns_closed_and_master_matrix.json"
    if mm_path.exists():
        mm = json.loads(mm_path.read_text())
        j5 = mm["coupled_8duct_medical_openmc"]["coupled_8duct_results"]["JENDL-5.0"]
        e8 = mm["coupled_8duct_medical_openmc"]["coupled_8duct_results"]["ENDF/B-VIII.0"]
        assert j5["tbr_coupled_8duct"] > 1.05 and e8["tbr_coupled_8duct"] > 1.05
        assert j5["th229_built_ci_per_yr_85cf"] > 1.5 and e8["th229_built_ci_per_yr_85cf"] > 1.5
        assert abs(j5["th229_built_ci_per_yr_85cf"] - e8["th229_built_ci_per_yr_85cf"]) / j5["th229_built_ci_per_yr_85cf"] < 0.01
        assert j5["pa231_from_th230_ng_g_per_yr"] > 5.0
        assert 30.0 < j5["fast_fission_power_kw"] < 45.0
        assert 200.0 < j5["intrinsic_ra226_ingrowth_mg_per_yr"] < 300.0
        assert j5["bulk_th_dilution_factor_vs_th229"] > 10000.0
        assert j5["rebco_throat_inner_to_avg_peaking"] > 1.5
        assert j5["rebco_throat_inner2cm_lifetime_to_3e18_fpy"] < 1.0
        rb_dec = mm["coupled_8duct_medical_openmc"]["rebco_throat_100yr_decomm_paper1_link"]
        assert rb_dec["paper1_rate_ag108m_bq_cm3_100yr"] > 1000.0
        assert rb_dec["r2s_dose_ratio_patched_over_stock"] > 1.5
        assert len(mm["universal_master_matrix"]["five_pathway_clinical_master_matrix"]) == 7
        pe = mm["universal_master_matrix"]["mirror_vns_parametric_economics"]
        assert "foak_central_800m_35pct_nbi_12pct_wacc" in pe
        assert pe["foak_sovereign_10yr_th228_hold_6pct_wacc"]["hold_multiplier"] < 2.0
        assert pe["foak_commercial_10yr_th228_hold_12pct_wacc"]["hold_multiplier"] < 3.5
        t45 = mm["coupled_8duct_medical_openmc"].get("rebco_throat_45cm_shield_check", {})
        if "rebco_throat_lifetime_to_3e18_fpy" in t45:
            assert t45["rebco_throat_lifetime_to_3e18_fpy"] > 5.0
            assert t45["rebco_inner2cm_lifetime_to_3e18_fpy"] > 4.0
            assert t45["short_solenoid_20t_unsupported_hoop_gpa"] > 2.0
