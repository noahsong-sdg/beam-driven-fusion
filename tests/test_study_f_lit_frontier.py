"""Verification tests for Novel Study F: ZBL-BCA C++17 engine, LiT thermochemistry, and Ac-225/Ac-227 Bateman kinetics."""

from __future__ import annotations

import math
import shutil

import pytest


def test_lit_thermochemistry_and_bateman_ac225_invariants():
    """Veleckis (1979) Li-LiT plateau pressure, k_LiT degradation, and Bateman Ac-225/Ac-227 scaling."""
    from beam_driven_fusion.novel_f_lit_frontier import (
        _bateman_ac225_ac227_from_rates,
        lit_plateau_t2_pressure_pa,
        lit_thermal_conductivity_w_mk,
    )

    p_h_500 = float(lit_plateau_t2_pressure_pa(500.0, "H"))
    p_t_500 = float(lit_plateau_t2_pressure_pa(500.0, "T"))
    p_t_280 = float(lit_plateau_t2_pressure_pa(280.0, "T"))
    assert 5.0 <= p_h_500 <= 30.0
    assert 1.5 <= (p_t_500 / p_h_500) <= 3.0
    assert p_t_280 < 1.0e-3 < p_t_500

    k300 = lit_thermal_conductivity_w_mk(27.0, dpa=0.0)
    k500 = lit_thermal_conductivity_w_mk(500.0, dpa=0.0)
    k500_irr = lit_thermal_conductivity_w_mk(500.0, dpa=10.0)
    assert 8.0 <= k300 <= 12.0
    assert 2.5 <= k500 <= 5.0
    assert k500_irr < k500 < k300

    b1 = _bateman_ac225_ac227_from_rates(r_n2n_per_s=1.0e12, r_ng_per_s=1.0e11)
    b2 = _bateman_ac225_ac227_from_rates(r_n2n_per_s=1.0e12, r_ng_per_s=1.0e12)
    assert b1["ac225_annual_ci"] > 0.0
    assert math.isclose(
        b2["ac227_to_ac225_activity_ratio_pct"] / b1["ac227_to_ac225_activity_ratio_pct"],
        10.0,
        rel_tol=1e-9,
    )


def test_zbl_bca_rutherford_and_stopping_ordering():
    """Verify Gauss-Legendre ZBL-BCA Rutherford parity (<1e-10 rad), energy conservation, and LiT > ScT2 > TiT."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not installed in this container; runs on host with g++")

    from beam_driven_fusion.bca_zbl import run_bca_simulation, verify_rutherford_quadrature

    assert verify_rutherford_quadrature() < 1.0e-10
    r_lit = run_bca_simulation("LiT", 250.0, n_ions=1500, seed=11)
    r_sct = run_bca_simulation("ScT_2", 250.0, n_ions=1500, seed=12)
    r_tit = run_bca_simulation("TiT_1.5", 250.0, n_ions=1500, seed=13)
    assert 0.995 <= r_lit["energy_conservation_sum"] <= 1.005
    assert r_lit["yield_n_s_per_ma"] > r_sct["yield_n_s_per_ma"] > r_tit["yield_n_s_per_ma"]
    assert 1.6 <= (r_lit["yield_n_s_per_ma"] / r_tit["yield_n_s_per_ma"]) <= 2.0
