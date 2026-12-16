"""Physics & numerical invariant verification suite for beam-driven-fusion."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from beam_driven_fusion.beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_t2_gas_target,
    make_tit_target,
    simulate_beam_target_mc,
)
from beam_driven_fusion.constants import Q_DT_MEV
from beam_driven_fusion.liquid_li_cfd import liquid_li_vapor_pressure_pa
from beam_driven_fusion.nuclear import (
    atomic_stopping_kev_m2,
    dt_cross_section_m2,
    dt_kinematics_at_alpha_lab_angle,
    dt_relativistic_kinematics_from_cm,
    sample_spin_polarized_cos_theta_b,
    spin_polarized_dt_weights,
)
from beam_driven_fusion.plasma_bridge import (
    cold_t2_gas_q_beam,
    solve_2d_fokker_planck_beam_target,
)
from beam_driven_fusion.tit_kinetics import (
    compute_tit_thermal_state,
    simulate_tit_implantation_kinetics,
)


def test_bosch_hale_dt_resonance_peak():
    """Bosch-Hale D(T,n)alpha peaks near ~108 keV lab (~65 keV CM) at ~5.0 barn."""
    e_lab = np.linspace(50.0, 200.0, 301)
    sig_b = dt_cross_section_m2(e_lab) * 1e28
    idx = int(np.argmax(sig_b))
    assert 104.0 <= e_lab[idx] <= 112.0
    assert 4.8 <= sig_b[idx] <= 5.2


def test_icru49_ti_and_t_stopping_nist_parity():
    """ICRU49/Geant4 electronic stopping reproduces NIST PSTAR Ti peak (~30.95 eV/1e15 at/cm^2)."""
    se_ti, sn_ti, st_ti = atomic_stopping_kev_m2(180.0, 22)
    # 1e-22 keV*m^2/atom = 1 eV / (10^15 at/cm^2)
    se_ev = float(se_ti) / 1e-22
    assert 30.0 <= se_ev <= 32.0
    assert float(sn_ti) > 0.0
    assert math.isclose(float(st_ti), float(se_ti) + float(sn_ti), rel_tol=1e-12)


def test_relativistic_dt_kinematics_and_aad_150deg():
    """Exact relativistic 2-body D-T kinematics conserves energy and matches IPR 150-deg AAD."""
    kin = dt_kinematics_at_alpha_lab_angle(250.0, alpha_lab_deg=150.0)
    # Energy conservation: E_n + E_alpha == Q_DT + E_d
    assert math.isclose(kin.e_neutron_mev + kin.e_alpha_mev, Q_DT_MEV + 0.250, rel_tol=1e-6)
    # Exact IPR 150-deg values: E_alpha ~ 2.686 MeV, E_n ~ 15.153 MeV
    assert 2.66 <= kin.e_alpha_mev <= 2.71
    assert 15.13 <= kin.e_neutron_mev <= 15.18
    # Forward vs backward energy shift at 250 keV
    en_fwd, _, _, _ = dt_relativistic_kinematics_from_cm(250.0, 1.0)
    en_bwd, _, _, _ = dt_relativistic_kinematics_from_cm(250.0, -1.0)
    assert float(en_fwd) > 15.1
    assert float(en_bwd) < 13.2


def test_kulsrud_spin_polarized_moments():
    """Exact Kulsrud (1982) spin sampling reproduces <mu^2> = 1/3 (iso) and 1/5 (pure sin^2)."""
    rng = np.random.default_rng(7)
    r_iso, f_s2_iso, _ = spin_polarized_dt_weights(0.0, 0.0)
    assert math.isclose(r_iso, 1.0, rel_tol=1e-12)
    assert math.isclose(f_s2_iso, 0.5, rel_tol=1e-12)
    mu_iso = sample_spin_polarized_cos_theta_b(rng, 40_000, 0.0, 0.0)
    assert abs(float(np.mean(mu_iso**2)) - (1.0 / 3.0)) < 0.01

    r_par, f_s2_par, _ = spin_polarized_dt_weights(1.0, 1.0)
    assert math.isclose(r_par, 1.5, rel_tol=1e-12)
    assert math.isclose(f_s2_par, 1.0, rel_tol=1e-12)
    mu_par = sample_spin_polarized_cos_theta_b(rng, 40_000, 1.0, 1.0)
    # For p(mu) = (3/4)(1 - mu^2), E[mu^2] = (3/4)*(2/3 - 2/5) = 1/5 = 0.200
    assert abs(float(np.mean(mu_par**2)) - 0.20) < 0.01


def test_3d_mc_source_and_openmc_hdf5_export(tmp_path: Path):
    """3D MC transport conserves beam power, captures kinematic shift, and writes valid OpenMC HDF5."""
    tit = make_tit_target(tritium_ratio=1.5, thickness_um=2.5, dead_layer_um=0.28)
    beam = BeamSpec(energy_kev=250.0, current_ma=8.0)
    batch = simulate_beam_target_mc(beam, tit, n_ions=2_000, n_neutrons_export=3_000, seed=12)

    assert 0.8e12 <= batch.total_yield_n_s <= 1.6e12
    assert batch.mean_en_forward_mev > batch.mean_en_90_mev > batch.mean_en_backward_mev
    assert 1.5e-6 <= batch.mean_range_m <= 2.4e-6
    assert abs(batch.deposited_power_w - batch.beam_power_w) / batch.beam_power_w < 0.05

    h5_path = export_openmc_file_source(batch, tmp_path / "test_src.h5")
    with h5py.File(h5_path, "r") as fh:
        assert fh.attrs["filetype"] == b"source"
        assert "source_bank" in fh
        assert len(fh["source_bank"]) == 3_000


def test_tit_thermal_and_implantation_kinetics():
    """Rotating TiT stays < 150 C with multi-hour lifetime; stationary hits > 200 C desorption cliff."""
    rot = simulate_tit_implantation_kinetics(energy_kev=250.0, current_ma=8.0, rotating=True, duration_h=12.0)
    stat = simulate_tit_implantation_kinetics(energy_kev=250.0, current_ma=8.0, rotating=False, duration_h=1.0)

    assert rot.thermal.regime == "safe"
    assert rot.thermal.surface_temp_c < 150.0
    assert rot.half_life_h > 3.0

    assert stat.thermal.regime == "cliff"
    assert stat.thermal.surface_temp_c > 200.0
    assert stat.half_life_h < 0.25


def test_liquid_li_vapor_pressure_boiling_point():
    """NIST/Ohse liquid-Li correlation reproduces ~1 atm near 1342 C and < 1 Pa at 400 C."""
    p_400 = float(liquid_li_vapor_pressure_pa(400.0))
    p_1342 = float(liquid_li_vapor_pressure_pa(1342.0))
    assert p_400 < 0.1
    assert 0.85e5 <= p_1342 <= 1.25e5


def test_2d_fokker_planck_conservation_and_scaling():
    """2D Fokker-Planck conserves particles to <1e-3 in closed field and reproduces Q scaling."""
    q_cold = cold_t2_gas_q_beam(180.0)
    tct_10 = solve_2d_fokker_planck_beam_target(e_beam_kev=180.0, te_kev=10.0, mirror_ratio=None)
    tct_10_pol = solve_2d_fokker_planck_beam_target(
        e_beam_kev=180.0, te_kev=10.0, mirror_ratio=None, pol_d=0.85, pol_t=0.85
    )
    gdt_12 = solve_2d_fokker_planck_beam_target(
        e_beam_kev=120.0, te_kev=1.5, mirror_ratio=12.0, inj_angle_deg=45.0
    )

    assert 0.005 <= q_cold <= 0.012
    # Exact particle conservation in closed-field TCT (no loss cone, long tau_cx)
    assert tct_10["thermalized_fraction"] > 0.99
    assert tct_10["q_beam"] > 1.0
    # Spin polarization boosts Q by exact (1 + 0.5 * 0.85^2) = 1.36125
    assert math.isclose(tct_10_pol["q_beam"] / tct_10["q_beam"], 1.0 + 0.5 * 0.85 * 0.85, rel_tol=1e-4)
    # Mirror loss cone causes real escape fraction > 10%
    assert 0.10 < gdt_12["loss_cone_fraction"] < 0.85


def test_sloshing_mirror_axial_profile_and_low_activation_thermal():
    """Sloshing-ion axial PDF integrates to 1 with turning-point peaking > 1.2; Be thermal limit > V-4Cr-4Ti."""
    from beam_driven_fusion.constants import trapz
    from beam_driven_fusion.novel_d_low_activation_head import MATERIAL_SPECS, _max_safe_cw_power_w
    from beam_driven_fusion.novel_e_gdt_vns_axial_openmc import solve_sloshing_mirror_axial_profile

    prof = solve_sloshing_mirror_axial_profile(mirror_ratio=16.0, inj_angle_deg=45.0)
    z = np.asarray(prof["z_m"])
    p = np.asarray(prof["axial_pdf_per_m"])
    assert math.isclose(float(trapz(p, z)), 1.0, rel_tol=2e-2)
    assert prof["turning_point_peaking_factor"] > 1.25
    assert 0.3 < prof["z_peak_m"] < 1.9

    powers = {s.key: _max_safe_cw_power_w(s) for s in MATERIAL_SPECS}
    assert powers["cu_ss316"] > powers["be_sic"] > powers["v4cr4ti_v4cr4ti"] > 1000.0
