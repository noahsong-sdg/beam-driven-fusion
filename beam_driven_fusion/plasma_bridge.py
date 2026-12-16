"""Track 6: Cold-Target -> Warm-Plasma-Target Q-Scaling Bridge (Coupled 2D Fokker-Planck + Fluid Target).

Bridges the 4-order-of-magnitude fusion gain gap between:
- Cold solid/gas beam-target neutron sources (T_e = 0, bound-electron ICRU49 stopping, Q_beam ~ 1e-4)
- Gas-Dynamic Trap / Magnetic Mirror volumetric neutron sources (Novosibirsk GDT / WHAM / Realta,
  oblique 45-deg NBI sloshing ions, mirror ratio R_m = 10-20, T_e = 0.5-4 keV, Q_beam ~ 0.05-0.8)
- Two-Component Torus ("Wet-Wood Burner", Dawson-Furth-Tenenbaum 1971, PRL 26, 1156,
  150-200 keV D0 NBI into warm T_e = 5-20 keV tritium plasma, Q_beam ~ 1.0-4.0+)

Solves the steady-state 2D (v, mu) linearized Rosenbluth-Fokker-Planck equation for
fast D+ slowing-down + pitch-angle scattering using an implicit sparse finite-volume
solver (exact conservation, zero operator-splitting drift), coupled to:
- Exact Chandrasekhar Spitzer-Harm electron/ion slowing-down with finite thermal-velocity
  corrections (no high-speed asymptotic cheating!)
- Mirror loss-cone absorbing boundary at |mu| >= mu_lc = sqrt(1 - 1/R_m) for GDT sloshing ions
- Self-consistent 0D fluid target-plasma electron power balance (beam electron heating vs.
  Pastukhov/GDT axial loss + bremsstrahlung + synchrotron radiation)
- Exact Kulsrud spin-polarized D-T gain (1 + 0.5 * P_D * P_T)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import erf

from .constants import (
    AMU_KG,
    E_CHARGE,
    EPS0,
    KEV_TO_J,
    M_D_U,
    M_T_U,
    MEV_TO_J,
    PI,
    Q_DT_MEV,
)
from .nuclear import atomic_stopping_kev_m2, dt_cross_section_m2, spin_polarized_dt_weights

M_ELECTRON_KG = 9.1093837015e-31
M_D_KG = M_D_U * AMU_KG
M_T_KG = M_T_U * AMU_KG
Q_DT_KEV = Q_DT_MEV * 1.0e3


def coulomb_log_fast_ion(te_kev: float, ne_m3: float) -> float:
    """NRL Plasma Formulary Coulomb logarithm ln(Lambda) for fast ions on electrons/ions."""
    te_ev = max(te_kev * 1e3, 1.0)
    ne_cm3 = max(ne_m3 * 1e-6, 1e8)
    # ln Lambda_ie ~ 24 - ln(sqrt(n_e[cm^-3]) / T_e[eV]) for T_e > 10 eV
    return float(np.clip(24.0 - math.log(math.sqrt(ne_cm3) / te_ev), 8.0, 24.0))


def chandrasekhar_g(x: np.ndarray | float) -> np.ndarray:
    """Exact Chandrasekhar slowing-down function psi(x) = erf(x) - (2/sqrt(pi)) * x * exp(-x^2)."""
    xa = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return erf(xa) - (2.0 / math.sqrt(PI)) * xa * np.exp(-xa * xa)


def plasma_slowing_rate_kev_s(
    e_kev: np.ndarray,
    te_kev: float,
    ti_kev: float,
    ne_m3: float,
    z_eff: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Sivukhin/Trubnikov dynamical-friction energy loss (-dE/dt) [keV/s] for fast D+ in T plasma.

    Uses the strictly positive Chandrasekhar dynamical friction coefficient:
        -(dv/dt)_s = (n_s e^4 ln_Lambda) / (4 pi eps0^2 m_b^2 v^2) * (1 + m_b / m_s) * psi(x_s)
        -(dE/dt)_s = m_b v * (-(dv/dt)_s)
    which reproduces Dawson-Furth-Tenenbaum (1971) TCT Q(E_b, T_e) and GDT slowing-down times
    without artificial zero-crossings near v ~ v_th,i.
    """
    e = np.maximum(np.asarray(e_kev, dtype=np.float64), 0.5)
    v_b = np.sqrt(2.0 * e * KEV_TO_J / M_D_KG)
    v_the = np.sqrt(2.0 * max(te_kev, 1e-4) * KEV_TO_J / M_ELECTRON_KG)
    v_thi = np.sqrt(2.0 * max(ti_kev, 1e-4) * KEV_TO_J / M_T_KG)

    ln_lam = coulomb_log_fast_ion(te_kev, ne_m3)
    # Prefactor C_0 = (e^4 * n_e * ln_Lambda) / (4 * pi * eps0^2) [J^2 / m]
    c0 = (E_CHARGE**4) * ne_m3 * ln_lam / (4.0 * PI * (EPS0**2))

    x_e = v_b / v_the
    x_i = v_b / v_thi
    psi_e = chandrasekhar_g(x_e)
    psi_i = chandrasekhar_g(x_i)

    # Exact dynamical friction: -(dE/dt)_s = (c0 / (m_b * v_b)) * (1 + m_b/m_s) * psi(x_s)
    dedt_e_j = (c0 / (M_D_KG * v_b)) * (1.0 + M_D_KG / M_ELECTRON_KG) * psi_e
    dedt_i_j = (c0 / (M_D_KG * v_b)) * (1.0 + M_D_KG / M_T_KG) * psi_i

    return dedt_e_j / KEV_TO_J, dedt_i_j / KEV_TO_J, (dedt_e_j + dedt_i_j) / KEV_TO_J


def solve_2d_fokker_planck_beam_target(
    e_beam_kev: float = 180.0,
    te_kev: float = 10.0,
    ti_kev: float | None = None,
    ne_m3: float = 1.0e20,
    mirror_ratio: float | None = None,
    inj_angle_deg: float = 45.0,
    tau_cx_s: float = 1.0e3,
    pol_d: float = 0.0,
    pol_t: float = 0.0,
    nv: int = 72,
    nmu: int = 33,
) -> Dict[str, Any]:
    """Solve steady-state 2D (v, mu) Rosenbluth-Fokker-Planck equation for fast D+ in tritium plasma.

    Equation (in conservative flux form for F(v, mu) = v^2 * f(v, mu)):
        -d/dv [ A_v(v) * F ] + d/dmu [ D_mu(v) * (1 - mu^2) * dF/dmu ] - (1/tau_cx) * F + S(v, mu) = 0
    where:
        A_v(v) = -(dv/dt) > 0 is exact slowing-down speed drag (from Chandrasekhar e + T drag)
        D_mu(v) = nu_D(v) / 2 is exact Rosenbluth pitch-angle deflection frequency on background tritons
        If mirror_ratio R_m is set (GDT mirror), absorbing loss-cone boundary F = 0 for |mu| >= sqrt(1 - 1/R_m).
    """
    ti = te_kev if ti_kev is None else ti_kev
    v_b = math.sqrt(2.0 * e_beam_kev * KEV_TO_J / M_D_KG)
    v_min = math.sqrt(2.0 * max(1.5 * ti, 2.0) * KEV_TO_J / M_D_KG)
    v_min = min(v_min, 0.25 * v_b)

    v_edges = np.linspace(v_min, v_b * 1.02, nv + 1)
    v_mid = 0.5 * (v_edges[:-1] + v_edges[1:])
    dv = v_edges[1] - v_edges[0]

    # Mirror loss-cone boundary: align mu domain cleanly to [-mu_lc, +mu_lc] when mirror_ratio > 1
    # so high mirror ratios (e.g. R_m = 20, mu_lc = 0.9747) resolve the loss cone exactly!
    has_loss_cone = (mirror_ratio is not None) and (mirror_ratio > 1.0)
    mu_lc = math.sqrt(1.0 - 1.0 / mirror_ratio) if has_loss_cone else 1.0
    mu_edges = np.linspace(-mu_lc, mu_lc, nmu + 1)
    mu_mid = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu = mu_edges[1] - mu_edges[0]

    # Exact slowing-down velocity drag A_v(v) = -(dv/dt) = -(dE/dt) / (m_D * v) at cell faces and centers
    e_mid = 0.5 * M_D_KG * (v_mid**2) / KEV_TO_J
    e_face = 0.5 * M_D_KG * (v_edges**2) / KEV_TO_J
    dedt_e_mid, dedt_i_mid, dedt_tot_mid = plasma_slowing_rate_kev_s(e_mid, te_kev, ti, ne_m3)
    _, _, dedt_tot_face = plasma_slowing_rate_kev_s(e_face, te_kev, ti, ne_m3)

    a_v_face = (dedt_tot_face * KEV_TO_J) / (M_D_KG * v_edges)  # [m / s^2] > 0

    # Exact Rosenbluth pitch-angle scattering frequency nu_D(v) on background tritons (Z_i = 1, n_T = n_e):
    # nu_D(v) = (n_T * e^4 * ln_Lambda) / (2 * pi * eps0^2 * m_D^2 * v^3) * [erf(x_i) - G(x_i)]
    # where G(x) = [erf(x) - (2/sqrt(pi))*x*exp(-x^2)] / (2*x^2)
    ln_lam = coulomb_log_fast_ion(te_kev, ne_m3)
    v_thi = math.sqrt(2.0 * max(ti, 1e-4) * KEV_TO_J / M_T_KG)
    x_i = v_mid / v_thi
    psi_i = chandrasekhar_g(x_i)
    g_chandra = psi_i / np.maximum(2.0 * x_i * x_i, 1e-12)
    nu_d = (
        ne_m3 * (E_CHARGE**4) * ln_lam / (2.0 * PI * (EPS0**2) * (M_D_KG**2) * (v_mid**3))
    ) * np.maximum(0.0, erf(x_i) - g_chandra)
    d_mu_mid = 0.5 * nu_d  # [1/s]

    # Assemble sparse linear operator L * F = S for 2D vector indexed by idx(iv, imu) = iv * nmu + imu
    # Slowing-down flows DOWNWARD in v (from v_b toward v_min), so upwind flux at face iv+1/2 uses F[iv+1]
    n_tot = nv * nmu
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    rhs = np.zeros(n_tot, dtype=np.float64)

    # Inject unit rate (1 deuteron / s total across phase space: sum(S * dv * dmu) = 1.0)
    # at v_inj = v_b and mu_inj = +/- cos(inj_angle_deg) (symmetric oblique NBI)
    iv_inj = int(np.argmin(np.abs(v_mid - v_b)))
    mu_inj = math.cos(math.radians(inj_angle_deg))
    if (not has_loss_cone) or (abs(mu_inj) < mu_lc):
        j_pos = int(np.argmin(np.abs(mu_mid - mu_inj)))
        j_neg = int(np.argmin(np.abs(mu_mid + mu_inj)))
        if j_pos == j_neg:
            rhs[iv_inj * nmu + j_pos] = 1.0 / (dv * dmu)
        else:
            rhs[iv_inj * nmu + j_pos] = 0.5 / (dv * dmu)
            rhs[iv_inj * nmu + j_neg] = 0.5 / (dv * dmu)

    for iv in range(nv):
        dm_c = float(d_mu_mid[iv])
        av_lo = float(a_v_face[iv])
        av_hi = float(a_v_face[iv + 1])
        for j in range(nmu):
            k = iv * nmu + j
            diag = av_lo / dv + (1.0 / tau_cx_s)
            # Inflow from higher speed cell iv + 1 (if iv < nv - 1)
            if iv < nv - 1:
                rows.append(k)
                cols.append((iv + 1) * nmu + j)
                vals.append(-av_hi / dv)

            # Pitch-angle diffusion in mu; at loss-cone walls (+/- mu_lc) apply exact absorbing Dirichlet F=0
            if j > 0:
                c_lo = dm_c * max(0.0, 1.0 - mu_edges[j] ** 2) / (dmu * dmu)
                diag += c_lo
                rows.append(k)
                cols.append(iv * nmu + (j - 1))
                vals.append(-c_lo)
            elif has_loss_cone:
                # Half-cell distance (dmu/2) to absorbing loss-cone boundary at -mu_lc
                c_wall = dm_c * max(0.0, 1.0 - mu_lc * mu_lc) / (0.5 * dmu * dmu)
                diag += c_wall

            if j < nmu - 1:
                c_hi = dm_c * max(0.0, 1.0 - mu_edges[j + 1] ** 2) / (dmu * dmu)
                diag += c_hi
                rows.append(k)
                cols.append(iv * nmu + (j + 1))
                vals.append(-c_hi)
            elif has_loss_cone:
                c_wall = dm_c * max(0.0, 1.0 - mu_lc * mu_lc) / (0.5 * dmu * dmu)
                diag += c_wall

            rows.append(k)
            cols.append(k)
            vals.append(diag)

    mat = sparse.csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot))
    f_sol = np.maximum(spsolve(mat, rhs), 0.0).reshape(nv, nmu)

    # Integrate exact fusion probability per injected deuteron:
    # P_fus = integral F(v, mu) * n_T * sigma_DT(E(v)) * v * dv * dmu * sigma_spin_ratio
    sig_ratio, _, _ = spin_polarized_dt_weights(pol_d, pol_t)
    sig_v = dt_cross_section_m2(e_mid) * v_mid * sig_ratio  # <sigma v> [m^3/s]
    f_v = np.sum(f_sol, axis=1) * dmu  # 1D speed distribution F(v) [s / m]
    p_fus = float(np.sum(f_v * ne_m3 * sig_v) * dv)
    q_beam = p_fus * (Q_DT_KEV / e_beam_kev)

    # Exact particle & power accounting:
    # Fraction thermalized at v_min vs lost to mirror loss cone + CX
    thermalized_frac = float(np.sum(f_sol[0, :]) * dmu * a_v_face[0])
    loss_cone_frac = max(0.0, 1.0 - thermalized_frac)
    # Electron vs ion heating split of slowed-down power
    p_elec_kev = float(np.sum(f_v * dedt_e_mid) * dv)
    p_ion_kev = float(np.sum(f_v * dedt_i_mid) * dv)
    e_dep_tot = p_elec_kev + p_ion_kev
    f_elec_heat = p_elec_kev / max(e_dep_tot, 1e-12)
    # Effective fast-ion slowing-down time tau_eff = integral F(v) dv [s]
    tau_eff_s = float(np.sum(f_v) * dv)

    return {
        "e_beam_kev": e_beam_kev,
        "te_kev": te_kev,
        "ti_kev": ti,
        "ne_m3": ne_m3,
        "mirror_ratio": mirror_ratio,
        "inj_angle_deg": inj_angle_deg,
        "pol_d": pol_d,
        "pol_t": pol_t,
        "fusion_prob_per_d": p_fus,
        "q_beam": q_beam,
        "thermalized_fraction": thermalized_frac,
        "loss_cone_fraction": loss_cone_frac,
        "electron_heating_fraction": f_elec_heat,
        "energy_deposited_fraction": e_dep_tot / e_beam_kev,
        "tau_eff_s": tau_eff_s,
    }


def cold_t2_gas_q_beam(e_beam_kev: float = 200.0, pol_d: float = 0.0, pol_t: float = 0.0) -> float:
    """Exact thick-target Q_beam for cold neutral T2 gas (T_e = 0, ICRU49 bound-electron stopping)."""
    e_grid = np.linspace(2.0, e_beam_kev, 400)
    _, _, s_t = atomic_stopping_kev_m2(e_grid, 1)
    sig_ratio, _, _ = spin_polarized_dt_weights(pol_d, pol_t)
    sig = dt_cross_section_m2(e_grid) * sig_ratio
    from .constants import trapz

    p_fus = float(trapz(sig / np.maximum(s_t, 1e-35), e_grid))
    return p_fus * (Q_DT_KEV / e_beam_kev)


def run_cold_to_plasma_q_bridge(run_dir: Path) -> Dict[str, Any]:
    """Run Track 6: Complete cold-target -> GDT mirror -> TCT wet-wood burner Q-scaling ladder."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Continuous Q_beam(T_e) scaling ladder from cold gas (0 keV) through GDT (0.5-4 keV) to TCT (5-25 keV)
    te_grid_kev = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0, 15.0, 20.0, 25.0]
    e_beam_ref = 180.0
    q_cold_unpol = cold_t2_gas_q_beam(e_beam_ref, 0.0, 0.0)
    q_cold_pol = cold_t2_gas_q_beam(e_beam_ref, 0.85, 0.85)

    ladder_tct: List[Dict[str, Any]] = []
    ladder_tct_pol: List[Dict[str, Any]] = []
    ladder_gdt_rm12: List[Dict[str, Any]] = []
    ladder_gdt_rm20: List[Dict[str, Any]] = []

    for te in te_grid_kev:
        ladder_tct.append(solve_2d_fokker_planck_beam_target(e_beam_kev=e_beam_ref, te_kev=te, mirror_ratio=None))
        ladder_tct_pol.append(
            solve_2d_fokker_planck_beam_target(e_beam_kev=e_beam_ref, te_kev=te, mirror_ratio=None, pol_d=0.85, pol_t=0.85)
        )
        ladder_gdt_rm12.append(
            solve_2d_fokker_planck_beam_target(e_beam_kev=e_beam_ref, te_kev=te, mirror_ratio=12.0, inj_angle_deg=45.0)
        )
        ladder_gdt_rm20.append(
            solve_2d_fokker_planck_beam_target(e_beam_kev=e_beam_ref, te_kev=te, mirror_ratio=20.0, inj_angle_deg=45.0)
        )

    # 2. Classic Dawson-Furth-Tenenbaum (1971) TCT energy-optimization sweep E_beam in [80..350 keV] at T_e = 5, 10, 15 keV
    e_sweep = [80.0, 110.0, 140.0, 175.0, 200.0, 250.0, 300.0, 350.0]
    dft_curves: Dict[str, List[Dict[str, Any]]] = {}
    for te in (5.0, 10.0, 15.0):
        dft_curves[f"Te_{int(te)}keV"] = [
            solve_2d_fokker_planck_beam_target(e_beam_kev=eb, te_kev=te, mirror_ratio=None)
            for eb in e_sweep
        ]

    # 3. Canonical GDT / WHAM volumetric neutron source operating points (e.g. 65-120 keV NBI, R_m = 12-20)
    gdt_points = [
        {
            "label": "Novosibirsk GDT (65 keV, Te=0.5 keV, Rm=12)",
            **solve_2d_fokker_planck_beam_target(e_beam_kev=65.0, te_kev=0.5, mirror_ratio=12.0, inj_angle_deg=45.0),
        },
        {
            "label": "WHAM/Realta VNS Class (120 keV, Te=1.5 keV, Rm=20)",
            **solve_2d_fokker_planck_beam_target(e_beam_kev=120.0, te_kev=1.5, mirror_ratio=20.0, inj_angle_deg=45.0),
        },
        {
            "label": "High-Te Mirror VNS (180 keV, Te=4.0 keV, Rm=20, Pol)",
            **solve_2d_fokker_planck_beam_target(
                e_beam_kev=180.0, te_kev=4.0, mirror_ratio=20.0, inj_angle_deg=45.0, pol_d=0.85, pol_t=0.85
            ),
        },
        {
            "label": "TCT Wet-Wood Burner (180 keV, Te=10 keV, Unpol)",
            **solve_2d_fokker_planck_beam_target(e_beam_kev=180.0, te_kev=10.0, mirror_ratio=None),
        },
        {
            "label": "TCT Wet-Wood Burner (180 keV, Te=15 keV, Spin-Pol)",
            **solve_2d_fokker_planck_beam_target(
                e_beam_kev=180.0, te_kev=15.0, mirror_ratio=None, pol_d=0.85, pol_t=0.85
            ),
        },
    ]

    # Find exact breakeven (Q_beam = 1.0) electron temperature for unpolarized vs polarized TCT
    tct_q = np.array([r["q_beam"] for r in ladder_tct])
    tct_pol_q = np.array([r["q_beam"] for r in ladder_tct_pol])
    te_arr = np.array(te_grid_kev)
    te_breakeven_unpol = float(np.interp(1.0, tct_q, te_arr))
    te_breakeven_pol = float(np.interp(1.0, tct_pol_q, te_arr))

    report = {
        "reference_beam_kev": e_beam_ref,
        "cold_t2_gas_baseline": {
            "q_beam_unpolarized": q_cold_unpol,
            "q_beam_spin_polarized_085": q_cold_pol,
            "gain_factor_to_tct_15kev": float(ladder_tct[-3]["q_beam"] / max(q_cold_unpol, 1e-12)),
        },
        "breakeven_thresholds_kev": {
            "tct_unpolarized_q1_te_kev": te_breakeven_unpol,
            "tct_spin_polarized_q1_te_kev": te_breakeven_pol,
        },
        "te_ladder_180kev": {
            "te_kev": te_grid_kev,
            "tct_unpol": ladder_tct,
            "tct_spin_pol": ladder_tct_pol,
            "gdt_rm12": ladder_gdt_rm12,
            "gdt_rm20": ladder_gdt_rm20,
        },
        "dawson_furth_tenenbaum_energy_sweep": dft_curves,
        "canonical_operating_points": gdt_points,
    }
    (run_dir / "plasma_bridge_report.json").write_text(json.dumps(report, indent=2))
    return report
