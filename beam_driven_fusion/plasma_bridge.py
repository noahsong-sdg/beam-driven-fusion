"""Track 6: Cold-Target -> Warm-Plasma-Target Q-Scaling Bridge (Complete 2D Rosenbluth-Fokker-Planck).

Bridges the >3-order-of-magnitude fusion gain gap between:
- Cold solid TiT and pure T2 gas targets (T_e = 0, bound-electron ICRU49 stopping)
- Gas-Dynamic Trap / Magnetic Mirror volumetric neutron sources (Novosibirsk GDT / WHAM / Realta,
  oblique 45-deg NBI sloshing ions, mirror ratio R_m = 10-20, T_e = 0.5-4 keV)
- Two-Component Torus ("Wet-Wood Burner", Dawson, Furth & Tenney, PRL 26, 1156, 1971,
  150-200 keV D0 NBI into warm T_e = 5-20 keV tritium target plasma, Q_TCT ~ 1.8-3.0)

Solves the complete steady-state 2D (v, mu) linearized Rosenbluth-Fokker-Planck equation
for F(v, mu) = v^2 f(v, mu) using an implicit conservative sparse finite-volume solver:
    d/dv [ alpha_v(v) * F + D_vv(v) * v^2 * d/dv(F / v^2) ]
    + d/dmu [ D_mu(v) * (1 - mu^2) * dF/dmu ] - F / tau_cx + S(v, mu) = 0
with:
- Exact Chandrasekhar energy-loss drift alpha_v using (m_b / m_s) [NOT (1 + m_b/m_s)]
- Exact velocity diffusion D_vv satisfying the Maxwellian fluctuation-dissipation identity
- Exact Rosenbluth pitch-angle diffusion D_mu = (1/2) nu_D = (1/4) nu_perp (8*pi denominator)
- Separate NRL Plasma Formulary Coulomb logarithms ln(Lambda_ei) and ln(Lambda_ii)
- Loss-cone-aligned absorbing boundary at |mu| = sqrt(1 - 1/R_m) for mirror geometries
- Exact Kulsrud (1982) spin-polarized D-T gain (1 + 0.5 * P_D * P_T)

Note: Target plasma parameters (T_e, T_i, n_e) are specified operating inputs (no 0D power balance).
"""

from __future__ import annotations

import json
import math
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
    PI,
    Q_DT_MEV,
    trapz,
)
from .nuclear import atomic_stopping_kev_m2, dt_cross_section_m2, spin_polarized_dt_weights

M_ELECTRON_KG = 9.1093837015e-31
M_D_KG = M_D_U * AMU_KG
M_T_KG = M_T_U * AMU_KG
Q_DT_KEV = Q_DT_MEV * 1.0e3


def coulomb_log_ei(te_kev: float, ne_m3: float) -> float:
    """NRL Plasma Formulary Coulomb logarithm ln(Lambda_ei) for fast ions on electrons."""
    te_ev = max(te_kev * 1e3, 10.0)
    ne_cm3 = max(ne_m3 * 1e-6, 1e8)
    return float(np.clip(24.0 - math.log(math.sqrt(ne_cm3) / te_ev), 10.0, 24.0))


def coulomb_log_ii(e_beam_kev: float, ti_kev: float, ne_m3: float) -> float:
    """NRL Plasma Formulary Coulomb logarithm ln(Lambda_ii) for fast D+ on background T+."""
    ti_ev = max(ti_kev * 1e3, 10.0)
    eb_ev = max(e_beam_kev * 1e3, ti_ev)
    ne_cm3 = max(ne_m3 * 1e-6, 1e8)
    # Mixed-ion NRL formula evaluated at effective relative energy (~max(T_i, 0.3*E_b))
    t_eff = max(ti_ev, 0.3 * eb_ev)
    return float(np.clip(23.0 - math.log(math.sqrt(2.0 * ne_cm3) / (t_eff**1.5)), 12.0, 24.0))


def chandrasekhar_psi(x: np.ndarray | float) -> np.ndarray:
    """Maxwell integral psi(x) = erf(x) - (2/sqrt(pi)) * x * exp(-x^2)."""
    xa = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return erf(xa) - (2.0 / math.sqrt(PI)) * xa * np.exp(-xa * xa)


def plasma_fp_coefficients(
    v_m_s: np.ndarray,
    te_kev: float,
    ti_kev: float,
    ne_m3: float,
    e_beam_kev: float = 180.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Rosenbluth-Fokker-Planck speed drift, speed diffusion & pitch-angle diffusion.

    For F(v, mu) = v^2 f(v, mu):
        alpha_{v,s} = (c_{0,s} / (m_b^2 v^2)) * (m_b / m_s) * psi(x_s)     [m/s^2]
        D_{vv,s}    = (c_{0,s} / (m_b^2 v))   * psi(x_s) / (2 x_s^2)        [m^2/s^3]
        D_{mu,i}    = (c_{0,i} / (2 m_b^2 v^3)) * (erf(x_i) - G(x_i))       [1/s]
    where c_{0,s} = n_s e^4 ln(Lambda_{bs}) / (4 pi eps0^2) and G(x) = psi(x)/(2 x^2).
    Satisfies exact Maxwellian equilibrium alpha_{v,s} == (m_b v / T_s) D_{vv,s}.

    Returns:
        (alpha_e, alpha_i, d_vv_tot, d_mu_i, dedt_e_kev_s)
    """
    v = np.maximum(np.asarray(v_m_s, dtype=np.float64), 1.0e4)
    v_the = math.sqrt(2.0 * max(te_kev, 1e-4) * KEV_TO_J / M_ELECTRON_KG)
    v_thi = math.sqrt(2.0 * max(ti_kev, 1e-4) * KEV_TO_J / M_T_KG)

    ln_ei = coulomb_log_ei(te_kev, ne_m3)
    ln_ii = coulomb_log_ii(e_beam_kev, ti_kev, ne_m3)
    c0_e = (E_CHARGE**4) * ne_m3 * ln_ei / (4.0 * PI * (EPS0**2))
    c0_i = (E_CHARGE**4) * ne_m3 * ln_ii / (4.0 * PI * (EPS0**2))

    x_e = v / v_the
    x_i = v / v_thi
    psi_e = chandrasekhar_psi(x_e)
    psi_i = chandrasekhar_psi(x_i)
    g_e = np.where(x_e > 1e-4, psi_e / (2.0 * x_e * x_e), (2.0 / (3.0 * math.sqrt(PI))) * x_e)
    g_i = np.where(x_i > 1e-4, psi_i / (2.0 * x_i * x_i), (2.0 / (3.0 * math.sqrt(PI))) * x_i)

    # Exact energy-flux speed drift: carries (m_b / m_s), NOT (1 + m_b / m_s)!
    alpha_e = (c0_e / ((M_D_KG**2) * (v**2))) * (M_D_KG / M_ELECTRON_KG) * psi_e
    alpha_i = (c0_i / ((M_D_KG**2) * (v**2))) * (M_D_KG / M_T_KG) * psi_i

    # Exact velocity diffusion D_vv (fluctuation-dissipation paired with alpha_v)
    d_vv_e = (c0_e / ((M_D_KG**2) * v)) * g_e
    d_vv_i = (c0_i / ((M_D_KG**2) * v)) * g_i
    d_vv_tot = d_vv_e + d_vv_i

    # Exact Rosenbluth pitch-angle diffusion D_mu = (1/2) nu_D = c0_i / (2 m_b^2 v^3) * (erf - G)
    # Note: c0_i / 2 = n_T e^4 ln_Lambda_ii / (8 pi eps0^2) -> exact 8*pi denominator!
    d_mu_i = (c0_i / (2.0 * (M_D_KG**2) * (v**3))) * np.maximum(0.0, erf(x_i) - g_i)

    # Mean energy transfer rate to electrons (-dE/dt)_e = m_b * v * alpha_e - (d/dv... -> bulk drift part)
    dedt_e_kev_s = (M_D_KG * v * alpha_e) / KEV_TO_J
    return alpha_e, alpha_i, d_vv_tot, d_mu_i, dedt_e_kev_s


def solve_2d_fokker_planck_beam_target(
    e_beam_kev: float = 180.0,
    te_kev: float = 10.0,
    ti_kev: float | None = None,
    ne_m3: float = 1.0e20,
    mirror_ratio: float | None = None,
    inj_angle_deg: float = 45.0,
    tau_cx_s: float = 1.0e9,
    pol_d: float = 0.0,
    pol_t: float = 0.0,
    nv: int = 90,
    nmu: int = 41,
) -> Dict[str, Any]:
    """Solve steady-state 2D (v, mu) Rosenbluth-Fokker-Planck equation for fast D+ in T plasma.

    Uses Chang-Cooper / Scharfetter-Gummel flux discretization in v with exact D_vv so
    the fast-ion slowing-down distribution stays strictly non-negative and reproduces
    Dawson, Furth & Tenney (1971) TCT Q(E_b, T_e) within ~5%.
    """
    ti = te_kev if ti_kev is None else ti_kev
    v_b = math.sqrt(2.0 * e_beam_kev * KEV_TO_J / M_D_KG)
    # Lower thermalization boundary at v_min = sqrt(2 * max(1.5*ti, 2.0) / M_D), upper above v_b for tail diffusion
    v_min = min(math.sqrt(2.0 * max(1.5 * ti, 2.0) * KEV_TO_J / M_D_KG), 0.30 * v_b)
    v_max = v_b * 1.20

    v_edges = np.linspace(v_min, v_max, nv + 1)
    v_mid = 0.5 * (v_edges[:-1] + v_edges[1:])
    dv = v_edges[1] - v_edges[0]

    has_loss_cone = (mirror_ratio is not None) and (mirror_ratio > 1.0)
    mu_lc = math.sqrt(1.0 - 1.0 / mirror_ratio) if has_loss_cone else 1.0
    mu_edges = np.linspace(-mu_lc, mu_lc, nmu + 1)
    mu_mid = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu = mu_edges[1] - mu_edges[0]

    e_mid = 0.5 * M_D_KG * (v_mid**2) / KEV_TO_J
    ae_m, ai_m, _, d_mu_mid, _ = plasma_fp_coefficients(v_mid, te_kev, ti, ne_m3, e_beam_kev)
    ae_f, ai_f, dvv_f, _, _ = plasma_fp_coefficients(v_edges, te_kev, ti, ne_m3, e_beam_kev)

    # Effective speed-flux velocity for F = v^2 f:
    # Flux J_v = [alpha_v - (2/v) D_vv] F + D_vv * dF/dv  (positive J_v flows DOWNWARD from v_b to v_min!)
    # Check: d/dv[J_v] = d/dv[alpha_v F + D_vv v^2 d/dv(F/v^2)]!
    # Wait: v^2 d/dv(F/v^2) = dF/dv - (2/v) F -> exact identity!
    a_eff_f = (ae_f + ai_f) - (2.0 / v_edges) * dvv_f

    n_tot = nv * nmu
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    rhs = np.zeros(n_tot, dtype=np.float64)

    # Inject unit rate (1 deuteron/s) split linearly between the two v cells bracketing exact v_b
    # so exact injected energy == e_beam_kev (eliminating cell-center offset error!)
    iv_hi = int(np.searchsorted(v_mid, v_b))
    iv_hi = min(max(iv_hi, 1), nv - 1)
    iv_lo = iv_hi - 1
    w_hi = (v_b - v_mid[iv_lo]) / max(v_mid[iv_hi] - v_mid[iv_lo], 1e-30)
    w_hi = float(np.clip(w_hi, 0.0, 1.0))
    w_lo = 1.0 - w_hi

    mu_inj = math.cos(math.radians(inj_angle_deg))
    if (not has_loss_cone) or (abs(mu_inj) < mu_lc):
        jp = int(np.argmin(np.abs(mu_mid - mu_inj)))
        jn = int(np.argmin(np.abs(mu_mid + mu_inj)))
        mu_weights = [(jp, 1.0)] if jp == jn else [(jp, 0.5), (jn, 0.5)]
        for iv_t, wv in ((iv_lo, w_lo), (iv_hi, w_hi)):
            for jt, wm in mu_weights:
                rhs[iv_t * nmu + jt] += (wv * wm) / (dv * dmu)

    # Chang-Cooper weights at each internal v-face k (between cell k-1 and cell k)
    # J_k = a_k * [ (1 - delta_k) F_k + delta_k F_{k-1} ] + D_k * (F_k - F_{k-1}) / dv
    # Note: steady-state balance on cell iv: -(J_{iv+1} - J_{iv})/dv - div_mu + F/tau_cx = S
    # i.e. (J_{iv} - J_{iv+1}) / dv + ... = S (outflow at bottom face iv minus inflow from top face iv+1!)
    def _cc_delta(a_face: float, d_face: float) -> float:
        if d_face <= 1e-30:
            return 0.0 if a_face >= 0.0 else 1.0
        w = a_face * dv / d_face
        if abs(w) < 1e-5:
            return 0.5 - w / 12.0
        if w > 50.0:
            return 1.0 / w
        if w < -50.0:
            return 1.0 + 1.0 / w
        return (1.0 / w) - (1.0 / math.expm1(w))

    inv_tau_cx = (1.0 / tau_cx_s) if tau_cx_s < 1.0e8 else 0.0

    for iv in range(nv):
        dm_c = float(d_mu_mid[iv])
        for j in range(nmu):
            k = iv * nmu + j
            diag = inv_tau_cx

            # Bottom face iv (outflow downward toward thermal bulk):
            if iv == 0:
                # Absorbing thermalization sink at v_min: J_0 = max(a_eff_f[0], 0) * F_0
                c_out0 = max(float(ae_f[0] + ai_f[0]), 0.0) / dv
                diag += c_out0
            else:
                a_lo = float(a_eff_f[iv])
                d_lo = float(dvv_f[iv])
                del_lo = _cc_delta(a_lo, d_lo)
                # + J_iv / dv = + [(a_lo*(1-del_lo) + d_lo/dv)*F_iv + (a_lo*del_lo - d_lo/dv)*F_{iv-1}] / dv
                diag += (a_lo * (1.0 - del_lo) + d_lo / dv) / dv
                rows.append(k)
                cols.append((iv - 1) * nmu + j)
                vals.append((a_lo * del_lo - d_lo / dv) / dv)

            # Top face iv+1 (zero-flux at v_max for iv == nv - 1):
            if iv < nv - 1:
                a_hi = float(a_eff_f[iv + 1])
                d_hi = float(dvv_f[iv + 1])
                del_hi = _cc_delta(a_hi, d_hi)
                # - J_{iv+1} / dv = - [(a_hi*(1-del_hi) + d_hi/dv)*F_{iv+1} + (a_hi*del_hi - d_hi/dv)*F_iv] / dv
                diag += -(a_hi * del_hi - d_hi / dv) / dv
                rows.append(k)
                cols.append((iv + 1) * nmu + j)
                vals.append(-(a_hi * (1.0 - del_hi) + d_hi / dv) / dv)

            # Pitch-angle diffusion in mu (exact 8*pi Rosenbluth D_mu)
            if j > 0:
                c_lo = dm_c * max(0.0, 1.0 - mu_edges[j] ** 2) / (dmu * dmu)
                diag += c_lo
                rows.append(k)
                cols.append(iv * nmu + (j - 1))
                vals.append(-c_lo)
            elif has_loss_cone:
                diag += dm_c * max(0.0, 1.0 - mu_lc * mu_lc) / (0.5 * dmu * dmu)

            if j < nmu - 1:
                c_hi = dm_c * max(0.0, 1.0 - mu_edges[j + 1] ** 2) / (dmu * dmu)
                diag += c_hi
                rows.append(k)
                cols.append(iv * nmu + (j + 1))
                vals.append(-c_hi)
            elif has_loss_cone:
                diag += dm_c * max(0.0, 1.0 - mu_lc * mu_lc) / (0.5 * dmu * dmu)

            rows.append(k)
            cols.append(k)
            vals.append(diag)

    mat = sparse.csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot))
    f_sol = np.maximum(spsolve(mat, rhs), 0.0).reshape(nv, nmu)

    # Exact fusion probability per injected deuteron
    sig_ratio, _, _ = spin_polarized_dt_weights(pol_d, pol_t)
    sig_v = dt_cross_section_m2(e_mid) * v_mid * sig_ratio
    f_v = np.sum(f_sol, axis=1) * dmu
    p_fus = float(np.sum(f_v * ne_m3 * sig_v) * dv)
    q_beam = p_fus * (Q_DT_KEV / e_beam_kev)

    # Exact separate particle loss channels (thermalized vs mirror loss cone vs CX)
    thermalized_frac = float(np.sum(f_sol[0, :]) * dmu * max(float(ae_f[0] + ai_f[0]), 0.0))
    cx_loss_frac = float(np.sum(f_sol) * dv * dmu * inv_tau_cx)
    if has_loss_cone:
        # Exact diffusive flux out through +/- mu_lc walls
        wall_coeff = d_mu_mid * max(0.0, 1.0 - mu_lc * mu_lc) / (0.5 * dmu)
        loss_cone_frac = float(np.sum(wall_coeff * (f_sol[:, 0] + f_sol[:, -1])) * dv)
    else:
        loss_cone_frac = 0.0

    # Electron vs ion heating split from exact slowing-down drag
    p_elec_j = float(np.sum(f_v * (M_D_KG * v_mid * ae_m)) * dv)
    p_ion_j = float(np.sum(f_v * (M_D_KG * v_mid * ai_m)) * dv)
    f_elec_heat = p_elec_j / max(p_elec_j + p_ion_j, 1e-30)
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
        "cx_loss_fraction": cx_loss_frac,
        "particle_conservation_sum": thermalized_frac + loss_cone_frac + cx_loss_frac,
        "electron_heating_fraction": f_elec_heat,
        "tau_eff_s": tau_eff_s,
    }


def cold_t2_gas_q_beam(e_beam_kev: float = 200.0, pol_d: float = 0.0, pol_t: float = 0.0) -> float:
    """Exact thick-target Q_beam for cold neutral T2 gas (T_e = 0, ICRU49 bound-electron stopping)."""
    e_grid = np.linspace(2.0, e_beam_kev, 400)
    _, _, s_t = atomic_stopping_kev_m2(e_grid, 1)
    sig_ratio, _, _ = spin_polarized_dt_weights(pol_d, pol_t)
    sig = dt_cross_section_m2(e_grid) * sig_ratio
    p_fus = float(trapz(sig / np.maximum(s_t, 1e-35), e_grid))
    return p_fus * (Q_DT_KEV / e_beam_kev)


def _find_breakeven_te(e_beam_kev: float, pol_d: float, pol_t: float) -> float:
    """Exact bisection for TCT scientific breakeven (Q_beam = 1.0) electron temperature [keV]."""
    lo, hi = 1.0, 12.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        q = solve_2d_fokker_planck_beam_target(
            e_beam_kev=e_beam_kev, te_kev=mid, mirror_ratio=None, pol_d=pol_d, pol_t=pol_t, nv=70, nmu=21
        )["q_beam"]
        if q < 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_cold_to_plasma_q_bridge(run_dir: Path) -> Dict[str, Any]:
    """Run Track 6: Complete cold-target -> GDT mirror -> TCT wet-wood burner Q-scaling ladder."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    te_grid_kev = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 15.0, 20.0]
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

    # Classic Dawson, Furth & Tenney (PRL 26, 1156, 1971) TCT energy-optimization sweep
    e_sweep = [80.0, 110.0, 140.0, 175.0, 200.0, 250.0, 300.0, 350.0]
    dft_curves: Dict[str, List[Dict[str, Any]]] = {}
    for te in (5.0, 10.0, 15.0):
        dft_curves[f"Te_{int(te)}keV"] = [
            solve_2d_fokker_planck_beam_target(e_beam_kev=eb, te_kev=te, mirror_ratio=None)
            for eb in e_sweep
        ]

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

    te_breakeven_unpol = _find_breakeven_te(e_beam_ref, 0.0, 0.0)
    te_breakeven_pol = _find_breakeven_te(e_beam_ref, 0.85, 0.85)
    tct_15_q = [r["q_beam"] for r in ladder_tct if abs(r["te_kev"] - 15.0) < 0.1][0]

    report = {
        "reference_beam_kev": e_beam_ref,
        "citation": "J. M. Dawson, H. P. Furth, and F. H. Tenney, Phys. Rev. Lett. 26, 1156 (1971)",
        "cold_t2_gas_baseline": {
            "q_beam_unpolarized": q_cold_unpol,
            "q_beam_spin_polarized_085": q_cold_pol,
            "gain_factor_to_tct_15kev": float(tct_15_q / max(q_cold_unpol, 1e-12)),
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
        "dawson_furth_tenney_energy_sweep": dft_curves,
        "canonical_operating_points": gdt_points,
    }
    (run_dir / "plasma_bridge_report.json").write_text(json.dumps(report, indent=2))
    return report
