"""Nuclear cross sections, ICRU49/Geant4 stopping, and relativistic D-T kinematics.

Provides:
- Bosch-Hale (1992) D(T,n)4He and D(D,n)3He fusion cross sections
- Geant4 v11.4.0 ICRU49 electronic + Ziegler (1985) universal nuclear stopping
  for deuterons in H/D/T (Z=1), Li (Z=3), O (Z=8), Ti (Z=22), Cu (Z=29)
- Bohr/Chu electronic energy-loss straggling (vanishing smoothly as E -> 0)
- Exact relativistic 2-body D(T,n)4He lab kinematics (neutron & alpha energy,
  lab emission angle, differential solid-angle Jacobian)
- Exact Kulsrud (1982) spin-polarized D-T differential cross-section PDF
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .constants import (
    BARN_TO_M2,
    M_ALPHA_MEV,
    M_CU_U,
    M_D_U,
    M_DEUTERON_MEV,
    M_LI_NAT_U,
    M_NEUTRON_MEV,
    M_O_U,
    M_T_U,
    M_TI_U,
    M_TRITON_MEV,
    UNIT_STOP_KEV_M2,
)

# ---------------------------------------------------------------------------
# 1. Bosch-Hale (1992) Fusion Cross Sections (Nucl. Fusion 32, 611)
# ---------------------------------------------------------------------------

# T(d,n)4He: E_cm in [0.5, 550] keV (low) and [550, 4700] keV (high)
_DT_BG = 34.3827
_DT_LOW = (6.927e4, 7.454e8, 2.050e6, 5.2002e4, 0.0, 6.38e1, -9.95e-1, 6.981e-5, 1.728e-4)
_DT_HIGH = (-1.4714e6, 0.0, 0.0, 0.0, 0.0, -8.4127e-3, 4.7983e-6, -1.0748e-9, 8.5184e-14)

# D(d,n)3He: E_cm in [0.5, 4900] keV
_DDN_BG = 31.3970
_DDN_COEFF = (5.3701e4, 3.3027e2, -1.2706e-1, 2.9327e-5, -2.5151e-9, 0.0, 0.0, 0.0, 0.0)


def dt_cross_section_m2(energy_lab_kev: np.ndarray | float) -> np.ndarray:
    """Bosch-Hale D(T,n)4He cross section [m^2] for a deuteron hitting stationary T."""
    e_lab = np.asarray(energy_lab_kev, dtype=np.float64)
    # CM energy for D hitting stationary T: E_cm = E_lab * m_T / (m_D + m_T)
    e_cm = np.maximum(e_lab * (M_T_U / (M_D_U + M_T_U)), 0.0)
    out = np.zeros_like(e_cm, dtype=np.float64)
    valid = e_cm >= 0.5
    if not np.any(valid):
        return out

    ev = e_cm[valid]
    low_mask = ev <= 550.0
    s_val = np.empty_like(ev)

    if np.any(low_mask):
        e = ev[low_mask]
        a1, a2, a3, a4, a5, b1, b2, b3, b4 = _DT_LOW
        num = a1 + e * (a2 + e * (a3 + e * (a4 + e * a5)))
        den = 1.0 + e * (b1 + e * (b2 + e * (b3 + e * b4)))
        s_val[low_mask] = num / den

    if np.any(~low_mask):
        e = np.minimum(ev[~low_mask], 4700.0)
        a1, a2, a3, a4, a5, b1, b2, b3, b4 = _DT_HIGH
        num = a1 + e * (a2 + e * (a3 + e * (a4 + e * a5)))
        den = 1.0 + e * (b1 + e * (b2 + e * (b3 + e * b4)))
        s_val[~low_mask] = num / den

    # S(E) in keV*mb -> sigma in mb = S / (E * exp(BG/sqrt(E))) -> m^2 = 1e-31
    sigma_mb = np.maximum(s_val, 0.0) / (ev * np.exp(_DT_BG / np.sqrt(ev)))
    out[valid] = sigma_mb * 1.0e-31
    return out


def ddn_cross_section_m2(energy_lab_kev: np.ndarray | float) -> np.ndarray:
    """Bosch-Hale D(D,n)3He cross section [m^2] for a deuteron hitting stationary D."""
    e_lab = np.asarray(energy_lab_kev, dtype=np.float64)
    e_cm = np.maximum(e_lab * 0.5, 0.0)
    out = np.zeros_like(e_cm, dtype=np.float64)
    valid = e_cm >= 0.5
    if not np.any(valid):
        return out
    ev = np.minimum(e_cm[valid], 4900.0)
    a1, a2, a3, a4, a5, b1, b2, b3, b4 = _DDN_COEFF
    num = a1 + ev * (a2 + ev * (a3 + ev * (a4 + ev * a5)))
    den = 1.0 + ev * (b1 + ev * (b2 + ev * (b3 + ev * b4)))
    sigma_mb = np.maximum(num / den, 0.0) / (ev * np.exp(_DDN_BG / np.sqrt(ev)))
    out[valid] = sigma_mb * 1.0e-31
    return out


# ---------------------------------------------------------------------------
# 2. ICRU49 / Andersen-Ziegler Electronic & Ziegler Universal Nuclear Stopping
# ---------------------------------------------------------------------------

# Geant4 G4hICRU49p / Andersen-Ziegler proton electronic stopping [A2, A3, A4, A5]
# (eV / (10^15 atoms/cm^2)) for proton equivalent energy T = E_D / (M_D / M_p) ~ E_D / 2
_ICRU49_ELECTRONIC_COEFF = {
    1:  (1.440, 242.6,  12000.0, 0.1159),    # H / D / T (gas/molecular)
    3:  (1.600, 725.6,   3013.0, 0.04578),   # Li
    8:  (2.652, 1920.0,  2000.0, 0.02230),   # O (NIST PSTAR / ICRU49)
    21: (5.610, 4930.0,   610.0, 0.01008),   # Sc (I = 216 eV; synced with bca_zbl_kernel.cpp)
    22: (5.496, 5165.0,   568.5, 0.009474),  # Ti (Geant4 / NIST PSTAR)
    23: (5.220, 5400.0,   530.0, 0.00890),   # V (synced with bca_zbl_kernel.cpp)
    29: (4.175, 6789.0,   319.5, 0.007452),  # Cu (Geant4 / NIST PSTAR)
    42: (6.700, 9850.0,   240.0, 0.00514),   # Mo (synced with bca_zbl_kernel.cpp)
    74: (8.200, 17350.0,  145.0, 0.00300),   # W (synced with bca_zbl_kernel.cpp)
}

_DEFAULT_MASS_U = {
    1: M_T_U,
    3: M_LI_NAT_U,
    8: M_O_U,
    21: 44.955908,
    22: M_TI_U,
    23: 50.9415,
    29: M_CU_U,
    42: 95.95,
    74: 183.84,
}


def electronic_stopping_kev_m2(energy_kev: np.ndarray | float, z_target: int) -> np.ndarray:
    """ICRU49 electronic stopping cross section [keV*m^2/atom] for deuterons."""
    if z_target not in _ICRU49_ELECTRONIC_COEFF:
        raise ValueError(f"Unsupported stopping target Z={z_target}")
    e = np.maximum(np.asarray(energy_kev, dtype=np.float64), 0.1)
    per_u = e / 2.0  # equivalent proton energy per amu (matches Geant4 ICRU49 scaling)
    t = np.maximum(per_u, 10.0)
    low_scale = np.where(per_u < 10.0, np.sqrt(per_u / 10.0), 1.0)
    a2, a3, a4, a5 = _ICRU49_ELECTRONIC_COEFF[z_target]
    s_low = a2 * np.power(t, 0.45)
    s_high = (a3 / t) * np.log(1.0 + a4 / t + a5 * t)
    return (s_low * s_high / (s_low + s_high)) * low_scale * UNIT_STOP_KEV_M2


def nuclear_stopping_kev_m2(
    energy_kev: np.ndarray | float,
    z_target: int,
    mass_target_u: float | None = None,
) -> np.ndarray:
    """Ziegler-Biersack-Littmark (1985) universal nuclear stopping [keV*m^2/atom] for D+."""
    m2 = _DEFAULT_MASS_U[z_target] if mass_target_u is None else mass_target_u
    e = np.maximum(np.asarray(energy_kev, dtype=np.float64), 0.05)
    z_screen = 1.0 + float(z_target) ** 0.23
    eps = (32.53 * m2 * e) / (z_target * (M_D_U + m2) * z_screen)
    s_n = np.where(
        eps <= 30.0,
        np.log(1.0 + 1.1383 * eps)
        / (2.0 * (eps + 0.01321 * np.power(eps, 0.21226) + 0.19593 * np.sqrt(eps))),
        np.log(eps) / (2.0 * eps),
    )
    prefactor = (8.462 * z_target * M_D_U) / ((M_D_U + m2) * z_screen)
    return prefactor * s_n * UNIT_STOP_KEV_M2


def atomic_stopping_kev_m2(
    energy_kev: np.ndarray | float,
    z_target: int,
    mass_target_u: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (electronic, nuclear, total) deuteron stopping [keV*m^2/atom]."""
    se = electronic_stopping_kev_m2(energy_kev, z_target)
    sn = nuclear_stopping_kev_m2(energy_kev, z_target, mass_target_u)
    return se, sn, se + sn


def bohr_straggling_kev2_m2(z_target: int) -> float:
    """Bohr electronic energy-loss straggling coefficient Omega_B^2 / (N dx) [keV^2 * m^2 / atom].

    Omega_B^2 = 4 pi (e^2 / 4 pi eps0)^2 Z1^2 Z2 N dx = 2.60e-22 * Z1^2 * Z2 [keV^2 m^2/atom] * N dx.
    (4 pi e^4 / (4 pi eps0)^2 = 4 pi * (1.43996e-12 keV*m)^2 = 2.6056e-23 keV^2*m^2 -> wait:
    1.43996e-15 MeV*m = 1.43996e-12 keV*m? Check: e^2/(4*pi*eps0) = 1.4399645 MeV*fm = 1.4399645e-12 keV*m!
    (1.4399645e-12)^2 * 4 * pi = 2.6056e-23 keV^2*m^2/atom!)
    """
    return 2.60563e-23 * float(z_target)


def chu_straggling_factor(energy_kev: np.ndarray | float, z_target: int) -> np.ndarray:
    """Low-energy Chu/Lindhard-Scharff suppression of Bohr straggling.

    Vanishes smoothly as sqrt(E) when E -> 0 (no artificial non-zero floor) and
    saturates smoothly to 1.0 in the high-velocity Bohr regime.
    """
    e = np.maximum(np.asarray(energy_kev, dtype=np.float64), 0.0)
    # Bohr velocity for deuteron corresponds to E_D ~ 50 keV (v_0 = c/137).
    # Lindhard-Scharff scaled velocity parameter x = (v / v_0)^2 / Z_target.
    x = (e / 50.0) / float(z_target)
    u = 1.36 * np.sqrt(x)
    return u / np.sqrt(1.0 + u * u)


# ---------------------------------------------------------------------------
# 3. Exact Relativistic 2-Body D(T,n)4He Kinematics & Spin Polarization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DTKinematics:
    """Exact relativistic 2-body D(T,n)4He kinematics at a given lab angle."""

    e_deuteron_kev: float
    cos_theta_cm: float
    e_neutron_mev: float
    e_alpha_mev: float
    cos_theta_n_lab: float
    cos_theta_alpha_lab: float
    lab_to_cm_jacobian_n: float
    lab_to_cm_jacobian_alpha: float


def dt_relativistic_kinematics_from_cm(
    e_deuteron_kev: np.ndarray | float,
    cos_theta_n_cm: np.ndarray | float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact relativistic 2-body D(T,n)4He lab energies and cosines from CM neutron angle.

    Args:
        e_deuteron_kev: Incident deuteron lab kinetic energy [keV] (stationary triton).
        cos_theta_n_cm: Cosine of neutron emission angle in CM frame relative to D velocity.

    Returns:
        (e_n_lab_mev, cos_theta_n_lab, e_alpha_lab_mev, cos_theta_alpha_lab)
    """
    ed_mev = np.maximum(np.asarray(e_deuteron_kev, dtype=np.float64), 0.0) * 1.0e-3
    mu_cm = np.clip(np.asarray(cos_theta_n_cm, dtype=np.float64), -1.0, 1.0)
    sin_cm = np.sqrt(np.maximum(0.0, 1.0 - mu_cm * mu_cm))

    e_d_tot = M_DEUTERON_MEV + ed_mev
    p_d = np.sqrt(np.maximum(0.0, e_d_tot * e_d_tot - M_DEUTERON_MEV * M_DEUTERON_MEV))
    e_tot = e_d_tot + M_TRITON_MEV
    s = M_DEUTERON_MEV * M_DEUTERON_MEV + M_TRITON_MEV * M_TRITON_MEV + 2.0 * M_TRITON_MEV * e_d_tot
    sqrt_s = np.sqrt(s)

    beta_cm = p_d / e_tot
    gamma_cm = e_tot / sqrt_s

    e_n_cm = (s + M_NEUTRON_MEV * M_NEUTRON_MEV - M_ALPHA_MEV * M_ALPHA_MEV) / (2.0 * sqrt_s)
    p_n_cm = np.sqrt(np.maximum(0.0, e_n_cm * e_n_cm - M_NEUTRON_MEV * M_NEUTRON_MEV))
    e_a_cm = sqrt_s - e_n_cm

    # Neutron boost
    e_n_lab_tot = gamma_cm * (e_n_cm + beta_cm * p_n_cm * mu_cm)
    p_n_par = gamma_cm * (p_n_cm * mu_cm + beta_cm * e_n_cm)
    p_n_perp = p_n_cm * sin_cm
    p_n_lab = np.sqrt(p_n_par * p_n_par + p_n_perp * p_n_perp)
    cos_n_lab = np.clip(p_n_par / np.maximum(p_n_lab, 1e-30), -1.0, 1.0)
    e_n_lab = e_n_lab_tot - M_NEUTRON_MEV

    # Alpha boost (opposite momentum in CM: -p_n_cm)
    e_a_lab_tot = gamma_cm * (e_a_cm - beta_cm * p_n_cm * mu_cm)
    p_a_par = gamma_cm * (-p_n_cm * mu_cm + beta_cm * e_a_cm)
    p_a_perp = p_n_perp
    p_a_lab = np.sqrt(p_a_par * p_a_par + p_a_perp * p_a_perp)
    cos_a_lab = np.clip(p_a_par / np.maximum(p_a_lab, 1e-30), -1.0, 1.0)
    e_a_lab = e_a_lab_tot - M_ALPHA_MEV

    return e_n_lab, cos_n_lab, e_a_lab, cos_a_lab


def dt_kinematics_at_alpha_lab_angle(
    e_deuteron_kev: float,
    alpha_lab_deg: float = 150.0,
) -> DTKinematics:
    """Solve exact relativistic D(T,n)4He kinematics for a fixed AAD alpha lab angle."""
    target_cos_a = math.cos(math.radians(alpha_lab_deg))
    # Monotone bisection in cos_theta_n_cm in [-1, 1] -> alpha cos_lab decreases with mu_n_cm
    lo, hi = -1.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        _, _, _, ca = dt_relativistic_kinematics_from_cm(e_deuteron_kev, mid)
        if float(ca) > target_cos_a:
            lo = mid
        else:
            hi = mid
    mu_n_cm = 0.5 * (lo + hi)
    en, cn, ea, ca = dt_relativistic_kinematics_from_cm(e_deuteron_kev, mu_n_cm)

    # Central-difference exact Jacobian d(cos_cm)/d(cos_lab)
    eps = 1e-6
    mu_p = min(1.0, mu_n_cm + eps)
    mu_m = max(-1.0, mu_n_cm - eps)
    _, cn_p, _, ca_p = dt_relativistic_kinematics_from_cm(e_deuteron_kev, mu_p)
    _, cn_m, _, ca_m = dt_relativistic_kinematics_from_cm(e_deuteron_kev, mu_m)
    jac_n = abs((mu_p - mu_m) / (float(cn_p) - float(cn_m)))
    jac_a = abs((mu_p - mu_m) / (float(ca_p) - float(ca_m)))

    return DTKinematics(
        e_deuteron_kev=e_deuteron_kev,
        cos_theta_cm=mu_n_cm,
        e_neutron_mev=float(en),
        e_alpha_mev=float(ea),
        cos_theta_n_lab=float(cn),
        cos_theta_alpha_lab=float(ca),
        lab_to_cm_jacobian_n=jac_n,
        lab_to_cm_jacobian_alpha=jac_a,
    )


def spin_polarized_dt_weights(
    pol_d: float = 0.0,
    pol_t: float = 0.0,
    p_zz: float | None = None,
) -> Tuple[float, float, float]:
    """Exact Kulsrud (1982) spin-polarized D-T cross-section enhancement & angular weights.

    Args:
        pol_d: Deuteron vector polarization P_D in [-1, 1].
        pol_t: Triton vector polarization P_T in [-1, 1].
        p_zz: Deuteron tensor polarization P_zz = 1 - 3*d_0 in [-2, 1].
              If None, uses physical Boltzmann/minimal-entropy spin-1 population
              consistent with P_D (interpolating smoothly from P_zz=0 at P_D=0 to P_zz=1 at |P_D|=1).

    Returns:
        (sigma_ratio, frac_sin2, frac_1_plus_3cos2)
        where sigma_pol = sigma_0 * sigma_ratio, and CM PDF relative to guide B is:
        p(mu_b) = frac_sin2 * (3/4)*(1 - mu_b^2) + frac_1_plus_3cos2 * (1/4)*(1 + 3*mu_b^2)
    """
    pd = float(np.clip(pol_d, -1.0, 1.0))
    pt = float(np.clip(pol_t, -1.0, 1.0))
    if p_zz is None:
        # Boltzmann spin-1 distribution: d_+, d_0, d_- ~ exp(+x), 1, exp(-x)
        # Yields exact P_zz = 2 - sqrt(4 - 3 P_D^2)
        pzz = 2.0 - math.sqrt(max(0.0, 4.0 - 3.0 * pd * pd))
    else:
        pzz = float(np.clip(p_zz, -2.0, 1.0))

    w_32 = (1.0 / 3.0) + (1.0 / 6.0) * pzz + 0.5 * pd * pt
    w_12 = (1.0 / 3.0) - (1.0 / 6.0) * pzz - (1.0 / 6.0) * pd * pt
    w_32 = max(0.0, w_32)
    w_12 = max(0.0, w_12)
    w_tot = w_32 + w_12
    sigma_ratio = 1.5 * w_tot  # = 1 + 0.5 * P_D * P_T
    if w_tot <= 0.0:
        return 0.0, 0.5, 0.5
    return sigma_ratio, w_32 / w_tot, w_12 / w_tot


def sample_spin_polarized_cos_theta_b(
    rng: np.random.Generator,
    n: int,
    pol_d: float = 0.0,
    pol_t: float = 0.0,
    p_zz: float | None = None,
) -> np.ndarray:
    """Exact inverse-CDF sampling of cos(theta_B) in CM frame for polarized D-T."""
    _, frac_sin2, _ = spin_polarized_dt_weights(pol_d, pol_t, p_zz)
    u_mix = rng.random(n)
    u = rng.random(n)
    use_sin2 = u_mix < frac_sin2

    mu = np.empty(n, dtype=np.float64)
    # Branch 1: p(mu) = (3/4)*(1 - mu^2), CDF(mu) = 0.5 + 0.75*mu - 0.25*mu^3 = u
    # Exact trigonometric solution of cubic: mu = 2 * cos((arccos(1 - 2u) + 4*pi) / 3)
    n1 = int(np.sum(use_sin2))
    if n1 > 0:
        u1 = u[use_sin2]
        mu[use_sin2] = 2.0 * np.cos((np.arccos(np.clip(1.0 - 2.0 * u1, -1.0, 1.0)) + 4.0 * np.pi) / 3.0)

    # Branch 2: p(mu) = (1/4)*(1 + 3*mu^2), CDF(mu) = 0.5 + 0.25*(mu + mu^3) = u
    # Exact hyperbolic solution of depressed cubic mu^3 + mu = 4u - 2:
    # mu = (2 / sqrt(3)) * sinh((1/3) * arcsinh((3*sqrt(3)/2) * (2u - 1)))? Check:
    # Let mu = (2/sqrt(3)) sinh(t) -> mu^3 + mu = (8/(3*sqrt(3))) sinh^3(t) + (2/sqrt(3)) sinh(t)
    # = (2/(3*sqrt(3))) (4 sinh^3(t) + 3 sinh(t)) = (2/(3*sqrt(3))) sinh(3t).
    # Setting equal to 4u - 2 -> sinh(3t) = (3*sqrt(3)/2) * (4u - 2) = 3*sqrt(3)*(2u - 1)!
    n2 = n - n1
    if n2 > 0:
        u2 = u[~use_sin2]
        rhs = 3.0 * math.sqrt(3.0) * (2.0 * u2 - 1.0)
        mu[~use_sin2] = (2.0 / math.sqrt(3.0)) * np.sinh(np.arcsinh(rhs) / 3.0)

    return np.clip(mu, -1.0, 1.0)
