"""Physical constants, exact nuclear masses, and published benchmark specs."""

from __future__ import annotations

import math

# CODATA 2018 exact / high-precision constants
E_CHARGE = 1.602176634e-19          # C
K_BOLTZMANN = 1.380649e-23          # J / K
EPS0 = 8.8541878128e-12             # F / m
C_LIGHT = 299_792_458.0             # m / s
AVOGADRO = 6.02214076e23            # mol^-1
AMU_KG = 1.66053906660e-27          # kg
MEV_PER_U = 931.49410242            # MeV / c^2 per u
KEV_TO_J = 1.0e3 * E_CHARGE         # J / keV
MEV_TO_J = 1.0e6 * E_CHARGE         # J / MeV
BARN_TO_M2 = 1.0e-28                # m^2 / barn
UNIT_STOP_KEV_M2 = 1.0e-22          # 1 eV / (10^15 atoms/cm^2) -> keV * m^2 / atom
SECONDS_PER_YEAR = 365.25 * 86400.0
CI_TO_BQ = 3.7e10

# Exact nuclear rest masses (MeV / c^2, AME2020)
M_ELECTRON_MEV = 0.51099895000
M_PROTON_MEV = 938.27208816
M_NEUTRON_MEV = 939.56542052
M_DEUTERON_MEV = 1875.61294257
M_TRITON_MEV = 2808.92113298
M_HE3_MEV = 2808.39160743
M_ALPHA_MEV = 3727.37940660

# Atomic masses (u) for stopping power & stoichiometry
M_H_U = 1.007825032
M_D_U = 2.014101778
M_T_U = 3.016049282
M_LI7_U = 7.016003437
M_LI_NAT_U = 6.941
M_TI_U = 47.867
M_O_U = 15.999
M_CU_U = 63.546

# Exact fusion Q-values (MeV)
Q_DT_MEV = M_DEUTERON_MEV + M_TRITON_MEV - M_NEUTRON_MEV - M_ALPHA_MEV   # 17.589248 MeV
Q_DD_N_MEV = 2.0 * M_DEUTERON_MEV - M_NEUTRON_MEV - M_HE3_MEV            # 3.268914 MeV

# Gas constants
R_UNIVERSAL = AVOGADRO * K_BOLTZMANN  # 8.314462618 J / (mol K)
MOLAR_MASS_T2 = 2.0 * M_T_U * 1e-3    # 6.0321e-3 kg / mol
R_T2 = R_UNIVERSAL / MOLAR_MASS_T2    # ~1378.37 J / (kg K)
GAMMA_DIATOMIC = 1.4

# Published IPR 14-MeV Neutron Generator experimental data
# S. Vala et al., Fusion Eng. Des. 217 (2025) 115158
IPR_FIG15_STATIONARY_ENERGY = [
    (100.0, 5.55e9),
    (125.0, 8.65e9),
    (150.0, 1.21e10),
]  # (E_keV, yield_n_s) at I = 0.75 mA, 48.6 Ci stationary TiT

IPR_FIG16_STATIONARY_CURRENT = [
    (1.75, 7.70e10),
    (2.25, 9.60e10),
    (3.00, 1.44e11),
]  # (I_mA, yield_n_s) at E = 200 keV, 48.6 Ci stationary TiT

IPR_FIG19_ROTATING_ENERGY = {
    4.0: [(125.0, 1.3e11), (150.0, 2.2e11), (175.0, 2.5e11), (200.0, 3.2e11), (225.0, 3.9e11)],
    6.0: [(125.0, 1.6e11), (150.0, 3.0e11), (175.0, 3.5e11), (200.0, 4.3e11), (225.0, 5.4e11)],
    8.0: [(125.0, 2.2e11), (150.0, 3.8e11), (175.0, 5.1e11), (200.0, 6.2e11), (225.0, 7.5e11)],
}  # {I_mA: [(E_keV, yield_n_s)]}, 270 Ci rotating TiT

IPR_FIG20_ROTATING_CURRENT = [
    (1.0, 1.80e11),
    (2.0, 3.40e11),
    (3.0, 5.40e11),
    (4.0, 7.80e11),
    (5.0, 9.80e11),
    (6.0, 1.08e12),
    (7.0, 1.26e12),
    (8.0, 1.44e12),
]  # (I_mA, yield_n_s) at E = 250 keV, 270 Ci rotating TiT

# ECRIS unseparated species fractions (IPR: 11 mA D+ out of 14 mA total = 78.6%)
IPR_ECRIS_SPECIES = {
    "D+": 0.786,
    "D2+": 0.164,
    "D3+": 0.050,
}

# Exact pi
PI = math.pi


def trapz(y, x):
    """NumPy 1.x / 2.x compatible trapezoidal integral."""
    import numpy as np

    fn = getattr(np, "trapezoid", None)
    if fn is None:
        fn = getattr(np, "trapz")
    return fn(y, x)


def liquid_li_vapor_pressure_pa(temp_c):
    """NIST / Ohse metallic liquid-Li saturation vapor pressure P_sat(T) [Pa].

    log10(P_Pa) = 10.061 - 8023 / T_K (accurate 500-1400 K; 1e-3 Pa accelerator
    vacuum limit at 341.12 C).
    """
    import numpy as np

    t_k = np.maximum(np.asarray(temp_c, dtype=np.float64) + 273.15, 455.0)
    return np.power(10.0, 10.061 - 8023.0 / t_k)
