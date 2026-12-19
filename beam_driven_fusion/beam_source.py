"""3D Monte Carlo deuteron slowing-down & 6D relativistic D-T neutron source generator.

The beam-driven counterpart to `openmc-plasma-source`:
- Transports 3D deuteron histories (D+, D2+, D3+ molecular ion breakup at surface)
  through solid (TiT, LiT), liquid (Li/LiT), or spatially varying gas targets rho(r,z)
- Models Geant4/ICRU49 electronic stopping + Ziegler universal nuclear stopping,
  Bohr/Chu electronic energy-loss straggling, and exact small-angle elastic
  nuclear-scattering angular transport variance:
  d<theta_lab^2>/ds = sum_s (m_s / m_proj) * n_s * S_{n,s}(E) / E
- Computes volumetric beam heating q'''(r,z) [W/m^3] on an (r,z) grid for 2-way CFD coupling
- Samples exact relativistic 2-body D(T,n)4He neutron emissions with lab energy-angle
  correlation and Kulsrud (1982) spin-polarized angular emission
- Exports OpenMC-native HDF5 FileSource files (compatible with OpenMC 0.16 FileSource)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import h5py
import numpy as np

from .constants import (
    AMU_KG,
    E_CHARGE,
    KEV_TO_J,
    M_D_U,
    M_LI_NAT_U,
    M_O_U,
    M_T_U,
    M_TI_U,
)
from .nuclear import (
    atomic_stopping_kev_m2,
    bohr_straggling_kev2_m2,
    chu_straggling_factor,
    dt_cross_section_m2,
    dt_relativistic_kinematics_from_cm,
    sample_spin_polarized_cos_theta_b,
    spin_polarized_dt_weights,
)


@dataclass(frozen=True)
class TargetSpecies:
    """One atomic constituent inside a target medium."""

    symbol: str
    z: int
    mass_u: float
    number_density_m3: float  # nominal density (scaled by density_field if provided)
    is_tritium: bool = False


@dataclass(frozen=True)
class BeamSpec:
    """Incident deuteron beam specification."""

    energy_kev: float = 250.0
    current_ma: float = 8.0
    sigma_x_m: float = 2.3e-3
    sigma_y_m: float = 2.9e-3
    divergence_rad: float = 0.005
    # Fractional beam current in D+, D2+, D3+ (D2+ breaks into 2 D at E/2; D3+ into 3 D at E/3)
    species_current_fractions: Dict[str, float] = field(
        default_factory=lambda: {"D+": 1.0}
    )
    pol_d: float = 0.0
    pol_t: float = 0.0
    p_zz: Optional[float] = None
    # Magnetic guide axis for spin polarization (unit vector in target frame; beam travels +z)
    b_field_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)


@dataclass
class TargetMedium:
    """Target geometry and stopping composition along beam direction +z."""

    name: str
    species: Sequence[TargetSpecies]
    thickness_m: float
    dead_layer_m: float = 0.0
    # Optional spatial scale factor f(r_m, z_m) -> dimensionless density multiplier
    density_scale_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
    # Optional depth-dependent tritium retention profile g(z_m) -> tritium multiplier in [0, 1]
    tritium_profile_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None


@dataclass
class NeutronSourceBatch:
    """6D neutron source batch ready for OpenMC FileSource export or analysis."""

    positions_cm: np.ndarray      # (N, 3) [cm]
    directions: np.ndarray        # (N, 3) unit vectors
    energies_ev: np.ndarray       # (N,) [eV]
    weights: np.ndarray           # (N,) normalized so mean(weights) == 1.0
    total_yield_n_s: float        # Total physical neutron emission rate [n/s]
    fusion_prob_per_d: float      # Mean fusion probability per incident deuteron atom
    mean_range_m: float           # Mean projected penetration depth [m]
    range_straggling_m: float     # Std-dev of projected penetration depth [m]
    beam_power_w: float           # Total incident beam power [W]
    deposited_power_w: float      # Power actually deposited inside thickness_m [W]
    mean_en_forward_mev: float    # Mean E_n for cos(theta_lab) > 0.9
    mean_en_90_mev: float         # Mean E_n for |cos(theta_lab)| < 0.1
    mean_en_backward_mev: float   # Mean E_n for cos(theta_lab) < -0.9
    # Optional 2D (r, z) volumetric heating deposition grid [W/m^3]
    r_edges_m: Optional[np.ndarray] = None
    z_edges_m: Optional[np.ndarray] = None
    q_vol_w_m3: Optional[np.ndarray] = None  # shape (nr, nz)


def make_tit_target(
    tritium_ratio: float = 1.5,
    thickness_um: float = 2.5,
    dead_layer_um: float = 0.28,
    bulk_retention: float = 1.0,
    tritium_profile_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> TargetMedium:
    """Titanium-tritide solid target (fcc delta-TiT_x, n_Ti = 4.66e28 m^-3).

    When `bulk_retention < 1`, displaced tritium sites are occupied by implanted
    deuterium so total Z=1 hydrogen stopping remains physically conserved.
    """
    n_ti = 4.66e28
    ret = float(np.clip(bulk_retention, 0.0, 1.0))
    n_h_tot = n_ti * max(0.0, tritium_ratio)
    n_t = n_h_tot * ret
    n_d = n_h_tot * (1.0 - ret)
    species = [
        TargetSpecies("Ti", 22, M_TI_U, n_ti, is_tritium=False),
        TargetSpecies("T", 1, M_T_U, n_t, is_tritium=True),
    ]
    if n_d > 0.0:
        species.append(TargetSpecies("D", 1, M_D_U, n_d, is_tritium=False))
    return TargetMedium(
        name=f"TiT_{tritium_ratio:.2f}",
        species=species,
        thickness_m=thickness_um * 1.0e-6,
        dead_layer_m=dead_layer_um * 1.0e-6,
        tritium_profile_fn=tritium_profile_fn,
    )


def make_t2_gas_target(
    pressure_pa: float = 1200.0,
    temperature_k: float = 300.0,
    length_m: float = 0.25,
    density_scale_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> TargetMedium:
    """Molecular T2 gas target with nominal ideal-gas density (scalable by CFD rho(r,z))."""
    from .constants import K_BOLTZMANN

    n_t2 = pressure_pa / (K_BOLTZMANN * temperature_k)
    n_t_atoms = 2.0 * n_t2
    return TargetMedium(
        name=f"T2_gas_{pressure_pa:.0f}Pa",
        species=[TargetSpecies("T", 1, M_T_U, n_t_atoms, is_tritium=True)],
        thickness_m=length_m,
        dead_layer_m=0.0,
        density_scale_fn=density_scale_fn,
    )


def make_liquid_li_target(
    temperature_c: float = 250.0,
    thickness_m: float = 0.025,
    tritium_atomic_fraction: float = 0.0,
) -> TargetMedium:
    """Flowing liquid lithium (IFMIF-DONES) or Li-T curtain target."""
    # Liquid Li density correlation [kg/m^3]: rho(T_K) = 562 - 0.100 * T_K
    t_k = temperature_c + 273.15
    rho_kg_m3 = max(400.0, 562.0 - 0.100 * t_k)
    n_li = (rho_kg_m3 / (M_LI_NAT_U * AMU_KG)) * (1.0 - tritium_atomic_fraction)
    species = [TargetSpecies("Li", 3, M_LI_NAT_U, n_li, is_tritium=False)]
    if tritium_atomic_fraction > 0.0:
        n_t = n_li * (tritium_atomic_fraction / max(1e-6, 1.0 - tritium_atomic_fraction))
        species.append(TargetSpecies("T", 1, M_T_U, n_t, is_tritium=True))
    return TargetMedium(
        name="Liquid_Li",
        species=species,
        thickness_m=thickness_m,
    )


def _rotate_around_axis(
    u_axis: np.ndarray,
    cos_theta: np.ndarray,
    phi: np.ndarray,
) -> np.ndarray:
    """Rotate unit direction vectors around per-particle axis `u_axis` (N, 3)."""
    n = len(cos_theta)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta * cos_theta))
    ux, uy, uz = u_axis[:, 0], u_axis[:, 1], u_axis[:, 2]

    # Build orthonormal basis (e1, e2, u_axis)
    use_x = np.abs(uz) > 0.9
    ref = np.zeros((n, 3), dtype=np.float64)
    ref[use_x, 0] = 1.0
    ref[~use_x, 2] = 1.0

    e1 = np.cross(u_axis, ref)
    e1_norm = np.linalg.norm(e1, axis=1, keepdims=True)
    e1 = e1 / np.maximum(e1_norm, 1e-30)
    e2 = np.cross(u_axis, e1)

    cphi = np.cos(phi)[:, None]
    sphi = np.sin(phi)[:, None]
    out = (
        cos_theta[:, None] * u_axis
        + sin_theta[:, None] * (cphi * e1 + sphi * e2)
    )
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)
    return out


def simulate_beam_target_mc(
    beam: BeamSpec,
    target: TargetMedium,
    n_ions: int = 8_000,
    n_neutrons_export: int = 100_000,
    n_steps: int = 160,
    seed: int = 42,
    r_edges_m: Optional[np.ndarray] = None,
    z_edges_m: Optional[np.ndarray] = None,
    target_origin_cm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    e_cutoff_kev: float = 0.5,
) -> NeutronSourceBatch:
    """Run vectorized 3D Monte Carlo deuteron slowing-down and sample 6D D-T neutrons.

    Uses track-length estimator for D-T fusion probability along each ion step so
    even rare reactions (p ~ 1e-5) achieve <0.3% statistical variance with 8,000 ions.

    Angular deflection uses the exact small-angle elastic nuclear-scattering transport
    variance d<theta_lab^2>/ds = sum_s (m_s / m_D) * n_s * S_{n,s}(E) / E coupled with
    Bohr-Chu electronic energy straggling (matching Lewis 1950 continuous-slowing-down
    transport; full binary-collision codes such as SRIM additionally include discrete
    single large-angle Rutherford backscattering tails).
    """
    rng = np.random.default_rng(seed)

    # 1. Expand molecular ion species (D+, D2+, D3+) into atomic deuterons
    frac_d1 = beam.species_current_fractions.get("D+", 0.0)
    frac_d2 = beam.species_current_fractions.get("D2+", 0.0)
    frac_d3 = beam.species_current_fractions.get("D3+", 0.0)
    f_sum = frac_d1 + frac_d2 + frac_d3
    if f_sum <= 0:
        raise ValueError("species_current_fractions must sum to > 0")
    frac_d1, frac_d2, frac_d3 = frac_d1 / f_sum, frac_d2 / f_sum, frac_d3 / f_sum

    # Total electrical current I_mA -> number of singly-charged ions/s = I / e
    # D2+ carries 2 deuterons at E/2; D3+ carries 3 deuterons at E/3
    ion_rate_s = (beam.current_ma * 1.0e-3) / E_CHARGE
    rate_d1 = ion_rate_s * frac_d1 * 1.0
    rate_d2 = ion_rate_s * frac_d2 * 2.0
    rate_d3 = ion_rate_s * frac_d3 * 3.0
    total_d_atom_rate_s = rate_d1 + rate_d2 + rate_d3
    beam_power_w = (beam.current_ma * 1.0e-3) * (beam.energy_kev * 1.0e3)

    probs = np.array([rate_d1, rate_d2, rate_d3]) / total_d_atom_rate_s
    species_choice = rng.choice([1, 2, 3], size=n_ions, p=probs)
    e_init = beam.energy_kev / species_choice.astype(np.float64)

    # Initial 3D position & direction (beam propagates along +z)
    pos = np.zeros((n_ions, 3), dtype=np.float64)
    pos[:, 0] = rng.normal(0.0, beam.sigma_x_m, size=n_ions)
    pos[:, 1] = rng.normal(0.0, beam.sigma_y_m, size=n_ions)
    pos[:, 2] = 0.0

    ang_x = rng.normal(0.0, beam.divergence_rad, size=n_ions)
    ang_y = rng.normal(0.0, beam.divergence_rad, size=n_ions)
    vel_dir = np.column_stack([ang_x, ang_y, np.ones(n_ions, dtype=np.float64)])
    vel_dir /= np.linalg.norm(vel_dir, axis=1, keepdims=True)

    energy = e_init.copy()
    alive = np.ones(n_ions, dtype=bool)
    ion_weight = np.ones(n_ions, dtype=np.float64)  # survival weight exp(-tau)

    # Adaptive step size: resolve range cleanly even for thick targets
    # Estimate nominal range at max energy to pick a step ds that never skips the Bragg peak
    e_probe = np.linspace(5.0, max(10.0, beam.energy_kev), 120)
    dedx_probe = np.zeros_like(e_probe)
    for sp in target.species:
        _, _, st = atomic_stopping_kev_m2(e_probe, sp.z, sp.mass_u)
        dedx_probe += sp.number_density_m3 * st
    from .constants import trapz

    est_range_m = float(trapz(1.0 / np.maximum(dedx_probe, 1e-30), e_probe))
    ds_base = min(target.thickness_m, max(est_range_m * 1.35, target.thickness_m * 0.25)) / n_steps
    # Also ensure we can traverse the entire thickness if beam punches through (e.g. gas blooming)
    max_steps = int(math.ceil(max(target.thickness_m * 1.5, est_range_m * 3.0) / max(ds_base, 1e-12)))
    max_steps = min(max_steps, max(n_steps * 4, 400))

    # Optional 2D (r, z) heating deposition accumulator
    track_heating = (r_edges_m is not None) and (z_edges_m is not None)
    if track_heating:
        nr = len(r_edges_m) - 1
        nz = len(z_edges_m) - 1
        edep_kev_grid = np.zeros((nr, nz), dtype=np.float64)

    # Spin enhancement on total D-T cross section
    sigma_spin_ratio, _, _ = spin_polarized_dt_weights(beam.pol_d, beam.pol_t, beam.p_zz)

    # Track-length reaction bank for importance-sampled neutron emission
    bank_pos = []
    bank_ud = []
    bank_ed = []
    bank_w = []

    deposited_kev_total = 0.0
    final_z = np.zeros(n_ions, dtype=np.float64)

    for _step in range(max_steps):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break

        p_act = pos[idx]
        u_act = vel_dir[idx]
        e_act = energy[idx]
        w_act = ion_weight[idx]

        r_act = np.hypot(p_act[:, 0], p_act[:, 1])
        z_act = p_act[:, 2]

        # Local density scaling (for gas-jet CFD coupling)
        if target.density_scale_fn is not None:
            rho_scale = np.maximum(0.0, target.density_scale_fn(r_act, z_act))
        else:
            rho_scale = np.ones(idx.size, dtype=np.float64)

        # Compute initial dE/ds [keV/m] and n_T at step start to choose adaptive step ds
        dedx_start = np.zeros(idx.size, dtype=np.float64)
        n_t_local = np.zeros(idx.size, dtype=np.float64)

        for sp in target.species:
            n_loc = sp.number_density_m3 * rho_scale
            _, _, st = atomic_stopping_kev_m2(e_act, sp.z, sp.mass_u)
            dedx_start += n_loc * st
            if sp.is_tritium:
                n_t_local += n_loc

        # Apply dead layer & depth-dependent tritium depletion profile
        if target.dead_layer_m > 0.0:
            n_t_local = np.where(z_act < target.dead_layer_m, 0.0, n_t_local)
        if target.tritium_profile_fn is not None:
            n_t_local = n_t_local * np.clip(target.tritium_profile_fn(z_act), 0.0, 1.0)

        # Clip step to remaining thickness along z (if moving forward)
        dz_rem = np.where(u_act[:, 2] > 1e-6, (target.thickness_m - z_act) / np.maximum(u_act[:, 2], 1e-6), ds_base)
        ds = np.minimum(ds_base, np.maximum(0.0, dz_rem))
        # Limit step so fractional energy loss <= 15% when above 5 keV
        ds_e = np.where(dedx_start > 1e-30, 0.15 * np.maximum(e_act, 5.0) / np.maximum(dedx_start, 1e-30), ds)
        ds = np.minimum(ds, ds_e)

        # Midpoint predictor energy for 2nd-order accurate stopping, straggling & elastic MCS
        e_pred = np.maximum(0.5, e_act - 0.5 * dedx_start * ds)
        dedx = np.zeros(idx.size, dtype=np.float64)
        mcs_coeff = np.zeros(idx.size, dtype=np.float64)
        omega2_per_m = np.zeros(idx.size, dtype=np.float64)

        for sp in target.species:
            n_loc = sp.number_density_m3 * rho_scale
            _, sn, st = atomic_stopping_kev_m2(e_pred, sp.z, sp.mass_u)
            dedx += n_loc * st
            # Exact small-angle lab elastic transport variance coefficient:
            # Delta E / E = [m1*m2/(m1+m2)^2] * theta_cm^2 and theta_lab = [m2/(m1+m2)] * theta_cm
            # => d<theta_lab^2>/ds = sum_s (m_s / m_proj) * n_s * S_{n,s}(E) / E
            mcs_coeff += (sp.mass_u / M_D_U) * (n_loc * sn)
            omega2_per_m += n_loc * bohr_straggling_kev2_m2(sp.z) * chu_straggling_factor(e_pred, sp.z)

        # Mean + Bohr-Chu straggled energy loss
        de_mean = dedx * ds
        sigma_de = np.sqrt(np.maximum(0.0, omega2_per_m * ds))
        de = de_mean + rng.normal(0.0, sigma_de)
        de = np.clip(de, 0.0, e_act)
        e_mid = np.maximum(0.5, e_act - 0.5 * de)

        # Track-length fusion reaction probability on this step: dp = n_T * sigma(E_mid) * ds
        sig_dt = dt_cross_section_m2(e_mid) * sigma_spin_ratio
        dtau = n_t_local * sig_dt * ds
        dp = w_act * (1.0 - np.exp(-dtau))
        w_new = w_act * np.exp(-dtau)

        # Midpoint coordinates for heating & neutron birth
        p_mid = p_act + (0.5 * ds)[:, None] * u_act

        # Record heating deposition
        deposited_kev_total += float(np.sum(de))
        if track_heating:
            r_mid = np.hypot(p_mid[:, 0], p_mid[:, 1])
            z_mid = p_mid[:, 2]
            ir = np.searchsorted(r_edges_m, r_mid) - 1
            iz = np.searchsorted(z_edges_m, z_mid) - 1
            in_grid = (ir >= 0) & (ir < nr) & (iz >= 0) & (iz < nz)
            if np.any(in_grid):
                np.add.at(edep_kev_grid, (ir[in_grid], iz[in_grid]), de[in_grid])

        # Record non-zero fusion emission events (subsample bank lightly to keep RAM compact)
        has_rxn = dp > 0.0
        if np.any(has_rxn):
            bank_pos.append(p_mid[has_rxn].astype(np.float32))
            bank_ud.append(u_act[has_rxn].astype(np.float32))
            bank_ed.append(e_mid[has_rxn].astype(np.float32))
            bank_w.append(dp[has_rxn].astype(np.float64))

        # Exact small-angle elastic nuclear-scattering angular transport variance:
        # d<theta_lab^2> = sum_s (m_s / m_D) * (n_s * S_{n,s}(E) / E) * ds
        dtheta2 = (mcs_coeff * ds) / np.maximum(e_mid, 1.0)
        theta_rms = np.sqrt(np.clip(dtheta2, 0.0, 2.0))
        theta_scat = np.minimum(rng.rayleigh(theta_rms / math.sqrt(2.0)), math.pi)
        phi_scat = rng.uniform(0.0, 2.0 * math.pi, size=idx.size)
        u_new = _rotate_around_axis(u_act, np.cos(theta_scat), phi_scat)

        # Advance state
        p_new = p_act + ds[:, None] * u_act
        e_new = e_act - de

        # For ions stopping inside the target (e_new <= e_cutoff_kev), deposit residual kinetic
        # energy into the stopping bin so total deposited energy is strictly conserved.
        stopped_inside = (
            (e_new <= e_cutoff_kev)
            & (p_new[:, 2] >= 0.0)
            & (p_new[:, 2] < target.thickness_m - 1e-12)
        )
        if np.any(stopped_inside):
            e_resid = e_new[stopped_inside]
            deposited_kev_total += float(np.sum(e_resid))
            if track_heating:
                p_stop = p_new[stopped_inside]
                r_stop = np.hypot(p_stop[:, 0], p_stop[:, 1])
                z_stop = p_stop[:, 2]
                ir_s = np.searchsorted(r_edges_m, r_stop) - 1
                iz_s = np.searchsorted(z_edges_m, z_stop) - 1
                in_g = (ir_s >= 0) & (ir_s < nr) & (iz_s >= 0) & (iz_s < nz)
                if np.any(in_g):
                    np.add.at(edep_kev_grid, (ir_s[in_g], iz_s[in_g]), e_resid[in_g])
            e_new = np.where(stopped_inside, 0.0, e_new)

        pos[idx] = p_new
        vel_dir[idx] = u_new
        energy[idx] = e_new
        ion_weight[idx] = w_new

        # Kill ions that stopped (<= e_cutoff_kev) or exited target [0, thickness_m]
        exited = (e_new <= e_cutoff_kev) | (p_new[:, 2] >= target.thickness_m - 1e-12) | (p_new[:, 2] < 0.0)
        if np.any(exited):
            done_idx = idx[exited]
            final_z[done_idx] = np.clip(p_new[exited, 2], 0.0, target.thickness_m)
            alive[done_idx] = False

    # Any still-alive ions record their final z
    if np.any(alive):
        final_z[alive] = np.clip(pos[alive, 2], 0.0, target.thickness_m)

    # Convert heating grid to physical W/m^3
    q_vol_w_m3 = None
    if track_heating:
        # Each simulated deuteron represents (total_d_atom_rate_s / n_ions) deuterons/s
        scale_w = (total_d_atom_rate_s / n_ions) * KEV_TO_J
        dr_area = math.pi * (r_edges_m[1:] ** 2 - r_edges_m[:-1] ** 2)  # (nr,)
        dz_len = z_edges_m[1:] - z_edges_m[:-1]                         # (nz,)
        cell_vol_m3 = np.outer(dr_area, dz_len)                         # (nr, nz)
        q_vol_w_m3 = (edep_kev_grid * scale_w) / np.maximum(cell_vol_m3, 1e-30)

    deposited_power_w = (deposited_kev_total / n_ions) * total_d_atom_rate_s * KEV_TO_J

    # 2. Sample 6D neutrons from the reaction bank with exact relativistic 2-body kinematics
    if not bank_w:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty1 = np.zeros((0,), dtype=np.float64)
        return NeutronSourceBatch(
            positions_cm=empty3,
            directions=empty3,
            energies_ev=empty1,
            weights=empty1,
            total_yield_n_s=0.0,
            fusion_prob_per_d=0.0,
            mean_range_m=float(np.mean(final_z)),
            range_straggling_m=float(np.std(final_z)),
            beam_power_w=beam_power_w,
            deposited_power_w=deposited_power_w,
            mean_en_forward_mev=0.0,
            mean_en_90_mev=0.0,
            mean_en_backward_mev=0.0,
            r_edges_m=r_edges_m,
            z_edges_m=z_edges_m,
            q_vol_w_m3=q_vol_w_m3,
        )

    all_pos = np.concatenate(bank_pos, axis=0)
    all_ud = np.concatenate(bank_ud, axis=0)
    all_ed = np.concatenate(bank_ed, axis=0)
    all_w = np.concatenate(bank_w, axis=0)

    total_w = float(np.sum(all_w))
    fusion_prob_per_d = total_w / n_ions
    total_yield_n_s = fusion_prob_per_d * total_d_atom_rate_s

    cdf = np.cumsum(all_w) / total_w
    pick = np.searchsorted(cdf, rng.random(n_neutrons_export))
    pick = np.minimum(pick, len(all_w) - 1)

    n_pos_m = all_pos[pick].astype(np.float64)
    n_ud = all_ud[pick].astype(np.float64)
    n_ed = all_ed[pick].astype(np.float64)

    # Sample CM neutron direction relative to magnetic guide axis b_field_axis
    b_axis = np.asarray(beam.b_field_axis, dtype=np.float64)
    b_axis = b_axis / max(float(np.linalg.norm(b_axis)), 1e-30)
    b_arr = np.broadcast_to(b_axis, (n_neutrons_export, 3)).copy()

    cos_b_cm = sample_spin_polarized_cos_theta_b(
        rng, n_neutrons_export, beam.pol_d, beam.pol_t, beam.p_zz
    )
    phi_b_cm = rng.uniform(0.0, 2.0 * math.pi, size=n_neutrons_export)
    u_cm = _rotate_around_axis(b_arr, cos_b_cm, phi_b_cm)

    # Project u_cm onto each deuteron's local velocity direction n_ud for exact Lorentz boost
    cos_theta_n_cm = np.clip(np.sum(u_cm * n_ud, axis=1), -1.0, 1.0)
    e_n_lab_mev, cos_n_lab, _, _ = dt_relativistic_kinematics_from_cm(n_ed, cos_theta_n_cm)

    # Reconstruct 3D lab unit direction vector preserving exact azimuthal plane around n_ud
    u_perp = u_cm - cos_theta_n_cm[:, None] * n_ud
    u_perp_norm = np.linalg.norm(u_perp, axis=1, keepdims=True)
    # Handle collinear edge case safely
    fallback = np.zeros_like(u_perp)
    fallback[:, 0] = 1.0
    u_perp_hat = np.where(u_perp_norm > 1e-12, u_perp / np.maximum(u_perp_norm, 1e-12), fallback)
    sin_n_lab = np.sqrt(np.maximum(0.0, 1.0 - cos_n_lab * cos_n_lab))
    u_n_lab = cos_n_lab[:, None] * n_ud + sin_n_lab[:, None] * u_perp_hat
    u_n_lab /= np.maximum(np.linalg.norm(u_n_lab, axis=1, keepdims=True), 1e-30)

    # Summary angular energies relative to +z beam axis
    uz = u_n_lab[:, 2]
    fwd = uz > 0.9
    mid = np.abs(uz) < 0.1
    bwd = uz < -0.9
    en_fwd = float(np.mean(e_n_lab_mev[fwd])) if np.any(fwd) else float(np.mean(e_n_lab_mev))
    en_90 = float(np.mean(e_n_lab_mev[mid])) if np.any(mid) else float(np.mean(e_n_lab_mev))
    en_bwd = float(np.mean(e_n_lab_mev[bwd])) if np.any(bwd) else float(np.mean(e_n_lab_mev))

    origin_cm = np.asarray(target_origin_cm, dtype=np.float64)
    positions_cm = n_pos_m * 100.0 + origin_cm[None, :]

    return NeutronSourceBatch(
        positions_cm=positions_cm,
        directions=u_n_lab,
        energies_ev=e_n_lab_mev * 1.0e6,
        weights=np.ones(n_neutrons_export, dtype=np.float64),
        total_yield_n_s=total_yield_n_s,
        fusion_prob_per_d=fusion_prob_per_d,
        mean_range_m=float(np.mean(final_z)),
        range_straggling_m=float(np.std(final_z)),
        beam_power_w=beam_power_w,
        deposited_power_w=deposited_power_w,
        mean_en_forward_mev=en_fwd,
        mean_en_90_mev=en_90,
        mean_en_backward_mev=en_bwd,
        r_edges_m=r_edges_m,
        z_edges_m=z_edges_m,
        q_vol_w_m3=q_vol_w_m3,
    )


def export_openmc_file_source(batch: NeutronSourceBatch, path: str | Path) -> Path:
    """Write a native OpenMC 0.16 HDF5 FileSource (compatible with `openmc.FileSource`)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(batch.energies_ev)
    # Exact OpenMC 0.16 SourceBank compound HDF5 dtype
    pos_dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8")])
    bank_dtype = np.dtype(
        [
            ("r", pos_dtype),
            ("u", pos_dtype),
            ("E", "<f8"),
            ("time", "<f8"),
            ("wgt", "<f8"),
            ("delayed_group", "<i4"),
            ("surf_id", "<i4"),
            ("particle", "<i4"),  # 0 = neutron in OpenMC ParticleType enum
        ]
    )
    arr = np.zeros(n, dtype=bank_dtype)
    arr["r"]["x"] = batch.positions_cm[:, 0]
    arr["r"]["y"] = batch.positions_cm[:, 1]
    arr["r"]["z"] = batch.positions_cm[:, 2]
    arr["u"]["x"] = batch.directions[:, 0]
    arr["u"]["y"] = batch.directions[:, 1]
    arr["u"]["z"] = batch.directions[:, 2]
    arr["E"] = batch.energies_ev
    arr["time"] = 0.0
    arr["wgt"] = batch.weights
    arr["delayed_group"] = 0
    arr["surf_id"] = 0
    arr["particle"] = 0

    with h5py.File(out_path, "w") as fh:
        fh.attrs["filetype"] = np.bytes_("source")
        fh.attrs["version"] = np.array([2, 0], dtype=np.int32)
        fh.attrs["total_yield_n_s"] = float(batch.total_yield_n_s)
        fh.attrs["beam_power_w"] = float(batch.beam_power_w)
        fh.create_dataset("source_bank", data=arr)

    return out_path
