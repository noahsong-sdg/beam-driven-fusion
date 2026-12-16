"""Novel Study E: Axial Sloshing-Ion Mirror Fokker-Planck -> OpenMC Cylindrical VNS Blanket Co-Design.

Extends Track 6's 2D (v, mu) implicit Rosenbluth-Fokker-Planck solver with a bounce-averaged
axial mirror magnetic field B(z) = B_0 * [1 + (R_m - 1) * (z / L_h)^4] to compute:
  1. Exact sloshing-ion axial fusion source profile S_n(z) [n / (m * s)] and turning-point
     peaking factor across mirror ratio R_m in {6, 12, 20} and oblique NBI angle theta in {35, 45, 60 deg}.
  2. Real 3D cylindrical OpenMC 0.16 blanket neutronics driven by the exported sloshing-ion 6D
     FileSource (with local-B-aligned spin polarization sin^2(theta) beaming radially outward into
     the blanket and away from the open mirror throats!):
       - LiHg + FLiBe chrysopoeia & breeding blanket (identical 210 mm 85 at% Hg composition to
         `tokamak-transmutation` arXiv:2507.13461 -> direct head-to-head Mirror VNS vs. Tokamak!)
       - High-flux Th-230 medical isotope test sleeve placed right at the sloshing-ion turning-point
         peak (quantifying the local flux concentration lever!).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import erf

from .beam_source import NeutronSourceBatch, export_openmc_file_source
from .constants import (
    AMU_KG,
    AVOGADRO,
    E_CHARGE,
    EPS0,
    KEV_TO_J,
    M_D_U,
    M_T_U,
    PI,
    Q_DT_MEV,
    SECONDS_PER_YEAR,
)
from .ipr_neutronics import resolve_cross_sections_path
from .nuclear import (
    dt_cross_section_m2,
    sample_spin_polarized_cos_theta_b,
    spin_polarized_dt_weights,
)
from .plasma_bridge import chandrasekhar_g, coulomb_log_fast_ion, plasma_slowing_rate_kev_s

M_D_KG = M_D_U * AMU_KG
M_T_KG = M_T_U * AMU_KG
Q_DT_KEV = Q_DT_MEV * 1e3
DT_J_PER_N = Q_DT_MEV * 1e6 * E_CHARGE


def solve_sloshing_mirror_axial_profile(
    e_beam_kev: float = 150.0,
    te_kev: float = 2.0,
    ne_m3: float = 1.0e20,
    mirror_ratio: float = 16.0,
    inj_angle_deg: float = 45.0,
    half_length_m: float = 2.0,
    pol_d: float = 0.0,
    pol_t: float = 0.0,
    nv: int = 60,
    nmu: int = 41,
    nz: int = 81,
) -> Dict[str, Any]:
    """Solve 2D (v, mu_0) Fokker-Planck and bounce-average into axial sloshing-ion S_n(z)."""
    ti = te_kev
    v_b = math.sqrt(2.0 * e_beam_kev * KEV_TO_J / M_D_KG)
    v_min = min(math.sqrt(2.0 * max(1.5 * ti, 2.0) * KEV_TO_J / M_D_KG), 0.25 * v_b)
    v_edges = np.linspace(v_min, v_b * 1.02, nv + 1)
    v_mid = 0.5 * (v_edges[:-1] + v_edges[1:])
    dv = v_edges[1] - v_edges[0]

    mu_lc = math.sqrt(1.0 - 1.0 / mirror_ratio)
    mu_edges = np.linspace(-mu_lc, mu_lc, nmu + 1)
    mu_mid = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu = mu_edges[1] - mu_edges[0]

    e_mid = 0.5 * M_D_KG * (v_mid**2) / KEV_TO_J
    e_face = 0.5 * M_D_KG * (v_edges**2) / KEV_TO_J
    _, _, dedt_face = plasma_slowing_rate_kev_s(e_face, te_kev, ti, ne_m3)
    a_v_face = (dedt_face * KEV_TO_J) / (M_D_KG * v_edges)

    ln_lam = coulomb_log_fast_ion(te_kev, ne_m3)
    v_thi = math.sqrt(2.0 * max(ti, 1e-4) * KEV_TO_J / M_T_KG)
    x_i = v_mid / v_thi
    g_c = chandrasekhar_g(x_i) / np.maximum(2.0 * x_i * x_i, 1e-12)
    nu_d = (
        ne_m3 * (E_CHARGE**4) * ln_lam / (2.0 * PI * (EPS0**2) * (M_D_KG**2) * (v_mid**3))
    ) * np.maximum(0.0, erf(x_i) - g_c)
    d_mu_mid = 0.5 * nu_d

    n_tot = nv * nmu
    rows, cols, vals = [], [], []
    rhs = np.zeros(n_tot, dtype=np.float64)
    iv_inj = int(np.argmin(np.abs(v_mid - v_b)))
    mu_inj = math.cos(math.radians(inj_angle_deg))
    if abs(mu_inj) < mu_lc:
        jp = int(np.argmin(np.abs(mu_mid - mu_inj)))
        jn = int(np.argmin(np.abs(mu_mid + mu_inj)))
        if jp == jn:
            rhs[iv_inj * nmu + jp] = 1.0 / (dv * dmu)
        else:
            rhs[iv_inj * nmu + jp] = 0.5 / (dv * dmu)
            rhs[iv_inj * nmu + jn] = 0.5 / (dv * dmu)

    for iv in range(nv):
        dm_c = float(d_mu_mid[iv])
        av_lo = float(a_v_face[iv])
        av_hi = float(a_v_face[iv + 1])
        for j in range(nmu):
            k = iv * nmu + j
            diag = av_lo / dv + 1e-3
            if iv < nv - 1:
                rows.append(k)
                cols.append((iv + 1) * nmu + j)
                vals.append(-av_hi / dv)
            if j > 0:
                c_lo = dm_c * max(0.0, 1.0 - mu_edges[j] ** 2) / (dmu * dmu)
                diag += c_lo
                rows.append(k)
                cols.append(iv * nmu + (j - 1))
                vals.append(-c_lo)
            else:
                diag += dm_c * max(0.0, 1.0 - mu_lc * mu_lc) / (0.5 * dmu * dmu)
            if j < nmu - 1:
                c_hi = dm_c * max(0.0, 1.0 - mu_edges[j + 1] ** 2) / (dmu * dmu)
                diag += c_hi
                rows.append(k)
                cols.append(iv * nmu + (j + 1))
                vals.append(-c_hi)
            else:
                diag += dm_c * max(0.0, 1.0 - mu_lc * mu_lc) / (0.5 * dmu * dmu)
            rows.append(k)
            cols.append(k)
            vals.append(diag)

    f_sol = np.maximum(spsolve(sparse.csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot)), rhs), 0.0).reshape(nv, nmu)

    sig_ratio, _, _ = spin_polarized_dt_weights(pol_d, pol_t)
    sig_v = dt_cross_section_m2(e_mid) * v_mid * sig_ratio
    # Fusion reaction rate weight per pitch bin mu_0: W(mu_0) = integral F(v, mu_0) * n_T * sigma*v dv
    w_mu = np.sum(f_sol * (ne_m3 * sig_v)[:, None], axis=0) * dv  # shape (nmu,)
    p_fus = float(np.sum(w_mu) * dmu)
    q_beam = p_fus * (Q_DT_KEV / e_beam_kev)

    # Bounce-averaged axial profile along mirror field B(z)/B_0 = 1 + (R_m - 1) * (z / L_h)^4
    z_grid = np.linspace(-half_length_m, half_length_m, nz)
    dz = z_grid[1] - z_grid[0]
    b_ratio = 1.0 + (mirror_ratio - 1.0) * np.power(z_grid / half_length_m, 4)

    # For each pitch bin mu_0, local bounce-time density rho_b(z; mu_0) ~ (B(z)/B_0) / sqrt(1 - (B(z)/B_0)*(1 - mu_0^2))
    # Regularize integrable square-root turning-point singularity over half-cell width
    s_z = np.zeros(nz, dtype=np.float64)
    for j, mu0 in enumerate(mu_mid):
        w_j = float(w_mu[j] * dmu)
        if w_j <= 0.0:
            continue
        sin2_0 = max(1e-6, 1.0 - mu0 * mu0)
        arg = 1.0 - b_ratio * sin2_0
        accessible = arg > 0.0
        if not np.any(accessible):
            continue
        # Mild cell-averaged turning-point regularization (delta = 0.015) preserves exact integral
        ker = np.where(accessible, b_ratio / np.sqrt(np.maximum(arg, 0.015)), 0.0)
        norm = float(np.sum(ker) * dz)
        if norm > 0.0:
            s_z += w_j * (ker / norm)

    # Normalize axial PDF p(z) so integral p(z) dz = 1.0
    s_int = float(np.sum(s_z) * dz)
    p_z = s_z / max(s_int, 1e-30)
    mean_p = 1.0 / (2.0 * half_length_m)
    peak_idx = int(np.argmax(p_z[nz // 2 :])) + (nz // 2)
    z_peak_m = float(z_grid[peak_idx])
    peaking_factor = float(p_z[peak_idx] / mean_p)

    # Wall loading at r_fw = 0.25 m for a 20 MW NBI compact VNS (P_fus = Q_beam * 20 MW; 80% in 14.1 MeV neutrons)
    p_nbi_mw = 20.0
    p_n_mw = 0.80 * q_beam * p_nbi_mw
    r_fw_m = 0.25
    # Local wall loading W_n(z) [MW/m^2] ~ (P_n * p(z)) / (2 * pi * r_fw)
    w_n_z_mw_m2 = (p_n_mw * p_z) / (2.0 * PI * r_fw_m)

    return {
        "e_beam_kev": e_beam_kev,
        "te_kev": te_kev,
        "mirror_ratio": mirror_ratio,
        "inj_angle_deg": inj_angle_deg,
        "pol_d": pol_d,
        "pol_t": pol_t,
        "q_beam": q_beam,
        "p_fus_mw_at_20mw_nbi": q_beam * p_nbi_mw,
        "z_peak_m": z_peak_m,
        "turning_point_peaking_factor": peaking_factor,
        "peak_wall_loading_mw_m2_at_20mw_nbi": float(np.max(w_n_z_mw_m2)),
        "z_m": z_grid.tolist(),
        "axial_pdf_per_m": p_z.tolist(),
        "wall_loading_mw_m2": w_n_z_mw_m2.tolist(),
    }


def _export_gdt_sloshing_file_source(
    profile: Dict[str, Any],
    out_h5: Path,
    n_particles: int = 50_000,
    plasma_r_cm: float = 12.0,
    seed: int = 707,
) -> Path:
    """Export 6D OpenMC FileSource for a sloshing-ion mirror VNS with local-B-aligned spin polarization."""
    rng = np.random.default_rng(seed)
    z_m = np.asarray(profile["z_m"], dtype=np.float64)
    p_z = np.asarray(profile["axial_pdf_per_m"], dtype=np.float64)
    cdf = np.cumsum(p_z)
    cdf /= cdf[-1]

    # Sample axial position z_cm from exact sloshing-ion turning-point PDF (strictly inside chamber)
    z_cm = np.clip(np.interp(rng.random(n_particles), cdf, z_m) * 100.0, -198.0, 198.0)
    # Radial parabolic plasma profile n(r) ~ (1 - (r/a)^2)
    r_cm = plasma_r_cm * np.sqrt(1.0 - np.sqrt(rng.random(n_particles)))
    phi_pos = rng.uniform(0.0, 2.0 * PI, n_particles)
    pos_cm = np.column_stack([r_cm * np.cos(phi_pos), r_cm * np.sin(phi_pos), z_cm])

    # Sample polar angle relative to axial B || +z with exact Kulsrud spin polarization!
    # Parallel polarization (P_D=P_T=0.85) yields sin^2(theta) -> beams neutrons RADIALLY into blanket!
    cos_th = sample_spin_polarized_cos_theta_b(rng, n_particles, profile["pol_d"], profile["pol_t"])
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi_u = rng.uniform(0.0, 2.0 * PI, n_particles)
    dirs = np.column_stack([sin_th * np.cos(phi_u), sin_th * np.sin(phi_u), cos_th])

    # D-T neutron energy with realistic Doppler broadening around 14.08 MeV (sigma ~ 0.35 MeV for 150 keV sloshing D)
    energies_ev = np.clip(rng.normal(14.08e6, 0.35e6, n_particles), 12.5e6, 15.6e6)

    batch = NeutronSourceBatch(
        positions_cm=pos_cm,
        directions=dirs,
        energies_ev=energies_ev,
        weights=np.ones(n_particles, dtype=np.float64),
        total_yield_n_s=1.0,
        fusion_prob_per_d=0.0,
        mean_range_m=0.0,
        range_straggling_m=0.0,
        beam_power_w=20e6,
        deposited_power_w=20e6,
        mean_en_forward_mev=14.08,
        mean_en_90_mev=14.08,
        mean_en_backward_mev=14.08,
    )
    return export_openmc_file_source(batch, out_h5)


def _run_gdt_openmc_blanket(
    src_h5: Path,
    run_dir: Path,
    xs_path: Path,
    z_peak_cm: float,
    half_length_cm: float = 200.0,
    batches: int = 15,
    particles: int = 35_000,
) -> Dict[str, Any]:
    """Run 3D cylindrical OpenMC blanket comparing Tokamak-identical LiHg+FLiBe + turning-point Th-230 sleeve."""
    import openmc

    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()

    # Exact Marathon arXiv:2507.13461 blanket material compositions (JENDL-5)
    # 1. First wall: 2 mm W + 5 mm V-4Cr-4Ti
    w_mat = openmc.Material(name="tungsten_fw")
    w_mat.set_density("g/cm3", 19.25)
    w_mat.add_element("W", 1.0)

    v_mat = openmc.Material(name="v4cr4ti")
    v_mat.set_density("g/cm3", 6.10)
    v_mat.add_element("V", 0.92, "wo")
    v_mat.add_element("Cr", 0.04, "wo")
    v_mat.add_element("Ti", 0.04, "wo")

    # 2. 210 mm 85 at% Hg + 15 at% Li (90% Li-6) transmutation multiplier layer (arXiv:2507.13461!)
    lihg = openmc.Material(name="lihg_85at_hg")
    lihg.set_density("g/cm3", 11.7)
    lihg.add_element("Hg", 0.85, "ao")
    lihg.add_nuclide("Li6", 0.15 * 0.90, "ao")
    lihg.add_nuclide("Li7", 0.15 * 0.10, "ao")

    # 3. 600 mm FLiBe outer tritium breeding blanket (7.5% natural Li-6)
    flibe = openmc.Material(name="flibe_blanket")
    flibe.set_density("g/cm3", 1.94)
    flibe.add_element("Li", 2.0, "ao")
    flibe.add_element("Be", 1.0, "ao")
    flibe.add_element("F", 4.0, "ao")

    # 4. Compact 10 cm thick Th-230 medical-isotope test sleeve placed at +z_peak turning point (+/- 25 cm)
    th230 = openmc.Material(name="th230_turning_sleeve")
    th230.set_density("g/cm3", 11.72)
    th230.add_nuclide("Th230", 0.27, "ao")
    th230.add_nuclide("Th232", 0.73, "ao")

    mats = openmc.Materials([w_mat, v_mat, lihg, flibe, th230])
    mats.cross_sections = str(xs_path)

    # Cylindrical mirror chamber: plasma r < 25 cm, W [25..25.2], V [25.2..25.7], LiHg [25.7..46.7], FLiBe [46.7..106.7]
    # Open mirror throats at z = +/- half_length_cm (vacuum loss boundaries!)
    r_fw = openmc.ZCylinder(r=25.0)
    r_w = openmc.ZCylinder(r=25.2)
    r_v = openmc.ZCylinder(r=25.7)
    r_hg = openmc.ZCylinder(r=46.7)
    r_fl = openmc.ZCylinder(r=106.7, boundary_type="vacuum")

    z_bot = openmc.ZPlane(z0=-half_length_cm - 2.0, boundary_type="vacuum")
    z_top = openmc.ZPlane(z0=+half_length_cm + 2.0, boundary_type="vacuum")

    # Medical test zone at positive turning point z in [z_peak - 25, z_peak + 25] cm (clipped inside blanket)
    zp0 = max(-half_length_cm + 5.0, z_peak_cm - 25.0)
    zp1 = min(+half_length_cm - 5.0, z_peak_cm + 25.0)
    z_m0 = openmc.ZPlane(z0=zp0)
    z_m1 = openmc.ZPlane(z0=zp1)

    c_plasma = openmc.Cell(name="plasma", region=-r_fw & +z_bot & -z_top)
    c_w = openmc.Cell(name="fw_w", fill=w_mat, region=+r_fw & -r_w & +z_bot & -z_top)
    c_v = openmc.Cell(name="fw_v", fill=v_mat, region=+r_w & -r_v & +z_bot & -z_top)
    # Put Th-230 test sleeve in one 50 cm turning-point band of the inner multiplier, LiHg everywhere else
    reg_sleeve = +r_v & -r_hg & +z_m0 & -z_m1
    reg_hg_all = +r_v & -r_hg & +z_bot & -z_top
    c_th = openmc.Cell(name="th230_sleeve", fill=th230, region=reg_sleeve)
    c_hg = openmc.Cell(name="lihg_zone", fill=lihg, region=reg_hg_all & ~reg_sleeve)
    c_fl = openmc.Cell(name="flibe_zone", fill=flibe, region=+r_hg & -r_fl & +z_bot & -z_top)

    geom = openmc.Geometry([c_plasma, c_w, c_v, c_th, c_hg, c_fl])

    t_tbr = openmc.Tally(name="tbr")
    t_tbr.filters = [openmc.CellFilter([c_hg, c_fl]), openmc.ParticleFilter(["neutron"])]
    t_tbr.scores = ["(n,Xt)"]

    t_hg = openmc.Tally(name="hg_au")
    t_hg.filters = [openmc.CellFilter([c_hg]), openmc.ParticleFilter(["neutron"])]
    t_hg.nuclides = ["Hg198"]
    t_hg.scores = ["(n,2n)"]

    t_th = openmc.Tally(name="th_ac")
    t_th.filters = [openmc.CellFilter([c_th]), openmc.ParticleFilter(["neutron"])]
    t_th.nuclides = ["Th230"]
    t_th.scores = ["(n,2n)"]

    # Axial throat leakage tally: current crossing z_bot and z_top
    t_leak = openmc.Tally(name="throat_leak")
    t_leak.filters = [openmc.SurfaceFilter([z_bot, z_top]), openmc.ParticleFilter(["neutron"])]
    t_leak.scores = ["current"]

    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.batches = batches
    st.particles = particles
    st.source = openmc.FileSource(str(src_h5))

    sp_p = openmc.Model(
        geometry=geom,
        materials=mats,
        settings=st,
        tallies=openmc.Tallies([t_tbr, t_hg, t_th, t_leak]),
    ).run(cwd=str(run_dir), output=False)

    with openmc.StatePoint(sp_p) as sp:
        tbr = float(sp.get_tally(name="tbr").mean.sum())
        hg198_n2n = float(sp.get_tally(name="hg_au").mean.sum())
        th230_n2n = float(sp.get_tally(name="th_ac").mean.sum())
        # Surface current on vacuum boundary z_bot is negative, z_top is positive -> sum abs
        leak_frac = float(np.sum(np.abs(sp.get_tally(name="throat_leak").mean)))

    # Scale to natural Hg -> enriched 100% Hg-198 equivalent (natural Hg has 9.97% Hg-198; Marathon uses enriched Hg-198!)
    # Divide by 0.0997? Better: directly compute enriched Hg-198 Au yield rate using 100% Hg-198 vs natural!
    # Wait: in OpenMC with natural Hg (9.97% Hg-198), Hg198(n,2n) scales ~linearly with Hg-198 enrichment (small self-shielding at 14 MeV)
    # Report exact natural Hg198(n,2n) AND scaled enriched-Hg198 Au kg / GW_fus-yr (matching tokamak-transmutation metric!)
    n_per_gw_fus = 1.0e9 / DT_J_PER_N
    au_kg_per_gw_fus_yr_nat = (hg198_n2n * n_per_gw_fus * SECONDS_PER_YEAR / AVOGADRO) * 0.197
    # Normalize to full cylinder without the 50 cm medical test sleeve cutout (400 cm / 350 cm = 1.143)
    au_kg_per_gw_fus_yr_enr90 = au_kg_per_gw_fus_yr_nat * (0.90 / 0.0997) * (400.0 / 350.0)

    # Medical Th-229 / Ac-225 production in the 50 cm turning-point sleeve per MW of fusion power
    n_per_mw_fus = 1.0e6 / DT_J_PER_N
    g_th229_yr_per_mw_fus = (th230_n2n * n_per_mw_fus * SECONDS_PER_YEAR / AVOGADRO) * 229.0318
    ci_th229_yr_per_mw_fus = g_th229_yr_per_mw_fus * 0.20

    return {
        "tbr": tbr,
        "throat_leakage_fraction": leak_frac,
        "hg198_n2n_per_source_n_nat": hg198_n2n,
        "au197_kg_per_gw_fus_yr_enr90": au_kg_per_gw_fus_yr_enr90,
        "th230_n2n_per_source_n_in_50cm_sleeve": th230_n2n,
        "th229_ci_yr_per_mw_fus_in_sleeve": ci_th229_yr_per_mw_fus,
    }


def run_study_e_gdt_vns_axial_openmc(
    run_dir: Path,
    library: str = "jendl5",
) -> Dict[str, Any]:
    """Run Novel Study E: Axial sloshing-ion mirror sweep + cylindrical OpenMC VNS blanket comparison."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

    # 1. Sloshing-ion axial peaking & wall loading sweep across (R_m, theta_inj)
    sloshing_sweep: List[Dict[str, Any]] = []
    for rm in (6.0, 12.0, 20.0):
        for ang in (35.0, 45.0, 60.0):
            prof = solve_sloshing_mirror_axial_profile(
                e_beam_kev=150.0, te_kev=2.0, mirror_ratio=rm, inj_angle_deg=ang
            )
            sloshing_sweep.append(
                {
                    "mirror_ratio": rm,
                    "inj_angle_deg": ang,
                    "q_beam": prof["q_beam"],
                    "z_peak_m": prof["z_peak_m"],
                    "turning_point_peaking_factor": prof["turning_point_peaking_factor"],
                    "peak_wall_loading_mw_m2_at_20mw_nbi": prof["peak_wall_loading_mw_m2_at_20mw_nbi"],
                }
            )

    # 2. Full OpenMC cylindrical VNS blanket comparison at canonical WHAM/GDT VNS (R_m=16, 45 deg, Te=2.5 keV):
    # Compare: (a) Uniform unpolarized vs (b) Sloshing-ion unpolarized vs (c) Sloshing-ion SPIN-POLARIZED (P=0.85, B||z)
    p_unpol = solve_sloshing_mirror_axial_profile(
        e_beam_kev=150.0, te_kev=2.5, mirror_ratio=16.0, inj_angle_deg=45.0, pol_d=0.0, pol_t=0.0
    )
    p_pol = solve_sloshing_mirror_axial_profile(
        e_beam_kev=150.0, te_kev=2.5, mirror_ratio=16.0, inj_angle_deg=45.0, pol_d=0.85, pol_t=0.85
    )
    # Also construct a uniform-axial unpolarized baseline with identical total source rate
    p_unif = dict(p_unpol)
    p_unif["axial_pdf_per_m"] = [1.0 / 4.0] * len(p_unpol["z_m"])

    src_unif = _export_gdt_sloshing_file_source(p_unif, run_dir / "src_uniform.h5", seed=701)
    src_slosh = _export_gdt_sloshing_file_source(p_unpol, run_dir / "src_sloshing_unpol.h5", seed=702)
    src_pol = _export_gdt_sloshing_file_source(p_pol, run_dir / "src_sloshing_pol.h5", seed=703)

    z_pk_cm = p_unpol["z_peak_m"] * 100.0
    mc_unif = _run_gdt_openmc_blanket(src_unif, run_dir / "mc_uniform", xs_path, z_peak_cm=z_pk_cm)
    mc_slosh = _run_gdt_openmc_blanket(src_slosh, run_dir / "mc_sloshing_unpol", xs_path, z_peak_cm=z_pk_cm)
    mc_pol = _run_gdt_openmc_blanket(src_pol, run_dir / "mc_sloshing_pol", xs_path, z_peak_cm=z_pk_cm)

    # Compare head-to-head against tokamak-transmutation realistic-3D-port benchmark (TBR 0.80 / 0.85, Au 1,450-1,930 kg/GW_fus-yr)
    report = {
        "sloshing_sweep_150keV_Te2keV": sloshing_sweep,
        "canonical_profile_unpol": p_unpol,
        "canonical_profile_spin_pol": p_pol,
        "openmc_vns_blanket_comparison": {
            "uniform_unpolarized": mc_unif,
            "sloshing_unpolarized": mc_slosh,
            "sloshing_spin_polarized_085": mc_pol,
            "sloshing_sleeve_concentration_gain_vs_uniform": mc_slosh["th230_n2n_per_source_n_in_50cm_sleeve"]
            / max(mc_unif["th230_n2n_per_source_n_in_50cm_sleeve"], 1e-30),
            "spin_pol_tbr_delta_vs_unpol": mc_pol["tbr"] - mc_slosh["tbr"],
            "spin_pol_throat_leak_reduction_pct": 100.0
            * (mc_slosh["throat_leakage_fraction"] - mc_pol["throat_leakage_fraction"])
            / max(mc_slosh["throat_leakage_fraction"], 1e-30),
            "spin_pol_fixed_nbi_medical_gain_vs_uniform": (
                (mc_pol["th230_n2n_per_source_n_in_50cm_sleeve"] * p_pol["q_beam"])
                / max(mc_unif["th230_n2n_per_source_n_in_50cm_sleeve"] * p_unpol["q_beam"], 1e-30)
            ),
        },
        "tokamak_transmutation_reference": {
            "ideal_100pct_tbr": 1.204,
            "realistic_3d_ports_tbr": 0.799,
            "realistic_3d_ports_spin_m0_tbr": 0.849,
            "au197_kg_per_gw_fus_yr_ideal": 1932.0,
            "au197_kg_per_gw_fus_yr_3d_ports": 1453.0,
        },
    }
    (run_dir / "study_e_report.json").write_text(json.dumps(report, indent=2))
    return report
