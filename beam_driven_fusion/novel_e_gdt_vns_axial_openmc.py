"""Novel Study E: Axial Sloshing-Ion Mirror Fokker-Planck -> OpenMC Cylindrical VNS Blanket Co-Design.

Audit-hardened version fixing C1, C2, C5, C6, M1, M4:
  1. Uses the exact complete 2D (v, mu) Rosenbluth-Fokker-Planck solver (m_b/m_s energy drag,
     exact D_vv velocity diffusion, exact 8*pi Rosenbluth pitch-angle diffusion D_mu).
  2. Exact bounce-averaged linear neutron emission per meter S_n(z; mu_0) ~ 1 / |mu(z; mu_0)|
     (flux-tube area A(z) = A_0 B_0 / B(z) cancels B(z)/B_0 identically — no double counting!),
     cell-averaged via 8-point Gauss-Legendre quadrature across each axial bin (eliminating
     discrete turning-point aliasing!) plus 3D view-factor smearing for first-wall W_n(z).
  3. True apples-to-apples OpenMC JENDL-5 Mirror VNS vs. Tokamak comparison:
       - Model 1 (Pure Chrysopoeia Blanket, ZERO embedded thorium!): exact arXiv:2507.13461
         radial build matching `tokamak-transmutation` (5 mm W + 10 mm inner V-4Cr-4Ti +
         210 mm 85 at% Hg [actual 90% enriched Hg-198!] / 15 at% Li [90% Li-6] +
         30 mm outer V-4Cr-4Ti + 600 mm FLiBe [90% Li-6] + 30 mm Eurofer97 tank), evaluated
         BOTH with ideal portless cylinder AND with realistic 45-deg opposing NBI port cutouts!
       - Model 2 (Dedicated Medical Isotope Sleeve): clean FLiBe blanket with a 10 cm thick,
         50 cm long 27 at% Th-230 test sleeve at the turning-point peak, tallying true plasma
         throat leakage (r < 25 cm) separately from blanket axial end-leakage.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .beam_source import NeutronSourceBatch, export_openmc_file_source
from .constants import (
    AMU_KG,
    AVOGADRO,
    E_CHARGE,
    KEV_TO_J,
    M_D_U,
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
from .plasma_bridge import plasma_fp_coefficients

M_D_KG = M_D_U * AMU_KG
Q_DT_KEV = Q_DT_MEV * 1e3
DT_J_PER_N = Q_DT_MEV * 1e6 * E_CHARGE

# 8-point Gauss-Legendre nodes/weights on [-1, 1] for exact cell-averaged turning-point integration
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def solve_sloshing_mirror_axial_profile(
    e_beam_kev: float = 150.0,
    te_kev: float = 2.0,
    ne_m3: float = 1.0e20,
    mirror_ratio: float = 16.0,
    inj_angle_deg: float = 45.0,
    half_length_m: float = 2.0,
    pol_d: float = 0.0,
    pol_t: float = 0.0,
    nv: int = 72,
    nmu: int = 81,
    nz: int = 80,
) -> Dict[str, Any]:
    """Solve exact 2D (v, mu_0) Fokker-Planck and cell-averaged bounce emission S_n(z)."""
    ti = te_kev
    v_b = math.sqrt(2.0 * e_beam_kev * KEV_TO_J / M_D_KG)
    v_min = min(math.sqrt(2.0 * max(1.5 * ti, 2.0) * KEV_TO_J / M_D_KG), 0.30 * v_b)
    v_max = v_b * 1.20
    v_edges = np.linspace(v_min, v_max, nv + 1)
    v_mid = 0.5 * (v_edges[:-1] + v_edges[1:])
    dv = v_edges[1] - v_edges[0]

    mu_lc = math.sqrt(1.0 - 1.0 / mirror_ratio)
    mu_edges = np.linspace(-mu_lc, mu_lc, nmu + 1)
    mu_mid = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu = mu_edges[1] - mu_edges[0]

    e_mid = 0.5 * M_D_KG * (v_mid**2) / KEV_TO_J
    _, _, _, d_mu_mid, _ = plasma_fp_coefficients(v_mid, te_kev, ti, ne_m3, e_beam_kev)
    ae_f, ai_f, dvv_f, _, _ = plasma_fp_coefficients(v_edges, te_kev, ti, ne_m3, e_beam_kev)
    a_eff_f = (ae_f + ai_f) - (2.0 / v_edges) * dvv_f

    n_tot = nv * nmu
    rows, cols, vals = [], [], []
    rhs = np.zeros(n_tot, dtype=np.float64)

    iv_hi = min(max(int(np.searchsorted(v_mid, v_b)), 1), nv - 1)
    iv_lo = iv_hi - 1
    w_hi = float(np.clip((v_b - v_mid[iv_lo]) / max(v_mid[iv_hi] - v_mid[iv_lo], 1e-30), 0.0, 1.0))
    w_lo = 1.0 - w_hi
    mu_inj = math.cos(math.radians(inj_angle_deg))
    if abs(mu_inj) < mu_lc:
        jp = int(np.argmin(np.abs(mu_mid - mu_inj)))
        jn = int(np.argmin(np.abs(mu_mid + mu_inj)))
        mw = [(jp, 1.0)] if jp == jn else [(jp, 0.5), (jn, 0.5)]
        for iv_t, wv in ((iv_lo, w_lo), (iv_hi, w_hi)):
            for jt, wm in mw:
                rhs[iv_t * nmu + jt] += (wv * wm) / (dv * dmu)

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

    for iv in range(nv):
        dm_c = float(d_mu_mid[iv])
        for j in range(nmu):
            k = iv * nmu + j
            diag = 0.0
            if iv == 0:
                diag += max(float(ae_f[0] + ai_f[0]), 0.0) / dv
            else:
                a_lo, d_lo = float(a_eff_f[iv]), float(dvv_f[iv])
                del_lo = _cc_delta(a_lo, d_lo)
                diag += (a_lo * (1.0 - del_lo) + d_lo / dv) / dv
                rows.append(k)
                cols.append((iv - 1) * nmu + j)
                vals.append((a_lo * del_lo - d_lo / dv) / dv)
            if iv < nv - 1:
                a_hi, d_hi = float(a_eff_f[iv + 1]), float(dvv_f[iv + 1])
                del_hi = _cc_delta(a_hi, d_hi)
                diag += -(a_hi * del_hi - d_hi / dv) / dv
                rows.append(k)
                cols.append((iv + 1) * nmu + j)
                vals.append(-(a_hi * (1.0 - del_hi) + d_hi / dv) / dv)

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
    w_mu = np.sum(f_sol * (ne_m3 * sig_v)[:, None], axis=0) * dv
    p_fus = float(np.sum(w_mu) * dmu)
    q_beam = p_fus * (Q_DT_KEV / e_beam_kev)

    # Exact cell-averaged linear axial emission S_n(z) [1/m] WITHOUT double-counting B(z)/B_0!
    # Flux-tube volume A(z) = A_0 B_0 / B(z) cancels n_fast(z) ~ (B(z)/B_0) / |mu(z)| -> S_n(z; mu0) ~ 1 / |mu(z; mu0)|.
    z_edges = np.linspace(-half_length_m, half_length_m, nz + 1)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    dz = z_edges[1] - z_edges[0]

    # Exact turning point z_t(mu0) for B(z)/B_0 = 1 + (R_m - 1) (z/L_h)^4 = 1 / (1 - mu0^2):
    # |z_t| = L_h * [ (mu0^2 / (1 - mu0^2)) / (R_m - 1) ]^(1/4)
    s_cell = np.zeros(nz, dtype=np.float64)
    for j, mu0 in enumerate(mu_mid):
        w_j = float(w_mu[j] * dmu)
        if w_j <= 0.0:
            continue
        sin2_0 = max(1e-8, 1.0 - mu0 * mu0)
        z_t = half_length_m * min(1.0, ((mu0 * mu0 / sin2_0) / max(mirror_ratio - 1.0, 1e-6)) ** 0.25)
        if z_t < 1e-4:
            # Midplane-trapped particle (mu0 == 0): split 50/50 symmetrically across the two midplane bins!
            ic = nz // 2
            s_cell[ic - 1] += 0.5 * w_j / dz
            s_cell[ic] += 0.5 * w_j / dz
            continue

        # Integrate 1 / sqrt(1 - b(z)*sin2_0) accurately inside every cell clipped to [-z_t, +z_t]
        # Using exact substitution z = z_t * sin(theta) so dz/sqrt(z_t^2 - z^2) = d(theta) removes the turning-point singularity!
        contrib = np.zeros(nz, dtype=np.float64)
        for iz in range(nz):
            za = max(z_edges[iz], -z_t)
            zb = min(z_edges[iz + 1], +z_t)
            if zb <= za + 1e-12:
                continue
            th_a = math.asin(max(-1.0, min(1.0, za / z_t)))
            th_b = math.asin(max(-1.0, min(1.0, zb / z_t)))
            th_q = 0.5 * (th_a + th_b) + 0.5 * (th_b - th_a) * _GL_X
            s_q = np.sin(th_q)
            # For quartic well b(z) = 1 + (R_m-1)(z/L_h)^4, 1 - b(z)*sin2_0 = mu0^2 * (1 - (z/z_t)^4) = mu0^2 * cos^2(th) * (1 + sin^2(th))
            # so dz / sqrt(1 - b*sin2_0) = (z_t * cos(th) dth) / (|mu0| * cos(th) * sqrt(1 + sin^2(th))) = (z_t / |mu0|) * dth / sqrt(1 + sin^2(th))!
            mu0_abs = max(abs(mu0), 1e-8)
            contrib[iz] = 0.5 * (th_b - th_a) * (z_t / mu0_abs) * float(np.sum(_GL_W / np.sqrt(1.0 + s_q * s_q)))
        tot_c = float(np.sum(contrib))
        if tot_c > 0.0:
            s_cell += w_j * (contrib / (tot_c * dz))

    p_z = s_cell / max(float(np.sum(s_cell) * dz), 1e-30)
    mean_p = 1.0 / (2.0 * half_length_m)
    pos_half = z_mid >= 0.0
    pos_indices = np.flatnonzero(pos_half)
    peak_idx = int(pos_indices[int(np.argmax(p_z[pos_half]))])
    z_peak_m = float(z_mid[peak_idx])
    peaking_factor = float(p_z[peak_idx] / mean_p)

    # First-wall 14-MeV neutron wall loading W_n(z) [MW/m^2] at r_fw = 0.25 m for 20 MW NBI
    # INCLUDING 3D 1/R view-factor smearing AND exact Kulsrud spin-polarized emission factor w_perp(mu):
    # w_perp(mu) = (1 - p_eff) + 1.5 * p_eff * (1 - mu^2), where 1 - mu^2 = r_fw^2 / (r_fw^2 + (z - z')^2)
    p_nbi_mw = 20.0
    p_n_mw = 0.80 * q_beam * p_nbi_mw
    r_fw_m = 0.25
    dz_mat = z_mid[:, None] - z_mid[None, :]
    r2_plus_dz2 = r_fw_m * r_fw_m + dz_mat * dz_mat
    sin2_theta = (r_fw_m * r_fw_m) / r2_plus_dz2
    # Exact Kulsrud (1982) spin-polarized angular factor matching nuclear.py spin_polarized_dt_weights:
    # 2 * p(mu) = frac_sin2 * (3/2) sin^2(theta) + frac_1_plus_3cos2 * (1/2) (1 + 3 cos^2(theta))
    _, frac_sin2, frac_1_plus_3cos2 = spin_polarized_dt_weights(pol_d, pol_t)
    cos2_theta = 1.0 - sin2_theta
    ang_fac = frac_sin2 * (1.5 * sin2_theta) + frac_1_plus_3cos2 * (0.5 * (1.0 + 3.0 * cos2_theta))
    kernel_3d = ang_fac * r_fw_m / np.power(r2_plus_dz2, 1.5)
    w_n_z_mw_m2 = (p_n_mw / (4.0 * PI)) * (kernel_3d @ (p_z * dz))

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
        "z_edges_m": z_edges.tolist(),
        "z_m": z_mid.tolist(),
        "axial_pdf_per_m": p_z.tolist(),
        "wall_loading_mw_m2": w_n_z_mw_m2.tolist(),
    }


def _export_gdt_sloshing_file_source(
    profile: Dict[str, Any],
    out_h5: Path,
    n_particles: int = 120_000,
    plasma_r0_cm: float = 12.0,
    seed: int = 707,
) -> Path:
    """Export 6D OpenMC FileSource using exact piecewise-constant cell CDF and flux-compressed r(z)."""
    rng = np.random.default_rng(seed)
    z_edges_m = np.asarray(profile["z_edges_m"], dtype=np.float64)
    p_z = np.asarray(profile["axial_pdf_per_m"], dtype=np.float64)
    dz = z_edges_m[1] - z_edges_m[0]
    probs = p_z * dz
    probs /= np.sum(probs)

    # Exact piecewise-uniform sampling inside each cell (zero dz/2 CDF shift!)
    cell_idx = rng.choice(len(p_z), size=n_particles, p=probs)
    z_m = z_edges_m[cell_idx] + rng.random(n_particles) * dz
    z_cm = np.clip(z_m * 100.0, -199.0, 199.0)

    # Flux-tube magnetic compression: plasma radius shrinks as a(z) = a_0 / sqrt(B(z)/B_0)
    rm = float(profile["mirror_ratio"])
    half_len_m = max(float(abs(z_edges_m[-1])), 1e-6)
    b_loc = 1.0 + (rm - 1.0) * np.power(z_m / half_len_m, 4)
    a_loc_cm = plasma_r0_cm / np.sqrt(b_loc)
    r_cm = a_loc_cm * np.sqrt(1.0 - np.sqrt(rng.random(n_particles)))
    phi_pos = rng.uniform(0.0, 2.0 * PI, n_particles)
    pos_cm = np.column_stack([r_cm * np.cos(phi_pos), r_cm * np.sin(phi_pos), z_cm])

    cos_th = sample_spin_polarized_cos_theta_b(rng, n_particles, profile["pol_d"], profile["pol_t"])
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi_u = rng.uniform(0.0, 2.0 * PI, n_particles)
    dirs = np.column_stack([sin_th * np.cos(phi_u), sin_th * np.sin(phi_u), cos_th])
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


def _oblique_nbi_quadric(radius_cm: float, theta_deg: float, phi_deg: float):
    """Exact OpenMC Quadric for a 45-deg oblique NBI duct cylinder through the midplane (0,0,0)."""
    import openmc

    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    ux = math.sin(th) * math.cos(ph)
    uy = math.sin(th) * math.sin(ph)
    uz = math.cos(th)
    return openmc.Quadric(
        a=1.0 - ux * ux,
        b=1.0 - uy * uy,
        c=1.0 - uz * uz,
        d=-2.0 * ux * uy,
        e=-2.0 * uy * uz,
        f=-2.0 * ux * uz,
        g=0.0,
        h=0.0,
        j=0.0,
        k=-(radius_cm**2),
    )


def _run_mirror_chrysopoeia_blanket(
    src_h5: Path,
    run_dir: Path,
    xs_path: Path,
    n_nbi_ducts: int = 0,
    duct_radius_cm: float = 25.0,
    half_length_cm: float = 200.0,
    batches: int = 16,
    particles: int = 35_000,
) -> Dict[str, Any]:
    """Apples-to-apples arXiv:2507.13461 chrysopoeia blanket (exact tokamak-transmutation radial build & 0/2/4/8 NBI ducts)."""
    import openmc

    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()

    # Exact tokamak-transmutation materials (arXiv:2507.13461, JENDL-5):
    w_mat = openmc.Material(name="tungsten_fw")
    w_mat.set_density("g/cm3", 19.25)
    w_mat.add_element("W", 1.0)

    v_mat = openmc.Material(name="v4cr4ti")
    v_mat.set_density("g/cm3", 6.10)
    v_mat.add_element("V", 0.92, "wo")
    v_mat.add_element("Cr", 0.04, "wo")
    v_mat.add_element("Ti", 0.04, "wo")

    # Exact tokamak-transmutation 900 K LiHg (10.644 g/cm^3, 85% Hg [90% Hg-198 + exact natural-proportional
    # remaining Hg isotopes] + 15% Li [90% Li-6]) for true apples-to-apples comparison!
    lihg = openmc.Material(name="lihg_90pct_hg198", temperature=900.0)
    lihg.set_density("g/cm3", 10.644)
    lihg.add_nuclide("Hg196", 0.85 * 0.00014, "ao")
    lihg.add_nuclide("Hg198", 0.85 * 0.90000, "ao")
    lihg.add_nuclide("Hg199", 0.85 * 0.01874, "ao")
    lihg.add_nuclide("Hg200", 0.85 * 0.02567, "ao")
    lihg.add_nuclide("Hg201", 0.85 * 0.01464, "ao")
    lihg.add_nuclide("Hg202", 0.85 * 0.03318, "ao")
    lihg.add_nuclide("Hg204", 0.85 * 0.00763, "ao")
    lihg.add_nuclide("Li6", 0.15 * 0.90, "ao")
    lihg.add_nuclide("Li7", 0.15 * 0.10, "ao")

    # Exact tokamak-transmutation FLiBe with 90% enriched Li-6!
    flibe = openmc.Material(name="flibe_90pct_li6")
    flibe.set_density("g/cm3", 1.94)
    flibe.add_nuclide("Li6", 2.0 * 0.90, "ao")
    flibe.add_nuclide("Li7", 2.0 * 0.10, "ao")
    flibe.add_element("Be", 1.0, "ao")
    flibe.add_element("F", 4.0, "ao")

    eurofer = openmc.Material(name="eurofer97")
    eurofer.set_density("g/cm3", 7.80)
    eurofer.add_element("Fe", 0.89, "wo")
    eurofer.add_element("Cr", 0.09, "wo")
    eurofer.add_element("W", 0.011, "wo")
    eurofer.add_element("Mn", 0.004, "wo")
    eurofer.add_element("V", 0.002, "wo")
    eurofer.add_element("C", 0.003, "wo")

    mats = openmc.Materials([w_mat, v_mat, lihg, flibe, eurofer])
    mats.cross_sections = str(xs_path)

    # Exact radial build matching tokamak-transmutation:
    # r < 25 cm plasma | 5 mm W | 10 mm V-4Cr-4Ti | 210 mm LiHg | 30 mm V-4Cr-4Ti | 600 mm FLiBe | 30 mm Eurofer97
    r_p = openmc.ZCylinder(r=25.0)
    r_w = openmc.ZCylinder(r=25.5)
    r_v1 = openmc.ZCylinder(r=26.5)
    r_hg = openmc.ZCylinder(r=47.5)
    r_v2 = openmc.ZCylinder(r=50.5)
    r_fl = openmc.ZCylinder(r=110.5)
    r_eu = openmc.ZCylinder(r=113.5, boundary_type="vacuum")

    z_bot = openmc.ZPlane(z0=-half_length_cm - 2.0, boundary_type="vacuum")
    z_top = openmc.ZPlane(z0=+half_length_cm + 2.0, boundary_type="vacuum")

    # Mathematically verified non-overlapping 45-deg oblique midplane-aimed NBI ducts WITH 1.0 cm V-4Cr-4Ti liners!
    # For n_nbi_ducts = 8, [(45,0), (45,90), (-45,0), (-45,90)] places 4 exits at 90-deg azimuth on +z AND 4 on -z
    # (exact max non-overlapping outer radius at r=25 cm = 17.678 cm > 16.0 cm liner outer radius -> ZERO overlap!).
    if n_nbi_ducts > 0:
        n_pairs = max(1, n_nbi_ducts // 2)
        if n_nbi_ducts == 8:
            duct_specs = [(45.0, 0.0), (45.0, 90.0), (-45.0, 0.0), (-45.0, 90.0)]
        else:
            duct_specs = [(45.0, k * (180.0 / n_pairs)) for k in range(n_pairs)]
        union_vac = None
        union_liner = None
        for th_d, ph in duct_specs:
            q_vac = _oblique_nbi_quadric(duct_radius_cm, th_d, ph)
            q_lin = _oblique_nbi_quadric(duct_radius_cm + 1.0, th_d, ph)
            union_vac = -q_vac if union_vac is None else (union_vac | -q_vac)
            union_liner = -q_lin if union_liner is None else (union_liner | -q_lin)
        port_reg = union_vac & +r_p & -r_eu
        liner_reg = (union_liner & ~union_vac) & +r_p & -r_eu
        cut_all = union_liner & +r_p & -r_eu
    else:
        port_reg = None
        liner_reg = None
        cut_all = None

    def _cut(reg):
        return reg & ~cut_all if cut_all is not None else reg

    c_pl = openmc.Cell(name="plasma", region=-r_p & +z_bot & -z_top)
    c_w = openmc.Cell(name="fw_w", fill=w_mat, region=_cut(+r_p & -r_w & +z_bot & -z_top))
    c_v1 = openmc.Cell(name="inner_v", fill=v_mat, region=_cut(+r_w & -r_v1 & +z_bot & -z_top))
    c_hg = openmc.Cell(name="lihg", fill=lihg, region=_cut(+r_v1 & -r_hg & +z_bot & -z_top))
    c_v2 = openmc.Cell(name="outer_v", fill=v_mat, region=_cut(+r_hg & -r_v2 & +z_bot & -z_top))
    c_fl = openmc.Cell(name="flibe", fill=flibe, region=_cut(+r_v2 & -r_fl & +z_bot & -z_top))
    c_eu = openmc.Cell(name="eurofer", fill=eurofer, region=_cut(+r_fl & -r_eu & +z_bot & -z_top))
    cells = [c_pl, c_w, c_v1, c_hg, c_v2, c_fl, c_eu]
    c_ports = None
    if port_reg is not None:
        c_ports = openmc.Cell(name="nbi_ports", region=port_reg & +z_bot & -z_top)
        cells.append(c_ports)
        cells.append(openmc.Cell(name="nbi_duct_liners", fill=v_mat, region=liner_reg & +z_bot & -z_top))
    geom = openmc.Geometry(cells)

    t_tbr = openmc.Tally(name="tbr")
    t_tbr.filters = [openmc.CellFilter([c_hg, c_fl]), openmc.ParticleFilter(["neutron"])]
    t_tbr.scores = ["(n,Xt)"]

    t_hg = openmc.Tally(name="hg198_n2n")
    t_hg.filters = [openmc.CellFilter([c_hg]), openmc.ParticleFilter(["neutron"])]
    t_hg.nuclides = ["Hg198"]
    t_hg.scores = ["(n,2n)"]

    # Separate TRUE plasma-throat leakage (r < 25 cm leaving c_pl) vs radial NBI duct leakage (leaving c_ports at r_eu)!
    t_throat = openmc.Tally(name="plasma_throat_leak")
    t_throat.filters = [openmc.CellFromFilter([c_pl]), openmc.SurfaceFilter([z_bot, z_top]), openmc.ParticleFilter(["neutron"])]
    t_throat.scores = ["current"]
    tallies_list = [t_tbr, t_hg, t_throat]
    if c_ports is not None:
        t_rad = openmc.Tally(name="radial_duct_leak")
        t_rad.filters = [openmc.CellFromFilter([c_ports]), openmc.SurfaceFilter([r_eu]), openmc.ParticleFilter(["neutron"])]
        t_rad.scores = ["current"]
        tallies_list.append(t_rad)

    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.batches = batches
    st.particles = particles
    st.temperature = {"method": "interpolation", "tolerance": 700.0}
    st.source = openmc.FileSource(str(src_h5))

    sp_p = openmc.Model(
        geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies(tallies_list)
    ).run(cwd=str(run_dir), output=False)

    with openmc.StatePoint(sp_p) as sp:
        tbr_t = sp.get_tally(name="tbr")
        hg_t = sp.get_tally(name="hg198_n2n")
        th_t = sp.get_tally(name="plasma_throat_leak")
        tbr = float(tbr_t.mean.sum())
        tbr_sd = float(np.sqrt(np.sum(tbr_t.std_dev**2)))
        hg_n2n = float(hg_t.mean.sum())
        hg_sd = float(np.sqrt(np.sum(hg_t.std_dev**2)))
        throat_leak = float(np.sum(np.abs(th_t.mean)))
        rad_duct_leak = float(np.sum(np.abs(sp.get_tally(name="radial_duct_leak").mean))) if c_ports is not None else 0.0

    n_per_gw_fus = 1.0e9 / DT_J_PER_N
    au_kg_gw_yr = (hg_n2n * n_per_gw_fus * SECONDS_PER_YEAR / AVOGADRO) * 0.197
    au_kg_sd = (hg_sd * n_per_gw_fus * SECONDS_PER_YEAR / AVOGADRO) * 0.197
    fw_area_cm2 = 2.0 * PI * 25.0 * (2.0 * half_length_cm)
    port_fw_area_frac = min(1.0, (n_nbi_ducts * PI * (duct_radius_cm**2) * math.sqrt(2.0)) / fw_area_cm2)

    return {
        "n_nbi_ducts": n_nbi_ducts,
        "duct_radius_cm": duct_radius_cm if n_nbi_ducts > 0 else 0.0,
        "duct_liner_v4cr4ti_cm": 1.0 if n_nbi_ducts > 0 else 0.0,
        "approx_fw_port_area_fraction": port_fw_area_frac,
        "include_nbi_ports": n_nbi_ducts > 0,
        "tbr": tbr,
        "tbr_sd": tbr_sd,
        "plasma_throat_leakage_fraction": throat_leak,
        "radial_nbi_duct_leakage_fraction": rad_duct_leak,
        "hg198_n2n_per_source_n": hg_n2n,
        "au197_kg_per_gw_fus_yr": au_kg_gw_yr,
        "au197_kg_per_gw_fus_yr_sd": au_kg_sd,
    }


def _run_throat_coil_shielding_scan(
    src_unpol_h5: Path,
    src_pol_h5: Path,
    run_dir: Path,
    xs_path: Path,
    p_fus_mw_unpol: float,
    p_fus_mw_pol: float,
    half_length_cm: float = 200.0,
    batches: int = 20,
    particles: int = 75_000,
) -> Dict[str, Any]:
    """3D coupled neutron+photon OpenMC (JENDL-5) 20 T REBCO HTS mirror-throat magnet shielding & lifetime scan.

    Uses EXACT physical volume-to-mass composition for 80 vol% WC / 10 vol% B4C (90% B-10) / 10 vol% H2O
    (rho = 12.856 g/cm^3; W=91.30%, C=6.41%, B=1.51%, H=0.087%, O=0.691% wt), true `photon_transport = True`
    capturing W(n,gamma) prompt photon heating, full central-cell W+V+LiHg+FLiBe blanket + 15 cm axial WC nose shield,
    and scores BOTH peak plasma-facing nose (200 < |z| < 215 cm) AND coil-average (200 < |z| < 260 cm) inner 3 cm layers!
    """
    import openmc

    run_dir.mkdir(parents=True, exist_ok=True)
    rebco_fluence_limit_n_cm2 = 3.0e18  # Fischer et al. (2018) / Prokopec et al. (2015) ~10% Ic degradation limit

    def _run_one(src_h5: Path, tag: str, t_shield_cm: float, p_fus_mw: float) -> Dict[str, Any]:
        cdir = run_dir / f"{tag}_sh{int(t_shield_cm)}cm"
        cdir.mkdir(parents=True, exist_ok=True)
        openmc.reset_auto_ids()

        # EXACT 80 vol% WC (15.63) + 10 vol% B4C (2.52, 90 at% B-10) + 10 vol% H2O (1.00) -> rho = 12.856 g/cm^3!
        wc_shield = openmc.Material(name="wc_b4c_h2o_shield")
        wc_shield.set_density("g/cm3", 12.856)
        wc_shield.add_element("W", 0.91296, "wo")
        wc_shield.add_element("C", 0.06415, "wo")
        wc_shield.add_nuclide("B10", 0.01347, "wo")
        wc_shield.add_nuclide("B11", 0.00164, "wo")
        wc_shield.add_element("H", 0.00087, "wo")
        wc_shield.add_element("O", 0.00691, "wo")

        # 20 T REBCO HTS winding pack (smeared 50% Hastelloy C-276 / 35% Cu / 10% REBCO / 5% He void -> 8.40 g/cm^3)
        rebco_pack = openmc.Material(name="rebco_20t_coil")
        rebco_pack.set_density("g/cm3", 8.40)
        rebco_pack.add_element("Cu", 0.42, "wo")
        rebco_pack.add_element("Ni", 0.28, "wo")
        rebco_pack.add_element("Fe", 0.14, "wo")
        rebco_pack.add_element("Cr", 0.09, "wo")
        rebco_pack.add_element("Mo", 0.05, "wo")
        rebco_pack.add_element("Ba", 0.01, "wo")
        rebco_pack.add_element("O", 0.01, "wo")

        w_mat = openmc.Material(name="fw_w"); w_mat.set_density("g/cm3", 19.25); w_mat.add_element("W", 1.0)
        v_mat = openmc.Material(name="v4cr4ti"); v_mat.set_density("g/cm3", 6.10)
        v_mat.add_element("V", 0.92, "wo"); v_mat.add_element("Cr", 0.04, "wo"); v_mat.add_element("Ti", 0.04, "wo")
        lihg = openmc.Material(name="lihg", temperature=900.0); lihg.set_density("g/cm3", 10.644)
        lihg.add_nuclide("Hg196", 0.85 * 0.00014, "ao"); lihg.add_nuclide("Hg198", 0.85 * 0.90000, "ao")
        lihg.add_nuclide("Hg199", 0.85 * 0.01874, "ao"); lihg.add_nuclide("Hg200", 0.85 * 0.02567, "ao")
        lihg.add_nuclide("Hg201", 0.85 * 0.01464, "ao"); lihg.add_nuclide("Hg202", 0.85 * 0.03318, "ao")
        lihg.add_nuclide("Hg204", 0.85 * 0.00763, "ao")
        lihg.add_nuclide("Li6", 0.15 * 0.90, "ao"); lihg.add_nuclide("Li7", 0.15 * 0.10, "ao")
        flibe = openmc.Material(name="flibe_cc"); flibe.set_density("g/cm3", 1.94)
        flibe.add_nuclide("Li6", 2.0 * 0.90, "ao"); flibe.add_nuclide("Li7", 2.0 * 0.10, "ao")
        flibe.add_element("Be", 1.0, "ao"); flibe.add_element("F", 4.0, "ao")
        eurofer = openmc.Material(name="eurofer_cc"); eurofer.set_density("g/cm3", 7.80)
        eurofer.add_element("Fe", 0.89, "wo"); eurofer.add_element("Cr", 0.09, "wo")
        eurofer.add_element("W", 0.011, "wo"); eurofer.add_element("Mn", 0.004, "wo")
        eurofer.add_element("V", 0.002, "wo"); eurofer.add_element("C", 0.003, "wo")

        mats = openmc.Materials([wc_shield, rebco_pack, w_mat, v_mat, lihg, flibe, eurofer])
        mats.cross_sections = str(xs_path)

        # Throat plasma bore r_bore = 10 cm; 15 cm axial WC nose shield at |z| = 185-200 cm protects coil front face!
        r_bore = 10.0
        r_coil_in = r_bore + t_shield_cm
        r_coil_inner_layer = r_coil_in + 3.0  # Inner 3 cm REBCO winding pack layer
        r_coil_out = r_coil_in + 20.0
        r_world = max(125.0, r_coil_out + 15.0)

        c_r_pl = openmc.ZCylinder(r=25.0)
        c_r_w1 = openmc.ZCylinder(r=25.5)
        c_r_v1 = openmc.ZCylinder(r=26.5)
        c_r_hg = openmc.ZCylinder(r=47.5)
        c_r_v2 = openmc.ZCylinder(r=50.5)
        c_r_fl = openmc.ZCylinder(r=110.5)
        c_r_eu = openmc.ZCylinder(r=113.5)
        c_r_bore = openmc.ZCylinder(r=r_bore)
        c_r_sh = openmc.ZCylinder(r=r_coil_in)
        c_r_c1 = openmc.ZCylinder(r=r_coil_inner_layer)
        c_r_c2 = openmc.ZCylinder(r=r_coil_out)
        c_r_w = openmc.ZCylinder(r=r_world, boundary_type="vacuum")

        z_m260 = openmc.ZPlane(z0=-(half_length_cm + 60.0), boundary_type="vacuum")
        z_m215 = openmc.ZPlane(z0=-(half_length_cm + 15.0))
        z_m200 = openmc.ZPlane(z0=-half_length_cm)
        z_m185 = openmc.ZPlane(z0=-(half_length_cm - 15.0))
        z_p185 = openmc.ZPlane(z0=+(half_length_cm - 15.0))
        z_p200 = openmc.ZPlane(z0=+half_length_cm)
        z_p215 = openmc.ZPlane(z0=+(half_length_cm + 15.0))
        z_p260 = openmc.ZPlane(z0=+(half_length_cm + 60.0), boundary_type="vacuum")

        # Full central cell (|z| < 185 cm): W + V + LiHg + outer V + FLiBe + Eurofer matching blanket model exactly!
        cc_z = +z_m185 & -z_p185
        nose_sh_z = (+z_p185 & -z_p200) | (+z_m200 & -z_m185)
        cell_cc_pl = openmc.Cell(name="cc_plasma", region=-c_r_pl & cc_z)
        cell_cc_w = openmc.Cell(name="cc_w", fill=w_mat, region=+c_r_pl & -c_r_w1 & cc_z)
        cell_cc_v = openmc.Cell(name="cc_v", fill=v_mat, region=+c_r_w1 & -c_r_v1 & cc_z)
        cell_cc_hg = openmc.Cell(name="cc_lihg", fill=lihg, region=+c_r_v1 & -c_r_hg & cc_z)
        cell_cc_v2 = openmc.Cell(name="cc_v2", fill=v_mat, region=+c_r_hg & -c_r_v2 & cc_z)
        cell_cc_fl = openmc.Cell(name="cc_flibe", fill=flibe, region=+c_r_v2 & -c_r_fl & cc_z)
        cell_cc_eu = openmc.Cell(name="cc_eurofer", fill=eurofer, region=+c_r_fl & -c_r_eu & cc_z)
        cell_cc_out = openmc.Cell(name="cc_void", region=+c_r_eu & -c_r_w & cc_z)

        cell_nose_pl = openmc.Cell(name="nose_plasma", region=-c_r_bore & nose_sh_z)
        cell_nose_wc = openmc.Cell(name="nose_wc_axial_shield", fill=wc_shield, region=+c_r_bore & -c_r_w & nose_sh_z)

        # Mirror throats (200 < |z| < 260 cm): split inner 3 cm REBCO into peak front nose (200-215 cm) + rear (215-260 cm)
        throat_z = (+z_p200 & -z_p260) | (+z_m260 & -z_m200)
        throat_nose_z = (+z_p200 & -z_p215) | (+z_m215 & -z_m200)
        throat_rear_z = (+z_p215 & -z_p260) | (+z_m260 & -z_m215)
        cell_th_bore = openmc.Cell(name="throat_bore", region=-c_r_bore & throat_z)
        cell_th_sh = openmc.Cell(name="throat_wc_shield", fill=wc_shield, region=+c_r_bore & -c_r_sh & throat_z)
        cell_coil_nose = openmc.Cell(name="rebco_inner_nose_15cm", fill=rebco_pack, region=+c_r_sh & -c_r_c1 & throat_nose_z)
        cell_coil_rear = openmc.Cell(name="rebco_inner_rear_45cm", fill=rebco_pack, region=+c_r_sh & -c_r_c1 & throat_rear_z)
        cell_coil_out = openmc.Cell(name="rebco_outer_bulk", fill=rebco_pack, region=+c_r_c1 & -c_r_c2 & throat_z)
        cell_th_void = openmc.Cell(name="throat_outer_void", region=+c_r_c2 & -c_r_w & throat_z)

        geom = openmc.Geometry([
            cell_cc_pl, cell_cc_w, cell_cc_v, cell_cc_hg, cell_cc_v2, cell_cc_fl, cell_cc_eu, cell_cc_out,
            cell_nose_pl, cell_nose_wc,
            cell_th_bore, cell_th_sh, cell_coil_nose, cell_coil_rear, cell_coil_out, cell_th_void,
        ])

        t_fast_nose = openmc.Tally(name="coil_fast_flux_nose")
        t_fast_nose.filters = [openmc.CellFilter([cell_coil_nose]), openmc.ParticleFilter(["neutron"]), openmc.EnergyFilter([0.1e6, 20.0e6])]
        t_fast_nose.scores = ["flux"]

        t_fast_avg = openmc.Tally(name="coil_fast_flux_avg")
        t_fast_avg.filters = [openmc.CellFilter([cell_coil_nose, cell_coil_rear]), openmc.ParticleFilter(["neutron"]), openmc.EnergyFilter([0.1e6, 20.0e6])]
        t_fast_avg.scores = ["flux"]

        # TRUE coupled neutron + photon heating (`photon_transport = True`, scores = ["heating"])!
        t_heat_nose = openmc.Tally(name="coil_heating_nose_ng")
        t_heat_nose.filters = [openmc.CellFilter([cell_coil_nose]), openmc.ParticleFilter(["neutron", "photon"])]
        t_heat_nose.scores = ["heating"]

        t_heat_avg = openmc.Tally(name="coil_heating_avg_ng")
        t_heat_avg.filters = [openmc.CellFilter([cell_coil_nose, cell_coil_rear]), openmc.ParticleFilter(["neutron", "photon"])]
        t_heat_avg.scores = ["heating"]

        st = openmc.Settings()
        st.run_mode = "fixed source"; st.batches = batches; st.particles = particles
        st.photon_transport = True
        st.temperature = {"method": "interpolation", "tolerance": 700.0}
        st.source = openmc.FileSource(str(src_h5)); st.seed = 8100 + int(t_shield_cm)

        # Two-stage OpenMC 0.16 native MAGIC WeightWindowGenerator for deep shields (t >= 35 cm)
        # so 35-45 cm coupled n+gamma REBCO nose tallies achieve <5-8% 1-sigma convergence!
        ww_used = False
        if t_shield_cm >= 35.0:
            wwg_dir = cdir / "wwg"
            wwg_dir.mkdir(exist_ok=True)
            cmesh = openmc.CylindricalMesh(
                r_grid=np.linspace(0.0, r_coil_out + 5.0, 14),
                phi_grid=np.array([0.0, 2.0 * PI]),
                z_grid=np.concatenate([
                    np.linspace(-(half_length_cm + 60.0), -half_length_cm, 7)[:-1],
                    np.linspace(-half_length_cm, +half_length_cm, 11)[:-1],
                    np.linspace(+half_length_cm, +(half_length_cm + 60.0), 7),
                ]),
            )
            st_wwg = openmc.Settings()
            st_wwg.run_mode = "fixed source"; st_wwg.batches = 8; st_wwg.particles = 15_000
            st_wwg.photon_transport = True
            st_wwg.temperature = {"method": "interpolation", "tolerance": 700.0}
            st_wwg.source = openmc.FileSource(str(src_h5)); st_wwg.seed = 8200 + int(t_shield_cm)
            st_wwg.weight_window_generators = [
                openmc.WeightWindowGenerator(
                    mesh=cmesh, energy_bounds=[0.0, 1.0e5, 2.0e7], particle_type="neutron",
                    method="magic", max_realizations=8, update_interval=2, on_the_fly=True,
                ),
                openmc.WeightWindowGenerator(
                    mesh=cmesh, energy_bounds=[0.0, 5.0e5, 2.0e6, 1.0e7], particle_type="photon",
                    method="magic", max_realizations=8, update_interval=2, on_the_fly=True,
                ),
            ]
            openmc.Model(geometry=geom, materials=mats, settings=st_wwg).run(cwd=str(wwg_dir), output=False)
            ww_file = wwg_dir / "weight_windows.h5"
            if ww_file.is_file():
                wws = openmc.WeightWindowsList.from_hdf5(str(ww_file))
                for ww in wws:
                    ww.max_split = 8
                st.weight_windows = wws
                st.weight_windows_on = True
                st.max_history_splits = 12
                st.particles = 30_000
                ww_used = True

        sp_p = openmc.Model(
            geometry=geom, materials=mats, settings=st,
            tallies=openmc.Tallies([t_fast_nose, t_fast_avg, t_heat_nose, t_heat_avg]),
        ).run(cwd=str(cdir), output=False)

        vol_nose_cm3 = 2.0 * 15.0 * PI * (r_coil_inner_layer**2 - r_coil_in**2)
        vol_avg_cm3 = 2.0 * 60.0 * PI * (r_coil_inner_layer**2 - r_coil_in**2)
        src_rate_n_s = (p_fus_mw * 1.0e6) / DT_J_PER_N
        with openmc.StatePoint(sp_p) as sp:
            tf_n = sp.get_tally(name="coil_fast_flux_nose")
            tf_a = sp.get_tally(name="coil_fast_flux_avg")
            th_n = sp.get_tally(name="coil_heating_nose_ng")
            th_a = sp.get_tally(name="coil_heating_avg_ng")
            fn_m, fn_s = float(tf_n.mean.sum()), float(np.sqrt(np.sum(tf_n.std_dev**2)))
            fa_m, fa_s = float(tf_a.mean.sum()), float(np.sqrt(np.sum(tf_a.std_dev**2)))
            # Breakdown neutron vs photon heating in nose voxel!
            hn_vals = th_n.mean.ravel()
            hn_sds = th_n.std_dev.ravel()
            hn_n_ev, hn_g_ev = float(hn_vals[0]), float(hn_vals[1])
            hn_tot_ev = hn_n_ev + hn_g_ev
            hn_tot_sd = float(math.hypot(float(hn_sds[0]), float(hn_sds[1])))
            ha_tot_ev = float(th_a.mean.sum())
            ha_tot_sd = float(np.sqrt(np.sum(th_a.std_dev**2)))

        # Report PEAK plasma-facing nose (200 < |z| < 215 cm) as primary metrics + coil-average alongside!
        flux_nose = (fn_m / vol_nose_cm3) * src_rate_n_s
        flux_nose_sd = (fn_s / vol_nose_cm3) * src_rate_n_s
        fluence_nose_fpy = flux_nose * SECONDS_PER_YEAR
        fluence_nose_sd = flux_nose_sd * SECONDS_PER_YEAR
        life_nose_fpy = rebco_fluence_limit_n_cm2 / max(fluence_nose_fpy, 1.0)
        life_nose_sd = life_nose_fpy * (fluence_nose_sd / max(fluence_nose_fpy, 1.0))

        conv_nose = 1.602176634e-19 * src_rate_n_s / vol_nose_cm3 * 1.0e3
        conv_avg = 1.602176634e-19 * src_rate_n_s / vol_avg_cm3 * 1.0e3
        heat_nose_mw = hn_tot_ev * conv_nose
        heat_nose_sd = hn_tot_sd * conv_nose
        heat_nose_gamma_frac = hn_g_ev / max(hn_tot_ev, 1e-30)

        flux_avg = (fa_m / vol_avg_cm3) * src_rate_n_s
        fluence_avg_fpy = flux_avg * SECONDS_PER_YEAR
        return {
            "source_mode": tag,
            "shield_thickness_cm": t_shield_cm,
            "coil_inner_radius_cm": r_coil_in,
            "p_fus_mw": p_fus_mw,
            "fast_flux_gt0_1mev_n_cm2_s": flux_nose,
            "fast_flux_sd_n_cm2_s": flux_nose_sd,
            "annual_fast_fluence_n_cm2_fpy": fluence_nose_fpy,
            "annual_fast_fluence_sd_n_cm2_fpy": fluence_nose_sd,
            "fluence_per_mw_fus_fpy": fluence_nose_fpy / max(p_fus_mw, 1e-6),
            "fluence_per_mw_fus_sd_fpy": fluence_nose_sd / max(p_fus_mw, 1e-6),
            "rebco_lifetime_fpy_at_3e18": life_nose_fpy,
            "rebco_lifetime_sd_fpy": life_nose_sd,
            "peak_nuclear_heating_mw_cm3": heat_nose_mw,
            "peak_nuclear_heating_sd_mw_cm3": heat_nose_sd,
            "peak_heating_photon_fraction": heat_nose_gamma_frac,
            "magic_weight_windows_used": ww_used,
            "coil_avg_fluence_n_cm2_fpy": fluence_avg_fpy,
            "coil_avg_heating_mw_cm3": ha_tot_ev * conv_avg,
            "coil_avg_heating_sd_mw_cm3": ha_tot_sd * conv_avg,
        }

    rows_unpol = [_run_one(src_unpol_h5, "unpolarized", t, p_fus_mw_unpol) for t in (15.0, 25.0, 35.0, 45.0)]
    rows_pol = [_run_one(src_pol_h5, "spin_pol_085", t, p_fus_mw_pol) for t in (15.0, 25.0, 35.0, 45.0)]
    u35 = rows_unpol[2]
    p35 = rows_pol[2]
    spin_fluence_reduction_per_mw_pct = 100.0 * (u35["fluence_per_mw_fus_fpy"] - p35["fluence_per_mw_fus_fpy"]) / max(u35["fluence_per_mw_fus_fpy"], 1e-30)
    return {
        "rebco_fluence_limit_n_cm2": rebco_fluence_limit_n_cm2,
        "photon_transport_enabled": True,
        "tally_voxel_note": "Peak inner 3 cm REBCO layer at plasma-facing nose (200 < |z| < 215 cm) behind 15 cm axial WC nose shield + full central-cell W/V/LiHg/FLiBe blanket.",
        "shield_composition": "Exact 80 vol% WC / 10 vol% B4C (90 at% B-10) / 10 vol% H2O (12.856 g/cm^3; W=91.30%, C=6.41%, B=1.51%, H=0.087%, O=0.691% wt)",
        "unpolarized_scan": rows_unpol,
        "spin_polarized_scan": rows_pol,
        "spin_pol_fluence_reduction_per_mw_at_35cm_pct": spin_fluence_reduction_per_mw_pct,
        "spin_pol_lifetime_gain_per_mw_at_35cm": u35["fluence_per_mw_fus_fpy"] / max(p35["fluence_per_mw_fus_fpy"], 1e-30),
    }


def evaluate_mirror_depolarization_budget(b_throat_t: float = 20.0, mirror_ratio: float = 16.0, half_length_m: float = 2.0) -> Dict[str, Any]:
    """Kulsrud (1982) / Heidbrink (2024) spin-polarization adiabaticity, FLR/shine-through closure & economics check."""
    # Nuclear gyromagnetic ratios: gamma_D / 2pi = 6.5359 MHz/T, gamma_T / 2pi = 45.4148 MHz/T
    b0_t = b_throat_t / mirror_ratio
    v_d_150kev = math.sqrt(2.0 * 150e3 * 1.602176634e-19 / (2.014102 * 1.660539e-27))
    v_t_2p5kev = math.sqrt(2.0 * 2.5e3 * 1.602176634e-19 / (3.016049 * 1.660539e-27))
    l_turn_m = 0.775
    f_bounce_d_mhz = (v_d_150kev / (4.0 * l_turn_m)) * 1e-6
    f_bounce_t_thermal_mhz = (v_t_2p5kev / (4.0 * l_turn_m)) * 1e-6
    f_larmor_d_mid_mhz = 6.5359 * b0_t
    f_larmor_t_mid_mhz = 45.4148 * b0_t
    adiab_d_mid = f_larmor_d_mid_mhz / f_bounce_d_mhz
    adiab_t_thermal_mid = f_larmor_t_mid_mhz / f_bounce_t_thermal_mhz
    adiab_d_2p5t = (6.5359 * 2.5) / f_bounce_d_mhz

    # Plasma closure check: FLR a/rho_D & NBI shine-through for nominal (150 keV, B0=1.25 T, a=12 cm)
    # vs physically closed unpolarized medical VNS (80 keV, B0=2.5 T, Rm=8, a=18 cm, n_e=1.5e20 m^-3)
    def _closure(e_kev: float, b0: float, a_cm: float, ne_m3: float) -> Dict[str, float]:
        v_d = math.sqrt(2.0 * e_kev * 1e3 * 1.602176634e-19 / (2.014102 * 1.660539e-27))
        v_perp = v_d * math.sin(math.radians(45.0))
        omega_ci = 1.602176634e-19 * b0 / (2.014102 * 1.660539e-27)
        rho_d_cm = (v_perp / omega_ci) * 100.0
        # Approximate Janev (1989) effective D0 beam-stopping cross section at 60-150 keV in D-T plasma
        sig_stop_m2 = 6.8e-20 * (60.0 / e_kev) ** 0.72
        path_m = (2.0 * a_cm * 1e-2) / math.sin(math.radians(45.0))
        shine_through = math.exp(-ne_m3 * sig_stop_m2 * path_m)
        return {
            "e_nbi_kev": e_kev, "b0_t": b0, "plasma_radius_cm": a_cm, "ne_m3": ne_m3,
            "rho_d_45deg_cm": rho_d_cm, "a_over_rho_d": a_cm / rho_d_cm,
            "nbi_shine_through_frac": shine_through,
        }

    p_inj = 0.90
    p_eff_mirror = p_inj * (1.0 - 0.08 * 0.5)
    return {
        "b_throat_t": b_throat_t,
        "b_midplane_t": b0_t,
        "sloshing_bounce_freq_d_150kev_mhz": f_bounce_d_mhz,
        "thermal_bounce_freq_t_2p5kev_mhz": f_bounce_t_thermal_mhz,
        "larmor_d_midplane_mhz": f_larmor_d_mid_mhz,
        "larmor_t_midplane_mhz": f_larmor_t_mid_mhz,
        "adiabaticity_ratio_d_at_b0": adiab_d_mid,
        "adiabaticity_ratio_t_thermal_at_b0": adiab_t_thermal_mid,
        "adiabaticity_ratio_d_at_b0_2p5t": adiab_d_2p5t,
        "aic_spin_flip_warning": "Deuteron spin precession f_L,D/f_ci,D = 0.857 lies inside the sloshing-ion Alfven Ion Cyclotron (AIC) instability band — RF-wave resonant depolarization is a critical open experimental risk beyond static bounce adiabaticity.",
        "mirror_low_recycling_p_eff": p_eff_mirror,
        "plasma_closure_nominal_150kev_b1p25t": _closure(150.0, 1.25, 12.0, 1.0e20),
        "plasma_closure_closed_80kev_b2p5t": _closure(80.0, 2.50, 18.0, 1.5e20),
        "chrysopoeia_vs_medical_economics_note": (
            "At Q_beam = 0.60-0.81 (12-16 MW_fus, 45 MW_e wall-plug = $20-$30M/yr electricity at $50-$80/MWh), "
            "a sub-breakeven mirror yields ~29 kg/yr Au ($2.9M/yr at $100k/kg) — losing money on chrysopoeia. "
            "Commercial sub-breakeven mirror VNS is strictly a high-$/g medical-isotope machine (200-290 Ci/yr Th-229 / Ac-225), "
            "whereas chrysopoeia requires GW-class electricity-generating fusion plants."
        ),
    }


def _run_mirror_medical_sleeve(
    src_h5: Path,
    run_dir: Path,
    xs_path: Path,
    z_peak_cm: float,
    half_length_cm: float = 200.0,
    batches: int = 16,
    particles: int = 35_000,
) -> Dict[str, Any]:
    """Dedicated 10 cm thick, 50 cm long Th-230 test sleeve at turning point (clean FLiBe surround)."""
    import openmc

    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()

    v_mat = openmc.Material(name="v4cr4ti")
    v_mat.set_density("g/cm3", 6.10)
    v_mat.add_element("V", 0.92, "wo")
    v_mat.add_element("Cr", 0.04, "wo")
    v_mat.add_element("Ti", 0.04, "wo")

    th230 = openmc.Material(name="th230_sleeve")
    th230.set_density("g/cm3", 11.72)
    th230.add_nuclide("Th230", 0.27, "ao")
    th230.add_nuclide("Th232", 0.73, "ao")

    flibe = openmc.Material(name="flibe_surround")
    flibe.set_density("g/cm3", 1.94)
    flibe.add_nuclide("Li6", 2.0 * 0.90, "ao")
    flibe.add_nuclide("Li7", 2.0 * 0.10, "ao")
    flibe.add_element("Be", 1.0, "ao")
    flibe.add_element("F", 4.0, "ao")

    mats = openmc.Materials([v_mat, th230, flibe])
    mats.cross_sections = str(xs_path)

    r_p = openmc.ZCylinder(r=25.0)
    r_v = openmc.ZCylinder(r=26.0)
    r_sl = openmc.ZCylinder(r=36.0)  # true 10 cm thick Th-230 test sleeve!
    r_out = openmc.ZCylinder(r=96.0, boundary_type="vacuum")
    z_bot = openmc.ZPlane(z0=-half_length_cm - 2.0, boundary_type="vacuum")
    z_top = openmc.ZPlane(z0=+half_length_cm + 2.0, boundary_type="vacuum")
    zm0 = openmc.ZPlane(z0=max(-half_length_cm + 5.0, z_peak_cm - 25.0))
    zm1 = openmc.ZPlane(z0=min(+half_length_cm - 5.0, z_peak_cm + 25.0))

    reg_sl = +r_v & -r_sl & +zm0 & -zm1
    c_pl = openmc.Cell(name="plasma", region=-r_p & +z_bot & -z_top)
    c_v = openmc.Cell(name="fw_v", fill=v_mat, region=+r_p & -r_v & +z_bot & -z_top)
    c_th = openmc.Cell(name="th230_sleeve", fill=th230, region=reg_sl)
    c_fl = openmc.Cell(name="flibe", fill=flibe, region=(+r_v & -r_out & +z_bot & -z_top) & ~reg_sl)
    geom = openmc.Geometry([c_pl, c_v, c_th, c_fl])

    t_th = openmc.Tally(name="th230_n2n")
    t_th.filters = [openmc.CellFilter([c_th]), openmc.ParticleFilter(["neutron"])]
    t_th.nuclides = ["Th230"]
    t_th.scores = ["(n,2n)"]

    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.batches = batches
    st.particles = particles
    st.temperature = {"method": "interpolation", "tolerance": 700.0}
    st.source = openmc.FileSource(str(src_h5))
    sp_p = openmc.Model(
        geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies([t_th])
    ).run(cwd=str(run_dir), output=False)

    with openmc.StatePoint(sp_p) as sp:
        t = sp.get_tally(name="th230_n2n")
        th_n2n = float(t.mean.sum())
        th_sd = float(np.sqrt(np.sum(t.std_dev**2)))

    n_per_mw_fus = 1.0e6 / DT_J_PER_N
    # Exact Th-229 specific activity for t1/2 = 7,932 yr: 0.1966 Ci/g
    th229_ci_per_g = (math.log(2.0) / (7932.0 * 365.25 * 86400.0)) * (AVOGADRO / 229.0318) / 3.7e10
    ci_th229_mw_yr = (th_n2n * n_per_mw_fus * SECONDS_PER_YEAR / AVOGADRO) * 229.0318 * th229_ci_per_g
    return {
        "th230_n2n_per_source_n_10cm_sleeve": th_n2n,
        "th230_n2n_sd": th_sd,
        "th229_ci_yr_per_mw_fus_in_sleeve": ci_th229_mw_yr,
        "th229_ci_yr_per_mw_fus_in_sleeve_85pct_duty": 0.85 * ci_th229_mw_yr,
    }


def run_study_e_gdt_vns_axial_openmc(
    run_dir: Path,
    library: str = "jendl5",
) -> Dict[str, Any]:
    """Run flagship Novel Study E: 0/2/4/8 symmetric NBI ducts, 20 T REBCO throat shielding, and depolarization budget."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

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

    p_unpol = solve_sloshing_mirror_axial_profile(
        e_beam_kev=150.0, te_kev=2.5, mirror_ratio=16.0, inj_angle_deg=45.0, pol_d=0.0, pol_t=0.0
    )
    p_pol = solve_sloshing_mirror_axial_profile(
        e_beam_kev=150.0, te_kev=2.5, mirror_ratio=16.0, inj_angle_deg=45.0, pol_d=0.85, pol_t=0.85
    )
    p_unif = dict(p_unpol)
    p_unif["axial_pdf_per_m"] = [1.0 / 4.0] * len(p_unpol["z_m"])

    src_unif = _export_gdt_sloshing_file_source(p_unif, run_dir / "src_uniform.h5", seed=701)
    src_slosh = _export_gdt_sloshing_file_source(p_unpol, run_dir / "src_sloshing_unpol.h5", seed=702)
    src_pol = _export_gdt_sloshing_file_source(p_pol, run_dir / "src_sloshing_pol.h5", seed=703)

    # Pure Chrysopoeia Blanket (exact tokamak-transmutation 900 K radial build & 90% Hg-198 across 0/2/4/8 NBI ducts,
    # running BOTH unpolarized AND spin-polarized NBI-duct suites so zero misattribution occurs!)
    chry_unif = _run_mirror_chrysopoeia_blanket(src_unif, run_dir / "chry_uniform", xs_path, n_nbi_ducts=0)
    chry_slosh = _run_mirror_chrysopoeia_blanket(src_slosh, run_dir / "chry_slosh_unpol", xs_path, n_nbi_ducts=0)
    chry_unpol_4d = _run_mirror_chrysopoeia_blanket(src_slosh, run_dir / "chry_slosh_unpol_4ducts_r15", xs_path, n_nbi_ducts=4, duct_radius_cm=15.0)
    chry_unpol_8d = _run_mirror_chrysopoeia_blanket(src_slosh, run_dir / "chry_slosh_unpol_8ducts_r15", xs_path, n_nbi_ducts=8, duct_radius_cm=15.0)
    chry_pol = _run_mirror_chrysopoeia_blanket(src_pol, run_dir / "chry_slosh_pol", xs_path, n_nbi_ducts=0)
    chry_pol_2d = _run_mirror_chrysopoeia_blanket(src_pol, run_dir / "chry_slosh_pol_2ducts_r25", xs_path, n_nbi_ducts=2, duct_radius_cm=25.0)
    chry_pol_4d = _run_mirror_chrysopoeia_blanket(src_pol, run_dir / "chry_slosh_pol_4ducts_r15", xs_path, n_nbi_ducts=4, duct_radius_cm=15.0)
    chry_pol_8d = _run_mirror_chrysopoeia_blanket(src_pol, run_dir / "chry_slosh_pol_8ducts_r15", xs_path, n_nbi_ducts=8, duct_radius_cm=15.0)

    # Separate Dedicated 10 cm Th-230 Turning-Point Medical Sleeve
    z_pk_cm = p_unpol["z_peak_m"] * 100.0
    med_unif = _run_mirror_medical_sleeve(src_unif, run_dir / "med_uniform", xs_path, z_peak_cm=z_pk_cm)
    med_slosh = _run_mirror_medical_sleeve(src_slosh, run_dir / "med_slosh_unpol", xs_path, z_peak_cm=z_pk_cm)
    med_pol = _run_mirror_medical_sleeve(src_pol, run_dir / "med_slosh_pol", xs_path, z_peak_cm=z_pk_cm)

    # Fully Closed Unpolarized Medical VNS Operating Point (80 keV, B0=2.5 T, Rm=8, a=18 cm, ne=1.5e20):
    # Re-solved self-consistently in 2D Fokker-Planck + 3D OpenMC medical sleeve & 8-duct blanket!
    p_closed_80 = solve_sloshing_mirror_axial_profile(
        e_beam_kev=80.0, te_kev=2.5, mirror_ratio=8.0, inj_angle_deg=45.0, ne_m3=1.5e20, pol_d=0.0, pol_t=0.0
    )
    src_closed_80 = _export_gdt_sloshing_file_source(p_closed_80, run_dir / "src_closed_80kev_unpol.h5", plasma_r0_cm=18.0, seed=709)
    chry_closed_80_8d = _run_mirror_chrysopoeia_blanket(src_closed_80, run_dir / "chry_closed_80kev_8ducts", xs_path, n_nbi_ducts=8, duct_radius_cm=15.0)
    med_closed_80 = _run_mirror_medical_sleeve(src_closed_80, run_dir / "med_closed_80kev_unpol", xs_path, z_peak_cm=p_closed_80["z_peak_m"] * 100.0)
    p_fus_closed_80 = 20.0 * float(p_closed_80["q_beam"])
    closed_80kev_medical_vns = {
        "e_beam_kev": 80.0, "b0_t": 2.5, "mirror_ratio": 8.0, "plasma_radius_cm": 18.0, "ne_m3": 1.5e20,
        "q_beam_unpol": float(p_closed_80["q_beam"]),
        "p_fus_mw_at_20mw_nbi": p_fus_closed_80,
        "z_peak_m": float(p_closed_80["z_peak_m"]),
        "turning_point_peaking_factor": float(p_closed_80["turning_point_peaking_factor"]),
        "peak_wall_loading_mw_m2_at_20mw_nbi": float(p_closed_80["peak_wall_loading_mw_m2_at_20mw_nbi"]),
        "tbr_8_nbi_ducts": chry_closed_80_8d["tbr"],
        "tbr_8_nbi_ducts_sd": chry_closed_80_8d["tbr_sd"],
        "throat_leakage_8_nbi_ducts": chry_closed_80_8d["plasma_throat_leakage_fraction"],
        "th229_ci_yr_100pct_duty": med_closed_80["th229_ci_yr_per_mw_fus_in_sleeve"] * p_fus_closed_80,
        "th229_ci_yr_85pct_duty": med_closed_80["th229_ci_yr_per_mw_fus_in_sleeve_85pct_duty"] * p_fus_closed_80,
    }

    # 20 T REBCO HTS Throat-Coil Shielding & Magnet Lifetime Scan (unpolarized vs spin-polarized!)
    p_fus_unpol = 20.0 * float(p_unpol["q_beam"])
    p_fus_pol = 20.0 * float(p_pol["q_beam"])
    throat_shielding = _run_throat_coil_shielding_scan(
        src_slosh, src_pol, run_dir / "throat_coil_shielding", xs_path, p_fus_unpol, p_fus_pol
    )
    depol_budget = evaluate_mirror_depolarization_budget(b_throat_t=20.0, mirror_ratio=16.0, half_length_m=2.0)

    report = {
        "sloshing_sweep_150keV_Te2keV": sloshing_sweep,
        "canonical_profile_unpol": p_unpol,
        "canonical_profile_spin_pol": p_pol,
        "closed_80kev_b2p5t_medical_vns": closed_80kev_medical_vns,
        "openmc_vns_blanket_comparison": {
            "uniform_unpolarized": {**chry_unif, **med_unif},
            "sloshing_unpolarized": {**chry_slosh, **med_slosh},
            "sloshing_unpolarized_4_nbi_ducts_r15": chry_unpol_4d,
            "sloshing_unpolarized_8_nbi_ducts_r15": chry_unpol_8d,
            "sloshing_spin_polarized_085": {**chry_pol, **med_pol},
            "sloshing_spin_polarized_with_nbi_ports": chry_pol_2d,
            "sloshing_spin_polarized_4_nbi_ducts_r15": chry_pol_4d,
            "sloshing_spin_polarized_8_nbi_ducts_r15": chry_pol_8d,
            "nbi_duct_scaling_table_unpol": [chry_slosh, chry_unpol_4d, chry_unpol_8d],
            "nbi_duct_scaling_table": [chry_pol, chry_pol_2d, chry_pol_4d, chry_pol_8d],
            "sloshing_sleeve_concentration_gain_vs_uniform": med_slosh["th230_n2n_per_source_n_10cm_sleeve"]
            / max(med_unif["th230_n2n_per_source_n_10cm_sleeve"], 1e-30),
            "spin_pol_tbr_delta_vs_unpol": chry_pol["tbr"] - chry_slosh["tbr"],
            "spin_pol_throat_leak_reduction_pct": 100.0
            * (chry_slosh["plasma_throat_leakage_fraction"] - chry_pol["plasma_throat_leakage_fraction"])
            / max(chry_slosh["plasma_throat_leakage_fraction"], 1e-30),
            "spin_pol_fixed_nbi_medical_gain_vs_uniform": (
                (med_pol["th230_n2n_per_source_n_10cm_sleeve"] * p_pol["q_beam"])
                / max(med_unif["th230_n2n_per_source_n_10cm_sleeve"] * p_unpol["q_beam"], 1e-30)
            ),
        },
        "rebco_20t_throat_coil_shielding": throat_shielding,
        "mirror_depolarization_physics": depol_budget,
        "tokamak_transmutation_reference": {
            "fusion_power_mw_ref": 1500.0,
            "ideal_100pct_tbr": 1.204,
            "realistic_3d_ports_tbr": 0.7994,
            "realistic_3d_ports_spin_parallel_tbr": 0.7865,
            "realistic_3d_ports_spin_m0_kulsrud_tbr": 0.8140,
            "realistic_3d_ports_lihg21_hg50_tbr": 1.0342,
            "au197_kg_per_gw_fus_yr_ideal": 1932.0,
            "au197_kg_per_gw_fus_yr_3d_ports": 1453.5,
            "au197_kg_per_gw_fus_yr_3d_ports_spin_parallel": 1422.8,
            "au197_kg_per_gw_fus_yr_3d_ports_spin_m0_kulsrud": 1487.2,
            "au197_kg_per_gw_fus_yr_3d_ports_lihg21_hg50": 1129.7,
            "realistic_3d_ports_pareto": [
                {"tag": "lihg21_hg85", "t_cm": 21.0, "hg_pct": 85.0, "tbr": 0.7994, "tbr_sd": 0.0015, "au_kg_gw_yr": 1453.5},
                {"tag": "lihg14_hg85", "t_cm": 14.0, "hg_pct": 85.0, "tbr": 0.8485, "tbr_sd": 0.0021, "au_kg_gw_yr": 1289.3},
                {"tag": "lihg08_hg85", "t_cm": 8.0, "hg_pct": 85.0, "tbr": 0.8865, "tbr_sd": 0.0023, "au_kg_gw_yr": 983.8},
                {"tag": "lihg04_hg85", "t_cm": 4.0, "hg_pct": 85.0, "tbr": 0.8958, "tbr_sd": 0.0018, "au_kg_gw_yr": 611.7},
                {"tag": "flibe_only_ports", "t_cm": 0.0, "hg_pct": 0.0, "tbr": 0.8880, "tbr_sd": 0.0018, "au_kg_gw_yr": 0.0},
                {"tag": "lihg21_hg50", "t_cm": 21.0, "hg_pct": 50.0, "tbr": 1.0342, "tbr_sd": 0.0027, "au_kg_gw_yr": 1129.7},
            ],
        },
    }
    (run_dir / "study_e_report.json").write_text(json.dumps(report, indent=2))
    return report
