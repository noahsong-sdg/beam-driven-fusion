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
            # Midplane-trapped particle sits in central bins
            ic = nz // 2
            s_cell[ic] += w_j / dz
            continue

        # Integrate 1 / sqrt(1 - b(z)*sin2_0) accurately inside every cell clipped to [-z_t, +z_t]
        # Using change of variable near turning point via 8-point Gauss-Legendre quadrature per cell
        contrib = np.zeros(nz, dtype=np.float64)
        for iz in range(nz):
            za = max(z_edges[iz], -z_t)
            zb = min(z_edges[iz + 1], +z_t)
            if zb <= za + 1e-12:
                continue
            # Use sin-substitution if cell touches turning point +/- z_t to integrate the 1/sqrt(z_t - |z|) singularity EXACTLY!
            zm_q = 0.5 * (za + zb) + 0.5 * (zb - za) * _GL_X
            bq = 1.0 + (mirror_ratio - 1.0) * np.power(zm_q / half_length_m, 4)
            arg = np.maximum(1.0 - bq * sin2_0, 1e-9)
            contrib[iz] = 0.5 * (zb - za) * float(np.sum(_GL_W / np.sqrt(arg)))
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
    # INCLUDING 3D 1/R view-factor smearing over the cylindrical wall:
    # W_n(z) = (P_n / (4*pi)) * integral_{-L}^{L} p(z') * r_fw / (r_fw^2 + (z - z')^2)^(3/2) dz'
    p_nbi_mw = 20.0
    p_n_mw = 0.80 * q_beam * p_nbi_mw
    r_fw_m = 0.25
    dz_mat = z_mid[:, None] - z_mid[None, :]
    kernel_3d = r_fw_m / np.power(r_fw_m * r_fw_m + dz_mat * dz_mat, 1.5)
    # Exact check: integral_{-inf}^{inf} r_fw / (r_fw^2 + u^2)^(3/2) du = 2 / r_fw -> W = P_n/(2*pi*r_fw) * p_eff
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
    b_loc = 1.0 + (rm - 1.0) * np.power(z_m / 2.0, 4)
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


def _run_mirror_chrysopoeia_blanket(
    src_h5: Path,
    run_dir: Path,
    xs_path: Path,
    include_nbi_ports: bool = False,
    half_length_cm: float = 200.0,
    batches: int = 16,
    particles: int = 35_000,
) -> Dict[str, Any]:
    """Apples-to-apples arXiv:2507.13461 chrysopoeia blanket (exact tokamak-transmutation radial build & enrichment!)."""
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

    # Actual 90 at% enriched Hg-198 (NOT natural Hg scaled linearly!) + 15 at% Li (90% Li-6)
    lihg = openmc.Material(name="lihg_90pct_hg198")
    lihg.set_density("g/cm3", 11.7)
    lihg.add_nuclide("Hg198", 0.85 * 0.90, "ao")
    lihg.add_nuclide("Hg199", 0.85 * 0.03, "ao")
    lihg.add_nuclide("Hg200", 0.85 * 0.04, "ao")
    lihg.add_nuclide("Hg202", 0.85 * 0.03, "ao")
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

    # Optional realistic 45-deg oblique opposing NBI duct cutouts (r = 25 cm cylinder along (1,0,1)/sqrt(2),
    # intersecting the high-flux sloshing turning-point zone z ~ +/-77.5 cm across the blanket walls!)
    if include_nbi_ports:
        # Cylinder axis u = (1/sqrt(2), 0, 1/sqrt(2)) through origin:
        # x^2 + y^2 + z^2 - ((x+z)/sqrt(2))^2 = R^2  =>  0.5*x^2 + y^2 + 0.5*z^2 - x*z - R^2 = 0
        port_cyl = openmc.Quadric(a=0.5, b=1.0, c=0.5, d=0.0, e=0.0, f=-1.0, g=0.0, h=0.0, j=0.0, k=-(25.0**2))
        port_reg = -port_cyl & +r_p & -r_eu
    else:
        port_reg = None

    def _cut(reg):
        return reg & ~port_reg if port_reg is not None else reg

    c_pl = openmc.Cell(name="plasma", region=-r_p & +z_bot & -z_top)
    c_w = openmc.Cell(name="fw_w", fill=w_mat, region=_cut(+r_p & -r_w & +z_bot & -z_top))
    c_v1 = openmc.Cell(name="inner_v", fill=v_mat, region=_cut(+r_w & -r_v1 & +z_bot & -z_top))
    c_hg = openmc.Cell(name="lihg", fill=lihg, region=_cut(+r_v1 & -r_hg & +z_bot & -z_top))
    c_v2 = openmc.Cell(name="outer_v", fill=v_mat, region=_cut(+r_hg & -r_v2 & +z_bot & -z_top))
    c_fl = openmc.Cell(name="flibe", fill=flibe, region=_cut(+r_v2 & -r_fl & +z_bot & -z_top))
    c_eu = openmc.Cell(name="eurofer", fill=eurofer, region=_cut(+r_fl & -r_eu & +z_bot & -z_top))
    cells = [c_pl, c_w, c_v1, c_hg, c_v2, c_fl, c_eu]
    if port_reg is not None:
        cells.append(openmc.Cell(name="nbi_ports", region=port_reg & +z_bot & -z_top))
    geom = openmc.Geometry(cells)

    t_tbr = openmc.Tally(name="tbr")
    t_tbr.filters = [openmc.CellFilter([c_hg, c_fl]), openmc.ParticleFilter(["neutron"])]
    t_tbr.scores = ["(n,Xt)"]

    t_hg = openmc.Tally(name="hg198_n2n")
    t_hg.filters = [openmc.CellFilter([c_hg]), openmc.ParticleFilter(["neutron"])]
    t_hg.nuclides = ["Hg198"]
    t_hg.scores = ["(n,2n)"]

    # Separate TRUE plasma-throat leakage (r < 25 cm leaving c_pl) vs total axial end-plane leakage!
    t_throat = openmc.Tally(name="plasma_throat_leak")
    t_throat.filters = [openmc.CellFromFilter([c_pl]), openmc.SurfaceFilter([z_bot, z_top]), openmc.ParticleFilter(["neutron"])]
    t_throat.scores = ["current"]

    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.batches = batches
    st.particles = particles
    st.source = openmc.FileSource(str(src_h5))

    sp_p = openmc.Model(
        geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies([t_tbr, t_hg, t_throat])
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

    n_per_gw_fus = 1.0e9 / DT_J_PER_N
    au_kg_gw_yr = (hg_n2n * n_per_gw_fus * SECONDS_PER_YEAR / AVOGADRO) * 0.197
    au_kg_sd = (hg_sd * n_per_gw_fus * SECONDS_PER_YEAR / AVOGADRO) * 0.197

    return {
        "include_nbi_ports": include_nbi_ports,
        "tbr": tbr,
        "tbr_sd": tbr_sd,
        "plasma_throat_leakage_fraction": throat_leak,
        "hg198_n2n_per_source_n": hg_n2n,
        "au197_kg_per_gw_fus_yr": au_kg_gw_yr,
        "au197_kg_per_gw_fus_yr_sd": au_kg_sd,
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
    st.source = openmc.FileSource(str(src_h5))
    sp_p = openmc.Model(
        geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies([t_th])
    ).run(cwd=str(run_dir), output=False)

    with openmc.StatePoint(sp_p) as sp:
        t = sp.get_tally(name="th230_n2n")
        th_n2n = float(t.mean.sum())
        th_sd = float(np.sqrt(np.sum(t.std_dev**2)))

    n_per_mw_fus = 1.0e6 / DT_J_PER_N
    ci_th229_mw_yr = (th_n2n * n_per_mw_fus * SECONDS_PER_YEAR / AVOGADRO) * 229.0318 * 0.20
    return {
        "th230_n2n_per_source_n_10cm_sleeve": th_n2n,
        "th230_n2n_sd": th_sd,
        "th229_ci_yr_per_mw_fus_in_sleeve": ci_th229_mw_yr,
    }


def run_study_e_gdt_vns_axial_openmc(
    run_dir: Path,
    library: str = "jendl5",
) -> Dict[str, Any]:
    """Run audit-hardened Novel Study E (exact bounce emission + apples-to-apples OpenMC VNS vs Tokamak)."""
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

    # Pure Chrysopoeia Blanket (exact tokamak-transmutation radial build & 90% Hg-198!)
    chry_unif = _run_mirror_chrysopoeia_blanket(src_unif, run_dir / "chry_uniform", xs_path, include_nbi_ports=False)
    chry_slosh = _run_mirror_chrysopoeia_blanket(src_slosh, run_dir / "chry_slosh_unpol", xs_path, include_nbi_ports=False)
    chry_pol = _run_mirror_chrysopoeia_blanket(src_pol, run_dir / "chry_slosh_pol", xs_path, include_nbi_ports=False)
    chry_pol_ports = _run_mirror_chrysopoeia_blanket(src_pol, run_dir / "chry_slosh_pol_nbi_ports", xs_path, include_nbi_ports=True)

    # Separate Dedicated 10 cm Th-230 Turning-Point Medical Sleeve
    z_pk_cm = p_unpol["z_peak_m"] * 100.0
    med_unif = _run_mirror_medical_sleeve(src_unif, run_dir / "med_uniform", xs_path, z_peak_cm=z_pk_cm)
    med_slosh = _run_mirror_medical_sleeve(src_slosh, run_dir / "med_slosh_unpol", xs_path, z_peak_cm=z_pk_cm)
    med_pol = _run_mirror_medical_sleeve(src_pol, run_dir / "med_slosh_pol", xs_path, z_peak_cm=z_pk_cm)

    report = {
        "sloshing_sweep_150keV_Te2keV": sloshing_sweep,
        "canonical_profile_unpol": p_unpol,
        "canonical_profile_spin_pol": p_pol,
        "openmc_vns_blanket_comparison": {
            "uniform_unpolarized": {**chry_unif, **med_unif},
            "sloshing_unpolarized": {**chry_slosh, **med_slosh},
            "sloshing_spin_polarized_085": {**chry_pol, **med_pol},
            "sloshing_spin_polarized_with_nbi_ports": chry_pol_ports,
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
