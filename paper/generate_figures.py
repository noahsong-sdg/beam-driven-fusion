"""Generate 5 Elsevier-ready (white background, 300 DPI PNG + vector PDF) figures for
Paper #2 (FED / ARI): Multiphysics Limits, Crossover Phase Maps, Cyclic Ra-225 Radiochemistry,
RTNS-II Calibration, Backward-Angle Th-230 Purity, Ra-226(n,3n) Pb UQ, and the Universal
10^12 -> 10^20 n/s 14-MeV Transmutation Phase Diagram.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"
NOVEL_JSON = Path(__file__).resolve().parent / "novel_studies_report.json"


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#222222", "axes.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#d0d7de", "grid.alpha": 0.65, "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans", "font.size": 9.0, "axes.titlesize": 10.0,
        "axes.labelsize": 9.0, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "legend.fontsize": 7.4, "figure.dpi": 300,
    })


def main() -> int:
    _style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    novel = json.loads(NOVEL_JSON.read_text())
    sa = novel["study_a_medical_6d_optimization"]
    sf = novel["study_f_lit_regen_radiopharma_frontier"]
    bca = sf["bca_blind_validation"]
    env = sf["lit_coupled_failure_envelope"]
    omc = sf["openmc_radiopharma_purity_and_uq"]
    ec = sf["economics_and_sobol"]

    # ------------------------------------------------------------------
    # Fig 1: ZBL-BCA SRIM Validation & Crank-Nicolson PDE Envelope
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    sw = bca["energy_sweep_100_to_400kev"]
    es = [r["energy_kev"] for r in sw]
    e250 = [r for r in sw if abs(r["energy_kev"] - 250.0) < 1.0][0]
    ax1.plot(es, [r["LiT"]["yield_n_s_per_ma"] * 1e-11 for r in sw], color="#1f77b4", lw=2.2, marker="o",
             label=f"LiT ({e250['lit_vs_tit_yield_ratio']:.2f}× TiT₁.₅ / {e250['lit_vs_sct2_yield_ratio']:.2f}× ScT₂)")
    ax1.plot(es, [r["ScT_2"]["yield_n_s_per_ma"] * 1e-11 for r in sw], color="#2ca02c", lw=2.0, marker="^", label="ScT₂ (Z=21, 2 T/Sc)")
    ax1.plot(es, [r["TiT_1.5"]["yield_n_s_per_ma"] * 1e-11 for r in sw], color="#555555", lw=1.8, ls="--", marker="s", label="TiT₁.₅ (IPR & RTNS-II ref)")
    ax1.scatter([250.0], [1.44e12 / 8.0 * 1e-11], color="#ff7f0e", s=75, marker="*", zorder=6,
                label=f"IPR Fig. 20 ({bca['ipr_2kw_benchmark']['rel_err_fresh_0um_pct']:+.1f}% fresh 0 µm)")
    ax1.scatter([400.0], [4.0e13 / 150.0 * 1e-11], color="#d62728", s=55, marker="D", zorder=6,
                label=f"RTNS-II 60 kW ({bca['rtns2_60kw_benchmark']['rel_err_tit18_fresh_pct']:+.1f}%, TiT₁.₈)")
    ax1.set_xlabel("Incident D⁺ Beam Energy [keV]")
    ax1.set_ylabel("Thick-Target D–T Yield [10¹¹ n/s per mA]")
    ax1.set_title(f"(a) ZBL-BCA Stopping Law (SRIM Mean Diff {bca['srim2013_pstar_code_benchmark']['mean_abs_diff_pct']:.1f}%)")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper left")

    sct_s = env["max_feasible_cw_summary"]["ScT2_pvd_metallic_hc20M_remote_swap"]
    tit_s = env["max_feasible_cw_summary"]["TiT15_pvd_metallic_hc20M_remote_swap"]
    lit_s = env["max_feasible_cw_summary"]["LiT_engineered_50cm_4500rpm_drum_wetted_hc500k_creep_compliant"]
    for mk, col, lbl, sh, cap_p, cap_y, fkey in (
        ("ScT_2", "#2ca02c", rf"ScT$_2$/Cu (PVD $h_c=20$ MW/m$^2$K, cap {sct_s['continuous_avg_yield_n_s']*1e-13:.2f}$\times 10^{{13}}$ @ {sct_s['optimal_cw_power_kw']:.0f} kW)", "^", sct_s["optimal_cw_power_kw"], sct_s["continuous_avg_yield_n_s"] * 1e-13, "feasible_all_limits"),
        ("TiT_1.5", "#555555", rf"TiT$_{{1.5}}$/Cu (PVD $h_c=20$ MW/m$^2$K, peak {tit_s['continuous_avg_yield_n_s']*1e-13:.2f}$\times 10^{{13}}$ @ {tit_s['optimal_cw_power_kw']:.0f} kW)", "s", tit_s["optimal_cw_power_kw"], tit_s["continuous_avg_yield_n_s"] * 1e-13, "feasible_all_limits"),
        ("LiT", "#1f77b4", rf"LiT/Mo-TZM (wetted $h_c=500$ kW/m$^2$K, cap {lit_s['continuous_avg_yield_n_s']*1e-13:.2f}$\times 10^{{13}}$ @ {lit_s['max_power_kw']:.1f} kW)", "o", lit_s["max_power_kw"], lit_s["continuous_avg_yield_n_s"] * 1e-13, "feasible_with_creep_compliant_film"),
    ):
        rows = env["material_power_sweeps_250kev"][mk]
        ps = [r["beam_power_kw"] for r in rows]
        ys = [r["continuous_avg_yield_n_s"] * 1e-13 for r in rows]
        feas = [r[fkey] for r in rows]
        ax2.plot(ps, ys, color=col, lw=1.2, ls=":", alpha=0.55)
        pts = sorted([(p, y) for p, y, ok in zip(ps, ys, feas) if ok], key=lambda t: t[0])
        if cap_y is not None and all(abs(p - cap_p) > 0.5 for p, _ in pts):
            pts.append((cap_p, cap_y))
            pts.sort(key=lambda t: t[0])
        if pts:
            ax2.plot([t[0] for t in pts], [t[1] for t in pts], color=col, lw=2.3, marker=sh, ms=4.8, label=lbl)
    ax2.axvline(50.0, color="#d62728", ls="--", lw=1.2, label="RTNS-II Single-DC Cap (200 mA / 50 kW)")
    ax2.set_ylim(-0.3, 10.2)
    ax2.set_xlabel("250 keV D⁺ Beam Power [kW]")
    ax2.set_ylabel("Continuous Duty-Averaged Yield [10¹³ n/s]")
    ax2.set_title("(b) Crank–Nicolson PDE Envelope (Monotone GCI 0.0014%)")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.6, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig1_bca_srim_and_cn_pde_envelope.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: 2D (h_c, f_esc) vs ScT2(swap_time) Crossover Phase Map
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    cmap_d = env["lit_vs_sct2_crossover_phase_map"]
    hc_g = np.asarray(cmap_d["hc_grid_kw_m2k"])
    fe_g = np.asarray(cmap_d["f_net_escape_grid"])
    z_2d = np.asarray(cmap_d["lit_max_continuous_yield_2d_n_s"]) * 1e-13  # 10^13 n/s
    im = ax1.imshow(z_2d, origin="lower", aspect="auto", cmap="viridis")
    cbar = fig.colorbar(im, ax=ax1, label="Max Feasible LiT Yield [10¹³ n/s]")
    ax1.set_xticks(np.arange(len(fe_g))); ax1.set_xticklabels([f"{v:.0e}" for v in fe_g])
    ax1.set_yticks(np.arange(len(hc_g))); ax1.set_yticklabels([f"{v:.0f}" for v in hc_g])
    for i in range(len(hc_g)):
        for j in range(len(fe_g)):
            v = z_2d[i, j]
            ax1.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v < 4.5 else "black", fontsize=7.6, fontweight="bold")
    ax1.set_xlabel(r"Radiolytic Net Tritium Escape Fraction $f_{\mathrm{esc}}$")
    ax1.set_ylabel(r"LiT/Mo-TZM Interfacial Conductance $h_c$ [kW/(m$^2\cdot$K)]")
    ax1.set_title(r"(a) Wetted LiT Maximum Continuous Yield Across ($h_c, f_{\mathrm{esc}}$)")

    sw_rows = cmap_d["sct2_max_continuous_yield_vs_swap_time"]
    sw_h = [r["swap_time_h"] for r in sw_rows]
    sw_y = [r["max_continuous_yield_n_s"] * 1e-13 for r in sw_rows]
    lit_nom = env["max_feasible_cw_summary"]["LiT_engineered_50cm_4500rpm_drum_wetted_hc500k_creep_compliant"]["continuous_avg_yield_n_s"] * 1e-13
    lit_hi = float(z_2d[-1, 0])  # h_c = 2000 kW/m2K, f_esc = 1e-4 (best-case LiT!)
    sct_200ma = env["max_feasible_cw_summary"]["ScT2_pvd_metallic_hc20M_remote_swap"]["realistic_200ma_50kw_yield_n_s"] * 1e-13
    sct_opt_kw = env["max_feasible_cw_summary"]["ScT2_pvd_metallic_hc20M_remote_swap"]["optimal_cw_power_kw"]
    ax2.plot(sw_h, sw_y, color="#2ca02c", lw=2.3, marker="^", label=rf"Fair PVD ScT$_2$ (Thermal/Stress Opt., {sct_opt_kw:.1f} kW)")
    ax2.axhline(lit_nom, color="#1f77b4", ls="--", lw=1.8, label=rf"Wetted LiT Nominal ($h_c=500$k, $f_{{\mathrm{{esc}}}}=10^{{-3}}$: {lit_nom:.2f}$\times 10^{{13}}$)")
    ax2.axhline(sct_200ma, color="#d62728", ls="-.", lw=1.6, label=rf"ScT$_2$ Single-DC Cap (200 mA / 50 kW: {sct_200ma:.2f}$\times 10^{{13}}$)")
    ax2.axhline(lit_hi, color="#9467bd", ls=":", lw=1.6, label=rf"Best-Case LiT ($h_c=2000$k, $f_{{\mathrm{{esc}}}}=10^{{-4}}$: {lit_hi:.2f}$\times 10^{{13}}$)")
    ax2.set_xlabel("ScT₂ Remote Target-Swap Downtime [hours]")
    ax2.set_ylabel("Optimal Continuous Duty-Avg Yield [10¹³ n/s]")
    ax2.set_title("(b) ScT₂ vs. LiT Crossover Boundary vs. Swap Downtime")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig2_lit_vs_sct2_crossover_phase_map.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Note: legacy Fig 3 (7-case shootout + Study A angle purity) was replaced by
    # Table 2 (full 7-case OpenMC matrix) and Fig. 4b (8-band relativistic Th-230).

    # ------------------------------------------------------------------
    # Fig 3: Physically Consistent Cyclic COGS & 10-Parameter QMC Sobol
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    keep_tags = ("$26M Opt.", "$65M Realistic", "1x100 g Ra", "2x100 g Carousel", "Proton Cyclotron", "40 MeV e-Linac")
    facs = [f for f in ec["cyclotron_vs_lit_economics"] if any(t in f["architecture"] for t in keep_tags)]
    short_f = ["44.5kW LiT\n($26M Opt)", "44.5kW LiT\n($65M Real)", "H₂O+Scrub\n(1×100g)", "H₂O+Scrub\n(2×100g)", "Cyclotron\n(Model Ref.)", "e-Linac\n(Model Ref.)"][: len(facs)]
    c_ex = [f["cogs_excl_ra226_usd_per_mci"] for f in facs]
    c_in = [f["cogs_usd_per_mci"] for f in facs]
    xf = np.arange(len(facs)); wf = 0.36
    b1 = ax1.bar(xf - wf / 2, c_ex, width=wf, color="#1f77b4", label="COGS excl. ²²⁶Ra CapEx")
    b2 = ax1.bar(xf + wf / 2, c_in, width=wf, color="#d62728", label="COGS incl. ²²⁶Ra ($100k/g)")
    ax1.axhspan(650.0, 1000.0, color="#2ca02c", alpha=0.12, label="Cyclotron Benchmark (USD 650–1,000)")
    for b, v in zip(b1, c_ex):
        ax1.text(b.get_x() + b.get_width() / 2 - 0.05, v + 55, f"${v:,.0f}", ha="center", va="bottom", fontsize=6.4, color="#1f77b4")
    for b, v in zip(b2, c_in):
        ax1.text(b.get_x() + b.get_width() / 2 + 0.05, v + 55, f"${v:,.0f}", ha="center", va="bottom", fontsize=6.4, color="#222222", fontweight="bold")
    ax1.set_xticks(xf); ax1.set_xticklabels(short_f, fontsize=7.2)
    ax1.set_ylim(0, max(c_in) * 1.18)
    ax1.set_ylabel("Levelized Cyclic COGS [USD / mCi ²²⁵Ac]")
    ax1.set_title("(a) Cyclic COGS Respecting ²²⁵Ra/²²⁶Ra Holdup vs. Incumbents")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper right")

    srows = list(reversed(ec["sobol_global_sensitivity"]["indices_ranked_by_ST_yield"]))
    ys = np.arange(len(srows))
    st_y = [r["ST_yield"] for r in srows]
    st_c = [r["ST_cogs"] for r in srows]
    short_p = {
        "h_contact_log10": r"LiT/Mo $h_c$ [log]",
        "f_net_escape_log10": r"Radiolysis $f_{\mathrm{esc}}$ [log]",
        "regen_min": "Regen Downtime",
        "rad_g_scale": r"Radiolysis $G$-Value",
        "k_lit_300k": r"LiT $k(300\ \mathrm{K})$",
        "free_li_frac": r"Free-Li Frac $f_{\mathrm{Li}}$",
        "dissoc_scale": r"Veleckis T$_2$ Scale",
        "eta_repl": r"D-for-T $\eta_{\mathrm{repl}}$",
        "n2n_xs_scale": r"$^{226}$Ra(n,2n) XS UQ",
        "capex_m_usd": "CapEx [USD 26–65M]",
    }
    ax2.barh(ys + 0.17, st_y, height=0.31, color="#1f77b4", label=r"Total-Effect Sobol $S_T$ (Yield)")
    ax2.barh(ys - 0.17, st_c, height=0.31, color="#d62728", label=r"Total-Effect Sobol $S_T$ ($\log_{10}$ COGS)")
    ax2.set_yticks(ys); ax2.set_yticklabels([short_p.get(r["param"], r["param"]) for r in srows], fontsize=7.8)
    ax2.set_xlabel(r"Total-Effect Sobol Sensitivity Index $S_T$ (98,304 Evals, Unclipped)")
    ax2.set_title("(b) 10-Parameter QMC Sobol (Surrogate RMS vs. PDE: 4.1%)")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig3_cyclic_cogs_and_10param_sobol.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Landmark Extensions — RTNS-II Calibration, 180 deg Th-230, Ra-226(n,3n) Pb UQ
    # ------------------------------------------------------------------
    lm_path = Path(__file__).resolve().parent / "paper2_landmark_extensions.json"
    if lm_path.exists():
        lm = json.loads(lm_path.read_text())
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.4))

        # (a) RTNS-II target-lifetime calibration (eta_repl = 0.25)
        c2a = lm["extension_2a_rtns2_ipr_lifetime_validation"]["comparative_curves_0_200h"]
        nom = lm["extension_2a_rtns2_ipr_lifetime_validation"]["rtns2_nominal_10um_eta025"]
        t_h = np.array(c2a["t_h"])
        ax1.fill_between(
            t_h, c2a["rtns2_exp_lo_80h_rel"], c2a["rtns2_exp_hi_100h_rel"],
            color="#2ca02c", alpha=0.22, label="LLNL RTNS-II Exp. Band (80–100 h)"
        )
        ax1.plot(t_h, c2a["rtns2_model_rel_yield"], color="#1b7837", lw=2.2,
                 label=rf"Calib. @ RTNS-II 2.5 cm ($t_{{1/2}}={nom['t_half_h']:.1f}\ \mathrm{{h}}$)")
        burn_h = lm["extension_2a_rtns2_ipr_lifetime_validation"]["rtns2_model_sweep"][0]["t_half_h"]
        ax1.plot(t_h, np.exp(-np.log(2.0) * t_h / burn_h), color="#ff7f0e", ls=":", lw=1.8,
                 label=rf"RTNS-II 1.5 cm / 4 $\mu$m TiT$_{{1.5}}$ ({burn_h:.1f} h)")
        ax1.plot(t_h, c2a["sct2_50kw_4um_rel_yield"], color="#1f77b4", lw=2.0, ls="--",
                 label=rf"50 kW PVD ScT$_2$/Cu ({c2a['sct2_50kw_t_half_h']:.1f} h)")
        ax1.plot(t_h, c2a["lit_44_5kw_passive_rel_yield"], color="#d62728", lw=2.0,
                 label=rf"44.5 kW LiT Passive ({c2a['lit_44_5kw_t_half_h']:.1f} h)")
        ax1.axhline(0.5, color="#555555", ls="-.", lw=0.9)
        ax1.set_xlim(0, 160); ax1.set_ylim(0, 1.05)
        ax1.set_xlabel("Irradiation Time [h]")
        ax1.set_ylabel(r"Normalized Neutron Yield $Y(t)/Y_0$")
        ax1.set_title(r"(a) RTNS-II Calibration ($\eta_{\mathrm{repl}}=0.25$)")
        ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.6, loc="upper right")

        # (b) Exact 8-Band Relativistic 160 keV Angle-Energy Th-230 Transport
        e2b = lm["extension_2b_constructive_sct2_th230_blueprint"]
        a_j5 = e2b["angular_openmc_transport"]["JENDL-5.0"]
        a_e8 = e2b["angular_openmc_transport"]["ENDF/B-VIII.0"]
        ef_lo, ef_hi = e2b["forward_band_energy_mev"]
        eb_lo, eb_hi = e2b["backward_band_energy_mev"]
        keys_a = ["forward_cone_0_60deg", "backward_annulus_120_165deg_clear_bore"]
        xlabels_a = [
            f"Forward Capsule\n0°–79° (core {ef_lo:.2f}–{ef_hi:.2f} MeV)",
            f"Clear-Bore Annulus\n100°–152° (core {eb_lo:.2f}–{eb_hi:.2f} MeV)",
        ]
        n2n_j5 = [a_j5[k]["Th230_n2n"] * 1e3 for k in keys_a]
        n2n_e8 = [a_e8[k]["Th230_n2n"] * 1e3 for k in keys_a]
        imp_j5 = [a_j5[k]["n3n_to_n2n_th230_ratio"] * 100.0 for k in keys_a]
        xb = np.arange(2); wb = 0.24
        ax2.bar(xb - wb / 2, n2n_j5, width=wb, color="#1f77b4", label=r"$^{230}$Th(n,2n)$^{229}$Th (JENDL-5)")
        ax2.bar(xb + wb / 2, n2n_e8, width=wb, color="#6baed6", label=r"$^{230}$Th(n,2n)$^{229}$Th (ENDF/B-VIII.0)")
        ax2.set_xticks(xb); ax2.set_xticklabels(xlabels_a, fontsize=7.5)
        ax2.set_ylabel(r"$^{230}$Th(n,2n) Yield [$10^{-3}$ per src n]", color="#1f77b4")
        ax2.set_ylim(0, 22.0)
        for xi, vj, ve in zip(xb, n2n_j5, n2n_e8):
            ax2.text(xi - wb / 2, vj + 0.35, f"{vj:.2f}", ha="center", va="bottom", fontsize=7.0, color="#1f77b4", fontweight="bold")
            ax2.text(xi + wb / 2, ve + 0.35, f"{ve:.2f}", ha="center", va="bottom", fontsize=7.0, color="#3182bd", fontweight="bold")
        ax2r = ax2.twinx()
        ax2r.plot(xb, imp_j5, color="#d62728", marker="s", lw=2.2, ms=6.5, label=r"$^{228}$Th/$^{229}$Th (n,3n)/(n,2n) [%]")
        for xi, vi in zip(xb, imp_j5):
            dy_r = 1.6 if xi == 0 else 1.2
            ax2r.text(xi + 0.08, vi + dy_r, f"{vi:.1f}%", ha="left", va="bottom", fontsize=7.6, color="#d62728", fontweight="bold")
        ax2r.set_ylabel(r"Impurity Ratio $^{230}$Th(n,3n)/(n,2n) [%]", color="#d62728")
        ax2r.set_ylim(0, 34)
        clean_x = imp_j5[0] / imp_j5[1]
        ax2.set_title(rf"(b) 8-Band Relativistic $^{{230}}$Th ({clean_x:.2f}× Cleaner Bwd)")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.4, loc="upper right")

        # (c) 3.15x Ra-226(n,3n) -> Tl-208+Bi-212 OpenMC ICRP-116 AP Pb shielding UQ
        pb_rows = lm["extension_2c_ra226_n3n_tl208_pb_shielding_uq"]["pb_shielding_curves_1m"]
        pb_cm = [r["pb_cm"] for r in pb_rows]
        d_bi = [r["bi214_secular_mSv_h"] for r in pb_rows]
        d_tl_j5 = [r["tl208_jendl5_1_67b_mSv_h"] for r in pb_rows]
        d_tl_exp = [r["tl208_exp_0_53b_mSv_h"] for r in pb_rows]
        ax3.semilogy(pb_cm, d_bi, "k-o", lw=1.9, ms=4.5, label=r"100 g $^{226}$Ra Secular ($^{214}$Bi)")
        ax3.semilogy(pb_cm, d_tl_j5, color="#d62728", marker="^", lw=2.0, ms=5, label=r"$^{208}$Tl+$^{212}$Bi (JENDL-5: 1.67 b)")
        ax3.semilogy(pb_cm, d_tl_exp, color="#1f77b4", marker="v", ls="--", lw=1.8, ms=5, label=r"$^{208}$Tl+$^{212}$Bi (O'Connor '60: 0.53 b)")
        ax3.fill_between(pb_cm, d_tl_exp, d_tl_j5, color="#d62728", alpha=0.16, label=r"3.15× UQ (ICRP-116 AP)")
        ax3.axhline(1.0e-2, color="#2ca02c", ls=":", lw=1.2, label=r"10 $\mu$Sv/h Hot-Cell Limit")
        ax3.set_xlabel("Lead Shielding Thickness [cm]")
        ax3.set_ylabel("Effective Dose Rate at 1 m [mSv/h]")
        ax3.set_title(r"(c) $^{226}$Ra(n,3n)$\to^{208}$Tl Pb UQ (ICRP-116 AP)")
        ax3.set_ylim(2e-5, 1e3)
        ax3.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.2, loc="upper right")

        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(OUT_DIR / f"fig4_landmark_rtns2_th230_pb_uq.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 5 (Centerpiece): Universal 10^12 -> 10^20 n/s 14-MeV Transmutation Phase Diagram
    #                      + Complete 5-Pathway Clinical Ac-225/Th-229 Master Matrix
    # ------------------------------------------------------------------
    mm_path = Path(__file__).resolve().parent / "mirror_vns_closed_and_master_matrix.json"
    if mm_path.exists():
        mm = json.loads(mm_path.read_text())
        m0d = mm["closed_0d_mirror_vns_plasma"]
        m3d_j5 = mm["coupled_8duct_medical_openmc"]["coupled_8duct_results"]["JENDL-5.0"]
        fr = mm["universal_master_matrix"]["universal_14mev_target_frontier"]
        p5 = mm["universal_master_matrix"]["five_pathway_clinical_master_matrix"]
        m_param = mm["universal_master_matrix"]["mirror_vns_parametric_economics"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.3), gridspec_kw={"width_ratios": [1.16, 1.04]})

        # (a) Universal 10^12 -> 10^20 n/s 4-Class Target Frontier
        cls_style = {
            "Solid Metal-Tritide": ("#1f77b4", "o", 72),
            "Solid Salt-Hydride": ("#d62728", "s", 78),
            "Windowless Gas Target": ("#ff7f0e", "^", 85),
            "Sub-Breakeven Plasma VNS": ("#2ca02c", "D", 105),
            "Power Plant Blanket": ("#7f3c8d", "*", 175),
        }
        # Horizontal application threshold bands
        ax1.axhspan(2e13, 2e14, color="#d62728", alpha=0.06)
        ax1.text(1.5e3, 7.0e13, "Direct $^{226}$Ra Zone\n(79× < Cyclotron)",
                 fontsize=6.7, color="#a50f15", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#fcae91", alpha=0.92))

        th229_yr = m3d_j5["th229_built_ci_per_yr_85cf"]
        ac225_yr = m3d_j5["permanent_ac225_capacity_added_ci_yr_per_yr"]
        ax1.axhspan(4e17, 2.5e18, color="#2ca02c", alpha=0.08)
        ax1.text(2.5, 1.05e18,
                 f"Sovereign $^{{230}}$Th$\\to^{{229}}$Th Cow Factory\n({th229_yr:.2f} Ci/yr $^{{229}}$Th = +{ac225_yr:.1f} Ci/yr $^{{225}}$Ac/yr)",
                 fontsize=6.9, color="#1b7837", fontweight="bold", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#a1d99b", alpha=0.92))

        ax1.axhspan(1e20, 1e21, color="#7f3c8d", alpha=0.07)
        ax1.text(2.5, 3.3e20, "GW Bulk Transmutation / Chrysopoeia\n($>10^{20}$ n/s, $Q_{\\mathrm{eng}}>1$ Required)",
                 fontsize=6.8, color="#54278f", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbc9e2", alpha=0.92))

        # Reference 5e11 n/s/kW solid-target ceiling line & plasma Q_beam line
        p_ref = np.geomspace(1.0, 3e6, 100)
        n_per_kw_vns = m0d["neutron_rate_n_s"] / (m0d["p_nbi_mw"] * 1e3)
        q_beam_vns = m0d["q_beam_gross_net_of_shine"]
        ax1.loglog(p_ref, 5e11 * p_ref, color="#888888", ls=":", lw=1.0, alpha=0.75,
                   label=r"Thick Solid D–T ($\sim 5\times10^{11}$ n/s/kW)")
        ax1.loglog(p_ref, n_per_kw_vns * p_ref, color="#2ca02c", ls="--", lw=1.0, alpha=0.6,
                   label=rf"Hot-Ion Plasma VNS ($Q_{{\mathrm{{beam}}}}={q_beam_vns:.3f}$)")

        seen_cls = set()
        # Custom label offsets (dx_factor, dy_factor, ha, va) with zero text/leader collisions
        offsets = [
            (1.45, 0.85, "left", "center"),     # IPR 2 kW
            (0.60, 0.25, "right", "center"),    # RTNS-II 60 kW
            (0.42, 0.95, "right", "center"),    # LiT 44.5 kW
            (1.40, 0.36, "left", "center"),     # ScT2 50 kW
            (1.45, 0.40, "left", "center"),     # ScT2 172 kW
            (0.45, 7.50, "right", "center"),    # Gas Jet 30 kW
            (1.30, 5.20, "left", "center"),     # Gas Jet 60 kW
            (0.50, 0.24, "center", "top"),      # 20 T Mirror VNS (leader terminates cleanly above box!)
            (0.45, 0.38, "right", "center"),    # GW Tokamak
        ]
        short_lbls = [
            "IPR TiT (2 kW)",
            "RTNS-II TiT (60 kW)\n[Exp. 80–100 h]",
            "LiT/Mo-TZM (44.5 kW)\n[Li vapor & 369°C]",
            "ScT₂/Cu (50 kW)",
            "ScT₂/Cu (172 kW)\n[350 MPa wall]",
            "Supersonic T₂ Jet\n(30 kW, 105 MCi T₂)",
            "Supersonic T₂ Jet\n(60 kW, 279 MCi T₂)",
            f"20 T HTS Mirror VNS\n(50 MW NBI, β={m0d['beta_tot']:.2f},\nTBR={m3d_j5['tbr_coupled_8duct']:.2f}, {m0d['p_fus_mw']:.2f} MW fus)",
            "GW Tokamak\n(350 MW heat / 1.5 GW fus)",
        ]
        for row, (fx, fy, ha_s, va_s), slbl in zip(fr, offsets, short_lbls):
            col, mk, sz = cls_style[row["class"]]
            lbl = row["class"] if row["class"] not in seen_cls else None
            seen_cls.add(row["class"])
            ax1.scatter(row["power_kw"], row["yield_n_s"], c=col, marker=mk, s=sz,
                        edgecolors="#111111", linewidths=0.7, zorder=5, label=lbl)
            ax1.annotate(
                slbl,
                xy=(row["power_kw"], row["yield_n_s"]),
                xytext=(row["power_kw"] * fx, row["yield_n_s"] * fy),
                fontsize=6.4, color="#111111", ha=ha_s, va=va_s,
                fontweight="bold" if row["class"] == "Sub-Breakeven Plasma VNS" else "normal",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7, alpha=0.8),
            )
        ax1.set_xlim(1.0, 2e6)
        ax1.set_ylim(5e11, 2e21)
        ax1.set_xlabel("Beam / Plasma Heating Power [kW]")
        ax1.set_ylabel("Continuous 14-MeV D–T Neutron Rate [n/s]")
        ax1.set_title(r"(a) Universal $10^{12}\to10^{20}$ n/s 14-MeV Target Frontier")
        ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.3, loc="lower right", ncol=1)

        # (b) Complete 5-Pathway Clinical Ac-225 / Th-229 Master Matrix (Honest FOAK & NOAK Envelope)
        c_noak = m_param["noak_optimistic_300m_50pct_nbi_12pct_wacc"]["cogs_levelized_cow_usd_per_mci"]
        c_foak_12 = m_param["foak_central_800m_35pct_nbi_12pct_wacc"]["cogs_levelized_cow_usd_per_mci"]
        c_foak_sov = m_param["foak_sovereign_10yr_th228_hold_6pct_wacc"]["cogs_levelized_cow_usd_per_mci"]
        p_labels = [
            "1. Proton Cyclotron\n(Ra-226(p,2n), 1 g Ra)",
            "2. 40 MeV e-Linac / PanTera\n(Ra-226(γ,n), 10 g Ra)",
            "3. Proton Spallation\n(Th-232(p,x), 0 g Ra)",
            "4. HFIR/SM-3 Reactor\n(Ra-226→Th-229, 5 g Ra)",
            "5a-i. Solid D–T LiT\n(44.5 kW on 100 g Ra)",
            "5a-ii. Solid D–T ScT₂/Cu\n(172 kW, 770 swaps/yr)",
            "5b. 20 T HTS Mirror VNS\n(FOAK USD 800M, 12% WACC)",
            "5b. 20 T HTS Mirror VNS\n(FOAK 6% Sov., 10-yr hold)",
            "5b. 20 T HTS Mirror VNS\n(NOAK USD 300M, 12% WACC)",
        ]
        cogs_vals = [
            p5[0]["cogs_usd_per_mci"],
            p5[1]["cogs_usd_per_mci"],
            p5[2]["cogs_usd_per_mci"],
            p5[3]["cogs_usd_per_mci"],
            p5[4]["cogs_usd_per_mci"],
            p5[5]["cogs_usd_per_mci"],
            c_foak_12,
            c_foak_sov,
            c_noak,
        ]
        notes_p = [
            "12 g Ra/100Ci | 0.001% Ac-227 [Best Direct]",
            "167 g Ra/100Ci | 0.0005% Ac-227",
            "0 g Ra | 0.20% Ac-227 (waiver/ISOL)",
            "143 g Ra | <0.0001% (scarce reactor)",
            "928 g Ra | 79× < cyclotron; USD 1,950 real.",
            "373 g Ra | 32× < cyclotron; USD 1,125 real.",
            "0 g ext. Ra | 35% NBI, ex-Thorex (USD 3,286 10-yr)",
            "0 g ext. Ra | 25-yr sov. VNS, ex-Thorex",
            "0 g ext. Ra | NOAK 30-yr cow (USD 129 undisc.)",
        ]
        cols_p = ["#1f77b4", "#6baed6", "#ff7f0e", "#9467bd", "#d62728", "#ef8a62", "#a1d99b", "#41ab5d", "#1b7837"]
        yp = np.arange(len(p_labels))
        ax2.barh(yp, cogs_vals, height=0.62, color=cols_p, edgecolor="#222222", linewidth=0.7)
        for yi, cv, nt in zip(yp, cogs_vals, notes_p):
            ax2.text(cv + 45, yi, f"${cv:,.0f}/mCi  ({nt})", va="center", ha="left",
                     fontsize=6.3, fontweight="bold" if yi >= 6 or yi == 0 else "normal")
        ax2.set_yticks(yp)
        ax2.set_yticklabels(p_labels, fontsize=6.8)
        ax2.invert_yaxis()
        ax2.set_xlim(0, 4850)
        ax2.set_xlabel("Standardized Levelized Clinical $^{225}$Ac COGS [USD / mCi]")
        ax2.set_title("(b) Complete 5-Pathway Clinical $^{225}$Ac / $^{229}$Th Master Matrix")

        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(OUT_DIR / f"fig5_universal_dt_transmutation_phase_diagram.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Generated 5 white-bg PNG+PDF figures (fig1..fig5) in", OUT_DIR)
    elif lm_path.exists():
        print("Generated 4 white-bg PNG+PDF figures (fig1..fig4) in", OUT_DIR)
    else:
        print("Generated 3 white-bg PNG+PDF figures (fig1..fig3) in", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
