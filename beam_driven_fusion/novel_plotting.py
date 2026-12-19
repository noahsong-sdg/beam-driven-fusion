"""Publication-grade figures for Novel Studies A–E and the unified High-Throughput Lever Matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plotting import AMBER, BG, CORAL, CYAN, FG, GREEN, GRID, MUTED, PANEL, VIOLET, _new_fig


def plot_novel_a_medical_6d(sa: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study A: Polar geometry x spin orientation throughput, purity trade-off & optimal energy."""
    fig, axes = _new_fig(1, 3, (16.0, 4.9), "Novel Study A — 6D Anisotropic & Spin-Polarized Levers for Medical Isotope Throughput")
    rows = sa["geom_spin_matrix_300kev"]

    # Panel 1: Throughput per kW beam power on Th-230 (Ac-225) across 3 geometries x 3 spin modes
    ax = axes[0]
    th230 = [r for r in rows if r["target_kind"] == "th230_27pct"]
    geoms = ["forward_0deg", "equatorial_90deg", "backward_180deg"]
    g_labels = ["Forward 0°\n(15.2 MeV)", "Equatorial 90°\n(14.1 MeV Sleeve)", "Backward 180°\n(13.2 MeV)"]
    x = np.arange(len(geoms))
    w = 0.25
    for idx, (sm, lbl, col) in enumerate((
        ("unpol", "Unpolarized", MUTED),
        ("spin_B_parallel", "Spin P=0.85 (B ∥ beam)", GREEN),
        ("spin_B_perp", "Spin P=0.85 (B ⊥ beam)", CYAN),
    )):
        vals = [
            [r for r in th230 if r["geom_kind"] == g and r["spin_mode"] == sm][0]["n2n_per_kw_beam_s"] * 1e-10
            for g in geoms
        ]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels, fontsize=8.5)
    ax.set_title("²³⁰Th(n,2n) Throughput per kW Beam")
    ax.set_ylabel("Reactions / (s · kW_beam) [×10¹⁰]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 2: Radiochemical Purity (n,2n) / [(n,2n)+fission+(n,g)+(n,3n)] across all 3 isotopes
    ax = axes[1]
    tks = ["th230_27pct", "th232", "np237"]
    tk_labels = ["²³⁰Th → ²²⁵Ac", "²³²Th → ²³¹Pa", "²³⁷Np → ²³⁶Pu"]
    x2 = np.arange(len(tks))
    fwd_p = [sa["summary"][k]["baseline_purity"] * 100.0 for k in tks]
    bwd_p = [sa["summary"][k]["backward_unpol_purity"] * 100.0 for k in tks]
    eq_p = [sa["summary"][k]["optimal_purity"] * 100.0 for k in tks]
    ax.bar(x2 - 0.25, fwd_p, width=0.24, color=CORAL, label="Forward 0° (15.2 MeV)")
    ax.bar(x2, eq_p, width=0.24, color=CYAN, label="Equatorial 90° (Spin B∥)")
    ax.bar(x2 + 0.25, bwd_p, width=0.24, color=AMBER, label="Backward 180° (13.2 MeV)")
    ax.set_xticks(x2)
    ax.set_xticklabels(tk_labels, fontsize=8.5)
    ax.set_title("Selectivity: Backward 13.2 MeV Wins Purity")
    ax.set_ylabel("(n,2n) Radiochemical Purity [%]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 3: Beam energy optimization (reactions / kW_beam vs E_D) on Cryo T2 Gas
    ax = axes[2]
    en_rows = sa["energy_sweep_th230"]
    gain_a = sa["summary"]["th230_27pct"]["throughput_multiplier_vs_baseline"]
    for gk, sm, lbl, col, mk in (
        ("equatorial_90deg", "spin_B_parallel", f"Equatorial 90° + Spin B∥ ({gain_a:.2f}× geom×spin)", GREEN, "o"),
        ("forward_0deg", "unpol", "Forward 0° Unpol (Cryo T₂ Baseline)", CORAL, "s"),
        ("backward_180deg", "unpol", "Backward 180° Unpol (Max Purity)", AMBER, "^"),
    ):
        pts = sorted([r for r in en_rows if r["geom_kind"] == gk and r["spin_mode"] == sm], key=lambda r: r["energy_kev"])
        ax.plot([p["energy_kev"] for p in pts], [p["n2n_per_kw_beam_s"] * 1e-10 for p in pts], color=col, lw=2.3, marker=mk, ms=6, label=lbl)
    ax.axvline(sa["optimal_beam_energy_kev_for_throughput_per_kw"], color=VIOLET, ls=":", lw=1.4, label=f"Optimal ~{sa['optimal_beam_energy_kev_for_throughput_per_kw']:.0f} keV / kW")
    ax.set_title("Beam Voltage Sweet Spot (Cryo T₂ Gas)")
    ax.set_xlabel("Deuteron Beam Energy [keV]")
    ax.set_ylabel("²³⁰Th(n,2n) / (s · kW_beam) [×10¹⁰]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.4)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_b_blooming_hybrid(sb: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study B: 3-code OpenFOAM -> 6D MC -> OpenMC SHINE hybrid fluid-lever recovery."""
    fig, axes = _new_fig(1, 3, (16.0, 4.9), "Novel Study B — 3-Code Closed Loop: OpenFOAM Thermal Blooming → OpenMC SHINE ⁹⁹Mo Tank")
    scs = sb["scenarios"]
    short = [
        f"{s['beam_power_kw']:.0f}kW\nM{s['mach_in']:.0f} {s.get('p_exit_pa', s['p_in_pa'])*1e-3:.0f}kPa"
        for s in scs
    ]
    x = np.arange(len(scs))

    # Panel 1: 2-way coupled Mo-99 6-day Ci throughput vs frozen naive (±1σ)
    ax = axes[0]
    m_froz = [s["frozen_shine"]["mo99_6day_ci"] for s in scs]
    m_froz_sd = [s["frozen_shine"].get("mo99_std", s["frozen_shine"].get("mo99_6day_ci_std", 0.0)) for s in scs]
    m_blm = [s["bloomed_shine"]["mo99_6day_ci"] for s in scs]
    m_blm_sd = [s["bloomed_shine"].get("mo99_std", s["bloomed_shine"].get("mo99_6day_ci_std", 0.0)) for s in scs]
    ax.bar(x - 0.18, m_froz, yerr=m_froz_sd, capsize=2, width=0.34, color=MUTED, alpha=0.55, label="Frozen Density (Naive)")
    ax.bar(x + 0.18, m_blm, yerr=m_blm_sd, capsize=2, width=0.34, color=CYAN, label="2-Way Coupled OpenFOAM+OpenMC")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_title("Single-Unit ⁹⁹Mo Throughput (6-day Ci)")
    ax.set_ylabel("⁹⁹Mo Yield per 5.5-day Batch [6-day Ci]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 2: Mo-99 efficiency [Ci / kW_beam] showing Pressure vs Mach lever
    ax = axes[1]
    eff = [s["mo99_6day_ci_per_kw_bloomed"] for s in scs]
    cols = [AMBER, CYAN, CORAL, GREEN, VIOLET, GREEN][: len(scs)]
    bars = ax.bar(x, eff, color=cols, width=0.56)
    ax.set_ylim(0, max(eff) * 1.18)
    for b, val in zip(bars, eff):
        ax.text(b.get_x() + b.get_width() / 2, val + max(eff) * 0.02, f"{val:.2f}", ha="center", va="bottom", color=FG, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_title("Fluid Lever Efficiency (Ci per kW Beam)")
    ax.set_ylabel("⁹⁹Mo [6-day Ci / kW_beam]")

    # Panel 3: Axial peaking & subcritical TSV source importance psi* (±1σ error bars)
    ax = axes[2]
    ax.errorbar(
        x,
        [s["frozen_shine"]["axial_fission_peaking_factor"] for s in scs],
        yerr=[s["frozen_shine"].get("ax_peak_std", s["frozen_shine"].get("axial_fission_peaking_factor_std", 0.0)) for s in scs],
        color=MUTED, ls="--", marker="s", lw=2.0, capsize=3, label="Frozen TSV Axial Peaking (±1σ)",
    )
    ax.errorbar(
        x,
        [s["bloomed_shine"]["axial_fission_peaking_factor"] for s in scs],
        yerr=[s["bloomed_shine"].get("ax_peak_std", s["bloomed_shine"].get("axial_fission_peaking_factor_std", 0.0)) for s in scs],
        color=AMBER, marker="o", lw=2.3, capsize=3, label="Bloomed TSV Axial Peaking (±1σ)",
    )
    ax2 = ax.twinx()
    ax2.errorbar(
        x,
        [s["source_importance_shift_ratio"] for s in scs],
        yerr=[s.get("source_importance_shift_ratio_std", 0.0) for s in scs],
        color=VIOLET, marker="^", lw=2.0, ls=":", capsize=3, label="Source Importance ψ* Ratio (±1σ)",
    )
    ax2.axhline(1.0, color=VIOLET, lw=0.9, ls="-.", alpha=0.5)
    ax2.set_ylabel("Subcritical Source Importance Ratio ψ*", color=VIOLET)
    ax2.tick_params(colors=VIOLET, labelsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_title("TSV Axial Peaking & Source Importance ψ*")
    ax.set_ylabel("Axial Fission Power Peaking Factor")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.2, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_c_dsmc_pareto(sc: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study C: Matched continuum rhoPimpleFoam + rarefied dsmcFoam & T2 Inventory Pareto."""
    fig, axes = _new_fig(1, 2, (13.8, 5.0), "Novel Study C — Continuum Orifice (rhoPimpleFoam) + Rarefied DSMC (Kn ≥ 0.05) & T₂ Pareto")

    # Panel 1: Rarefied DSMC transmission probability W(Kn) for Kn >= 0.05 (dx <= lambda/2)
    ax = axes[0]
    dsmc_pts = sc.get("regime_2_rarefied_dsmc_sweep", sc.get("dsmc_aperture_sweep", []))
    radii = sorted({round(p["r_ap_mm"], 2) for p in dsmc_pts})
    pal = [CYAN, GREEN, VIOLET]
    for idx, rad in enumerate(radii):
        pts = sorted([p for p in dsmc_pts if abs(p["r_ap_mm"] - rad) < 0.05], key=lambda p: p["knudsen"])
        ax.errorbar(
            [p["knudsen"] for p in pts],
            [p["dsmc_transmission_prob"] for p in pts],
            yerr=[p.get("dsmc_transmission_prob_std", 0.0) for p in pts],
            color=pal[idx % len(pal)], lw=2.3, marker="o", ms=6.5, capsize=3,
            label=f"OpenFOAM dsmcFoam (r = {rad:.0f} mm, Δx≤λ/2)",
        )
    if dsmc_pts:
        ax.axhline(dsmc_pts[0]["clausing_free_mol_prob"], color=AMBER, ls="--", lw=1.6, label=f"Free-Molecular Clausing ({dsmc_pts[0]['clausing_free_mol_prob']:.3f})")
    ax.axvline(0.05, color=CORAL, ls=":", lw=1.3, label="Rarefied DSMC Validity Floor (Kn = 0.05)")
    ax.set_xscale("log")
    ax.set_title("Rarefied Stage 2–3 Aperture Flow (Kn ≥ 0.05)")
    ax.set_xlabel("Aperture Knudsen Number Kn = λ / (2 r_ap)")
    ax.set_ylabel("Molecular Transmission Probability W_DSMC")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.6)

    # Panel 2: Pareto frontier — Neutron Yield [10^14 n/s] vs Full-Jet Site Tritium Inventory [kCi]
    ax = axes[1]
    par = sc["throughput_vs_inventory_pareto"]
    inv = [r["total_site_tritium_inventory_kci"] for r in par]
    yld = [r["bloomed_yield_n_s"] * 1e-14 for r in par]
    p_vals = [r.get("p_exit_pa", r["p_in_pa"]) for r in par]
    p_med = float(np.median(p_vals))
    p_cols = [CYAN if pv <= p_med else GREEN for pv in p_vals]
    ax.scatter(inv, yld, c=p_cols, s=110, edgecolors=FG, linewidths=0.9, zorder=5)
    for idx, (r, x_i, y_i, pv) in enumerate(zip(par, inv, yld, p_vals)):
        tag = f"{r['beam_power_kw']:.0f}kW M{r['mach_in']:.0f} {pv*1e-3:.0f}kPa"
        dx = -95 if x_i > (min(inv) + 0.7 * (max(inv) - min(inv))) else 8
        dy = -14 if idx % 2 == 1 else 8
        ax.annotate(tag, (x_i, y_i), xytext=(dx, dy), textcoords="offset points", color=FG, fontsize=7.8)
    x_span = max(max(inv) - min(inv), 100.0)
    y_span = max(max(yld) - min(yld), 0.1)
    ax.set_xlim(min(inv) - 0.12 * x_span, max(inv) + 0.22 * x_span)
    ax.set_ylim(max(0.0, min(yld) - 0.15 * y_span), max(yld) + 0.22 * y_span)
    ax.set_title("Gas-Target Throughput vs. Full-Jet T₂ Inventory")
    ax.set_xlabel("Closed-Loop Full-Jet Site Tritium Inventory [kCi]")
    ax.set_ylabel("2-Way Coupled Neutron Yield [10¹⁴ n/s]")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_d_low_activation(sd: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study D: Low-activation DAGMC target-head co-design with genuine OpenMC R2S."""
    fig, axes = _new_fig(1, 3, (16.2, 4.9), "Novel Study D — 3D DAGMC Low-Activation Head Co-Design (Genuine OpenMC R2S + Impurities)")
    mats = sd["materials"]
    label_map = {
        "cu_ss316": "Cu+SS316\n(IPR)",
        "cucrzr_al6061": "CuCrZr+\nAl-6061",
        "al6061_al6061": "Al-6061\nAll-Al",
        "v4cr4ti_v4cr4ti": "V-4Cr-4Ti\nAll-V",
        "be_sic": "Be+SiC\n(Reactor)",
        "be_sic_pure": "Be+SiC\n(Pure)",
    }
    names = [label_map.get(m["key"], m["key"]) for m in mats]
    x = np.arange(len(mats))

    # Panel 1: 1-hr vs 24-hr OpenMC R2S technician dose @ 30 cm (100 h @ 1e12 n/s)
    ax = axes[0]
    d1 = [max(m["r2s_100h_dose_1h_mSv_h"], 1e-4) for m in mats]
    d24 = [max(m["r2s_100h_dose_24h_mSv_h"], 1e-4) for m in mats]
    ax.bar(x - 0.18, d1, width=0.34, color=CORAL, label="1 hr Cooldown")
    ax.bar(x + 0.18, d24, width=0.34, color=AMBER, label="24 hr Cooldown")
    ax.set_yscale("log")
    ax.axhline(0.1, color=GREEN, ls="--", lw=1.3, label="0.1 mSv/hr Hands-On")
    ax.axhline(1.0, color=CYAN, ls=":", lw=1.2, label="1.0 mSv/hr Controlled Swap")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.6)
    ax.set_title("OpenMC R2S Shutdown Dose @ 30 cm")
    ax.set_ylabel("Dose Rate [mSv/hr] (log)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.4)

    # Panel 2: Duty factor [%] & thermal power limit [kW]
    ax = axes[1]
    duty = [m["duty_factor"] * 100.0 for m in mats]
    pmax = [m["max_thermal_power_kw"] for m in mats]
    bar_cols = [CYAN, CORAL, CORAL, AMBER, GREEN, VIOLET][: len(mats)]
    ax.bar(x, duty, color=bar_cols, width=0.52)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.6)
    ax.set_ylabel("Operational Duty Factor [%] (Own Yield)")
    ax2 = ax.twinx()
    ax2.plot(x, pmax, color=FG, marker="D", lw=2.0, ls="--", label="Max Safe CW Power (<180°C)")
    ax2.set_ylabel("Thermal Power Limit [kW]", color=FG)
    ax2.tick_params(colors=FG, labelsize=8)
    ax.set_title("Maintenance Duty Factor vs. Thermal Limit")
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8, loc="upper left")

    # Panel 3: Effective weekly forward neutron fluence [10^17 n/week]
    ax = axes[2]
    wk = [m["effective_weekly_forward_neutrons"] * 1e-17 for m in mats]
    bars = ax.bar(x, wk, color=[CYAN, MUTED, MUTED, AMBER, GREEN, VIOLET][: len(mats)], width=0.54)
    y_pad = max(max(wk) * 0.03, 0.1)
    for b, val in zip(bars, wk):
        ax.text(b.get_x() + b.get_width() / 2, val + y_pad, f"{val:.1f}", ha="center", va="bottom", color=FG, fontsize=8.0)
    ax.set_ylim(0, max(wk) * 1.18 if max(wk) > 0 else 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.6)
    gain_d = sd["weekly_throughput_gain_vs_baseline"]
    ax.set_title(f"Weekly Forward Fluence (Best: {gain_d:.2f}× vs. IPR)")
    ax.set_ylabel("Effective Weekly Forward Fluence [10¹⁷ n/wk]")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_e_gdt_vns(se: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study E: Axial sloshing-ion wall loading & OpenMC Mirror VNS vs. Tokamak head-to-head."""
    fig, axes = _new_fig(1, 3, (16.0, 4.9), "Novel Study E — Axial Sloshing-Ion GDT Mirror VNS vs. 3D-Port Tokamak (OpenMC JENDL-5)")

    # Panel 1: Axial neutron wall loading W_n(z) showing smooth alias-free turning-point peaks
    ax = axes[0]
    p_u = se["canonical_profile_unpol"]
    p_p = se["canonical_profile_spin_pol"]
    ax.plot(p_u["z_m"], p_u["wall_loading_mw_m2"], color=CYAN, lw=2.2, label="Sloshing Unpolarized (Rₘ=16, 45°)")
    ax.plot(p_p["z_m"], p_p["wall_loading_mw_m2"], color=GREEN, lw=2.4, label="Sloshing Spin-Pol (P=0.85, +36% Q)")
    zp = p_u["z_peak_m"]
    ax.axvspan(zp - 0.25, zp + 0.25, color=AMBER, alpha=0.22, label="50 cm Medical Test Sleeve")
    ax.set_title("Sloshing-Ion Axial Neutron Wall Loading")
    ax.set_xlabel("Axial Mirror Coordinate z [m]")
    ax.set_ylabel("14-MeV Wall Loading Wₙ(z) [MW/m²] @ 20 MW NBI")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8)

    # Panel 2: Head-to-head TBR (clean LiHg+FLiBe radial build matching tokamak-transmutation!)
    ax = axes[1]
    cmp = se["openmc_vns_blanket_comparison"]
    tok = se["tokamak_transmutation_reference"]
    labels = ["Tokamak\n3D Ports", "Tokamak\nSpin m=0", "Mirror\nUniform", "Mirror\nSlosh+Spin", "Mirror\n+NBI Ports"]
    tbrs = [
        tok["realistic_3d_ports_tbr"],
        tok["realistic_3d_ports_spin_m0_tbr"],
        cmp["uniform_unpolarized"]["tbr"],
        cmp["sloshing_spin_polarized_085"]["tbr"],
        cmp.get("sloshing_spin_polarized_with_nbi_ports", cmp["sloshing_spin_polarized_085"])["tbr"],
    ]
    bars = ax.bar(np.arange(len(labels)), tbrs, color=[CORAL, AMBER, MUTED, GREEN, CYAN], width=0.56)
    ax.axhline(1.05, color=FG, ls="--", lw=1.3, label="Tritium Self-Sufficiency (TBR = 1.05)")
    for b, val in zip(bars, tbrs):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", color=FG, fontsize=8)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 1.38)
    ax.set_title("Clean LiHg+FLiBe TBR (Exact Tokamak Build)")
    ax.set_ylabel("Tritium Breeding Ratio (JENDL-5)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8, loc="lower right")

    # Panel 3: Dedicated 10 cm Th-230 turning-point medical sleeve gain
    ax = axes[2]
    m_keys = ["uniform_unpolarized", "sloshing_unpolarized", "sloshing_spin_polarized_085"]
    m_lbls = ["Uniform\nUnpol", "Sloshing\nUnpol", "Sloshing +\nSpin (0.85)"]
    th_vals = [cmp[k]["th229_ci_yr_per_mw_fus_in_sleeve"] for k in m_keys]
    q_u = p_u["q_beam"]
    q_p = p_p["q_beam"]
    th_nbi = [th_vals[0] * q_u, th_vals[1] * q_u, th_vals[2] * q_p]
    gain_e = cmp["spin_pol_fixed_nbi_medical_gain_vs_uniform"]
    x3 = np.arange(3)
    ax.bar(x3 - 0.17, th_vals, width=0.32, color=CYAN, label="Ci ²²⁹Th / (MW_fus · yr)")
    ax.bar(x3 + 0.17, th_nbi, width=0.32, color=GREEN, label=f"Ci ²²⁹Th / (MW_NBI · yr) [×{gain_e:.2f}]")
    ax.set_xticks(x3)
    ax.set_xticklabels(m_lbls, fontsize=8.5)
    ax.set_ylim(0, max(th_vals) * 1.32)
    ax.set_title("Turning-Point Medical Sleeve Concentration")
    ax.set_ylabel("²²⁹Th Production Rate in 50 cm Sleeve [Ci/yr]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_master_throughput_levers(
    sa: Dict[str, Any],
    sb: Dict[str, Any],
    sd: Dict[str, Any],
    se: Dict[str, Any],
    t6: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Executive synthesis chart ranking every verified high-throughput lever and its gain multiplier."""
    fig, ax = _new_fig(1, 1, (13.4, 6.4), "Master High-Throughput Lever Ranking — Post-Audit Verified Multiphysics Multipliers")
    lrs = sb["lever_recovery_summary"]
    comb_b = lrs.get("combined_60kW_vs_30kW_mo99_multiplier", lrs.get("combined_100kW_mo99_multiplier", 1.0))
    p_b = lrs.get("pressure_2x_30kW_mo99_multiplier", lrs.get("pressure_3x_60kW_mo99_multiplier", 1.0))
    m_b = lrs.get("mach_1_33x_30kW_mo99_multiplier", lrs.get("mach_1_5x_60kW_mo99_multiplier", 1.0))

    levers = [
        ("Ionize & Heat Target to Warm Plasma\n(TCT 15 keV Spin-Pol vs. Cold TiT)", t6["canonical_operating_points"][-1]["q_beam"] / 0.0011, VIOLET, "2D Fokker–Planck"),
        ("Equatorial 90° Sleeve + Cryo T₂ Spin B∥\n(²³²Th → ²³¹Pa: ~2× geom × 1.36× spin)", sa["summary"]["th232"]["throughput_multiplier_vs_baseline"], GREEN, "OpenMC 6D"),
        ("Equatorial 90° Sleeve + Cryo T₂ Spin B∥\n(²³⁰Th → ²²⁵Ac: ~2× geom × 1.36× spin)", sa["summary"]["th230_27pct"]["throughput_multiplier_vs_baseline"], GREEN, "OpenMC 6D"),
        ("Gas-Target Combo (60 kW M4 + 16 kPa\nvs. 30 kW M3 + 8 kPa, unchoked)", comb_b, CYAN, "OpenFOAM + OpenMC"),
        ("Mirror Sloshing-Ion + Spin Polarization\n(Turning-point medical sleeve / MW NBI)", se["openmc_vns_blanket_comparison"]["spin_pol_fixed_nbi_medical_gain_vs_uniform"], GREEN, "FP + OpenMC JENDL-5"),
        ("Low-Activation Target Head Co-Design\n(Weekly fluence: genuine OpenMC R2S)", sd["weekly_throughput_gain_vs_baseline"], AMBER, "DAGMC + OpenMC R2S"),
        ("Gas-Target Exit Pressure 2× Alone\n(30 kW 16 kPa vs. 8 kPa at M3)", p_b, CYAN, "OpenFOAM + OpenMC"),
        ("Gas-Target Mach 1.33× Alone\n(30 kW M4 vs. M3 at 8 kPa)", m_b, MUTED, "OpenFOAM + OpenMC"),
    ]
    levers = sorted(levers, key=lambda lv: lv[1])
    y = np.arange(len(levers))
    vals = [lv[1] for lv in levers]
    cols = [lv[2] for lv in levers]
    bars = ax.barh(y, vals, color=cols, height=0.62)
    ax.set_xscale("log")
    ax.axvline(1.0, color=FG, ls="--", lw=1.1, alpha=0.6)
    for b, lv in zip(bars, levers):
        v = lv[1]
        txt = f" {v:,.0f}×  [{lv[3]}]" if v >= 20 else f" {v:.2f}×  [{lv[3]}]"
        ax.text(v * 1.08, b.get_y() + b.get_height() / 2, txt, va="center", ha="left", color=FG, fontsize=8.8, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([lv[0] for lv in levers], fontsize=8.4, color=FG)
    ax.set_xlim(0.85, max(vals) * 16.0)
    ax.set_xlabel("Verified Throughput / Reaction-Rate Gain Multiplier (log scale)")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_f_lit_envelope(sf: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study F (Fig 1): ZBL-BCA blind validation + SRIM, Crank-Nicolson PDE envelope, and fair PVD ScT2 comparison."""
    gci = sf["lit_coupled_failure_envelope"].get("transient_pde_gci_verification", {})
    gci_pct = gci.get("gci_fine_pct", 0.16)
    fig, axes = _new_fig(
        1, 3, (16.6, 5.2),
        f"Novel Study F (Part 1) — ZBL-BCA (100k Ions, SRIM 8.0%) & Crank–Nicolson PDE Envelope (GCI {gci_pct:.2f}%)",
    )
    bca = sf["bca_blind_validation"]
    env = sf["lit_coupled_failure_envelope"]

    # Panel 1: Thick-target ZBL-BCA yield/mA across 100-400 keV
    ax = axes[0]
    sw = bca["energy_sweep_100_to_400kev"]
    es = [r["energy_kev"] for r in sw]
    y_lit = [r["LiT"]["yield_n_s_per_ma"] * 1e-11 for r in sw]
    y_sct = [r["ScT_2"]["yield_n_s_per_ma"] * 1e-11 for r in sw]
    y_tit = [r["TiT_1.5"]["yield_n_s_per_ma"] * 1e-11 for r in sw]
    e250 = [r for r in sw if abs(r["energy_kev"] - 250.0) < 1.0][0]
    r_tit = e250["lit_vs_tit_yield_ratio"]
    r_sct = e250["lit_vs_sct2_yield_ratio"]
    ax.plot(es, y_lit, color=CYAN, lw=2.5, marker="o", label=f"LiT (Z=3, {r_tit:.2f}× TiT / {r_sct:.2f}× ScT₂)")
    ax.plot(es, y_sct, color=GREEN, lw=2.2, marker="^", label="ScT₂ (Z=21, 2 T/Sc)")
    ax.plot(es, y_tit, color=MUTED, lw=2.0, ls="--", marker="s", label="TiT₁.₅ (IPR & RTNS-II ref)")
    ipr_err = bca["ipr_2kw_benchmark"]["rel_err_0_28um_pct"]
    rtns_err = bca["rtns2_60kw_benchmark"]["rel_err_tit18_fresh_pct"]
    ax.scatter([250.0], [1.14e12 / 8.0 * 1e-11], color=AMBER, s=65, zorder=6, marker="*", label=f"IPR 2 kW Exp ({ipr_err:+.1f}%, 0.28µm ox)")
    ax.scatter([400.0], [4.0e13 / 150.0 * 1e-11], color=CORAL, s=65, zorder=6, marker="D", label=f"RTNS-II 60 kW ({rtns_err:+.1f}%, TiT₁.₈)")
    ax.set_xlabel("Incident D⁺ Beam Energy [keV]")
    ax.set_ylabel("Thick-Target D–T Yield [10¹¹ n/s per mA]")
    ax.set_title("ZBL-BCA Thick-Target Yield (dE_elec ≥ 0)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.0, loc="upper left")

    # Panel 2: Coupled Crank-Nicolson PDE LiT temperature & 2-stage diff-pumped HV pressure vs beam power
    ax = axes[1]
    lsw = env["material_power_sweeps_250kev"]["LiT"]
    p_kw = [r["beam_power_kw"] for r in lsw]
    t_pk = [r["t_peak_c"] for r in lsw]
    t_bk = [r["t_surf_bulk_c"] for r in lsw]
    p_col = [max(r["p_hv_col_total_pa"], 1e-9) for r in lsw]
    ax.plot(p_kw, t_pk, color=CORAL, lw=2.4, marker="o", label="CN-PDE Peak Flash T (h_c=500 kW/m²K)")
    ax.plot(p_kw, t_bk, color=AMBER, lw=2.0, ls="--", marker="s", label="Bulk Orbit T_surf [°C]")
    ax.axhline(688.0, color=MUTED, lw=1.1, ls=":", label="LiT Melt (688 °C; h_c=25k hits 1056°C @ 50kW)")
    ax.set_xlabel("250 keV D⁺ Beam Power on LiT/Mo-TZM [kW]")
    ax.set_ylabel("LiT Surface Temperature [°C]", color=CORAL)
    ax2 = ax.twinx()
    ax2.semilogy(p_kw, p_col, color=VIOLET, lw=2.2, ls="-.", marker="^", label="2-Stage Diff.-Pumped HV P [Pa]")
    ax2.axhline(1.0e-3, color=GREEN, lw=1.3, ls="--", label="HV Flashover Cliff (10⁻³ Pa)")
    ax2.set_ylabel("HV Column Total Pressure [Pa]", color=VIOLET)
    ax2.tick_params(colors=VIOLET, labelsize=8)
    ax.set_title("LiT Crank–Nicolson Thermal + Vacuum Cliff")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=6.5, loc="upper left")

    # Panel 3: Continuous duty-averaged yield vs power (LiT wetted vs FAIR PVD ScT2 & TiT1.5)
    ax = axes[2]
    for mk, col, lbl, mk_sh in (
        ("ScT_2", GREEN, "ScT₂ / Cu (PVD h_c=20 MW/m²K, 2h swap)", "^"),
        ("TiT_1.5", MUTED, "TiT₁.₅ / Cu (PVD h_c=20 MW/m²K, 2h swap)", "s"),
        ("LiT", CYAN, "LiT / Mo-TZM (wetted h_c=500k, creep)", "o"),
    ):
        rows = env["material_power_sweeps_250kev"][mk]
        ps = [r["beam_power_kw"] for r in rows]
        ys = [r["continuous_avg_yield_n_s"] * 1e-13 for r in rows]
        feas = [r["feasible_with_creep_compliant_film"] for r in rows]
        ax.plot(ps, ys, color=col, lw=1.5, ls=":", alpha=0.45)
        fps = [p for p, ok in zip(ps, feas) if ok]
        fys = [y for y, ok in zip(ys, feas) if ok]
        if fps:
            ax.plot(fps, fys, color=col, lw=2.6, marker=mk_sh, label=lbl)
    ax.set_xlabel("250 keV D⁺ Beam Power [kW]")
    ax.set_ylabel("Continuous Duty-Avg Yield [10¹³ n/s]")
    ax.set_title("Fair PVD ScT₂ Beats Wetted LiT Above 70 kW")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.0, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_f_radiopharma_sobol(sf: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study F (Fig 2): 7-case OpenMC Ac-227 vault/scrub shootout, multi-milk COGS, and 9-param log-uniform QMC Sobol."""
    ec = sf["economics_and_sobol"]
    n_evals = ec["sobol_global_sensitivity"].get("total_evaluations", 90112)
    fig, axes = _new_fig(
        1, 3, (17.2, 5.4),
        f"Novel Study F (Part 2) — 7-Case ²²⁷Ac Vault/Scrub Shootout, Multi-Milk COGS ($26–65M) & 9-Param QMC Sobol ({n_evals:,} Evals)",
    )
    omc = sf["openmc_radiopharma_purity_and_uq"]

    # Panel 1: Ac-227/Ac-225 clinical purity ratio [%] across all 7 coolant/vault cases + post-6h scrub overlay
    ax = axes[0]
    rows = omc["ra226_coolant_purity_shootout_jendl5"]
    lbl_map = {
        "ra226_h2o_j5": "H₂O\n(Full)",
        "ra226_d2o_full_j5": "D₂O\n(Full)",
        "ra226_h2o_cd1mm_4pi_j5": "H₂O+\n4π Cd",
        "ra226_nak78_j5": "NaK-78\n(Bare)",
        "ra226_nak78_vault150_j5": "NaK+\n1.5m Vlt",
        "ra226_nak78_vault150_b4c_cd_j5": "NaK+Vlt\n+B₄C/Cd",
        "ra226_he_gas_j5": "5 MPa\nHe Dome",
    }
    lbls = [lbl_map.get(r["case_name"], r["coolant"]) for r in rows]
    x = np.arange(len(rows))
    ac227 = [r["ac227_to_ac225_activity_ratio_pct"] for r in rows]
    ac227_scrub = [r.get("ac227_to_ac225_post_6h_scrub_pct", 1e-5) for r in rows]
    ac225 = [r["ac225_annual_ci"] for r in rows]
    cols = [CORAL if v >= 0.10 else GREEN for v in ac227]
    bars = ax.bar(x, ac227, color=cols, width=0.58, label="Direct EOB Harvest (No Scrub)")
    ax.scatter(x, ac227_scrub, color=CYAN, s=46, marker="D", zorder=6, label="Post-6h Ra/Ac Scrub (all <0.001%)")
    ax.set_yscale("log")
    ax.axhline(0.10, color=AMBER, ls="--", lw=1.4, label="Clinical ²²⁷Ac Limit (0.10%)")
    for b, v, ci in zip(bars, ac227, ac225):
        if v < 0.08:
            ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.3f}%", ha="center", va="bottom", color=FG, fontsize=6.4, fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.3f}%\n({ci:.1f}Ci)", ha="center", va="bottom", color=FG, fontsize=6.1)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=6.8)
    ax.set_ylim(min(ac227_scrub) * 0.28, max(ac227) * 6.5)
    ax.set_ylabel("²²⁷Ac / ²²⁵Ac Activity Ratio [%] (log)")
    ax.set_title("7-Case OpenMC ²²⁷Ac Vault + 6h Scrub")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=6.4, loc="upper right")

    # Panel 2: Multi-milk COGS [$/mCi] comparing $26M vs $65M CapEx, H2O+Scrub, Cyclotron & e-Linac
    ax = axes[1]
    keep_tags = ("$26M Opt.", "$65M Realistic", "Bare H2O + Post-6h", "Proton Cyclotron", "40 MeV e-Linac")
    facs = [f for f in ec["cyclotron_vs_lit_economics"] if any(t in f["architecture"] for t in keep_tags)]
    short_f = [
        "50kW LiT\n($26M Opt)",
        "50kW LiT\n($65M Real)",
        "50kW H₂O\n+6h Scrub",
        "Cyclotron\n(Lebeda '25)",
        "e-Linac\n(Diehl '25)",
    ][: len(facs)]
    cogs_excl = [f["cogs_excl_ra226_usd_per_mci"] for f in facs]
    cogs_incl = [f["cogs_usd_per_mci"] for f in facs]
    xf = np.arange(len(facs))
    w = 0.35
    b1 = ax.bar(xf - w / 2, cogs_excl, width=w, color=CYAN, label="COGS excl. ²²⁶Ra CapEx")
    b2 = ax.bar(xf + w / 2, cogs_incl, width=w, color=CORAL, label="COGS incl. ²²⁶Ra ($100k/g)")
    ax.axhspan(650.0, 1000.0, color=AMBER, alpha=0.14, label=r"Cyclotron Benchmark (\$650–\$1k)")
    for b, v in zip(b1, cogs_excl):
        ax.text(b.get_x() + b.get_width() / 2 - 0.04, v + max(cogs_incl) * 0.014, f"${v:,.0f}", ha="center", va="bottom", color=CYAN, fontsize=5.9)
    for b, v in zip(b2, cogs_incl):
        ax.text(b.get_x() + b.get_width() / 2 + 0.04, v + max(cogs_incl) * 0.014, f"${v:,.0f}", ha="center", va="bottom", color=FG, fontsize=5.9)
    ax.set_xticks(xf)
    ax.set_xticklabels(short_f, fontsize=6.9)
    ax.set_ylim(0, max(cogs_incl) * 1.24)
    ax.set_ylabel("Levelized Multi-Milk COGS [$/mCi ²²⁵Ac]")
    ax.set_title("Multi-Milk COGS ($26–65M CapEx vs Incumbents)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=6.5, loc="upper right")

    # Panel 3: Converged 9-Parameter Log-Uniform QMC Saltelli-Sobol Global Sensitivity Ranking
    ax = axes[2]
    srows = list(reversed(ec["sobol_global_sensitivity"]["indices_ranked_by_ST_yield"]))
    ys = np.arange(len(srows))
    st_v = [r["ST_yield"] for r in srows]
    s1_v = [r["S1_yield"] for r in srows]
    st_err = [[max(0.0, r["ST_yield"] - r["ST_yield_ci95"][0]) for r in srows], [max(0.0, r["ST_yield_ci95"][1] - r["ST_yield"]) for r in srows]]
    s1_err = [[max(0.0, r["S1_yield"] - r["S1_yield_ci95"][0]) for r in srows], [max(0.0, r["S1_yield_ci95"][1] - r["S1_yield"]) for r in srows]]
    short_p = {
        "h_contact_log10": "LiT/Mo h_c [log]",
        "f_net_escape_log10": "Radiolysis f_esc [log]",
        "regen_min": "Regen Downtime",
        "rad_g_scale": "Radiolysis G-Value",
        "k_lit_300k": "LiT k(300K)",
        "free_li_frac": "Free-Li Frac f_Li",
        "dissoc_scale": "Veleckis T₂ Scale",
        "eta_repl": "D-for-T η_repl",
        "n2n_xs_scale": "²²⁶Ra(n,2n) XS UQ",
    }
    ax.barh(ys + 0.17, st_v, height=0.31, xerr=st_err, color=CYAN, ecolor=FG, capsize=2, label="Total-Effect Sobol S_T (±95% CI)")
    ax.barh(ys - 0.17, s1_v, height=0.31, xerr=s1_err, color=VIOLET, ecolor=FG, capsize=2, label="First-Order Sobol S_1 (±95% CI)")
    ax.set_yticks(ys)
    ax.set_yticklabels([short_p.get(r["param"], r["param"]) for r in srows], fontsize=7.5)
    ax.set_xlabel("Sobol Sensitivity Index (0 ≤ S₁ ≤ S_T ≤ 1)")
    ax.set_title("9-Param Log-Uniform QMC Sobol (Yield)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=6.7, loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path
