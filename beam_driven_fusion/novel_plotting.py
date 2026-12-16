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

    # Panel 3: Beam energy optimization (reactions / kW_beam vs E_D)
    ax = axes[2]
    en_rows = sa["energy_sweep_th230"]
    for gk, sm, lbl, col, mk in (
        ("equatorial_90deg", "spin_B_parallel", "Equatorial 90° + Spin B∥ (2.9×)", GREEN, "o"),
        ("forward_0deg", "unpol", "Forward 0° Unpol (Baseline)", CORAL, "s"),
        ("backward_180deg", "unpol", "Backward 180° Unpol (Max Purity)", AMBER, "^"),
    ):
        pts = sorted([r for r in en_rows if r["geom_kind"] == gk and r["spin_mode"] == sm], key=lambda r: r["energy_kev"])
        ax.plot([p["energy_kev"] for p in pts], [p["n2n_per_kw_beam_s"] * 1e-10 for p in pts], color=col, lw=2.3, marker=mk, ms=6, label=lbl)
    ax.axvline(sa["optimal_beam_energy_kev_for_throughput_per_kw"], color=VIOLET, ls=":", lw=1.4, label="Optimal ~220 keV / kW")
    ax.set_title("Beam Voltage Sweet Spot (~220 keV)")
    ax.set_xlabel("Deuteron Beam Energy [keV]")
    ax.set_ylabel("²³⁰Th(n,2n) / (s · kW_beam) [×10¹⁰]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_b_blooming_hybrid(sb: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study B: 3-code OpenFOAM -> 6D MC -> OpenMC SHINE hybrid fluid-lever recovery."""
    fig, axes = _new_fig(1, 3, (16.0, 4.9), "Novel Study B — 3-Code Closed Loop: OpenFOAM Thermal Blooming → OpenMC SHINE ⁹⁹Mo Tank")
    scs = sb["scenarios"]
    short = ["30kW\nBase", "60kW\nBase", "100kW\nBase", "60kW\nP×3", "60kW\nM×1.5", "100kW\nM4+P×3"]
    x = np.arange(len(scs))

    # Panel 1: 2-way coupled Mo-99 6-day Ci throughput vs frozen naive
    ax = axes[0]
    m_froz = [s["frozen_shine"]["mo99_6day_ci"] for s in scs]
    m_blm = [s["bloomed_shine"]["mo99_6day_ci"] for s in scs]
    ax.bar(x - 0.18, m_froz, width=0.34, color=MUTED, alpha=0.55, label="Frozen Density (Naive)")
    ax.bar(x + 0.18, m_blm, width=0.34, color=CYAN, label="2-Way Coupled OpenFOAM+OpenMC")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_title("Single-Unit ⁹⁹Mo Throughput (6-day Ci)")
    ax.set_ylabel("⁹⁹Mo Yield per 5.5-day Batch [6-day Ci]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 2: Mo-99 efficiency [Ci / kW_beam] showing 3x Pressure vs 1.5x Mach lever!
    ax = axes[1]
    eff = [s["mo99_6day_ci_per_kw_bloomed"] for s in scs]
    cols = [AMBER, CORAL, CORAL, GREEN, CYAN, GREEN]
    bars = ax.bar(x, eff, color=cols, width=0.56)
    ax.set_ylim(0, max(eff) * 1.18)
    for b, val in zip(bars, eff):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", color=FG, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_title("Fluid Lever Efficiency (Ci per kW Beam)")
    ax.set_ylabel("⁹⁹Mo [6-day Ci / kW_beam]")

    # Panel 3: Axial elongation & subcritical TSV source importance psi* / axial fission peaking
    ax = axes[2]
    ax.plot(x, [s["frozen_shine"]["axial_fission_peaking_factor"] for s in scs], color=MUTED, ls="--", marker="s", lw=2.0, label="Frozen TSV Axial Peaking")
    ax.plot(x, [s["bloomed_shine"]["axial_fission_peaking_factor"] for s in scs], color=AMBER, marker="o", lw=2.3, label="Bloomed TSV Axial Peaking")
    ax2 = ax.twinx()
    ax2.plot(x, [s["source_importance_shift_ratio"] for s in scs], color=VIOLET, marker="^", lw=2.0, ls=":", label="Source Importance ψ* Ratio")
    ax2.set_ylabel("Subcritical Source Importance Ratio ψ*", color=VIOLET)
    ax2.tick_params(colors=VIOLET, labelsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_title("Blooming Flattens Axial TSV Power Peaking")
    ax.set_ylabel("Axial Fission Power Peaking Factor")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_c_dsmc_pareto(sc: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study C: OpenFOAM dsmcFoam rarefied transmission & Yield vs. Site T2 Inventory Pareto."""
    fig, axes = _new_fig(1, 2, (13.8, 5.0), "Novel Study C — OpenFOAM dsmcFoam Rarefied Aperture Leakage & Tritium-Inventory Pareto")

    # Panel 1: DSMC transmission probability W(Kn) vs free-molecular Clausing across r=5 mm points
    ax = axes[0]
    pts5 = sorted([p for p in sc["dsmc_aperture_sweep"] if abs(p["r_ap_mm"] - 5.0) < 0.1], key=lambda p: p["knudsen"])
    kns = [p["knudsen"] for p in pts5]
    ax.semilogx(kns, [p["dsmc_transmission_prob"] for p in pts5], color=CYAN, lw=2.4, marker="o", ms=7, label="OpenFOAM dsmcFoam (r = 5 mm)")
    ax.axhline(pts5[0]["clausing_free_mol_prob"], color=AMBER, ls="--", lw=1.6, label=f"Free-Molecular Clausing Limit ({pts5[0]['clausing_free_mol_prob']:.3f})")
    ax.axvline(0.05, color=GREEN, ls=":", lw=1.3, label="Slip / Transitional Onset (Kn = 0.05)")
    ax.set_title("Continuum → Transitional → Free-Molecular Flow")
    ax.set_xlabel("Aperture Knudsen Number Kn = λ / (2 r_ap)")
    ax.set_ylabel("Molecular Transmission Probability W_DSMC")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 2: Pareto frontier — Neutron Yield [10^14 n/s] vs Total Site Tritium Inventory [kCi]
    ax = axes[1]
    par = sc["throughput_vs_inventory_pareto"]
    inv = [r["total_site_tritium_inventory_kci"] for r in par]
    yld = [r["bloomed_yield_n_s"] * 1e-14 for r in par]
    p_cols = [CYAN if r["p_in_pa"] < 4000 else GREEN for r in par]
    ax.scatter(inv, yld, c=p_cols, s=110, edgecolors=FG, linewidths=0.9, zorder=5)
    offsets = {
        "base_30kW_M3_2.5kPa": (10, -14),
        "base_60kW_M3_2.5kPa": (10, -2),
        "base_100kW_M3_2.5kPa": (-12, 16),
        "lever_highM_60kW_M4.5_2.5kPa": (12, -4),
        "lever_highP_60kW_M3_7.5kPa": (-10, 12),
        "lever_combo_100kW_M4_7.5kPa": (-128, -4),
    }
    for r, x_i, y_i in zip(par, inv, yld):
        tag = f"{r['beam_power_kw']:.0f}kW M{r['mach_in']:.1f} {r['p_in_pa']*1e-3:.1f}kPa"
        dx, dy = offsets.get(r["scenario"], (6, 4))
        ax.annotate(tag, (x_i, y_i), xytext=(dx, dy), textcoords="offset points", color=FG, fontsize=7.8)
    ax.set_xlim(1800, 10400)
    ax.set_ylim(0.05, 2.55)
    ax.set_title("Gas-Target Throughput vs. Site Tritium Inventory")
    ax.set_xlabel("Closed-Loop Site Tritium Inventory [kCi]")
    ax.set_ylabel("2-Way Coupled Neutron Yield [10¹⁴ n/s]")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_d_low_activation(sd: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study D: Low-activation DAGMC target-head co-design & weekly throughput duty factor."""
    fig, axes = _new_fig(1, 3, (16.0, 4.9), "Novel Study D — 3D DAGMC Low-Activation Target-Head Co-Design (Thermal vs. R2S Duty Factor)")
    mats = sd["materials"]
    names = ["Cu+SS316\n(IPR)", "CuCrZr+\nAl-6061", "Al-6061\nAll-Al", "V-4Cr-4Ti\nAll-V", "Be+SiC\n(n,2n)"]
    x = np.arange(len(mats))

    # Panel 1: 1-hr vs 24-hr R2S technician dose @ 30 cm (exposes Al-6061 Na-24 trap vs Be+SiC win!)
    ax = axes[0]
    d1 = [max(m["r2s_100h_dose_1h_mSv_h"], 1e-3) for m in mats]
    d24 = [max(m["r2s_100h_dose_24h_mSv_h"], 1e-3) for m in mats]
    ax.bar(x - 0.18, d1, width=0.34, color=CORAL, label="1 hr Cooldown")
    ax.bar(x + 0.18, d24, width=0.34, color=AMBER, label="24 hr Cooldown")
    ax.set_yscale("log")
    ax.axhline(1.0, color=GREEN, ls="--", lw=1.3, label="1 mSv/hr Hands-On Swap")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_title("R2S Shutdown Dose @ 30 cm (100 h)")
    ax.set_ylabel("Dose Rate [mSv/hr] (log)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 2: Duty factor [%] & thermal power limit [kW]
    ax = axes[1]
    duty = [m["duty_factor"] * 100.0 for m in mats]
    pmax = [m["max_thermal_power_kw"] for m in mats]
    ax.bar(x, duty, color=[CYAN, CORAL, CORAL, AMBER, GREEN], width=0.52)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Operational Duty Factor [%]")
    ax2 = ax.twinx()
    ax2.plot(x, pmax, color=FG, marker="D", lw=2.0, ls="--", label="Max Safe CW Power (<180°C)")
    ax2.set_ylabel("Thermal Power Limit [kW]", color=FG)
    ax2.tick_params(colors=FG, labelsize=8)
    ax.set_title("Maintenance Duty Factor vs. Thermal Limit")
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8, loc="upper left")

    # Panel 3: Effective weekly forward neutron fluence [10^17 n/week]
    ax = axes[2]
    wk = [m["effective_weekly_forward_neutrons"] * 1e-17 for m in mats]
    bars = ax.bar(x, wk, color=[CYAN, MUTED, MUTED, AMBER, GREEN], width=0.54)
    for b, val in zip(bars, wk):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.1f}", ha="center", va="bottom", color=FG, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_title("Be+SiC Doubles Weekly Neutron Fluence (1.99×)")
    ax.set_ylabel("Effective Weekly Forward Fluence [10¹⁷ n/wk]")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_novel_e_gdt_vns(se: Dict[str, Any], out_path: Path) -> Path:
    """Novel Study E: Axial sloshing-ion wall loading & OpenMC Mirror VNS vs. Tokamak head-to-head."""
    fig, axes = _new_fig(1, 3, (16.0, 4.9), "Novel Study E — Axial Sloshing-Ion GDT Mirror VNS vs. 3D-Port Tokamak (OpenMC JENDL-5)")

    # Panel 1: Axial neutron wall loading W_n(z) showing sharp turning-point peaks!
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

    # Panel 2: Head-to-head TBR & Throat Leakage (Mirror VNS vs Realistic 3D-Port Tokamak!)
    ax = axes[1]
    cmp = se["openmc_vns_blanket_comparison"]
    tok = se["tokamak_transmutation_reference"]
    labels = ["Tokamak\n3D Ports", "Tokamak\nSpin m=0", "Mirror\nUniform", "Mirror\nSloshing", "Mirror\nSlosh+Spin"]
    tbrs = [
        tok["realistic_3d_ports_tbr"],
        tok["realistic_3d_ports_spin_m0_tbr"],
        cmp["uniform_unpolarized"]["tbr"],
        cmp["sloshing_unpolarized"]["tbr"],
        cmp["sloshing_spin_polarized_085"]["tbr"],
    ]
    bars = ax.bar(np.arange(len(labels)), tbrs, color=[CORAL, AMBER, MUTED, CYAN, GREEN], width=0.56)
    ax.axhline(1.05, color=FG, ls="--", lw=1.3, label="Tritium Self-Sufficiency (TBR = 1.05)")
    for b, val in zip(bars, tbrs):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", color=FG, fontsize=8)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.35)
    ax.set_title("Global TBR: Linear Mirror Beats 3D-Port Tokamak")
    ax.set_ylabel("Tritium Breeding Ratio (JENDL-5)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8, loc="lower right")

    # Panel 3: Gold chrysopoeia [kg/GW_fus-yr] & Turning-point Th-229 medical gain
    ax = axes[2]
    m_keys = ["uniform_unpolarized", "sloshing_unpolarized", "sloshing_spin_polarized_085"]
    m_lbls = ["Uniform\nUnpol", "Sloshing\nUnpol", "Sloshing +\nSpin (0.85)"]
    th_vals = [cmp[k]["th229_ci_yr_per_mw_fus_in_sleeve"] for k in m_keys]
    # Fixed-NBI relative throughput (accounting for +36% Q_beam boost from spin polarization!)
    q_u = p_u["q_beam"]
    q_p = p_p["q_beam"]
    th_nbi = [th_vals[0] * q_u, th_vals[1] * q_u, th_vals[2] * q_p]
    x3 = np.arange(3)
    ax.bar(x3 - 0.17, th_vals, width=0.32, color=CYAN, label="Ci ²²⁹Th / (MW_fus · yr)")
    ax.bar(x3 + 0.17, th_nbi, width=0.32, color=GREEN, label="Ci ²²⁹Th / (MW_NBI · yr) [×1.94!]")
    ax.set_xticks(x3)
    ax.set_xticklabels(m_lbls, fontsize=8.5)
    ax.set_ylim(0, max(th_vals) * 1.28)
    ax.set_title("Turning-Point Medical Sleeve Concentration")
    ax.set_ylabel("²²⁹Th Production Rate in 50 cm Sleeve [Ci/yr]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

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
    fig, ax = _new_fig(1, 1, (13.0, 6.2), "Master High-Throughput Lever Ranking — Verified Multiphysics Multipliers")

    levers = [
        ("Ionize & Heat Target to Warm Plasma\n(TCT 15 keV Spin-Pol vs. Cold TiT)", t6["canonical_operating_points"][-1]["q_beam"] / 0.0011, VIOLET, "2D Fokker–Planck"),
        ("Gas-Target Plenum Pressure + Mach\n(100 kW M4 + 7.5 kPa vs. 2.5 kPa)", sb["lever_recovery_summary"]["combined_100kW_mo99_multiplier"], CYAN, "OpenFOAM + OpenMC"),
        ("Gas-Target Plenum Pressure 3× Alone\n(60 kW 7.5 kPa vs. 2.5 kPa, beats blooming)", sb["lever_recovery_summary"]["pressure_3x_60kW_mo99_multiplier"], CYAN, "OpenFOAM + OpenMC"),
        ("Equatorial 90° Sleeve + Spin B ∥ Beam\n(²³²Th → ²³¹Pa per kW beam vs. 0° slab)", sa["summary"]["th232"]["throughput_multiplier_vs_baseline"], GREEN, "OpenMC 6D"),
        ("Equatorial 90° Sleeve + Spin B ∥ Beam\n(²³⁰Th → ²²⁵Ac per kW beam vs. 0° slab)", sa["summary"]["th230_27pct"]["throughput_multiplier_vs_baseline"], GREEN, "OpenMC 6D"),
        ("Low-Activation Be + SiC Target Head\n(Weekly fluence via 93% vs. 37% duty)", sd["weekly_throughput_gain_vs_baseline"], AMBER, "DAGMC + OpenMC R2S"),
        ("Mirror Sloshing-Ion + Spin Polarization\n(Turning-point medical sleeve per MW NBI)", se["openmc_vns_blanket_comparison"]["spin_pol_fixed_nbi_medical_gain_vs_uniform"], GREEN, "FP + OpenMC JENDL-5"),
        ("Gas-Target Mach 1.5× Alone\n(60 kW M4.5 vs. M3.0 at fixed 2.5 kPa)", sb["lever_recovery_summary"]["mach_1_5x_60kW_mo99_multiplier"], MUTED, "OpenFOAM + OpenMC"),
    ]
    # Plot horizontal log-scale bar chart (excluding the 1660x plasma jump? No — log scale handles 1.3x to 1660x cleanly!)
    levers = list(reversed(levers))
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
    ax.set_yticklabels([lv[0] for lv in levers], fontsize=8.5, color=FG)
    ax.set_xlim(0.9, max(vals) * 14.0)
    ax.set_xlabel("Verified Throughput / Reaction-Rate Gain Multiplier (log scale)")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path
