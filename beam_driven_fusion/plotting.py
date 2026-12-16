"""Publication-grade dark editorial figure generators for all 6 beam-driven fusion tracks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Editorial obsidian palette matching Atom Planetarium / tokamak-transmutation
BG = "#0b0f17"
PANEL = "#111827"
GRID = "#1f2937"
FG = "#e5e7eb"
MUTED = "#9ca3af"
CYAN = "#38bdf8"
AMBER = "#fbbf24"
GREEN = "#34d399"
CORAL = "#f87171"
VIOLET = "#c084fc"


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)


def _new_fig(nrows: int, ncols: int, figsize: tuple[float, float], suptitle: str):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=BG)
    fig.suptitle(suptitle, color=FG, fontsize=13, fontweight="bold", y=0.98)
    for ax in np.atleast_1d(axes).ravel():
        _style_axes(ax)
    return fig, axes


def plot_track1_ipr_and_r2s(
    t1a: Dict[str, Any],
    t1b: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Fig 1: 3D MC validation vs IPR Figs. 16 & 20, angular hardware profile, and R2S shutdown dose."""
    fig, axes = _new_fig(1, 3, (15.5, 4.8), "Track 1 — IPR 14-MeV 3D MC Benchmark, DAGMC Target Attenuation & R2S Shutdown Dose")

    # Panel 1: Fig. 20 rotating current sweep (exp vs 3D MC pure D+ & unseparated)
    ax = axes[0]
    f20 = t1a["fig20_rotating_current"]
    i_vals = [r["current_ma"] for r in f20]
    ax.scatter(i_vals, [r["exp_n_s"] * 1e-12 for r in f20], color=AMBER, s=48, zorder=5, label="IPR Fig. 20 Exp (270 Ci TiT)")
    ax.plot(i_vals, [r["mc_n_s"] * 1e-12 for r in f20], color=CYAN, lw=2.2, label="3D MC (ICRU49 + straggling)")
    f16 = t1a["fig16_stationary_current"]
    ax.scatter([r["current_ma"] for r in f16], [r["exp_n_s"] * 1e-12 for r in f16], color=CORAL, marker="^", s=48, zorder=5, label="IPR Fig. 16 Exp (48.6 Ci Stat)")
    ax.plot([r["current_ma"] for r in f16], [r["mc_n_s"] * 1e-12 for r in f16], color=CORAL, lw=1.6, ls="--", label="3D MC Stationary (0.35 ret)")
    ax.set_title("3D MC vs. IPR Experimental Yields")
    ax.set_xlabel("Analyzed D+ Beam Current [mA]")
    ax.set_ylabel("Neutron Yield [10¹² n/s]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 2: Angular mean energy & hardware transmission (3D CadQuery/Gmsh DAGMC OpenMC)
    ax = axes[1]
    ap = t1b["angular_profile"]
    th = np.array(ap["theta_deg"])
    ax.plot(th, ap["mean_energy_bare_mev"], color=CYAN, lw=2.0, ls="--", label="Bare 6D Source ⟨Eₙ⟩")
    ax.plot(th, ap["mean_energy_hw_mev"], color=AMBER, lw=2.2, label="Through Cu+H₂O+SS316 DAGMC")
    ax.axvline(150.0, color=VIOLET, lw=1.2, ls=":", label="IPR AAD 150° Port")
    ax.set_title("3D DAGMC Angular Energy Shift")
    ax.set_xlabel("Lab Polar Angle θ from +z Beam [deg]")
    ax.set_ylabel("Mean Neutron Energy [MeV]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 3: R2S technician shutdown dose at 30 cm after 100 h @ 1.44e12 n/s
    ax = axes[2]
    r2s = t1b["r2s_shutdown_activation"]
    t_h = [max(r["cooldown_h"], 0.05) for r in r2s]
    d_msv = [r["dose_at_30cm_mSv_h"] for r in r2s]
    ax.loglog(t_h, d_msv, color=CORAL, lw=2.4, marker="o", ms=5, label="Total R2S Dose @ 30 cm")
    ax.axhline(0.01, color=GREEN, ls="--", lw=1.2, label="10 µSv/hr Occupational")
    ax.axhline(1.0, color=AMBER, ls=":", lw=1.2, label="1 mSv/hr Controlled Swap")
    ax.set_title("Target-Head R2S Shutdown Dose (100 h)")
    ax.set_xlabel("Cooldown Time After Shutdown [hours]")
    ax.set_ylabel("Technician Dose Rate @ 30 cm [mSv/hr]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_track2_gas_jet_blooming(t2: Dict[str, Any], out_path: Path) -> Path:
    """Fig 2: OpenFOAM 2-way coupled supersonic T2 gas-jet thermal blooming."""
    fig, axes = _new_fig(1, 3, (15.5, 4.8), "Track 2 — OpenFOAM 2-Way Coupled Supersonic T₂ Gas-Jet Thermal Blooming (Mach 3)")
    sweep = t2["power_sweep"]
    p_kw = [r["beam_power_kw"] for r in sweep if r["beam_power_kw"] > 0]

    # Panel 1: Axial core density drop rho(z)/rho_0 across beam powers
    ax = axes[0]
    rho0 = t2["inlet_specs"]["rho_in_kg_m3"]
    colors = [MUTED, CYAN, GREEN, AMBER, CORAL, VIOLET]
    for idx, r in enumerate(sweep):
        z_cm = np.array(r["cfd"]["z_m"]) * 100.0
        rho_ratio = np.array(r["cfd"]["rho_core_kg_m3"]) / rho0
        ax.plot(z_cm, rho_ratio, color=colors[idx % len(colors)], lw=2.0, label=f"{r['beam_power_kw']:.0f} kW")
    ax.set_title("OpenFOAM Core Gas Rarefaction")
    ax.set_xlabel("Axial Distance z in Target [cm]")
    ax.set_ylabel("Core Density Ratio ρ(z) / ρ₀")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8, ncol=2)

    # Panel 2: 1-way frozen vs 2-way coupled neutron yield
    ax = axes[1]
    y1 = [r["one_way_yield_n_s"] * 1e-13 for r in sweep if r["beam_power_kw"] > 0]
    y2 = [r["two_way_yield_n_s"] * 1e-13 for r in sweep if r["beam_power_kw"] > 0]
    ax.plot(p_kw, y1, color=MUTED, lw=2.0, ls="--", marker="s", ms=5, label="1-Way Frozen Density (Naive)")
    ax.plot(p_kw, y2, color=CYAN, lw=2.4, marker="o", ms=6, label="2-Way Coupled OpenFOAM + MC")
    ax.fill_between(p_kw, y2, y1, color=CORAL, alpha=0.18, label="Thermal Blooming Loss")
    ax.set_title("1-Way vs. 2-Way Coupled Yield")
    ax.set_xlabel("300 keV D⁺ Beam Power [kW]")
    ax.set_ylabel("D–T Neutron Yield [10¹³ n/s]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 3: Burn-through fraction & Knudsen number validity
    ax = axes[2]
    burn = [r["burnthrough_fraction"] * 100.0 for r in sweep if r["beam_power_kw"] > 0]
    kn_max = [r["cfd"]["core_max_kn"] for r in sweep if r["beam_power_kw"] > 0]
    ax.plot(p_kw, burn, color=CORAL, lw=2.2, marker="o", label="Beam Burn-Through [%]")
    ax.set_xlabel("300 keV D⁺ Beam Power [kW]")
    ax.set_ylabel("Beam Power Punch-Through [%]", color=CORAL)
    ax2 = ax.twinx()
    ax2.plot(p_kw, kn_max, color=GREEN, lw=2.0, ls="--", marker="^", label="Peak Core Knudsen Kn")
    ax2.axhline(0.05, color=AMBER, ls=":", lw=1.2, label="Continuum Limit Kn = 0.05")
    ax2.set_ylabel("Peak Local Knudsen Number Kn", color=GREEN)
    ax2.tick_params(colors=GREEN, labelsize=8)
    ax.set_title("Burn-Through Cliff & Continuum Check")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5, loc="center right")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_track3_liquid_li_boiling(t3: Dict[str, Any], out_path: Path) -> Path:
    """Fig 3: OpenFOAM interFoam curved-backplate liquid-Li VOF & subsurface Bragg-peak boiling cliff."""
    fig, axes = _new_fig(1, 3, (15.5, 4.8), "Track 3 — OpenFOAM interFoam Liquid-Li Curtain & Subsurface Bragg-Peak Boiling Cliff")
    vs = t3["velocity_sweep"]
    v15 = [r for r in vs if abs(r["v_jet_m_s"] - 15.0) < 0.5][0]
    p10 = [p for p in v15["power_sweep"] if abs(p["beam_power_mw"] - 10.0) < 0.5][0]
    p20 = [p for p in v15["power_sweep"] if abs(p["beam_power_mw"] - 20.0) < 0.5][0]

    # Panel 1: Centrifugal pressure CFD vs analytic rho*v^2*h/R
    ax = axes[0]
    v_arr = [r["v_jet_m_s"] for r in vs]
    ax.plot(v_arr, [r["analytic_centrifugal_pressure_kpa"] for r in vs], color=MUTED, ls="--", lw=2.0, label="Analytic ρv²h/R")
    ax.plot(v_arr, [r["cfd_backplate_pressure_kpa"] for r in vs], color=CYAN, marker="o", ms=7, lw=2.4, label="OpenFOAM interFoam VOF")
    ax.set_title("Curved Backplate Centrifugal Pressure")
    ax.set_xlabel("Liquid-Li Jet Velocity [m/s]")
    ax.set_ylabel("Backplate Gauge Pressure [kPa]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8.5)

    # Panel 2: Depth profile T(y) vs T_boil(y) at v = 15 m/s
    ax = axes[1]
    y_mm = p10["y_depth_mm"]
    ax.plot(y_mm, p10["t_boil_profile_c"], color=CORAL, lw=2.2, ls="--", label="Local T_boil(P_CFD) [v=15 m/s]")
    ax.plot(y_mm, p10["temp_profile_c"], color=CYAN, lw=2.2, label="10 MW CW (IFMIF-DONES Nominal)")
    ax.plot(y_mm, p20["temp_profile_c"], color=AMBER, lw=2.2, label="20 MW CW (2× Overdrive)")
    ax.axvline(19.0, color=VIOLET, ls=":", lw=1.3, label="40 MeV D⁺ Bragg Peak (19 mm)")
    ax.set_title("Subsurface Bragg-Peak Temperature vs. Boiling")
    ax.set_xlabel("Depth from Free Surface y [mm]")
    ax.set_ylabel("Temperature [°C]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8)

    # Panel 3: Max safe CW beam power vs jet velocity
    ax = axes[2]
    ax.bar([f"{v:.0f} m/s" for v in v_arr], [r["max_safe_cw_power_mw"] for r in vs], color=[AMBER, CYAN, GREEN], width=0.52)
    ax.axhline(10.0, color=CORAL, ls="--", lw=1.5, label="IFMIF-DONES 10 MW Design")
    ax.set_title("Cavitation-Free CW Power Ceiling")
    ax.set_xlabel("Liquid-Li Jet Velocity")
    ax.set_ylabel("Max Safe CW Beam Power [MW]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_track4_ibsimu_optics(
    t4: Dict[str, Any],
    ibsimu_run_dir: Path,
    out_path: Path,
) -> Path:
    """Fig 4: Official JYFL IBSimu extraction trajectories, axial potential & perveance V-curve."""
    fig, axes = _new_fig(1, 3, (15.5, 4.8), "Track 4 — Official JYFL IBSimu 3D/Cylindrical ECRIS D⁺ Extraction & Perveance Curve")

    # Panel 1: Real IBSimu beam trajectories & electrodes (nominal 11 mA dump)
    ax = axes[0]
    traj_csv = ibsimu_run_dir / "nominal_11mA_trajectories.csv"
    if traj_csv.exists():
        tracks: Dict[str, tuple[list[float], list[float]]] = {}
        with traj_csv.open() as fh:
            for row in csv.DictReader(fh):
                tid = row["traj_id"]
                if tid not in tracks:
                    tracks[tid] = ([], [])
                tracks[tid][0].append(float(row["z_mm"]))
                tracks[tid][1].append(float(row["r_mm"]))
        for zs, rs in tracks.values():
            ax.plot(zs, rs, color=CYAN, lw=0.7, alpha=0.75)
            ax.plot(zs, [-r for r in rs], color=CYAN, lw=0.7, alpha=0.75)
    # Draw electrode cross-sections
    ax.axvspan(16, 21, ymin=0.67, ymax=1.0, color=AMBER, alpha=0.45, label="Puller (-2 kV)")
    ax.axvspan(16, 21, ymin=0.0, ymax=0.33, color=AMBER, alpha=0.45)
    ax.axvspan(28, 34, ymin=0.72, ymax=1.0, color=MUTED, alpha=0.45, label="Ground (0 V)")
    ax.axvspan(28, 34, ymin=0.0, ymax=0.28, color=MUTED, alpha=0.45)
    ax.set_xlim(0, 78)
    ax.set_ylim(-20, 20)
    ax.set_title("IBSimu Self-Consistent D⁺ Trajectories")
    ax.set_xlabel("Axial Position z [mm]")
    ax.set_ylabel("Radius r [mm]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 2: Perveance V-curve (RMS normalized emittance vs D+ current)
    ax = axes[1]
    c0 = t4["curves"]["unneutralized_fe0"]
    c85 = t4["curves"]["neutralized_fe85"]
    ax.plot([p["current_ma"] for p in c0], [p["rms_norm_emit_pi_mm_mrad"] for p in c0], color=CORAL, lw=2.2, marker="s", label="Unneutralized (fₑ = 0)")
    ax.plot([p["current_ma"] for p in c85], [p["rms_norm_emit_pi_mm_mrad"] for p in c85], color=CYAN, lw=2.2, marker="o", label="Space-Charge Neutralized (fₑ = 0.85)")
    ax.axhspan(0.27, 0.32, color=GREEN, alpha=0.18, label="IPR Measured ε_n,rms (0.27–0.32)")
    ax.set_title("RMS Normalized Emittance vs. Current")
    ax.set_xlabel("Extracted D⁺ Current [mA] @ 30 kV")
    ax.set_ylabel("ε_rms,norm [π·mm·mrad]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 3: Transmission & exit beam radius
    ax = axes[2]
    ax.plot([p["current_ma"] for p in c85], [p["transmission_fraction"] * 100.0 for p in c85], color=GREEN, lw=2.2, marker="o", label="Aperture Transmission [%]")
    ax.set_xlabel("Extracted D⁺ Current [mA]")
    ax.set_ylabel("Transmission [%]", color=GREEN)
    ax2 = ax.twinx()
    ax2.plot([p["current_ma"] for p in c0], [p["r_rms_exit_mm"] for p in c0], color=CORAL, lw=1.8, ls="--", label="Exit r_rms (fₑ=0) [mm]")
    ax2.plot([p["current_ma"] for p in c85], [p["r_rms_exit_mm"] for p in c85], color=AMBER, lw=1.8, ls=":", label="Exit r_rms (fₑ=0.85) [mm]")
    ax2.set_ylabel("Exit RMS Beam Radius [mm]", color=AMBER)
    ax2.tick_params(colors=AMBER, labelsize=8)
    ax.set_title("Perveance Window & Space-Charge Blowup")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_track5_medical_hybrid_bunker(
    t5a: Dict[str, Any],
    t5b: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Fig 5: Anisotropic medical (n,2n) delta, SHINE subcritical keff curve, and ICRP-116 bunker attenuation."""
    fig, axes = _new_fig(1, 3, (15.5, 4.8), "Track 5 — OpenMC 6D Anisotropy Impact, SHINE Subcritical Hybrid & Bunker ICRP-116 Dose")

    # Panel 1: Marathon medical targets delta vs naive isotropic 14.1 MeV
    ax = axes[0]
    labels = ["²³²Th → ²³¹Pa", "²³⁰Th → ²²⁵Ac", "²³⁷Np → ²³⁶Pu"]
    keys = ["th232_20cm", "th230_27pct_20cm", "np237_1kg"]
    x = np.arange(len(keys))
    rel_d = [t5a[k]["deltas_vs_isotropic"]["relativistic_n2n_pct"] for k in keys]
    pol_d = [t5a[k]["deltas_vs_isotropic"]["spin_polarized_fixed_beam_pct"] for k in keys]
    ax.bar(x - 0.18, rel_d, width=0.34, color=CORAL, label="Real 300 keV 6D (Unpol)")
    ax.bar(x + 0.18, pol_d, width=0.34, color=GREEN, label="Real 300 keV + Spin-Pol (0.85)")
    ax.axhline(0.0, color=MUTED, lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_title("Error of Isotropic 14.1 MeV Disc")
    ax.set_ylabel("Δ(n,2n) Yield vs. Naive Isotropic [%]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 2: SHINE subcritical LEU UO2SO4 k_eff scan
    ax = axes[1]
    h = t5b["shine_subcritical_hybrid"]
    ks = h["keff_scan"]
    ax.errorbar(
        [r["u_conc_g_l"] for r in ks],
        [r["keff"] for r in ks],
        yerr=[r["keff_sd"] * 3 for r in ks],
        color=CYAN,
        lw=2.2,
        marker="o",
        label="OpenMC ENDF/B-VIII.0 k_eff",
    )
    ax.axhline(1.0, color=CORAL, ls="--", lw=1.4, label="Criticality k_eff = 1.0")
    ax.scatter([h["design_u_conc_g_l"]], [h["design_keff"]], color=AMBER, s=90, zorder=6, label=f"Design ({h['design_u_conc_g_l']:.0f} g/L, M={h['subcritical_multiplication_M']:.1f})")
    ax.set_title("SHINE Subcritical LEU TSV Criticality")
    ax.set_xlabel("Uranium Concentration [g U / L] (19.75% LEU)")
    ax.set_ylabel("Effective Multiplication k_eff")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # Panel 3: Coupled n-gamma bunker ICRP-116 dose attenuation
    ax = axes[2]
    b = t5b["bunker_shielding_1e14_ns"]
    rows = b["thickness_scan"]
    c_cm = [r["concrete_cm"] for r in rows]
    ax.semilogy(c_cm, [r["neutron_dose_uSv_h"] for r in rows], color=CYAN, lw=2.2, marker="o", label="Neutron ICRP-116 AP")
    ax.semilogy(c_cm, [r["photon_dose_uSv_h"] for r in rows], color=AMBER, lw=2.0, marker="^", label="Secondary Photon (n,γ)")
    ax.semilogy(c_cm, [r["total_dose_uSv_h"] for r in rows], color=CORAL, lw=2.2, ls="--", label="Total Dose (10¹⁴ n/s)")
    ax.axhline(10.0, color=GREEN, ls=":", lw=1.3, label="10 µSv/hr Occupational")
    ax.set_title(f"Bunker Shielding (TVL = {b['fitted_concrete_tvl_cm']:.1f} cm)")
    ax.set_xlabel("Concrete Thickness (+20 cm B-PE + 5 cm Pb) [cm]")
    ax.set_ylabel("Exterior Dose Rate [µSv/hr]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_track6_plasma_bridge(t6: Dict[str, Any], out_path: Path) -> Path:
    """Fig 6: Unified 4-order-of-magnitude Q_beam(T_e) scaling ladder & DFT energy optimization."""
    fig, axes = _new_fig(1, 2, (13.5, 5.0), "Track 6 — Cold Target → GDT Mirror → TCT Wet-Wood Burner (2D Fokker–Planck Bridge)")

    # Panel 1: Log-log Q_beam(T_e) ladder at 180 keV
    ax = axes[0]
    lad = t6["te_ladder_180kev"]
    te = lad["te_kev"]
    ax.loglog(te, [r["q_beam"] for r in lad["tct_unpol"]], color=CYAN, lw=2.4, marker="o", ms=5, label="TCT Closed-Field (Unpolarized)")
    ax.loglog(te, [r["q_beam"] for r in lad["tct_spin_pol"]], color=GREEN, lw=2.4, marker="s", ms=5, label="TCT Closed-Field (Spin-Pol 0.85)")
    ax.loglog(te, [r["q_beam"] for r in lad["gdt_rm20"]], color=AMBER, lw=2.0, ls="--", marker="^", ms=5, label="GDT Mirror VNS (Rₘ = 20, 45° NBI)")
    ax.loglog(te, [r["q_beam"] for r in lad["gdt_rm12"]], color=VIOLET, lw=1.8, ls=":", label="GDT Mirror (Rₘ = 12, 45° NBI)")
    q_t2 = t6["cold_t2_gas_baseline"]["q_beam_unpolarized"]
    ax.axhline(q_t2, color=MUTED, ls="-.", lw=1.3, label=f"Cold Pure T₂ Gas (Q = {q_t2:.4f})")
    ax.axhline(0.0011, color=CORAL, ls=":", lw=1.3, label="Cold Solid TiT₁.₅ (Q ≈ 0.0011)")
    ax.axhline(1.0, color=FG, ls="--", lw=1.2, alpha=0.6, label="Scientific Breakeven (Q = 1)")
    ax.set_title("Bound-to-Free Electron Stopping Transition (180 keV D)")
    ax.set_xlabel("Target Plasma Electron Temperature Tₑ [keV]")
    ax.set_ylabel("Fusion Energy Gain Q_beam = P_fus / P_beam")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8, loc="lower right")

    # Panel 2: Dawson-Furth-Tenenbaum (1971) beam energy optimization Q(E_b, T_e)
    ax = axes[1]
    dft = t6["dawson_furth_tenenbaum_energy_sweep"]
    palette = {"Te_5keV": AMBER, "Te_10keV": CYAN, "Te_15keV": GREEN}
    for key, pts in dft.items():
        ax.plot(
            [p["e_beam_kev"] for p in pts],
            [p["q_beam"] for p in pts],
            color=palette.get(key, CYAN),
            lw=2.3,
            marker="o",
            ms=5,
            label=f"TCT {key.replace('_', ' = ')}",
        )
    ax.axhline(1.0, color=FG, ls="--", lw=1.1, alpha=0.6, label="Breakeven Q = 1")
    ax.set_title("Dawson–Furth–Tenenbaum Beam Energy Optimization")
    ax.set_xlabel("Injected Deuteron Beam Energy E_b [keV]")
    ax.set_ylabel("TCT Fusion Gain Q_beam")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path
