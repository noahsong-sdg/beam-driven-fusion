"""Publication-grade dark editorial figure generators for all 6 beam-driven fusion tracks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Polygon, Rectangle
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

    # Panel 3: R2S technician shutdown dose at 30 cm after 100 h (OpenMC deplete + photon transport)
    ax = axes[2]
    r2s = t1b["r2s_shutdown_activation"]
    t_h = [max(r["cooldown_h"], 0.05) for r in r2s]
    d_msv = [r["dose_at_30cm_mSv_h"] for r in r2s]
    d_sd = [r.get("dose_at_30cm_mSv_h_sd", 0.0) for r in r2s]
    ax.errorbar(t_h, d_msv, yerr=d_sd, color=CORAL, lw=2.4, marker="o", ms=5, capsize=3, label="OpenMC R2S Dose @ 30 cm (±1σ)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(0.01, color=GREEN, ls="--", lw=1.2, label="10 µSv/hr Occupational")
    ax.axhline(0.1, color=CYAN, ls="-.", lw=1.1, label="0.1 mSv/hr Hands-On")
    ax.axhline(1.0, color=AMBER, ls=":", lw=1.2, label="1 mSv/hr Controlled Swap")
    ax.set_title("OpenMC R2S Shutdown Dose (100 h)")
    ax.set_xlabel("Cooldown Time After Shutdown [hours]")
    ax.set_ylabel("Technician Dose Rate @ 30 cm [mSv/hr]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)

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

    # Panel 3: Plume range elongation & core minimum Mach number (approach to Rayleigh choking)
    ax = axes[2]
    r1 = [r["one_way_range_cm"] for r in sweep if r["beam_power_kw"] > 0]
    r2 = [r["two_way_range_cm"] for r in sweep if r["beam_power_kw"] > 0]
    m_min = [r["cfd"]["core_min_mach"] for r in sweep if r["beam_power_kw"] > 0]
    ax.plot(p_kw, r1, color=MUTED, lw=1.8, ls="--", marker="s", label="1-Way Frozen Range [cm]")
    ax.plot(p_kw, r2, color=CORAL, lw=2.3, marker="o", label="2-Way Bloomed Range [cm]")
    ax.set_xlabel("300 keV D⁺ Beam Power [kW]")
    ax.set_ylabel("Mean Stopping Range [cm]", color=CORAL)
    ax2 = ax.twinx()
    ax2.plot(p_kw, m_min, color=GREEN, lw=2.1, ls="-.", marker="^", label="Core Min Mach M_min")
    ax2.axhline(1.0, color=AMBER, ls=":", lw=1.3, label="Rayleigh Choking (M = 1)")
    ax2.set_ylim(0.8, 3.2)
    ax2.set_ylabel("Minimum Local Core Mach Number", color=GREEN)
    ax2.tick_params(colors=GREEN, labelsize=8)
    ax.set_title("Plume Elongation & Rayleigh Choking Margin")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.3, loc="center right")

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

    # Panel 1: Centrifugal pressure CFD vs exact analytic rho*v^2*ln(R/(R-h))
    ax = axes[0]
    v_arr = [r["v_jet_m_s"] for r in vs]
    ax.plot(v_arr, [r["analytic_centrifugal_pressure_kpa"] for r in vs], color=MUTED, ls="--", lw=2.0, label="Analytic ρv² ln(R/(R−h))")
    ax.plot(v_arr, [r["cfd_backplate_pressure_kpa"] for r in vs], color=CYAN, marker="o", ms=7, lw=2.4, label="OpenFOAM interFoam (k-ω SST)")
    ax.set_title("Curved Backplate Centrifugal Pressure")
    ax.set_xlabel("Liquid-Li Jet Velocity [m/s]")
    ax.set_ylabel("Backplate Gauge Pressure [kPa]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8.2)

    # Panel 2: Depth profile T(y) vs T_boil(y) at v = 15 m/s
    ax = axes[1]
    y_mm = p10["y_depth_mm"]
    t_evap_lim = t3.get("geometry", {}).get("surface_evap_temp_limit_c", 341.1)
    ax.plot(y_mm, p10["t_boil_profile_c"], color=CORAL, lw=2.2, ls="--", label="Local T_boil(P_CFD) [v=15 m/s]")
    ax.axhline(t_evap_lim, color=GREEN, lw=1.3, ls="-.", label=f"10⁻³ Pa Surface Evap ({t_evap_lim:.0f} °C)")
    ax.plot(y_mm, p10["temp_profile_c"], color=CYAN, lw=2.2, label="10 MW CW (IFMIF-DONES Nominal)")
    ax.plot(y_mm, p20["temp_profile_c"], color=AMBER, lw=2.2, label="20 MW CW (2× Overdrive)")
    r_bragg = t3.get("geometry", {}).get("csda_range_mm", 19.96)
    ax.axvline(r_bragg, color=VIOLET, ls=":", lw=1.3, label=f"40 MeV D⁺ CSDA ({r_bragg:.1f} mm)")
    ax.set_title("ICRU49 Bragg Profile vs. Boiling & Evap")
    ax.set_xlabel("Depth from Free Surface y [mm]")
    ax.set_ylabel("Temperature [°C]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.4)

    # Panel 3: Max safe CW beam power vs jet velocity (evap-limited vs subsurface boiling)
    ax = axes[2]
    x_v = np.arange(len(v_arr))
    p_evap = [r.get("max_safe_cw_power_evap_mw", r["max_safe_cw_power_mw"]) for r in vs]
    p_boil = [r.get("max_safe_cw_power_subsurface_boiling_mw", r["max_safe_cw_power_mw"]) for r in vs]
    ax.bar(x_v - 0.18, p_evap, width=0.34, color=CYAN, label="10⁻³ Pa Surface Evap Ceiling")
    ax.bar(x_v + 0.18, p_boil, width=0.34, color=AMBER, alpha=0.85, label="Subsurface Boiling Ceiling")
    ax.axhline(10.0, color=CORAL, ls="--", lw=1.5, label="IFMIF-DONES 10 MW Design")
    ax.set_xticks(x_v)
    ax.set_xticklabels([f"{v:.0f} m/s" for v in v_arr])
    ax.set_title("Evaporation vs. Subsurface Boiling Limit")
    ax.set_xlabel("Liquid-Li Jet Velocity")
    ax.set_ylabel("Max Safe CW Beam Power [MW]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.6)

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
    # Draw exact simulated electrode cross-sections in data coordinates [mm]
    specs = t4["column_specs"]
    dom = specs.get("domain", {"z_min_mm": 0.0, "z_max_mm": 65.0, "r_max_mm": 24.0})
    elecs = specs.get("electrodes", {})
    r_top = float(dom["r_max_mm"])
    if "plasma_electrode" in elecs:
        poly_u = np.array(elecs["plasma_electrode"]["polygon_upper_zr_mm"], dtype=float)
        poly_l = poly_u.copy()
        poly_l[:, 1] *= -1.0
        ax.add_patch(Polygon(poly_u, closed=True, facecolor=VIOLET, alpha=0.45, edgecolor=VIOLET, lw=0.8, label="Plasma (+30 kV)"))
        ax.add_patch(Polygon(poly_l, closed=True, facecolor=VIOLET, alpha=0.45, edgecolor=VIOLET, lw=0.8))
    for key, col, lbl in (
        ("puller", AMBER, "Puller (-2 kV)"),
        ("suppressor", CORAL, "Suppressor (-4 kV)"),
        ("ground", MUTED, "Ground (0 V)"),
    ):
        if key in elecs:
            e = elecs[key]
            w_z = e["z_max_mm"] - e["z_min_mm"]
            r_ap = e["r_ap_mm"]
            ax.add_patch(Rectangle((e["z_min_mm"], r_ap), w_z, r_top - r_ap, facecolor=col, alpha=0.45, edgecolor=col, lw=0.8, label=lbl))
            ax.add_patch(Rectangle((e["z_min_mm"], -r_top), w_z, r_top - r_ap, facecolor=col, alpha=0.45, edgecolor=col, lw=0.8))
    ax.set_xlim(dom["z_min_mm"], dom["z_max_mm"])
    ax.set_ylim(-16.0, 16.0)
    ax.set_title("IBSimu Self-Consistent D⁺ Trajectories")
    ax.set_xlabel("Axial Position z [mm]")
    ax.set_ylabel("Radius r [mm]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.2, loc="lower right")

    # Panel 2: Perveance V-curve (Cartesian EmittanceConv RMS normalized emittance vs D+ current)
    ax = axes[1]
    c0 = t4["curves"]["unneutralized_fe0"]
    c85 = t4["curves"]["neutralized_fe85"]
    ax.plot([p["current_ma"] for p in c0], [p["rms_norm_emit_pi_mm_mrad"] for p in c0], color=CORAL, lw=2.2, marker="s", label="Unneutralized (fₑ = 0)")
    ax.plot([p["current_ma"] for p in c85], [p["rms_norm_emit_pi_mm_mrad"] for p in c85], color=CYAN, lw=2.2, marker="o", label="Downstream Neut. (fₑ = 0.85)")
    ax.axhspan(0.27, 0.32, color=GREEN, alpha=0.18, label="IPR Measured ε_n,rms (0.27–0.32)")
    ax.set_title("Cartesian EmittanceConv vs. Current")
    ax.set_xlabel("Nominal Aperture D⁺ Current [mA] (30 keV, 32 kV gap)")
    ax.set_ylabel("ε_rms,norm [π·mm·mrad]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.8)

    # Panel 3: Transmission & exit beam radius
    ax = axes[2]
    ax.plot([p["current_ma"] for p in c85], [p["transmission_fraction"] * 100.0 for p in c85], color=GREEN, lw=2.2, marker="o", label="Aperture Transmission [%]")
    ax.set_xlabel("Nominal Aperture D⁺ Current [mA]")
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
    pol_d = [t5a[k]["deltas_vs_isotropic"].get("spin_polarized_vs_unpol_t2_gas_fixed_beam_pct", t5a[k]["deltas_vs_isotropic"]["spin_polarized_fixed_beam_pct"]) for k in keys]
    ax.bar(x - 0.18, rel_d, width=0.34, color=CORAL, label="300 keV 6D Solid TiT vs Iso")
    ax.bar(x + 0.18, pol_d, width=0.34, color=GREEN, label="Cryo T₂ Spin-Pol (0.85) vs Unpol T₂")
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

    # Panel 3: Coupled n-gamma bunker ICRP-116 dose attenuation (with Weight Windows ±1σ)
    ax = axes[2]
    b = t5b["bunker_shielding_1e14_ns"]
    rows = b["thickness_scan"]
    c_cm = [r["concrete_cm"] for r in rows]
    ax.errorbar(c_cm, [r["neutron_dose_uSv_h"] for r in rows], yerr=[r.get("neutron_dose_sd_uSv_h", 0.0) for r in rows], color=CYAN, lw=2.2, marker="o", capsize=3, label="Neutron ICRP-116 AP (±1σ)")
    ax.errorbar(c_cm, [r["photon_dose_uSv_h"] for r in rows], yerr=[r.get("photon_dose_sd_uSv_h", 0.0) for r in rows], color=AMBER, lw=2.0, marker="^", capsize=3, label="Secondary Photon (n,γ) (±1σ)")
    ax.errorbar(c_cm, [r["total_dose_uSv_h"] for r in rows], yerr=[r.get("total_dose_sd_uSv_h", 0.0) for r in rows], color=CORAL, lw=2.2, ls="--", capsize=3, label="Total Dose (10¹⁴ n/s)")
    ax.set_yscale("log")
    ax.axhline(10.0, color=GREEN, ls=":", lw=1.3, label="10 µSv/hr Occupational")
    ax.set_title(f"Bunker Weight-Window Dose (TVL = {b['fitted_concrete_tvl_cm']:.1f} cm)")
    ax.set_xlabel("Concrete Thickness (+20 cm B-PE + 5 cm Pb) [cm]")
    ax.set_ylabel("Exterior Dose Rate [µSv/hr]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_track6_plasma_bridge(t6: Dict[str, Any], out_path: Path) -> Path:
    """Fig 6: Maximum 14-MeV Neutron Flux Frontier, Compact HTS Mirror Scaling & OpenMC Spectrum Shootout."""
    if "architecture_frontier" not in t6:
        # Legacy fallback for standalone plasma_bridge_report.json
        fig, axes = _new_fig(1, 2, (13.5, 5.0), "Track 6 — Cold Target → GDT Mirror → TCT Wet-Wood Burner (2D Fokker–Planck Bridge)")
        ax = axes[0]
        lad = t6["te_ladder_180kev"]
        ax.loglog(lad["te_kev"], [r["q_beam"] for r in lad["tct_unpol"]], color=CYAN, lw=2.4, marker="o", label="TCT Unpol")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, facecolor=BG)
        plt.close(fig)
        return out_path

    fig, axes = _new_fig(
        1,
        3,
        (16.6, 5.2),
        "Track 6 — Maximum 14-MeV Neutron Flux Frontier & OpenMC (JENDL-5) Spectrum Shootout",
    )

    # Panel 1: Architecture Frontier — Local High-Energy Flux Phi_{>8 MeV} vs Duty-Averaged Total Rate N_dot
    ax = axes[0]
    archs = t6["architecture_frontier"]
    cat_colors = {
        "Solid Target": CORAL,
        "Solid Target (Upgraded)": AMBER,
        "Windowless Gas Curtain": CYAN,
        "Liquid-Metal Stripping": VIOLET,
        "Sub-Breakeven Warm Plasma": GREEN,
        "Pulsed Pinch Reference": MUTED,
        "Ignition-Class Reference": FG,
    }
    short_names = {
        "solid_tit_ipr": "TiT IPR\n(8% duty)",
        "solid_sct2_besic": "ScT₂+Be/SiC\n(90% duty)",
        "gas_jet_single_60kw": "T₂ Gas 60kW",
        "gas_jet_4beam_240kw": "4-Beam Gas\n240kW",
        "liquid_li_40mev_ifmif": "40 MeV D–Li\n(IFMIF 10MW)",
        "hts_gdt_mirror_unpol": "20T Mirror\n(Q=0.60)",
        "hts_gdt_mirror_spin_pol": "20T Mirror\n+Spin (Q=0.81)",
        "sfs_zpinch_ref": "SFS Z-Pinch\n(1 Hz ref)",
        "tokamak_500mw_ref": "Tokamak\n500 MW_fus",
    }
    offsets = {
        "solid_tit_ipr": (8, -14),
        "solid_sct2_besic": (8, -10),
        "gas_jet_single_60kw": (8, -12),
        "gas_jet_4beam_240kw": (-14, 12),
        "liquid_li_40mev_ifmif": (-64, 10),
        "hts_gdt_mirror_unpol": (-64, -30),
        "hts_gdt_mirror_spin_pol": (-66, 14),
        "sfs_zpinch_ref": (8, -14),
        "tokamak_500mw_ref": (-12, -28),
    }
    for a in archs:
        col = cat_colors.get(a["category"], CYAN)
        mk = "*" if "hts_gdt" in a["key"] else ("D" if "ref" in a["key"] else "o")
        ms = 145 if "hts_gdt" in a["key"] else 75
        ax.scatter(
            a["duty_avg_yield_n_s"],
            a["duty_avg_high_e_flux_n_cm2_s"],
            c=col,
            marker=mk,
            s=ms,
            edgecolors=BG,
            linewidths=0.8,
            zorder=5,
        )
        dx, dy = offsets.get(a["key"], (6, 6))
        ax.annotate(
            short_names.get(a["key"], a["name"]),
            (a["duty_avg_yield_n_s"], a["duty_avg_high_e_flux_n_cm2_s"]),
            xytext=(dx, dy),
            textcoords="offset points",
            color=FG,
            fontsize=7.3,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5e10, 5e21)
    ax.set_ylim(5e8, 8e14)
    ax.set_title("High-Energy Flux vs. Total Rate (Duty-Avg)")
    ax.set_xlabel("Duty-Averaged Total Neutron Rate Ṅ [n/s]")
    ax.set_ylabel("Local High-Energy Flux Φ (>8 MeV) [n/cm²/s]")

    # Panel 2: Compact HTS Mirror turning-point 14.1 MeV flux vs Te & B_throat (Q < 1 beats tokamak!)
    ax = axes[1]
    msw = t6["compact_hts_mirror_flux_sweep"]
    b_colors = {12.0: MUTED, 16.0: CYAN, 20.0: GREEN, 25.0: AMBER}
    for bt in (12.0, 16.0, 20.0, 25.0):
        pts = sorted([r for r in msw if abs(r["b_throat_t"] - bt) < 0.1], key=lambda r: r["te_kev"])
        ax.plot(
            [p["te_kev"] for p in pts],
            [p["peak_14mev_flux_spin_pol_n_cm2_s"] * 1e-14 for p in pts],
            color=b_colors[bt],
            lw=2.2,
            marker="o",
            ms=5.5,
            label=f"B_throat = {bt:.0f} T (R_w={pts[0]['r_wall_m']*100:.0f} cm)",
        )
    tok_phi = t6["summary"]["tokamak_500mw_wall_14mev_flux_n_cm2_s"] * 1e-14
    ax.axhline(tok_phi, color=CORAL, ls="--", lw=1.5, label=f"500 MW Tokamak Wall ({tok_phi:.2f}×10¹⁴)")
    ax.set_title("Sub-Breakeven HTS Mirror Flux (20 MW NBI)")
    ax.set_xlabel("Warm Plasma Electron Temp Tₑ [keV] (Q_beam < 1)")
    ax.set_ylabel("Peak Turning-Point 14.1 MeV Flux [10¹⁴ n/cm²/s]")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.4, loc="upper left")

    # Panel 3: Real OpenMC (JENDL-5) 5-Spectrum & Multiplier Shootout on Th-230 & Hg-198 (±1σ)
    ax = axes[2]
    sh = t6["openmc_spectrum_shootout"]["shootout_by_target"]
    spec_order = [
        ("dt_14mev_bare", "Bare\n14.1 D–T"),
        ("dt_14mev_be_mult", "D–T +\n10cm Be"),
        ("dt_14mev_leu_booster", "D–T +\nLEU Boost"),
        ("d_li_40mev_stripping", "40 MeV\nD–Li*"),
        ("spallation_500mev_p_pb", "500 MeV\np–Pb"),
    ]
    x = np.arange(len(spec_order))
    th_r = [sh["th230"][sk]["n2n_ratio_vs_bare_dt"] for sk, _ in spec_order]
    th_sd = [sh["th230"][sk]["n2n_ratio_vs_bare_dt_sd"] for sk, _ in spec_order]
    hg_r = [sh["hg198"][sk]["n2n_ratio_vs_bare_dt"] for sk, _ in spec_order]
    hg_sd = [sh["hg198"][sk]["n2n_ratio_vs_bare_dt_sd"] for sk, _ in spec_order]
    ax.bar(x - 0.18, th_r, yerr=th_sd, capsize=3, width=0.34, color=CYAN, label="²³⁰Th(n,2n) → ²²⁵Ac (E_th 6.8 MeV)")
    ax.bar(x + 0.18, hg_r, yerr=hg_sd, capsize=3, width=0.34, color=AMBER, label="¹⁹⁸Hg(n,2n) → ¹⁹⁷Au (E_th 8.5 MeV)")
    ax.axhline(1.0, color=GREEN, ls="--", lw=1.2, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in spec_order], fontsize=7.8)
    ax.set_ylim(0, max(max(th_r), max(hg_r)) * 1.24)
    ax.set_title("OpenMC (JENDL-5) Spectrum Shootout / Source n")
    ax.set_ylabel("(n,2n) Yield Relative to Bare 14.1 MeV D–T")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.4, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path
