"""Novel Study B: Full 3-Code Closed Loop (OpenFOAM Thermal Blooming -> 6D MC Source -> OpenMC SHINE Hybrid).

Closes the feedback loop between supersonic T2 gas-jet CFD (`rhoPimpleFoam`), 3D deuteron
slowing-down (`beam_source.py`), and subcritical LEU uranyl-sulfate fission neutronics
(`OpenMC 0.16`, k_eff = 0.9558) across high-throughput fluid levers:
  - Baseline Mach 3.0, 2.5 kPa at 30 / 60 / 100 kW (300 keV D+)
  - Pressure Lever (3x): 7.5 kPa, Mach 3.0 at 60 kW
  - Mach Lever (1.5x): Mach 4.5, 2.5 kPa at 60 kW
  - Combined High-Throughput Jet: Mach 4.0, 7.5 kPa at 100 kW

Quantifies BOTH:
  1. How thermal blooming stretches the neutron emission zone axially and alters
     subcritical source importance psi* and axial fission power peaking in the TSV.
  2. Which fluid levers (pressure vs. Mach vs. combined) recover Mo-99 Ci/kW-beam
     and peak Mo-99 batch throughput!
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_t2_gas_target,
    simulate_beam_target_mc,
)
from .constants import CI_TO_BQ, R_T2
from .gas_jet_cfd import _create_supersonic_t2_case, _run_openfoam_case
from .hybrid_bunker import LAMBDA_MO99_S, YIELD_MO99_U235, _build_shine_tsv_model
from .ipr_neutronics import resolve_cross_sections_path

SCENARIOS = [
    # (key, label, power_kw, mach_in, p_in_pa, t_in_k)
    ("base_30kW_M3_2.5kPa", "Baseline 30 kW (M=3.0, 2.5 kPa)", 30.0, 3.0, 2500.0, 150.0),
    ("base_60kW_M3_2.5kPa", "Baseline 60 kW (M=3.0, 2.5 kPa)", 60.0, 3.0, 2500.0, 150.0),
    ("base_100kW_M3_2.5kPa", "Baseline 100 kW (M=3.0, 2.5 kPa)", 100.0, 3.0, 2500.0, 150.0),
    ("lever_highP_60kW_M3_7.5kPa", "Pressure 3x: 60 kW (M=3.0, 7.5 kPa)", 60.0, 3.0, 7500.0, 150.0),
    ("lever_highM_60kW_M4.5_2.5kPa", "Mach 1.5x: 60 kW (M=4.5, 2.5 kPa)", 60.0, 4.5, 2500.0, 150.0),
    ("lever_combo_100kW_M4_7.5kPa", "Combined: 100 kW (M=4.0, 7.5 kPa)", 100.0, 4.0, 7500.0, 150.0),
]


def step1_cfd_export_sources(
    run_dir: Path,
    beam_energy_kev: float = 300.0,
    length_m: float = 0.25,
    radius_m: float = 0.024,
    beam_core_r_m: float = 0.008,
    n_axial_zones: int = 10,
    max_picard_iters: int = 5,
    relax_omega: float = 0.55,
) -> Dict[str, Any]:
    """Run inside `beam-fusion-cfd:latest`: 2-way OpenFOAM blooming + export 6D HDF5 sources."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    src_dir = run_dir / "sources"
    src_dir.mkdir(exist_ok=True)

    z_edges = np.linspace(0.0, length_m, n_axial_zones + 1)
    r_edges = np.array([0.0, beam_core_r_m, radius_m], dtype=np.float64)

    def _make_density_fn(fields: Dict[str, np.ndarray], rho_nom: float):
        cc = fields["C"]
        r_cc = np.hypot(cc[:, 0], cc[:, 1])
        z_cc = cc[:, 2]
        rho_cc = fields["rho"]
        r_grid = np.linspace(0.0, radius_m, 14)
        z_grid = np.linspace(0.0, length_m, 36)
        rho_tab = np.full((len(r_grid) - 1, len(z_grid) - 1), rho_nom, dtype=np.float64)
        for ir in range(len(r_grid) - 1):
            rm = (r_cc >= r_grid[ir]) & (r_cc < r_grid[ir + 1] + 1e-9)
            for iz in range(len(z_grid) - 1):
                zm = rm & (z_cc >= z_grid[iz]) & (z_cc < z_grid[iz + 1] + 1e-9)
                if np.any(zm):
                    rho_tab[ir, iz] = float(np.mean(rho_cc[zm]))

        def _scale(r_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
            ir = np.clip(np.searchsorted(r_grid, r_arr) - 1, 0, rho_tab.shape[0] - 1)
            iz = np.clip(np.searchsorted(z_grid, z_arr) - 1, 0, rho_tab.shape[1] - 1)
            return rho_tab[ir, iz] / rho_nom

        return _scale

    def _mc_zone_powers(mc_res) -> np.ndarray:
        dr_area = math.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
        dz_len = z_edges[1:] - z_edges[:-1]
        vol = np.outer(dr_area, dz_len)
        return np.sum(mc_res.q_vol_w_m3 * vol, axis=0)

    records: List[Dict[str, Any]] = []
    for key, label, p_kw, mach_in, p_in_pa, t_in_k in SCENARIOS:
        rho_nom = p_in_pa / (R_T2 * t_in_k)
        current_ma = (p_kw * 1e3) / beam_energy_kev
        beam = BeamSpec(
            energy_kev=beam_energy_kev,
            current_ma=current_ma,
            sigma_x_m=beam_core_r_m * 0.42,
            sigma_y_m=beam_core_r_m * 0.42,
            divergence_rad=0.004,
        )

        # 1-way frozen cold density reference
        t_cold = make_t2_gas_target(p_in_pa, t_in_k, length_m=length_m)
        mc_frozen = simulate_beam_target_mc(
            beam,
            t_cold,
            n_ions=5_000,
            n_neutrons_export=40_000,
            seed=801,
            r_edges_m=r_edges,
            z_edges_m=z_edges,
            target_origin_cm=(0.0, 0.0, -12.5),
        )
        frozen_h5 = export_openmc_file_source(mc_frozen, src_dir / f"{key}_frozen.h5")

        # 2-way coupled OpenFOAM Picard loop
        q_cur = _mc_zone_powers(mc_frozen)
        residual = 1.0
        mc_hot = mc_frozen
        fields = None
        for it in range(1, max_picard_iters + 1):
            cdir = run_dir / f"of_{key}_it{it}"
            _create_supersonic_t2_case(
                cdir,
                p_in_pa=p_in_pa,
                t_in_k=t_in_k,
                mach_in=mach_in,
                length_m=length_m,
                radius_m=radius_m,
                beam_core_r_m=beam_core_r_m,
                n_axial_zones=n_axial_zones,
                zone_powers_w=q_cur.tolist(),
                end_time_s=3.8e-4,
            )
            fields = _run_openfoam_case(cdir)
            scale_fn = _make_density_fn(fields, rho_nom)
            t_hot = make_t2_gas_target(p_in_pa, t_in_k, length_m=length_m, density_scale_fn=scale_fn)
            mc_hot = simulate_beam_target_mc(
                beam,
                t_hot,
                n_ions=5_000,
                n_neutrons_export=40_000,
                seed=801 + it,
                r_edges_m=r_edges,
                z_edges_m=z_edges,
                target_origin_cm=(0.0, 0.0, -12.5),
            )
            q_new = _mc_zone_powers(mc_hot)
            residual = float(np.linalg.norm(q_new - q_cur) / max(float(np.linalg.norm(q_new)), 1e-12))
            q_cur = (1.0 - relax_omega) * q_cur + relax_omega * q_new
            shutil.rmtree(cdir, ignore_errors=True)
            if residual < 0.025:
                break

        hot_h5 = export_openmc_file_source(mc_hot, src_dir / f"{key}_bloomed.h5")
        cc = fields["C"]
        core = np.hypot(cc[:, 0], cc[:, 1]) <= beam_core_r_m
        # Axial spread of emitted neutrons [cm]
        z_std_frozen = float(np.std(mc_frozen.positions_cm[:, 2]))
        z_std_bloomed = float(np.std(mc_hot.positions_cm[:, 2]))
        z_mean_bloomed = float(np.mean(mc_hot.positions_cm[:, 2]))

        records.append(
            {
                "key": key,
                "label": label,
                "beam_power_kw": p_kw,
                "mach_in": mach_in,
                "p_in_pa": p_in_pa,
                "picard_residual": residual,
                "core_min_rho_ratio": float(np.min(fields["rho"][core]) / rho_nom),
                "core_max_temp_k": float(np.max(fields["T"][core])),
                "frozen_yield_n_s": mc_frozen.total_yield_n_s,
                "bloomed_yield_n_s": mc_hot.total_yield_n_s,
                "blooming_yield_ratio": mc_hot.total_yield_n_s / max(mc_frozen.total_yield_n_s, 1e-30),
                "burnthrough_fraction": max(0.0, 1.0 - mc_hot.deposited_power_w / max(mc_hot.beam_power_w, 1e-12)),
                "z_std_frozen_cm": z_std_frozen,
                "z_std_bloomed_cm": z_std_bloomed,
                "z_mean_bloomed_cm": z_mean_bloomed,
                "frozen_h5": str(frozen_h5.relative_to(run_dir)),
                "bloomed_h5": str(hot_h5.relative_to(run_dir)),
            }
        )

    meta = {"beam_energy_kev": beam_energy_kev, "scenarios": records}
    (run_dir / "step1_cfd_manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


def step2_openmc_shine_eval(
    run_dir: Path,
    library: str = "endfb80",
    u_conc_g_l: float = 128.0,
    batches: int = 16,
    particles: int = 12_000,
) -> Dict[str, Any]:
    """Run inside `marathon-neutronics:latest`: drive SHINE TSV with every CFD-exported 6D FileSource."""
    import openmc

    run_dir = Path(run_dir).resolve()
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

    manifest = json.loads((run_dir / "step1_cfd_manifest.json").read_text())
    t_irrad_s = 5.5 * 86400.0
    t_cal_s = 6.0 * 86400.0

    def _eval_source(h5_path: Path, source_rate_n_s: float, sub_dir: Path) -> Dict[str, Any]:
        sub_dir.mkdir(parents=True, exist_ok=True)
        geom, mats, c_sol = _build_shine_tsv_model(u_conc_g_l, xs_path)
        t_fiss = openmc.Tally(name="tsv_fiss")
        t_fiss.filters = [openmc.CellFilter([c_sol]), openmc.ParticleFilter(["neutron"])]
        t_fiss.scores = ["fission", "nu-fission", "heating"]

        # 10 axial bins along the 65 cm tall TSV to measure axial fission peaking factor!
        ax_mesh = openmc.RegularMesh()
        ax_mesh.lower_left = [-25.0, -25.0, -32.5]
        ax_mesh.upper_right = [25.0, 25.0, +32.5]
        ax_mesh.dimension = [1, 1, 10]
        t_ax = openmc.Tally(name="ax_fiss")
        t_ax.filters = [openmc.MeshFilter(ax_mesh), openmc.ParticleFilter(["neutron"])]
        t_ax.scores = ["fission"]

        st = openmc.Settings()
        st.run_mode = "fixed source"
        st.batches = batches
        st.particles = particles
        st.source = openmc.FileSource(str(h5_path))

        sp_p = openmc.Model(
            geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies([t_fiss, t_ax])
        ).run(cwd=str(sub_dir), output=False)

        with openmc.StatePoint(sp_p) as sp:
            df = sp.get_tally(name="tsv_fiss").get_pandas_dataframe()
            ax_f = sp.get_tally(name="ax_fiss").mean.ravel()

        fiss_per_n = float(df[df["score"] == "fission"]["mean"].sum())
        nu_fiss_per_n = float(df[df["score"] == "nu-fission"]["mean"].sum())
        heat_ev_per_n = float(df[df["score"] == "heating"]["mean"].sum())

        m_sub = 1.0 + nu_fiss_per_n
        p_fiss_kwth = (heat_ev_per_n * 1.602176634e-19 * source_rate_n_s) * 1e-3
        mo99_eob_ci = (
            fiss_per_n * source_rate_n_s * YIELD_MO99_U235 * (1.0 - math.exp(-LAMBDA_MO99_S * t_irrad_s))
        ) / CI_TO_BQ
        mo99_6d_ci = mo99_eob_ci * math.exp(-LAMBDA_MO99_S * t_cal_s)
        ax_peak = float(np.max(ax_f) / max(float(np.mean(ax_f)), 1e-30))

        return {
            "fission_per_source_n": fiss_per_n,
            "subcritical_M": m_sub,
            "fission_power_kwth": p_fiss_kwth,
            "mo99_6day_ci": mo99_6d_ci,
            "axial_fission_peaking_factor": ax_peak,
        }

    combined_rows: List[Dict[str, Any]] = []
    for rec in manifest["scenarios"]:
        key = rec["key"]
        ev_frozen = _eval_source(run_dir / rec["frozen_h5"], rec["frozen_yield_n_s"], run_dir / f"mc_{key}_frozen")
        ev_bloom = _eval_source(run_dir / rec["bloomed_h5"], rec["bloomed_yield_n_s"], run_dir / f"mc_{key}_bloomed")
        # Relative importance ratio: how much the axial blooming shifts fissions per source neutron!
        psi_ratio = ev_bloom["fission_per_source_n"] / max(ev_frozen["fission_per_source_n"], 1e-30)
        mo99_per_kw_bloom = ev_bloom["mo99_6day_ci"] / rec["beam_power_kw"]
        mo99_per_kw_frozen = ev_frozen["mo99_6day_ci"] / rec["beam_power_kw"]
        combined_rows.append(
            {
                **rec,
                "frozen_shine": ev_frozen,
                "bloomed_shine": ev_bloom,
                "source_importance_shift_ratio": psi_ratio,
                "mo99_6day_ci_per_kw_frozen": mo99_per_kw_frozen,
                "mo99_6day_ci_per_kw_bloomed": mo99_per_kw_bloom,
            }
        )

    # Lever recovery ratios at 60 kW & 100 kW
    by_k = {r["key"]: r for r in combined_rows}
    report = {
        "u_conc_g_l": u_conc_g_l,
        "scenarios": combined_rows,
        "lever_recovery_summary": {
            "pressure_3x_60kW_mo99_multiplier": by_k["lever_highP_60kW_M3_7.5kPa"]["bloomed_shine"]["mo99_6day_ci"]
            / max(by_k["base_60kW_M3_2.5kPa"]["bloomed_shine"]["mo99_6day_ci"], 1e-30),
            "mach_1_5x_60kW_mo99_multiplier": by_k["lever_highM_60kW_M4.5_2.5kPa"]["bloomed_shine"]["mo99_6day_ci"]
            / max(by_k["base_60kW_M3_2.5kPa"]["bloomed_shine"]["mo99_6day_ci"], 1e-30),
            "combined_100kW_mo99_multiplier": by_k["lever_combo_100kW_M4_7.5kPa"]["bloomed_shine"]["mo99_6day_ci"]
            / max(by_k["base_100kW_M3_2.5kPa"]["bloomed_shine"]["mo99_6day_ci"], 1e-30),
            "peak_mo99_6day_ci_single_unit": max(r["bloomed_shine"]["mo99_6day_ci"] for r in combined_rows),
        },
    }
    (run_dir / "study_b_report.json").write_text(json.dumps(report, indent=2))
    return report
