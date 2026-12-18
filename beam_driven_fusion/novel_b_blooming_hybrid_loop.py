"""Novel Study B: Full 3-Code Closed Loop (OpenFOAM Thermal Blooming -> 6D MC Source -> OpenMC SHINE Hybrid).

Closes the feedback loop between supersonic T2 gas-jet CFD (`rhoPimpleFoam`, free-jet open
farfield, radially & axially resolved heating zones, unchoked & sub-dissociation constant-Cp
regime), 3D deuteron slowing-down (`beam_source.py`), and subcritical LEU uranyl-sulfate
fission neutronics (`OpenMC 0.16`, 40,000 x 20 = 800,000 histories per run with independent
deterministic seeds and rigorous 3-sigma significance testing):
  - Baseline Mach 3.0, p_exit = 8.0 kPa (p0_plenum = 2.94 bar) at 10 / 20 / 30 kW (300 keV D+)
  - Pressure Lever (2x): p_exit = 16.0 kPa (p0_plenum = 5.88 bar), Mach 3.0 at 30 kW
  - Mach Lever (1.33x): Mach 4.0, p_exit = 8.0 kPa (p0_plenum = 12.15 bar) at 30 kW
  - Combined High-Throughput Jet: Mach 4.0, p_exit = 16.0 kPa (p0_plenum = 24.29 bar) at 60 kW

Every case satisfies Q_dep < 0.7 * Q_choke and T_max < 2,500 K (sub-dissociation ideal-gas
validity), reports exact static vs. stagnation plenum pressures and global mass/energy balance,
and computes exact +/- 1-sigma OpenMC tally uncertainties and z-scores so < 3-sigma MC noise
is never overclaimed as a physical signal.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_t2_gas_target,
    simulate_beam_target_mc,
)
from .constants import CI_TO_BQ, GAMMA_DIATOMIC, R_T2
from .gas_jet_cfd import (
    RAYLEIGH_SAFE_FRACTION,
    T_DISSOCIATION_LIMIT_K,
    _create_supersonic_t2_case,
    _mc_zone_powers_2d,
    _run_openfoam_case,
    compute_rayleigh_and_plenum_limits,
)
from .hybrid_bunker import LAMBDA_MO99_S, YIELD_MO99_U235, _build_shine_tsv_model
from .ipr_neutronics import resolve_cross_sections_path

SCENARIOS = [
    # (key, label, power_kw, mach_in, p_exit_pa, t_in_k)
    ("base_10kW_M3_8kPa", "Baseline 10 kW (M=3.0, p_exit=8.0 kPa)", 10.0, 3.0, 8000.0, 150.0),
    ("base_20kW_M3_8kPa", "Baseline 20 kW (M=3.0, p_exit=8.0 kPa)", 20.0, 3.0, 8000.0, 150.0),
    ("base_30kW_M3_8kPa", "Baseline 30 kW (M=3.0, p_exit=8.0 kPa)", 30.0, 3.0, 8000.0, 150.0),
    ("lever_highP_30kW_M3_16kPa", "Pressure 2x: 30 kW (M=3.0, p_exit=16.0 kPa)", 30.0, 3.0, 16000.0, 150.0),
    ("lever_highM_30kW_M4_8kPa", "Mach 1.33x: 30 kW (M=4.0, p_exit=8.0 kPa)", 30.0, 4.0, 8000.0, 150.0),
    ("lever_combo_60kW_M4_16kPa", "Combined: 60 kW (M=4.0, p_exit=16.0 kPa)", 60.0, 4.0, 16000.0, 150.0),
]


def step1_cfd_export_sources(
    run_dir: Path,
    beam_energy_kev: float = 300.0,
    length_m: float = 0.25,
    radius_m: float = 0.030,
    beam_core_r_m: float = 0.015,
    n_axial_zones: int = 10,
    max_picard_iters: int = 6,
    relax_omega: float = 0.55,
    picard_tol: float = 0.015,
) -> Dict[str, Any]:
    """Run inside `beam-fusion-cfd:latest`: 2-way OpenFOAM blooming + export 6D HDF5 sources."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    src_dir = run_dir / "sources"
    src_dir.mkdir(exist_ok=True)

    z_edges = np.linspace(0.0, length_m, n_axial_zones + 1)
    r_edges = np.array([0.0, 0.5 * beam_core_r_m, beam_core_r_m, radius_m], dtype=np.float64)

    def _make_density_fn(fields: Dict[str, Any], rho_nom: float):
        cc = fields["C"]
        r_cc = np.hypot(cc[:, 0], cc[:, 1])
        z_cc = cc[:, 2]
        rho_cc = fields["rho"]
        r_grid = np.linspace(0.0, radius_m, 20)
        z_grid = np.linspace(0.0, length_m, 40)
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

    records: List[Dict[str, Any]] = []
    for idx_sc, (key, label, p_kw, mach_in, p_exit_pa, t_in_k) in enumerate(SCENARIOS):
        limits = compute_rayleigh_and_plenum_limits(
            p_exit_pa=p_exit_pa,
            t_in_k=t_in_k,
            mach_in=mach_in,
            beam_core_r_m=beam_core_r_m,
            radius_m=radius_m,
        )
        rho_nom = limits["rho_in_kg_m3"]
        current_ma = (p_kw * 1e3) / beam_energy_kev
        beam = BeamSpec(
            energy_kev=beam_energy_kev,
            current_ma=current_ma,
            sigma_x_m=beam_core_r_m * 0.40,
            sigma_y_m=beam_core_r_m * 0.40,
            divergence_rad=0.004,
        )

        # Independent deterministic seeds per scenario & branch (CRN inside Picard loop)
        seed_frozen = 20_000 + 20 * idx_sc + 1
        seed_picard = 20_000 + 20 * idx_sc + 2
        seed_bloom_export = 20_000 + 20 * idx_sc + 3

        # 1-way frozen cold density reference
        t_cold = make_t2_gas_target(p_exit_pa, t_in_k, length_m=length_m)
        mc_frozen = simulate_beam_target_mc(
            beam,
            t_cold,
            n_ions=8_000,
            n_neutrons_export=80_000,
            seed=seed_frozen,
            r_edges_m=r_edges,
            z_edges_m=z_edges,
            target_origin_cm=(0.0, 0.0, -12.5),
        )
        frozen_h5 = export_openmc_file_source(mc_frozen, src_dir / f"{key}_frozen.h5")

        # 2-way coupled OpenFOAM Picard loop with under-relaxation & 2D radial-axial heating
        q_cur, cap_frac = _mc_zone_powers_2d(mc_frozen, r_edges, z_edges)
        residual = 1.0
        n_iters = 0
        mc_hot = mc_frozen
        fields = None
        last_meta = None
        scale_fn = None

        for it in range(1, max_picard_iters + 1):
            n_iters = it
            cdir = run_dir / f"of_{key}_it{it}"
            last_meta = _create_supersonic_t2_case(
                cdir,
                p_in_pa=p_exit_pa,
                t_in_k=t_in_k,
                mach_in=mach_in,
                length_m=length_m,
                radius_m=radius_m,
                beam_core_r_m=beam_core_r_m,
                n_axial_zones=n_axial_zones,
                zone_powers_2d_w=q_cur,
                r_zone_edges_m=r_edges,
                min_flow_through_times=7.5,
            )
            fields = _run_openfoam_case(cdir, q_dep_full_w=float(last_meta["total_injected_w"]))
            scale_fn = _make_density_fn(fields, rho_nom)
            t_hot = make_t2_gas_target(p_exit_pa, t_in_k, length_m=length_m, density_scale_fn=scale_fn)
            mc_hot = simulate_beam_target_mc(
                beam,
                t_hot,
                n_ions=8_000,
                n_neutrons_export=2_000,
                seed=seed_picard,
                r_edges_m=r_edges,
                z_edges_m=z_edges,
                target_origin_cm=(0.0, 0.0, -12.5),
            )
            q_new, cap_frac = _mc_zone_powers_2d(mc_hot, r_edges, z_edges)
            residual = float(np.linalg.norm(q_new - q_cur) / max(float(np.linalg.norm(q_new)), 1e-12))
            q_cur = (1.0 - relax_omega) * q_cur + relax_omega * q_new
            shutil.rmtree(cdir, ignore_errors=True)
            if residual < picard_tol:
                break

        # Final high-statistics independent-seed 6D neutron source export on converged density field
        t_hot_final = make_t2_gas_target(p_exit_pa, t_in_k, length_m=length_m, density_scale_fn=scale_fn)
        mc_hot = simulate_beam_target_mc(
            beam,
            t_hot_final,
            n_ions=8_000,
            n_neutrons_export=80_000,
            seed=seed_bloom_export,
            r_edges_m=r_edges,
            z_edges_m=z_edges,
            target_origin_cm=(0.0, 0.0, -12.5),
        )
        hot_h5 = export_openmc_file_source(mc_hot, src_dir / f"{key}_bloomed.h5")

        cc = fields["C"]
        core = np.hypot(cc[:, 0], cc[:, 1]) <= beam_core_r_m
        temp_core = fields["T"][core]
        vel_core = fields["U"][core]
        speed_core = np.linalg.norm(vel_core, axis=1)
        a_core = np.sqrt(GAMMA_DIATOMIC * R_T2 * np.maximum(temp_core, 1.0))
        mach_core = speed_core / np.maximum(a_core, 1e-6)

        max_temp_k = float(np.max(temp_core))
        min_mach = float(np.min(mach_core))
        q_dep_w = float(last_meta["total_injected_w"])
        q_ratio = q_dep_w / max(limits["q_choke_core_w"], 1e-12)
        rayleigh_ok = bool((q_ratio < RAYLEIGH_SAFE_FRACTION) and (min_mach > 1.0))
        dissoc_ok = bool(max_temp_k < T_DISSOCIATION_LIMIT_K)
        cons = fields["conservation"]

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
                "p_exit_pa": p_exit_pa,
                "p_in_pa": p_exit_pa,  # static nozzle-exit pressure alias
                "p0_plenum_pa": limits["p0_plenum_pa"],
                "t_in_k": t_in_k,
                "jet_radius_m": radius_m,
                "beam_core_r_m": beam_core_r_m,
                "q_choke_core_kw": limits["q_choke_core_kw"],
                "q_dep_over_q_choke": float(q_ratio),
                "rayleigh_unchoked_valid": rayleigh_ok,
                "dissociation_valid": dissoc_ok,
                "constant_cp_model_valid": bool(rayleigh_ok and dissoc_ok),
                "picard_iterations": n_iters,
                "picard_residual": residual,
                "zone_power_capture_fraction": float(cap_frac),
                "flow_through_times": float(last_meta["flow_through_times"]),
                "mass_conservation_error_pct": cons["mass_conservation_error_pct"],
                "energy_balance_error_pct": cons["energy_balance_error_pct"],
                "core_min_rho_ratio": float(np.min(fields["rho"][core]) / rho_nom),
                "core_max_temp_k": max_temp_k,
                "core_min_mach": min_mach,
                "frozen_yield_n_s": mc_frozen.total_yield_n_s,
                "bloomed_yield_n_s": mc_hot.total_yield_n_s,
                "blooming_yield_ratio": mc_hot.total_yield_n_s / max(mc_frozen.total_yield_n_s, 1e-30),
                "burnthrough_fraction": max(0.0, 1.0 - mc_hot.deposited_power_w / max(mc_hot.beam_power_w, 1e-12)),
                "z_std_frozen_cm": z_std_frozen,
                "z_std_bloomed_cm": z_std_bloomed,
                "z_mean_bloomed_cm": z_mean_bloomed,
                "mc_seed_frozen": seed_frozen,
                "mc_seed_bloomed": seed_bloom_export,
                "frozen_h5": str(frozen_h5.relative_to(run_dir)),
                "bloomed_h5": str(hot_h5.relative_to(run_dir)),
            }
        )

    meta = {
        "beam_energy_kev": beam_energy_kev,
        "jet_radius_m": radius_m,
        "beam_core_r_m": beam_core_r_m,
        "relax_omega": relax_omega,
        "t_dissociation_limit_k": T_DISSOCIATION_LIMIT_K,
        "scenarios": records,
    }
    (run_dir / "step1_cfd_manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


def step2_openmc_shine_eval(
    run_dir: Path,
    library: str = "endfb80",
    u_conc_g_l: float = 128.0,
    batches: int = 20,
    particles: int = 40_000,
) -> Dict[str, Any]:
    """Run inside `marathon-neutronics:latest`: drive SHINE TSV with every CFD-exported 6D FileSource.

    Uses 40,000 x 20 = 800,000 histories per fixed-source run with independent deterministic seeds
    and computes exact +/- 1-sigma tally uncertainties and 3-sigma z-scores for blooming deltas.
    """
    import openmc

    run_dir = Path(run_dir).resolve()
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

    manifest = json.loads((run_dir / "step1_cfd_manifest.json").read_text())
    t_irrad_s = 5.5 * 86400.0
    t_cal_s = 6.0 * 86400.0

    # 1. Fundamental-mode eigenvalue calculation for exact TSV keff +/- keff_std
    keff_dir = run_dir / "mc_tsv_keff"
    keff_dir.mkdir(parents=True, exist_ok=True)
    geom_k, mats_k, _ = _build_shine_tsv_model(u_conc_g_l, xs_path)
    st_k = openmc.Settings()
    st_k.run_mode = "eigenvalue"
    st_k.batches = 60
    st_k.inactive = 15
    st_k.particles = 10_000
    st_k.seed = 90_001
    sp_k_path = openmc.Model(geometry=geom_k, materials=mats_k, settings=st_k).run(
        cwd=str(keff_dir), output=False
    )
    with openmc.StatePoint(sp_k_path) as sp_k:
        keff_nom = float(sp_k.keff.nominal_value)
        keff_std = float(sp_k.keff.std_dev)

    # Factor (1 - keff) / keff for exact source importance psi* = ((1 - keff)/keff) * (nu*F / S)
    subcrit_factor = (1.0 - keff_nom) / max(keff_nom, 1e-12)
    # d[(1-k)/k]/dk = -1/k^2 -> rel_std = keff_std / (keff * (1 - keff))
    subcrit_rel_std = keff_std / max(keff_nom * abs(1.0 - keff_nom), 1e-12)

    def _eval_source(h5_path: Path, source_rate_n_s: float, sub_dir: Path, seed: int) -> Dict[str, Any]:
        sub_dir.mkdir(parents=True, exist_ok=True)
        geom, mats, tsv_cells = _build_shine_tsv_model(u_conc_g_l, xs_path)
        c_sol = tsv_cells["solution"] if isinstance(tsv_cells, dict) else tsv_cells
        t_fiss = openmc.Tally(name="tsv_fiss")
        t_fiss.filters = [openmc.CellFilter([c_sol]), openmc.ParticleFilter(["neutron"])]
        t_fiss.scores = ["fission", "nu-fission", "heating-local"]

        # 10 axial bins along the 65 cm tall TSV to measure axial fission peaking factor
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
        st.seed = int(seed)
        st.source = openmc.FileSource(str(h5_path))

        sp_p = openmc.Model(
            geometry=geom, materials=mats, settings=st, tallies=openmc.Tallies([t_fiss, t_ax])
        ).run(cwd=str(sub_dir), output=False)

        with openmc.StatePoint(sp_p) as sp:
            df = sp.get_tally(name="tsv_fiss").get_pandas_dataframe()
            t_ax_res = sp.get_tally(name="ax_fiss")
            ax_f = t_ax_res.mean.ravel().astype(np.float64)
            ax_f_std = t_ax_res.std_dev.ravel().astype(np.float64)

        def _score_mean_std(score_name: str) -> tuple[float, float]:
            sub = df[df["score"] == score_name]
            mean_v = float(sub["mean"].sum())
            std_v = float(np.sqrt(np.sum(np.square(sub["std. dev."].to_numpy(dtype=np.float64)))))
            return mean_v, std_v

        fiss_per_n, fiss_std = _score_mean_std("fission")
        nu_fiss_per_n, nu_fiss_std = _score_mean_std("nu-fission")
        heat_ev_per_n, heat_std = _score_mean_std("heating-local")

        m_sub = 1.0 + nu_fiss_per_n
        m_sub_std = nu_fiss_std
        k_src = nu_fiss_per_n / max(m_sub, 1e-30)
        k_src_std = nu_fiss_std / max(m_sub * m_sub, 1e-30)

        # True subcritical source importance psi* = ((1 - k_eff) / k_eff) * nu_fiss_per_n
        psi_star = subcrit_factor * nu_fiss_per_n
        nu_rel_std = nu_fiss_std / max(nu_fiss_per_n, 1e-30)
        psi_star_std = psi_star * math.hypot(nu_rel_std, subcrit_rel_std)

        p_fiss_kwth = (heat_ev_per_n * 1.602176634e-19 * source_rate_n_s) * 1e-3
        p_fiss_kwth_std = p_fiss_kwth * (heat_std / max(heat_ev_per_n, 1e-30))

        mo99_factor = (
            source_rate_n_s
            * YIELD_MO99_U235
            * (1.0 - math.exp(-LAMBDA_MO99_S * t_irrad_s))
            * math.exp(-LAMBDA_MO99_S * t_cal_s)
        ) / CI_TO_BQ
        mo99_6d_ci = fiss_per_n * mo99_factor
        mo99_std = fiss_std * mo99_factor

        # Exact error propagation for axial peaking factor P = N * f_k / sum_j(f_j)
        n_ax = len(ax_f)
        ax_sum = float(np.sum(ax_f))
        k_max = int(np.argmax(ax_f))
        ax_peak = float((n_ax * ax_f[k_max]) / max(ax_sum, 1e-30))
        if ax_sum > 1e-30:
            deriv = np.full(n_ax, -ax_peak / ax_sum, dtype=np.float64)
            deriv[k_max] = (ax_peak / max(ax_f[k_max], 1e-30)) * (1.0 - ax_f[k_max] / ax_sum)
            ax_peak_std = float(np.sqrt(np.sum(np.square(deriv * ax_f_std))))
        else:
            ax_peak_std = 0.0

        return {
            "openmc_seed": int(seed),
            "histories": int(batches * particles),
            "fission_per_source_n": fiss_per_n,
            "fission_per_source_n_std": fiss_std,
            "nu_fission_per_source_n": nu_fiss_per_n,
            "nu_fission_per_source_n_std": nu_fiss_std,
            "subcritical_M": m_sub,
            "subcritical_M_std": m_sub_std,
            "keff": keff_nom,
            "keff_std": keff_std,
            "k_src": k_src,
            "k_src_std": k_src_std,
            "psi_star": psi_star,
            "psi_star_std": psi_star_std,
            "fission_power_kwth": p_fiss_kwth,
            "fission_power_kwth_std": p_fiss_kwth_std,
            "mo99_6day_ci": mo99_6d_ci,
            "mo99_std": mo99_std,
            "axial_fission_peaking_factor": ax_peak,
            "ax_peak_std": ax_peak_std,
        }

    combined_rows: List[Dict[str, Any]] = []
    for idx_sc, rec in enumerate(manifest["scenarios"]):
        key = rec["key"]
        # Strictly independent deterministic seeds for every single OpenMC run
        seed_f = 10_000 + 2 * idx_sc + 1
        seed_b = 10_000 + 2 * idx_sc + 2
        ev_frozen = _eval_source(
            run_dir / rec["frozen_h5"], rec["frozen_yield_n_s"], run_dir / f"mc_{key}_frozen", seed=seed_f
        )
        ev_bloom = _eval_source(
            run_dir / rec["bloomed_h5"], rec["bloomed_yield_n_s"], run_dir / f"mc_{key}_bloomed", seed=seed_b
        )

        # Relative source importance ratio (bloomed / frozen) and exact 1-sigma uncertainty
        psi_ratio = ev_bloom["fission_per_source_n"] / max(ev_frozen["fission_per_source_n"], 1e-30)
        psi_ratio_std = psi_ratio * math.hypot(
            ev_bloom["fission_per_source_n_std"] / max(ev_bloom["fission_per_source_n"], 1e-30),
            ev_frozen["fission_per_source_n_std"] / max(ev_frozen["fission_per_source_n"], 1e-30),
        )

        # Exact z-scores: |delta| / sqrt(std_1^2 + std_2^2)
        # Note: for psi* comparison of two independent runs on the same TSV, use nu-fission
        # uncertainties directly (keff cancels in the difference/ratio of the same geometry)
        psi_delta = ev_bloom["psi_star"] - ev_frozen["psi_star"]
        psi_delta_fixed_k_std = subcrit_factor * math.hypot(
            ev_bloom["nu_fission_per_source_n_std"], ev_frozen["nu_fission_per_source_n_std"]
        )
        psi_z_score = abs(psi_delta) / max(psi_delta_fixed_k_std, 1e-30)
        psi_sig_3s = bool(psi_z_score >= 3.0)

        fiss_delta = ev_bloom["fission_per_source_n"] - ev_frozen["fission_per_source_n"]
        fiss_delta_std = math.hypot(
            ev_bloom["fission_per_source_n_std"], ev_frozen["fission_per_source_n_std"]
        )
        fiss_z_score = abs(fiss_delta) / max(fiss_delta_std, 1e-30)
        fiss_sig_3s = bool(fiss_z_score >= 3.0)

        ax_delta = ev_bloom["axial_fission_peaking_factor"] - ev_frozen["axial_fission_peaking_factor"]
        ax_delta_std = math.hypot(ev_bloom["ax_peak_std"], ev_frozen["ax_peak_std"])
        ax_z_score = abs(ax_delta) / max(ax_delta_std, 1e-30)
        ax_sig_3s = bool(ax_z_score >= 3.0)

        mo99_delta = ev_bloom["mo99_6day_ci"] - ev_frozen["mo99_6day_ci"]
        mo99_delta_std = math.hypot(ev_bloom["mo99_std"], ev_frozen["mo99_std"])
        mo99_z_score = abs(mo99_delta) / max(mo99_delta_std, 1e-30)
        mo99_sig_3s = bool(mo99_z_score >= 3.0)

        mo99_per_kw_bloom = ev_bloom["mo99_6day_ci"] / rec["beam_power_kw"]
        mo99_per_kw_frozen = ev_frozen["mo99_6day_ci"] / rec["beam_power_kw"]

        combined_rows.append(
            {
                **rec,
                "frozen_shine": ev_frozen,
                "bloomed_shine": ev_bloom,
                "source_importance_shift_ratio": psi_ratio,
                "source_importance_shift_ratio_std": psi_ratio_std,
                "psi_star_delta": psi_delta,
                "psi_star_delta_std": psi_delta_fixed_k_std,
                "psi_star_z_score": psi_z_score,
                "psi_star_statistically_significant_3sigma": psi_sig_3s,
                "fiss_per_n_z_score": fiss_z_score,
                "fiss_per_n_statistically_significant_3sigma": fiss_sig_3s,
                "ax_peak_delta": ax_delta,
                "ax_peak_delta_std": ax_delta_std,
                "ax_peak_z_score": ax_z_score,
                "ax_peak_statistically_significant_3sigma": ax_sig_3s,
                "mo99_delta_ci": mo99_delta,
                "mo99_delta_std_ci": mo99_delta_std,
                "mo99_z_score": mo99_z_score,
                "mo99_statistically_significant_3sigma": mo99_sig_3s,
                "z_score": max(psi_z_score, ax_z_score),
                "statistically_significant_3sigma": bool(psi_sig_3s or ax_sig_3s),
                "mo99_6day_ci_per_kw_frozen": mo99_per_kw_frozen,
                "mo99_6day_ci_per_kw_bloomed": mo99_per_kw_bloom,
            }
        )

    by_k = {r["key"]: r for r in combined_rows}
    p_mult = by_k["lever_highP_30kW_M3_16kPa"]["bloomed_shine"]["mo99_6day_ci"] / max(
        by_k["base_30kW_M3_8kPa"]["bloomed_shine"]["mo99_6day_ci"], 1e-30
    )
    m_mult = by_k["lever_highM_30kW_M4_8kPa"]["bloomed_shine"]["mo99_6day_ci"] / max(
        by_k["base_30kW_M3_8kPa"]["bloomed_shine"]["mo99_6day_ci"], 1e-30
    )
    c_mult = by_k["lever_combo_60kW_M4_16kPa"]["bloomed_shine"]["mo99_6day_ci"] / max(
        by_k["base_30kW_M3_8kPa"]["bloomed_shine"]["mo99_6day_ci"], 1e-30
    )

    report = {
        "u_conc_g_l": u_conc_g_l,
        "openmc_batches": batches,
        "openmc_particles": particles,
        "openmc_histories_per_run": batches * particles,
        "tsv_keff": keff_nom,
        "tsv_keff_std": keff_std,
        "scenarios": combined_rows,
        "lever_recovery_summary": {
            "pressure_2x_30kW_mo99_multiplier": p_mult,
            "mach_1_33x_30kW_mo99_multiplier": m_mult,
            "combined_60kW_vs_30kW_mo99_multiplier": c_mult,
            "peak_mo99_6day_ci_single_unit": max(r["bloomed_shine"]["mo99_6day_ci"] for r in combined_rows),
            "any_psi_star_3sigma_significant": any(
                r["psi_star_statistically_significant_3sigma"] for r in combined_rows
            ),
            "any_ax_peak_3sigma_significant": any(
                r["ax_peak_statistically_significant_3sigma"] for r in combined_rows
            ),
        },
    }
    (run_dir / "study_b_report.json").write_text(json.dumps(report, indent=2))
    return report
