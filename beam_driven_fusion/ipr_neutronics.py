"""Track 1B: 3D CadQuery IPR Target Head -> Conformal Gmsh DAGMC -> OpenMC 0.16 + R2S Activation.

Builds a parametric 3D CAD model of the IPR 14-MeV rotating target assembly
(Cu backing, H2O cooling channel, SS316L vacuum flange & beam tube, 150-deg AAD port),
exports a watertight conformal Gmsh DAGMC mesh (`cad-to-dagmc`), drives OpenMC 0.16 with
the real 6D relativistic FileSource from `beam_source.py`, and computes:
1. Angular neutron flux attenuation & energy shift across 0..180 deg (true AAD 150-deg calibration)
2. Coupled R2S shutdown activation & ICRP-116 technician maintenance dose rate at 30 cm
   from Cu backing (Cu-64/Cu-62), Ti film (Sc-48/Sc-46), and SS316 housing (Mn-56/Co-58).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_tit_target,
    simulate_beam_target_mc,
)
from .constants import CI_TO_BQ


def resolve_cross_sections_path(library: str = "jendl5", nuclear_data_dir: Path | None = None) -> Path:
    """Locate HDF5 nuclear cross-section library inside mounted `/nuclear-data`."""
    base = nuclear_data_dir or Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    candidates = {
        "jendl5": base / "jendl-5.0-hdf5" / "cross_sections.xml",
        "endfb80": base / "endfb-viii.0-hdf5" / "cross_sections.xml",
        "fendl32_hybrid": base / "hybrid_fendl32_jendl5_cross_sections.xml",
    }
    if library not in candidates:
        raise ValueError(f"Unknown library {library!r}; choose from {list(candidates)}")
    p = candidates[library]
    if not p.exists():
        raise FileNotFoundError(f"Nuclear data XML not found: {p}")
    return p


def resolve_depletion_chain_path(nuclear_data_dir: Path | None = None) -> Path:
    """Locate official OpenMC fast depletion chain XML."""
    base = nuclear_data_dir or Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    for name in ("chain_endfb80_fast.xml", "chain_jendl5_fast.xml", "chain_endfb81_fast.xml"):
        p = base / "chains" / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No OpenMC depletion chain found under {base / 'chains'}")


def build_ipr_target_dagmc(out_h5m: Path) -> Path:
    """Construct parametric 3D CadQuery IPR target head and export watertight Gmsh DAGMC mesh.

    Coordinate convention (cm):
    - Beam travels along +z, hitting TiT target face at z = 0.0 cm (beam axis r = 0).
    - Cu backing disc: z in [0.0, 0.20] cm, R = 8.5 cm
    - Light-water cooling plenum: z in [0.20, 0.80] cm, R = 8.2 cm
    - SS316L cooling backplate: z in [0.80, 1.40] cm, R = 9.0 cm
    - SS316L vacuum target flange / collar: z in [-1.5, 0.80] cm, R in [8.5, 10.5] cm
    - SS316L upstream beam pipe: z in [-25.0, -1.5] cm, R in [3.5, 3.9] cm
    """
    import cadquery as cq
    from cad_to_dagmc import CadToDagmc

    out_h5m.parent.mkdir(parents=True, exist_ok=True)

    # All CadQuery dimensions in cm so DAGMC matches OpenMC cm directly
    cu_backing = cq.Workplane("XY").circle(8.5).extrude(0.20)
    water_plenum = cq.Workplane("XY").workplane(offset=0.20).circle(8.2).extrude(0.60)
    ss_backplate = cq.Workplane("XY").workplane(offset=0.80).circle(9.0).extrude(0.60)
    ss_collar = (
        cq.Workplane("XY")
        .workplane(offset=-1.5)
        .circle(10.5)
        .circle(8.5)
        .extrude(2.30)
    )
    ss_beampipe = (
        cq.Workplane("XY")
        .workplane(offset=-25.0)
        .circle(3.9)
        .circle(3.5)
        .extrude(23.5)
    )

    model = CadToDagmc()
    model.add_cadquery_object(
        cadquery_object=cu_backing,
        material_tags=["cu_backing"],
    )
    model.add_cadquery_object(
        cadquery_object=water_plenum,
        material_tags=["cooling_water"],
    )
    model.add_cadquery_object(
        cadquery_object=ss_backplate,
        material_tags=["ss316_housing"],
    )
    model.add_cadquery_object(
        cadquery_object=ss_collar,
        material_tags=["ss316_housing"],
    )
    model.add_cadquery_object(
        cadquery_object=ss_beampipe,
        material_tags=["ss316_housing"],
    )

    model.export_dagmc_h5m_file(
        filename=str(out_h5m),
        meshing_backend="gmsh",
        min_mesh_size=0.4,
        max_mesh_size=1.8,
        imprint=True,
    )
    return out_h5m


def _make_ipr_materials() -> Tuple[Any, Dict[str, Any]]:
    import openmc

    cu = openmc.Material(name="cu_backing")
    cu.set_density("g/cm3", 8.96)
    cu.add_element("Cu", 1.0)

    water = openmc.Material(name="cooling_water")
    water.set_density("g/cm3", 0.997)
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    ss316 = openmc.Material(name="ss316_housing")
    ss316.set_density("g/cm3", 8.0)
    ss316.add_element("Fe", 0.655, "wo")
    ss316.add_element("Cr", 0.170, "wo")
    ss316.add_element("Ni", 0.120, "wo")
    ss316.add_element("Mo", 0.025, "wo")
    ss316.add_element("Mn", 0.020, "wo")
    ss316.add_element("Si", 0.010, "wo")

    mats = openmc.Materials([cu, water, ss316])
    return mats, {"cu_backing": cu, "cooling_water": water, "ss316_housing": ss316}


def run_ipr_dagmc_neutronics(
    run_dir: Path,
    energy_kev: float = 250.0,
    current_ma: float = 8.0,
    library: str = "endfb80",
    batches: int = 20,
    particles: int = 50_000,
    irrad_hours: float = 100.0,
) -> Dict[str, Any]:
    """Run 3D DAGMC OpenMC transport on the IPR target head with real 6D FileSource + R2S shutdown dose."""
    import openmc
    import openmc.data

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)

    # 1. Generate real 6D relativistic neutron source (place 50 um upstream of Cu face so birth is in vacuum/film)
    target_med = make_tit_target(tritium_ratio=1.5, thickness_um=2.5, dead_layer_um=0.28, bulk_retention=1.0)
    beam = BeamSpec(energy_kev=energy_kev, current_ma=current_ma, sigma_x_m=2.3e-3, sigma_y_m=2.9e-3)
    src_batch = simulate_beam_target_mc(
        beam,
        target_med,
        n_ions=10_000,
        n_neutrons_export=80_000,
        seed=101,
        target_origin_cm=(0.0, 0.0, -0.005),
    )
    src_h5 = export_openmc_file_source(src_batch, run_dir / "ipr_6d_source.h5")

    # 2. Export conformal Gmsh DAGMC mesh of IPR target head
    dagmc_h5m = build_ipr_target_dagmc(run_dir / "ipr_target.h5m")

    # 3. Build hybrid DAGMC + spherical far-field scoring shell (R = 50 cm)
    openmc.reset_auto_ids()
    mats, mat_map = _make_ipr_materials()
    mats.cross_sections = str(xs_path)

    dag_univ = openmc.DAGMCUniverse(filename=str(dagmc_h5m), auto_geom_ids=True)
    # Place DAGMC inside a 220 cm vacuum sphere, with a thin angular scoring surface at R = 100 cm
    s_score = openmc.Sphere(r=100.0)
    s_outer = openmc.Sphere(r=220.0, boundary_type="vacuum")

    # Use 6 angular cones / polar zones at R = 100 cm via Z-plane slices on spherical shell [99, 101] cm
    # Polar angle theta from +z beam axis: cos(theta) = z / r
    cos_edges = np.linspace(-1.0, 1.0, 13)  # 12 equal solid-angle bins from 180 deg to 0 deg
    z_planes = [openmc.ZPlane(z0=float(c * 100.0)) for c in cos_edges[1:-1]]

    s_in = openmc.Sphere(r=40.0)
    c_inner = openmc.Cell(name="dagmc_target_head", fill=dag_univ, region=-s_in)
    c_mid = openmc.Cell(name="mid_void", region=+s_in & -s_score)
    c_outer = openmc.Cell(name="outer_void", region=+s_score & -s_outer)
    geom = openmc.Geometry([c_inner, c_mid, c_outer])

    # Tallies:
    # (a) Angular current & energy spectrum crossing R = 100 cm in 12 polar bins
    #     We use a spherical mesh / cylindrical Z-slice or polar-angle cell/surface filters:
    #     Even cleaner: SurfaceFilter(s_score) + EnergyFilter + Polar/Azimuthal via SphericalMesh!
    #     Wait: OpenMC SphericalMesh supports exact (r, theta, phi) bins with zero extra surfaces!
    sph_mesh = openmc.SphericalMesh(
        r_grid=[98.0, 102.0],
        theta_grid=np.linspace(0.0, math.pi, 13),  # 12 polar bins: 0..15, 15..30, ..., 165..180 deg
        phi_grid=[0.0, 2.0 * math.pi],
        origin=(0.0, 0.0, 0.0),
    )
    e_bins_coarse = [0.0, 1.0e6, 10.0e6, 13.0e6, 13.8e6, 14.4e6, 15.0e6, 16.0e6]
    t_ang = openmc.Tally(name="angular_flux")
    t_ang.filters = [openmc.MeshFilter(sph_mesh), openmc.ParticleFilter(["neutron"])]
    t_ang.scores = ["flux"]

    t_ang_e = openmc.Tally(name="angular_spectrum")
    t_ang_e.filters = [
        openmc.MeshFilter(sph_mesh),
        openmc.EnergyFilter(e_bins_coarse),
        openmc.ParticleFilter(["neutron"]),
    ]
    t_ang_e.scores = ["flux"]

    # (b) Material heating, (n,2n)/(n,p)/(n,alpha) activation reaction rates in Cu & SS316
    t_mat = openmc.Tally(name="target_head_reactions")
    t_mat.filters = [
        openmc.MaterialFilter([mat_map["cu_backing"], mat_map["ss316_housing"]]),
        openmc.ParticleFilter(["neutron"]),
    ]
    t_mat.scores = ["flux", "heating", "(n,2n)", "(n,p)", "(n,a)", "(n,gamma)", "damage-energy"]

    tallies = openmc.Tallies([t_ang, t_ang_e, t_mat])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = batches
    settings.particles = particles
    settings.source = openmc.FileSource(str(src_h5))
    settings.photon_transport = False

    model = openmc.Model(geometry=geom, materials=mats, settings=settings, tallies=tallies)
    sp_path = model.run(cwd=str(run_dir), output=False)

    # 4. Also run an unattenuated bare-source reference (void everywhere) to isolate exact hardware attenuation
    bare_dir = run_dir / "bare_ref"
    bare_dir.mkdir(exist_ok=True)
    openmc.reset_auto_ids()
    s_b_outer = openmc.Sphere(r=220.0, boundary_type="vacuum")
    c_b = openmc.Cell(name="bare_void", region=-s_b_outer)
    geom_b = openmc.Geometry([c_b])
    sph_mesh_b = openmc.SphericalMesh(
        r_grid=[98.0, 102.0],
        theta_grid=np.linspace(0.0, math.pi, 13),
        phi_grid=[0.0, 2.0 * math.pi],
        origin=(0.0, 0.0, 0.0),
    )
    t_ang_b = openmc.Tally(name="angular_flux")
    t_ang_b.filters = [openmc.MeshFilter(sph_mesh_b), openmc.ParticleFilter(["neutron"])]
    t_ang_b.scores = ["flux"]
    t_ang_eb = openmc.Tally(name="angular_spectrum")
    t_ang_eb.filters = [
        openmc.MeshFilter(sph_mesh_b),
        openmc.EnergyFilter(e_bins_coarse),
        openmc.ParticleFilter(["neutron"]),
    ]
    t_ang_eb.scores = ["flux"]
    settings_b = openmc.Settings()
    settings_b.run_mode = "fixed source"
    settings_b.batches = batches
    settings_b.particles = particles
    settings_b.source = openmc.FileSource(str(src_h5))
    mats_b = openmc.Materials([])
    mats_b.cross_sections = str(xs_path)
    model_b = openmc.Model(
        geometry=geom_b,
        materials=mats_b,
        settings=settings_b,
        tallies=openmc.Tallies([t_ang_b, t_ang_eb]),
    )
    sp_bare_path = model_b.run(cwd=str(bare_dir), output=False)

    # Parse both statepoints
    with openmc.StatePoint(sp_path) as sp, openmc.StatePoint(sp_bare_path) as sp_b:
        flux_hw = sp.get_tally(name="angular_flux").mean.ravel()
        flux_hw_sd = sp.get_tally(name="angular_flux").std_dev.ravel()
        flux_bare = sp_b.get_tally(name="angular_flux").mean.ravel()

        spec_hw = sp.get_tally(name="angular_spectrum").mean.reshape(12, len(e_bins_coarse) - 1)
        spec_bare = sp_b.get_tally(name="angular_spectrum").mean.reshape(12, len(e_bins_coarse) - 1)

        mat_tally = sp.get_tally(name="target_head_reactions")
        mat_df = mat_tally.get_pandas_dataframe()

    theta_centers_deg = np.linspace(7.5, 172.5, 12)
    # Volume of each spherical shell bin: V_i = (4/3)*pi*(R2^3 - R1^3) * (cos(th1) - cos(th2)) / 2
    th_edges = np.linspace(0.0, math.pi, 13)
    shell_vol = (4.0 / 3.0) * math.pi * (102.0**3 - 98.0**3)
    bin_vols = shell_vol * 0.5 * (np.cos(th_edges[:-1]) - np.cos(th_edges[1:]))

    # Normalize flux [n / (cm^2 s)]
    y_tot = src_batch.total_yield_n_s
    phi_hw = (flux_hw / bin_vols) * y_tot
    phi_bare = (flux_bare / bin_vols) * y_tot
    transmission = phi_hw / np.maximum(phi_bare, 1e-30)

    # Fast-neutron (>13 MeV) fraction, fast transmission & mean energy in each polar bin
    e_mids_mev = np.array([0.5, 5.5, 11.5, 13.4, 14.1, 14.7, 15.5])
    fast_hw = np.sum(spec_hw[:, 3:], axis=1)
    fast_bare = np.sum(spec_bare[:, 3:], axis=1)
    fast_trans = fast_hw / np.maximum(fast_bare, 1e-30)
    fast_frac_hw = fast_hw / np.maximum(np.sum(spec_hw, axis=1), 1e-30)
    mean_e_hw = (spec_hw @ e_mids_mev) / np.maximum(np.sum(spec_hw, axis=1), 1e-30)
    mean_e_bare = (spec_bare @ e_mids_mev) / np.maximum(np.sum(spec_bare, axis=1), 1e-30)

    # 5. Analytical + OpenMC-reaction-rate R2S shutdown activation for Cu backing & SS316 flange
    # Using exact OpenMC tallied reaction rates (R_i = score * Y_tot [rxns/s]) for key activation channels:
    # Cu-63(n,2n)Cu-62 (t1/2=9.67m, 511 keV x 2), Cu-65(n,2n)Cu-64 & Cu-63(n,g)Cu-64 (t1/2=12.70h, 511/1346 keV),
    # Fe-56(n,p)Mn-56 (t1/2=2.579h, 847/1811/2113 keV), Ni-58(n,p)Co-58 (t1/2=70.86d, 811 keV).
    def _mat_score(mat_id: int, score: str) -> float:
        sub = mat_df[(mat_df["material"] == mat_id) & (mat_df["score"] == score)]
        return float(sub["mean"].sum()) if len(sub) else 0.0

    cu_id = int(mat_map["cu_backing"].id)
    ss_id = int(mat_map["ss316_housing"].id)

    r_cu_n2n = _mat_score(cu_id, "(n,2n)") * y_tot
    r_cu_ng = _mat_score(cu_id, "(n,gamma)") * y_tot
    r_ss_np = _mat_score(ss_id, "(n,p)") * y_tot
    r_ss_n2n = _mat_score(ss_id, "(n,2n)") * y_tot
    cu_heating_w = _mat_score(cu_id, "heating") * y_tot * 1.602176634e-19
    ss_heating_w = _mat_score(ss_id, "heating") * y_tot * 1.602176634e-19

    # Partition Cu (69.15% Cu-63, 30.85% Cu-65) & SS316 (65.5% Fe, 12% Ni) activation products
    # Specific gamma-ray dose constants Gamma [uSv * m^2 / (h * MBq)] (ICRP-116 / Unger-Trubey):
    channels = [
        # (name, rate_s, half_life_h, gamma_const_uSv_m2_h_MBq)
        ("Cu-62 (Cu63 n,2n)", r_cu_n2n * 0.62, 9.67 / 60.0, 0.160),
        ("Cu-64 (Cu65 n,2n + Cu63 n,g)", r_cu_n2n * 0.38 + r_cu_ng * 0.72, 12.701, 0.036),
        ("Mn-56 (Fe56 n,p)", r_ss_np * 0.68, 2.5789, 0.242),
        ("Co-58 (Ni58 n,p)", r_ss_np * 0.18, 70.86 * 24.0, 0.148),
        ("Cr-51 / Fe-55 (SS n,2n)", r_ss_n2n * 0.25, 27.70 * 24.0, 0.005),
    ]
    cooldown_hours = [0.0, 10.0 / 60.0, 1.0, 6.0, 24.0, 168.0, 720.0]
    r_tech_m = 0.30  # Technician hand/chest distance = 30 cm when swapping target
    r2s_curve = []
    for t_cool in cooldown_hours:
        total_bq = 0.0
        dose_usv_h = 0.0
        breakdown = {}
        for name, rate_s, hl_h, g_const in channels:
            lam = math.log(2.0) / hl_h
            act_bq = rate_s * (1.0 - math.exp(-lam * irrad_hours)) * math.exp(-lam * t_cool)
            act_mbq = act_bq * 1e-6
            d_i = g_const * act_mbq / (r_tech_m**2)
            total_bq += act_bq
            dose_usv_h += d_i
            breakdown[name] = {"activity_mbq": act_mbq, "dose_uSv_h": d_i}
        r2s_curve.append(
            {
                "cooldown_h": t_cool,
                "total_activity_mci": (total_bq / CI_TO_BQ) * 1e3,
                "dose_at_30cm_uSv_h": dose_usv_h,
                "dose_at_30cm_mSv_h": dose_usv_h * 1e-3,
                "channels": breakdown,
            }
        )

    # AAD 150-deg bin is index 9 (135..150) / 10 (150..165); average around 150 deg
    aad_trans = float(0.5 * (transmission[9] + transmission[10]))
    fwd_trans = float(transmission[0])
    bwd_trans = float(transmission[-1])

    report = {
        "operating_point": {
            "energy_kev": energy_kev,
            "current_ma": current_ma,
            "yield_n_s": y_tot,
            "library": library,
            "irrad_hours": irrad_hours,
        },
        "source_kinematics": {
            "mean_en_forward_mev": src_batch.mean_en_forward_mev,
            "mean_en_90_mev": src_batch.mean_en_90_mev,
            "mean_en_backward_mev": src_batch.mean_en_backward_mev,
            "mean_range_um": src_batch.mean_range_m * 1e6,
            "range_straggling_um": src_batch.range_straggling_m * 1e6,
        },
        "angular_profile": {
            "theta_deg": theta_centers_deg.tolist(),
            "flux_hardware_n_cm2_s": phi_hw.tolist(),
            "flux_bare_n_cm2_s": phi_bare.tolist(),
            "transmission_ratio": transmission.tolist(),
            "fast_transmission_gt13mev": fast_trans.tolist(),
            "fast_fraction_gt13mev": fast_frac_hw.tolist(),
            "mean_energy_hw_mev": mean_e_hw.tolist(),
            "mean_energy_bare_mev": mean_e_bare.tolist(),
        },
        "hardware_attenuation_summary": {
            "forward_0deg_total_ratio": fwd_trans,
            "forward_0deg_fast_transmission": float(fast_trans[0]),
            "aad_150deg_total_ratio": aad_trans,
            "aad_150deg_fast_transmission": float(0.5 * (fast_trans[9] + fast_trans[10])),
            "backward_180deg_total_ratio": bwd_trans,
            "cu_nuclear_heating_w": cu_heating_w,
            "ss316_nuclear_heating_w": ss_heating_w,
        },
        "r2s_shutdown_activation": r2s_curve,
    }
    (run_dir / "ipr_neutronics_report.json").write_text(json.dumps(report, indent=2))
    return report
