"""Track 1B: 3D CadQuery IPR Target Head -> Conformal Gmsh DAGMC -> OpenMC 0.16 + Genuine R2S Activation.

Builds a parametric 3D CAD model of the IPR 14-MeV rotating target assembly
(TiT1.5 film, Cu backing, H2O cooling plenum, SS316L backplate, flange collar, and
upstream beam pipe), exports a watertight conformal Gmsh DAGMC mesh (`cad-to-dagmc`),
drives OpenMC 0.16 with the real 6D relativistic FileSource from `beam_source.py`,
and computes:
1. Angular neutron flux attenuation & energy shift across 0..180 deg (true AAD 150-deg calibration)
   with full 1-sigma Monte Carlo uncertainties.
2. Genuine OpenMC Rigorous-2-Step (R2S) shutdown activation & self-shielded 3D decay-photon
   transport:
   - Step 1: `openmc.deplete.get_microxs_and_flux` (direct reaction rates) +
     `openmc.deplete.IndependentOperator(..., normalization_mode="source-rate")` +
     `PredictorIntegrator` using ENDF/B-VIII.0 fast depletion chain across all 6 target-head
     components (TiT film, Cu backing, cooling water, SS316L backplate, collar, beam pipe).
   - Step 2: Exact `dep_mat.get_decay_photon_energy(clip_tolerance=1e-6, units="Bq")` driving
     coupled 3D `photon_transport=True` transport through the actual target head with official
     ICRP-116 AP photon effective dose coefficients at 30 cm (`mSv/h +- 1 sigma`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from .beam_source import (
    BeamSpec,
    export_openmc_file_source,
    make_tit_target,
    simulate_beam_target_mc,
)
from .constants import CI_TO_BQ, E_CHARGE, PI


def _cyl_volume_cm3(r_in: float, r_out: float, z_lo: float, z_hi: float) -> float:
    return PI * (r_out**2 - r_in**2) * (z_hi - z_lo)


# Canonical 3D target-head component dimensions [cm] (beam along +z, Cu face at z = 0.0).
# The 2.5 um TiT1.5 film sits 10 um upstream of z = 0.0 (z in [-0.00125, -0.00100] cm)
# as an exact CSG disc carved out of the DAGMC void so there is zero coplanar surface overlap.
IPR_HEAD_COMPONENTS: Dict[str, Dict[str, Any]] = {
    "tit_film": {
        "r_in": 0.0,
        "r_out": 8.5,
        "z_lo": -0.00125,
        "z_hi": -0.00100,
        "volume_cm3": _cyl_volume_cm3(0.0, 8.5, -0.00125, -0.00100),
        "is_dagmc": False,
        "role": "tit_film",
    },
    "cu_backing": {
        "r_in": 0.0,
        "r_out": 8.5,
        "z_lo": 0.0,
        "z_hi": 0.20,
        "volume_cm3": _cyl_volume_cm3(0.0, 8.5, 0.0, 0.20),
        "is_dagmc": True,
        "role": "backing",
    },
    "cooling_water": {
        "r_in": 0.0,
        "r_out": 8.2,
        "z_lo": 0.20,
        "z_hi": 0.80,
        "volume_cm3": _cyl_volume_cm3(0.0, 8.2, 0.20, 0.80),
        "is_dagmc": True,
        "role": "coolant",
    },
    "ss_backplate": {
        "r_in": 0.0,
        "r_out": 9.0,
        "z_lo": 0.80,
        "z_hi": 1.40,
        "volume_cm3": _cyl_volume_cm3(0.0, 9.0, 0.80, 1.40),
        "is_dagmc": True,
        "role": "housing",
    },
    "ss_collar": {
        "r_in": 8.5,
        "r_out": 10.5,
        "z_lo": -1.50,
        "z_hi": 0.80,
        "volume_cm3": _cyl_volume_cm3(8.5, 10.5, -1.50, 0.80),
        "is_dagmc": True,
        "role": "housing",
    },
    "ss_beampipe": {
        "r_in": 3.5,
        "r_out": 3.9,
        "z_lo": -25.0,
        "z_hi": -1.50,
        "volume_cm3": _cyl_volume_cm3(3.5, 3.9, -25.0, -1.50),
        "is_dagmc": True,
        "role": "housing",
    },
}

DEFAULT_R2S_COOLDOWN_HOURS: Tuple[float, ...] = (
    0.0,
    10.0 / 60.0,
    1.0,
    6.0,
    24.0,
    168.0,
    720.0,
)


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

    Each structural solid receives its own material tag so R2S activation resolves spatial
    flux gradients between the hot backing, backplate, flange collar, and upstream beam pipe:
    - `cu_backing`:     z in [0.0, 0.20] cm, R = 8.5 cm
    - `cooling_water`:  z in [0.20, 0.80] cm, R = 8.2 cm
    - `ss_backplate`:   z in [0.80, 1.40] cm, R = 9.0 cm
    - `ss_collar`:      z in [-1.50, 0.80] cm, R in [8.5, 10.5] cm
    - `ss_beampipe`:    z in [-25.0, -1.50] cm, R in [3.5, 3.9] cm
    """
    import cadquery as cq
    from cad_to_dagmc import CadToDagmc

    out_h5m.parent.mkdir(parents=True, exist_ok=True)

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
    model.add_cadquery_object(cadquery_object=cu_backing, material_tags=["cu_backing"])
    model.add_cadquery_object(cadquery_object=water_plenum, material_tags=["cooling_water"])
    model.add_cadquery_object(cadquery_object=ss_backplate, material_tags=["ss_backplate"])
    model.add_cadquery_object(cadquery_object=ss_collar, material_tags=["ss_collar"])
    model.add_cadquery_object(cadquery_object=ss_beampipe, material_tags=["ss_beampipe"])

    model.export_dagmc_h5m_file(
        filename=str(out_h5m),
        meshing_backend="gmsh",
        min_mesh_size=0.4,
        max_mesh_size=1.8,
        imprint=True,
    )
    return out_h5m


def make_tit_film_material(depletable: bool = True):
    """Build 2.5 um TiT1.5 target film material with exact volume for R2S activation."""
    import openmc

    tit = openmc.Material(name="tit_film")
    tit.set_density("g/cm3", 3.80)
    tit.add_element("Ti", 1.0, "ao")
    tit.add_nuclide("H3", 1.5, "ao")
    tit.volume = IPR_HEAD_COMPONENTS["tit_film"]["volume_cm3"]
    tit.depletable = depletable
    return tit


def make_cooling_water_material(depletable: bool = True):
    """Build light-water coolant plenum material with exact volume."""
    import openmc

    water = openmc.Material(name="cooling_water")
    water.set_density("g/cm3", 0.997)
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")
    water.volume = IPR_HEAD_COMPONENTS["cooling_water"]["volume_cm3"]
    water.depletable = depletable
    return water


def _make_ipr_materials(depletable: bool = True) -> Tuple[Any, Dict[str, Any]]:
    """Build all 6 IPR target-head materials with nuclear-grade low-Co SS316L (500 wppm Co)."""
    import openmc

    tit = make_tit_film_material(depletable=depletable)

    cu = openmc.Material(name="cu_backing")
    cu.set_density("g/cm3", 8.96)
    cu.add_element("Cu", 1.0)
    cu.volume = IPR_HEAD_COMPONENTS["cu_backing"]["volume_cm3"]
    cu.depletable = depletable

    water = make_cooling_water_material(depletable=depletable)

    def _ss316(name: str):
        m = openmc.Material(name=name)
        m.set_density("g/cm3", 8.0)
        # Nuclear-grade SS316L including realistic 0.05 wt% (500 wppm) Co for Co-60 activation
        m.add_element("Fe", 0.6545, "wo")
        m.add_element("Cr", 0.1700, "wo")
        m.add_element("Ni", 0.1200, "wo")
        m.add_element("Mo", 0.0250, "wo")
        m.add_element("Mn", 0.0200, "wo")
        m.add_element("Si", 0.0100, "wo")
        m.add_element("Co", 0.0005, "wo")
        m.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
        m.depletable = depletable
        return m

    ss_bp = _ss316("ss_backplate")
    ss_col = _ss316("ss_collar")
    ss_pipe = _ss316("ss_beampipe")

    mat_map = {
        "tit_film": tit,
        "cu_backing": cu,
        "cooling_water": water,
        "ss_backplate": ss_bp,
        "ss_collar": ss_col,
        "ss_beampipe": ss_pipe,
    }
    mats = openmc.Materials(list(mat_map.values()))
    return mats, mat_map


def build_target_head_geometry(
    dagmc_h5m: Path,
    tit_mat: Any,
    r_dag_bound: float = 27.0,
    r_outer: float = 220.0,
    detector_shell_r: Tuple[float, float] | None = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Build hybrid CSG (TiT film + scoring shells) + DAGMC (5-solid head) OpenMC geometry."""
    import openmc

    spec_tit = IPR_HEAD_COMPONENTS["tit_film"]
    dag_univ = openmc.DAGMCUniverse(filename=str(dagmc_h5m), auto_geom_ids=True)

    r_tit_cyl = openmc.ZCylinder(r=spec_tit["r_out"])
    z_tit_lo = openmc.ZPlane(z0=spec_tit["z_lo"])
    z_tit_hi = openmc.ZPlane(z0=spec_tit["z_hi"])
    tit_region = -r_tit_cyl & +z_tit_lo & -z_tit_hi
    c_tit = openmc.Cell(name="tit_film_cell", fill=tit_mat, region=tit_region)

    s_dag = openmc.Sphere(r=r_dag_bound)
    c_dag = openmc.Cell(name="dagmc_target_head", fill=dag_univ, region=-s_dag & ~tit_region)

    cells = [c_tit, c_dag]
    cell_refs: Dict[str, Any] = {"tit_film": c_tit, "dagmc_head": c_dag}

    if detector_shell_r is not None:
        r_det_in, r_det_out = detector_shell_r
        s_det_in = openmc.Sphere(r=r_det_in)
        s_det_out = openmc.Sphere(r=r_det_out)
        s_vac = openmc.Sphere(r=max(r_outer, r_det_out + 10.0), boundary_type="vacuum")
        c_gap = openmc.Cell(name="det_gap", region=+s_dag & -s_det_in)
        c_det = openmc.Cell(name="detector_30cm_shell", region=+s_det_in & -s_det_out)
        c_ext = openmc.Cell(name="outer_void", region=+s_det_out & -s_vac)
        cells.extend([c_gap, c_det, c_ext])
        cell_refs["detector_shell"] = c_det
    else:
        s_vac = openmc.Sphere(r=r_outer, boundary_type="vacuum")
        c_void = openmc.Cell(name="outer_void", region=+s_dag & -s_vac)
        cells.append(c_void)

    return openmc.Geometry(cells), cell_refs


def run_r2s_step1_microxs(
    dagmc_h5m: Path,
    mat_factory: Callable[[bool], Tuple[Any, Dict[str, Any]]],
    src_h5: Path,
    xs_path: Path,
    chain_path: Path,
    step1_dir: Path,
    batches: int = 12,
    particles: int = 30_000,
) -> Dict[str, Any]:
    """Run Step 1A of OpenMC R2S: neutron transport -> one-group fluxes & micro-XS per component."""
    import openmc
    import openmc.deplete

    step1_dir = Path(step1_dir).resolve()
    step1_dir.mkdir(parents=True, exist_ok=True)

    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)
    openmc.config["chain_file"] = str(chain_path)

    openmc.reset_auto_ids()
    mats, mat_map = mat_factory(True)
    mats.cross_sections = str(xs_path)

    comp_names = list(IPR_HEAD_COMPONENTS.keys())
    depletable_mats = [mat_map[name] for name in comp_names]
    for name, mat in zip(comp_names, depletable_mats):
        mat.depletable = True
        mat.volume = IPR_HEAD_COMPONENTS[name]["volume_cm3"]

    # Reduce full 3,820-nuclide chain to depth 3 from initial nuclides (exact for 1st/2nd/3rd-order
    # transmutation & decay chains including 9Be(n,a)6He -> 6Li(n,t)3H and trace impurities)
    initial_nuclides = sorted({nuc for m in depletable_mats for nuc in m.get_nuclides()})
    full_chain = openmc.deplete.Chain.from_xml(str(chain_path))
    reduced_chain = full_chain.reduce(initial_nuclides, level=3)
    reduced_chain_path = step1_dir / "chain_reduced.xml"
    reduced_chain.export_to_xml(str(reduced_chain_path))
    openmc.config["chain_file"] = str(reduced_chain_path)

    geom, _ = build_target_head_geometry(
        dagmc_h5m=dagmc_h5m,
        tit_mat=mat_map["tit_film"],
        r_dag_bound=27.0,
        r_outer=60.0,
    )
    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.batches = batches
    st.particles = particles
    st.source = openmc.FileSource(str(src_h5))
    st.photon_transport = False

    act_model = openmc.Model(geometry=geom, materials=mats, settings=st)
    fluxes, micros = openmc.deplete.get_microxs_and_flux(
        model=act_model,
        domains=depletable_mats,
        chain_file=str(reduced_chain_path),
        reaction_rate_mode="direct",
        run_kwargs={"cwd": str(step1_dir), "output": False},
    )

    orig_mat_ids = {name: str(mat_map[name].id) for name in comp_names}
    return {
        "comp_names": comp_names,
        "depletable_mats": depletable_mats,
        "fluxes": fluxes,
        "micros": micros,
        "reduced_chain_path": reduced_chain_path,
        "orig_mat_ids": orig_mat_ids,
    }


def integrate_r2s_depletion_schedule(
    step1_data: Dict[str, Any],
    irrad_hours: float,
    source_rate_n_s: float,
    cooldown_hours: Sequence[float],
    dep_dir: Path,
    xs_path: Path,
) -> List[Dict[str, Any]]:
    """Run Step 1B of OpenMC R2S: IndependentOperator depletion over irradiation + cooling steps."""
    import openmc
    import openmc.deplete

    dep_dir = Path(dep_dir).resolve()
    dep_dir.mkdir(parents=True, exist_ok=True)
    res_h5_path = dep_dir / "depletion_results.h5"
    if res_h5_path.exists():
        res_h5_path.unlink()

    reduced_chain_path = Path(step1_data["reduced_chain_path"])
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)
    openmc.config["chain_file"] = str(reduced_chain_path)

    cool_list = [float(t) for t in cooldown_hours]
    if not cool_list or abs(cool_list[0]) > 1e-12:
        raise ValueError("cooldown_hours must start at 0.0 h (end of irradiation)")

    timesteps_s: List[float] = [float(irrad_hours) * 3600.0]
    source_rates: List[float] = [float(source_rate_n_s)]
    for i in range(1, len(cool_list)):
        dt_s = (cool_list[i] - cool_list[i - 1]) * 3600.0
        if dt_s <= 0.0:
            raise ValueError(f"cooldown_hours must be strictly increasing, got {cool_list}")
        timesteps_s.append(dt_s)
        source_rates.append(0.0)

    depletable_mats = step1_data["depletable_mats"]
    dep_materials = openmc.Materials(depletable_mats)
    dep_materials.cross_sections = str(xs_path)

    prev_cwd = Path.cwd()
    os.chdir(dep_dir)
    try:
        operator = openmc.deplete.IndependentOperator(
            materials=dep_materials,
            fluxes=step1_data["fluxes"],
            micros=step1_data["micros"],
            chain_file=str(reduced_chain_path),
            normalization_mode="source-rate",
        )
        integrator = openmc.deplete.PredictorIntegrator(
            operator=operator,
            timesteps=timesteps_s,
            source_rates=source_rates,
            timestep_units="s",
        )
        integrator.integrate()
    finally:
        os.chdir(prev_cwd)

    results = openmc.deplete.Results(str(res_h5_path))
    comp_names: List[str] = step1_data["comp_names"]
    orig_mat_ids: Dict[str, str] = step1_data["orig_mat_ids"]

    snapshots: List[Dict[str, Any]] = []
    for idx, t_cool_h in enumerate(cool_list):
        step_res = results[idx + 1]
        comp_photon_dists: Dict[str, Any] = {}
        comp_photon_rates: Dict[str, float] = {}
        comp_activities_mbq: Dict[str, float] = {}
        comp_h3_bq: Dict[str, float] = {}
        nuclide_totals_bq: Dict[str, float] = {}
        total_induced_bq = 0.0

        for name in comp_names:
            vol_cm3 = IPR_HEAD_COMPONENTS[name]["volume_cm3"]
            dep_mat = step_res.get_material(orig_mat_ids[name])
            dep_mat.volume = vol_cm3

            photon_dist = dep_mat.get_decay_photon_energy(clip_tolerance=1e-6, units="Bq")
            rate_s = float(photon_dist.integral()) if photon_dist is not None else 0.0
            if rate_s > 0.0 and photon_dist is not None:
                comp_photon_dists[name] = photon_dist
            comp_photon_rates[name] = rate_s

            act_by_nuc = dep_mat.get_activity(units="Bq", by_nuclide=True, volume=vol_cm3)
            comp_h3_bq[name] = float(act_by_nuc.get("H3", 0.0))

            # Exclude initial 270 Ci H3 fuel load inside tit_film from induced activation totals
            comp_induced_bq = 0.0
            for nuc, bq in act_by_nuc.items():
                bq_f = float(bq)
                if bq_f <= 0.0:
                    continue
                if name == "tit_film" and nuc == "H3":
                    continue
                comp_induced_bq += bq_f
                nuclide_totals_bq[nuc] = nuclide_totals_bq.get(nuc, 0.0) + bq_f

            comp_activities_mbq[name] = comp_induced_bq * 1e-6
            total_induced_bq += comp_induced_bq

        top_nuclides = sorted(nuclide_totals_bq.items(), key=lambda kv: kv[1], reverse=True)[:12]
        snapshots.append(
            {
                "cooldown_h": t_cool_h,
                "total_induced_activity_bq": total_induced_bq,
                "total_activity_mci": (total_induced_bq / CI_TO_BQ) * 1e3,
                "total_decay_photon_rate_s": float(sum(comp_photon_rates.values())),
                "component_photon_dists": comp_photon_dists,
                "component_photon_rates_s": comp_photon_rates,
                "component_activities_mbq": comp_activities_mbq,
                "component_h3_bq": comp_h3_bq,
                "top_nuclides_mbq": {k: v * 1e-6 for k, v in top_nuclides},
            }
        )
    return snapshots


def run_r2s_step2_photon_transport(
    dagmc_h5m: Path,
    mat_factory: Callable[[bool], Tuple[Any, Dict[str, Any]]],
    xs_path: Path,
    snapshots: List[Dict[str, Any]],
    step2_dir: Path,
    photon_batches: int = 12,
    photon_particles: int = 25_000,
) -> List[Dict[str, Any]]:
    """Run Step 2 of OpenMC R2S: 3D self-shielded decay-photon transport with ICRP-116 AP dose."""
    import openmc
    import openmc.data

    step2_dir = Path(step2_dir).resolve()
    step2_dir.mkdir(parents=True, exist_ok=True)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)

    e_p_dose, h_p_dose = openmc.data.dose_coefficients("photon", geometry="AP", data_source="icrp116")
    r_det_in, r_det_out = 29.0, 31.0
    det_vol_cm3 = (4.0 / 3.0) * PI * (r_det_out**3 - r_det_in**3)
    dir_theta_edges = np.array([0.0, PI / 3.0, 2.0 * PI / 3.0, PI])
    dir_bin_vols = det_vol_cm3 * 0.5 * (np.cos(dir_theta_edges[:-1]) - np.cos(dir_theta_edges[1:]))

    r2s_curve: List[Dict[str, Any]] = []
    for idx, snap in enumerate(snapshots):
        t_cool_h = snap["cooldown_h"]
        tot_gamma_s = snap["total_decay_photon_rate_s"]
        comp_dists = snap["component_photon_dists"]

        if tot_gamma_s <= 0.0 or not comp_dists:
            r2s_curve.append(
                {
                    "cooldown_h": t_cool_h,
                    "total_activity_mci": snap["total_activity_mci"],
                    "total_decay_photon_rate_s": 0.0,
                    "dose_at_30cm_uSv_h": 0.0,
                    "dose_at_30cm_uSv_h_sd": 0.0,
                    "dose_at_30cm_mSv_h": 0.0,
                    "dose_at_30cm_mSv_h_sd": 0.0,
                    "dose_rel_err": 0.0,
                    "directional_dose_30cm_mSv_h": {
                        "forward_0_60deg": 0.0,
                        "forward_0_60deg_sd": 0.0,
                        "side_60_120deg": 0.0,
                        "side_60_120deg_sd": 0.0,
                        "backward_120_180deg": 0.0,
                        "backward_120_180deg_sd": 0.0,
                    },
                    "component_photon_rates_s": snap["component_photon_rates_s"],
                    "component_activities_mbq": snap["component_activities_mbq"],
                    "top_nuclides_mbq": snap["top_nuclides_mbq"],
                    "r2s_method": "openmc_r2s_independent_operator_icrp116_ap",
                }
            )
            continue

        cdir = step2_dir / f"cool_{idx:02d}_{t_cool_h:.3f}h"
        cdir.mkdir(parents=True, exist_ok=True)

        openmc.reset_auto_ids()
        mats_g, mat_map_g = mat_factory(False)
        mats_g.cross_sections = str(xs_path)
        geom_g, cell_refs_g = build_target_head_geometry(
            dagmc_h5m=dagmc_h5m,
            tit_mat=mat_map_g["tit_film"],
            r_dag_bound=27.0,
            r_outer=50.0,
            detector_shell_r=(r_det_in, r_det_out),
        )

        # Build volumetric photon sources constrained strictly to each activated component
        sources = []
        for comp_name, photon_dist in comp_dists.items():
            rate_k = snap["component_photon_rates_s"][comp_name]
            if rate_k <= 0.0:
                continue
            g = IPR_HEAD_COMPONENTS[comp_name]
            r_dist = openmc.stats.PowerLaw(a=g["r_in"], b=g["r_out"], n=1.0)
            phi_dist = openmc.stats.Uniform(a=0.0, b=2.0 * PI)
            z_dist = openmc.stats.Uniform(a=g["z_lo"], b=g["z_hi"])
            space_dist = openmc.stats.CylindricalIndependent(r=r_dist, phi=phi_dist, z=z_dist)
            domain_obj = cell_refs_g["tit_film"] if comp_name == "tit_film" else mat_map_g[comp_name]
            sources.append(
                openmc.IndependentSource(
                    space=space_dist,
                    angle=openmc.stats.Isotropic(),
                    energy=photon_dist,
                    particle="photon",
                    strength=rate_k / tot_gamma_s,
                    constraints={"domains": [domain_obj], "rejection_strategy": "resample"},
                )
            )

        t_dose_tot = openmc.Tally(name="r2s_dose_30cm")
        t_dose_tot.filters = [
            openmc.CellFilter([cell_refs_g["detector_shell"]]),
            openmc.ParticleFilter(["photon"]),
            openmc.EnergyFunctionFilter(e_p_dose, h_p_dose, interpolation="cubic"),
        ]
        t_dose_tot.scores = ["flux"]

        dir_mesh = openmc.SphericalMesh(
            r_grid=[r_det_in, r_det_out],
            theta_grid=dir_theta_edges,
            phi_grid=[0.0, 2.0 * PI],
            origin=(0.0, 0.0, 0.0),
        )
        t_dose_dir = openmc.Tally(name="r2s_dose_30cm_dir")
        t_dose_dir.filters = [
            openmc.MeshFilter(dir_mesh),
            openmc.ParticleFilter(["photon"]),
            openmc.EnergyFunctionFilter(e_p_dose, h_p_dose, interpolation="cubic"),
        ]
        t_dose_dir.scores = ["flux"]

        st_g = openmc.Settings()
        st_g.run_mode = "fixed source"
        st_g.batches = photon_batches
        st_g.particles = photon_particles
        st_g.photon_transport = True
        st_g.source = sources

        sp_g = openmc.Model(
            geometry=geom_g,
            materials=mats_g,
            settings=st_g,
            tallies=openmc.Tallies([t_dose_tot, t_dose_dir]),
        ).run(cwd=str(cdir), output=False)

        with openmc.StatePoint(sp_g) as sp:
            t_tot = sp.get_tally(name="r2s_dose_30cm")
            raw_mean = float(t_tot.mean.ravel()[0])
            raw_sd = float(t_tot.std_dev.ravel()[0])
            t_dir = sp.get_tally(name="r2s_dose_30cm_dir")
            dir_mean = t_dir.mean.ravel()
            dir_sd = t_dir.std_dev.ravel()

        # pSv*cm^2 * (track_len [cm] / vol [cm^3]) * S_gamma [1/s] * 3600 [s/h] * 1e-6 [uSv/pSv]
        conv_usv_h = (tot_gamma_s / det_vol_cm3) * 3600.0 * 1.0e-6
        dose_usv_h = raw_mean * conv_usv_h
        dose_usv_h_sd = raw_sd * conv_usv_h
        dose_msv_h = dose_usv_h * 1.0e-3
        dose_msv_h_sd = dose_usv_h_sd * 1.0e-3
        rel_err = dose_usv_h_sd / dose_usv_h if dose_usv_h > 0.0 else 0.0

        dir_conv_msv_h = (tot_gamma_s / dir_bin_vols) * 3600.0 * 1.0e-9
        dir_msv = dir_mean * dir_conv_msv_h
        dir_msv_sd = dir_sd * dir_conv_msv_h

        r2s_curve.append(
            {
                "cooldown_h": t_cool_h,
                "total_activity_mci": snap["total_activity_mci"],
                "total_decay_photon_rate_s": tot_gamma_s,
                "dose_at_30cm_uSv_h": dose_usv_h,
                "dose_at_30cm_uSv_h_sd": dose_usv_h_sd,
                "dose_at_30cm_mSv_h": dose_msv_h,
                "dose_at_30cm_mSv_h_sd": dose_msv_h_sd,
                "dose_rel_err": rel_err,
                "directional_dose_30cm_mSv_h": {
                    "forward_0_60deg": float(dir_msv[0]),
                    "forward_0_60deg_sd": float(dir_msv_sd[0]),
                    "side_60_120deg": float(dir_msv[1]),
                    "side_60_120deg_sd": float(dir_msv_sd[1]),
                    "backward_120_180deg": float(dir_msv[2]),
                    "backward_120_180deg_sd": float(dir_msv_sd[2]),
                },
                "component_photon_rates_s": snap["component_photon_rates_s"],
                "component_activities_mbq": snap["component_activities_mbq"],
                "top_nuclides_mbq": snap["top_nuclides_mbq"],
                "r2s_method": "openmc_r2s_independent_operator_icrp116_ap",
            }
        )
    return r2s_curve


def run_ipr_dagmc_neutronics(
    run_dir: Path,
    energy_kev: float = 250.0,
    current_ma: float = 8.0,
    library: str = "endfb80",
    batches: int = 20,
    particles: int = 50_000,
    irrad_hours: float = 100.0,
) -> Dict[str, Any]:
    """Run 3D DAGMC OpenMC transport on the IPR target head with real 6D FileSource + genuine R2S."""
    import openmc

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    xs_path = resolve_cross_sections_path(library)
    chain_path = resolve_depletion_chain_path()
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)
    openmc.config["chain_file"] = str(chain_path)

    # 1. Generate real 6D relativistic neutron source (>= 100,000 exported particles to avoid recycling)
    target_med = make_tit_target(tritium_ratio=1.5, thickness_um=2.5, dead_layer_um=0.28, bulk_retention=1.0)
    beam = BeamSpec(energy_kev=energy_kev, current_ma=current_ma, sigma_x_m=2.3e-3, sigma_y_m=2.9e-3)
    n_export = max(120_000, int(particles * 2))
    src_batch = simulate_beam_target_mc(
        beam,
        target_med,
        n_ions=15_000,
        n_neutrons_export=n_export,
        seed=101,
        target_origin_cm=(0.0, 0.0, IPR_HEAD_COMPONENTS["tit_film"]["z_lo"]),
    )
    src_h5 = export_openmc_file_source(src_batch, run_dir / "ipr_6d_source.h5")

    # 2. Export conformal Gmsh DAGMC mesh of IPR target head
    dagmc_h5m = build_ipr_target_dagmc(run_dir / "ipr_target.h5m")

    # 3. Forward angular neutron attenuation & heating run (hybrid CSG TiT + DAGMC head)
    openmc.reset_auto_ids()
    mats, mat_map = _make_ipr_materials(depletable=False)
    mats.cross_sections = str(xs_path)
    geom, _ = build_target_head_geometry(
        dagmc_h5m=dagmc_h5m,
        tit_mat=mat_map["tit_film"],
        r_dag_bound=40.0,
        r_outer=220.0,
    )

    sph_mesh = openmc.SphericalMesh(
        r_grid=[98.0, 102.0],
        theta_grid=np.linspace(0.0, PI, 13),  # 12 polar bins: 0..15, ..., 165..180 deg
        phi_grid=[0.0, 2.0 * PI],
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

    # Material nuclear heating (`heating-local` captures prompt gamma energy in neutron-only mode)
    ss_mats = [mat_map["ss_backplate"], mat_map["ss_collar"], mat_map["ss_beampipe"]]
    t_mat = openmc.Tally(name="target_head_reactions")
    t_mat.filters = [
        openmc.MaterialFilter([mat_map["cu_backing"], *ss_mats]),
        openmc.ParticleFilter(["neutron"]),
    ]
    t_mat.scores = ["flux", "heating-local", "(n,2n)", "(n,p)", "(n,a)", "(n,gamma)", "damage-energy"]

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = batches
    settings.particles = particles
    settings.source = openmc.FileSource(str(src_h5))
    settings.photon_transport = False

    model = openmc.Model(
        geometry=geom,
        materials=mats,
        settings=settings,
        tallies=openmc.Tallies([t_ang, t_ang_e, t_mat]),
    )
    sp_path = model.run(cwd=str(run_dir), output=False)

    # 4. Unattenuated bare-source reference (void everywhere) for exact hardware transmission
    bare_dir = run_dir / "bare_ref"
    bare_dir.mkdir(exist_ok=True)
    openmc.reset_auto_ids()
    s_b_outer = openmc.Sphere(r=220.0, boundary_type="vacuum")
    geom_b = openmc.Geometry([openmc.Cell(name="bare_void", region=-s_b_outer)])
    sph_mesh_b = openmc.SphericalMesh(
        r_grid=[98.0, 102.0],
        theta_grid=np.linspace(0.0, PI, 13),
        phi_grid=[0.0, 2.0 * PI],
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
    sp_bare_path = openmc.Model(
        geometry=geom_b,
        materials=mats_b,
        settings=settings_b,
        tallies=openmc.Tallies([t_ang_b, t_ang_eb]),
    ).run(cwd=str(bare_dir), output=False)

    with openmc.StatePoint(sp_path) as sp, openmc.StatePoint(sp_bare_path) as sp_b:
        t_hw = sp.get_tally(name="angular_flux")
        flux_hw = t_hw.mean.ravel()
        flux_hw_sd = t_hw.std_dev.ravel()

        t_br = sp_b.get_tally(name="angular_flux")
        flux_bare = t_br.mean.ravel()
        flux_bare_sd = t_br.std_dev.ravel()

        t_shw = sp.get_tally(name="angular_spectrum")
        spec_hw = t_shw.mean.reshape(12, len(e_bins_coarse) - 1)
        spec_hw_sd = t_shw.std_dev.reshape(12, len(e_bins_coarse) - 1)

        t_sbr = sp_b.get_tally(name="angular_spectrum")
        spec_bare = t_sbr.mean.reshape(12, len(e_bins_coarse) - 1)
        spec_bare_sd = t_sbr.std_dev.reshape(12, len(e_bins_coarse) - 1)

        mat_df = sp.get_tally(name="target_head_reactions").get_pandas_dataframe()

    theta_centers_deg = np.linspace(7.5, 172.5, 12)
    th_edges = np.linspace(0.0, PI, 13)
    shell_vol = (4.0 / 3.0) * PI * (102.0**3 - 98.0**3)
    bin_vols = shell_vol * 0.5 * (np.cos(th_edges[:-1]) - np.cos(th_edges[1:]))

    y_tot = src_batch.total_yield_n_s
    phi_hw = (flux_hw / bin_vols) * y_tot
    phi_hw_sd = (flux_hw_sd / bin_vols) * y_tot
    phi_bare = (flux_bare / bin_vols) * y_tot
    phi_bare_sd = (flux_bare_sd / bin_vols) * y_tot

    transmission = phi_hw / np.maximum(phi_bare, 1e-30)
    transmission_sd = transmission * np.sqrt(
        (phi_hw_sd / np.maximum(phi_hw, 1e-30)) ** 2
        + (phi_bare_sd / np.maximum(phi_bare, 1e-30)) ** 2
    )

    e_mids_mev = np.array([0.5, 5.5, 11.5, 13.4, 14.1, 14.7, 15.5])
    fast_hw = np.sum(spec_hw[:, 3:], axis=1)
    fast_hw_sd = np.sqrt(np.sum(spec_hw_sd[:, 3:] ** 2, axis=1))
    fast_bare = np.sum(spec_bare[:, 3:], axis=1)
    fast_bare_sd = np.sqrt(np.sum(spec_bare_sd[:, 3:] ** 2, axis=1))
    fast_trans = fast_hw / np.maximum(fast_bare, 1e-30)
    fast_trans_sd = fast_trans * np.sqrt(
        (fast_hw_sd / np.maximum(fast_hw, 1e-30)) ** 2
        + (fast_bare_sd / np.maximum(fast_bare, 1e-30)) ** 2
    )
    fast_frac_hw = fast_hw / np.maximum(np.sum(spec_hw, axis=1), 1e-30)
    mean_e_hw = (spec_hw @ e_mids_mev) / np.maximum(np.sum(spec_hw, axis=1), 1e-30)
    mean_e_bare = (spec_bare @ e_mids_mev) / np.maximum(np.sum(spec_bare, axis=1), 1e-30)

    def _mat_score_mean_sd(mat_ids: Sequence[int], score: str) -> Tuple[float, float]:
        sub = mat_df[(mat_df["material"].isin(mat_ids)) & (mat_df["score"] == score)]
        if len(sub) == 0:
            return 0.0, 0.0
        mean_v = float(sub["mean"].sum())
        sd_v = float(np.sqrt(np.sum(sub["std. dev."].to_numpy(dtype=float) ** 2)))
        return mean_v, sd_v

    cu_id = int(mat_map["cu_backing"].id)
    ss_ids = [int(m.id) for m in ss_mats]
    cu_heat_ev, cu_heat_ev_sd = _mat_score_mean_sd([cu_id], "heating-local")
    ss_heat_ev, ss_heat_ev_sd = _mat_score_mean_sd(ss_ids, "heating-local")
    cu_heating_w = cu_heat_ev * y_tot * E_CHARGE
    cu_heating_sd_w = cu_heat_ev_sd * y_tot * E_CHARGE
    ss_heating_w = ss_heat_ev * y_tot * E_CHARGE
    ss_heating_sd_w = ss_heat_ev_sd * y_tot * E_CHARGE

    # 5. Genuine OpenMC R2S Pipeline (Step 1 depletion + Step 2 self-shielded photon transport)
    r2s_dir = run_dir / "r2s"
    step1_data = run_r2s_step1_microxs(
        dagmc_h5m=dagmc_h5m,
        mat_factory=_make_ipr_materials,
        src_h5=src_h5,
        xs_path=xs_path,
        chain_path=chain_path,
        step1_dir=r2s_dir / "step1_microxs",
        batches=max(12, batches // 2),
        particles=min(particles, 40_000),
    )
    snapshots = integrate_r2s_depletion_schedule(
        step1_data=step1_data,
        irrad_hours=irrad_hours,
        source_rate_n_s=y_tot,
        cooldown_hours=DEFAULT_R2S_COOLDOWN_HOURS,
        dep_dir=r2s_dir / "step1_deplete",
        xs_path=xs_path,
    )
    r2s_curve = run_r2s_step2_photon_transport(
        dagmc_h5m=dagmc_h5m,
        mat_factory=_make_ipr_materials,
        xs_path=xs_path,
        snapshots=snapshots,
        step2_dir=r2s_dir / "step2_photons",
        photon_batches=12,
        photon_particles=25_000,
    )

    aad_trans = float(0.5 * (transmission[9] + transmission[10]))
    aad_trans_sd = float(0.5 * math.sqrt(transmission_sd[9] ** 2 + transmission_sd[10] ** 2))
    aad_fast = float(0.5 * (fast_trans[9] + fast_trans[10]))
    aad_fast_sd = float(0.5 * math.sqrt(fast_trans_sd[9] ** 2 + fast_trans_sd[10] ** 2))

    report = {
        "operating_point": {
            "energy_kev": energy_kev,
            "current_ma": current_ma,
            "yield_n_s": y_tot,
            "library": library,
            "depletion_chain": chain_path.name,
            "irrad_hours": irrad_hours,
            "file_source_particles": n_export,
            "r2s_method": "openmc_r2s_independent_operator_icrp116_ap",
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
            "flux_hardware_sd_n_cm2_s": phi_hw_sd.tolist(),
            "flux_bare_n_cm2_s": phi_bare.tolist(),
            "flux_bare_sd_n_cm2_s": phi_bare_sd.tolist(),
            "transmission_ratio": transmission.tolist(),
            "transmission_ratio_sd": transmission_sd.tolist(),
            "fast_transmission_gt13mev": fast_trans.tolist(),
            "fast_transmission_gt13mev_sd": fast_trans_sd.tolist(),
            "fast_fraction_gt13mev": fast_frac_hw.tolist(),
            "mean_energy_hw_mev": mean_e_hw.tolist(),
            "mean_energy_bare_mev": mean_e_bare.tolist(),
        },
        "hardware_attenuation_summary": {
            "forward_0deg_total_ratio": float(transmission[0]),
            "forward_0deg_total_ratio_sd": float(transmission_sd[0]),
            "forward_0deg_fast_transmission": float(fast_trans[0]),
            "forward_0deg_fast_transmission_sd": float(fast_trans_sd[0]),
            "aad_150deg_total_ratio": aad_trans,
            "aad_150deg_total_ratio_sd": aad_trans_sd,
            "aad_150deg_fast_transmission": aad_fast,
            "aad_150deg_fast_transmission_sd": aad_fast_sd,
            "backward_180deg_total_ratio": float(transmission[-1]),
            "backward_180deg_total_ratio_sd": float(transmission_sd[-1]),
            "cu_nuclear_heating_w": cu_heating_w,
            "cu_nuclear_heating_sd_w": cu_heating_sd_w,
            "ss316_nuclear_heating_w": ss_heating_w,
            "ss316_nuclear_heating_sd_w": ss_heating_sd_w,
        },
        "r2s_shutdown_activation": r2s_curve,
    }
    (run_dir / "ipr_neutronics_report.json").write_text(json.dumps(report, indent=2))
    return report
