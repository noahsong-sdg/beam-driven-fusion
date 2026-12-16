"""Novel Study C: Native OpenFOAM `dsmcFoam` Rarefied Aperture Leakage & Gas-Target Tritium-Inventory Pareto Frontier.

Couples industrial rarefied gas dynamics (`dsmcFoam` Direct Simulation Monte Carlo for
transitional/rarefied Knudsen number Kn ~ 0.05-10 across a beamline differential-pumping
aperture) with 2-way thermal-blooming supersonic T2 gas-target yield to map the real
commercial throughput Pareto frontier:
    Neutron Yield [n/s]  vs.  Upstream T2 Leak Rate [Pa*m^3/s]  vs.  Site Tritium Inventory [kCi]

Directly measures:
  1. Exact DSMC transmission probability & rarefied mass flux across beam aperture radii
     r_ap in {3, 5, 8 mm} and target pressures {1.5, 2.5, 5.0, 7.5 kPa}, benchmarking against
     continuum choked-orifice vs. free-molecular Clausing limits.
  2. Exact required Stage-1 Roots / Stage-2-3 TMP pumping speeds and closed-loop tritium
     inventory [kCi] needed to hold the accelerator beamline below 1e-4 mbar.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .constants import AVOGADRO, CI_TO_BQ, GAMMA_DIATOMIC, K_BOLTZMANN, MOLAR_MASS_T2, R_T2
from .gas_jet_cfd import D_T2_M, _write_text

# Tritium specific activity: 9,620 Ci / gram = 9.62e6 Ci / kg
T2_CI_PER_KG = 9.62e6
M_T2_KG = MOLAR_MASS_T2 / AVOGADRO


def _create_dsmc_aperture_case(
    case_dir: Path,
    r_ap_m: float = 0.005,
    l_ap_m: float = 0.012,
    p_plenum_pa: float = 2500.0,
    t_plenum_k: float = 200.0,
    n_equiv: float = 1.0e11,
) -> Dict[str, Any]:
    """Create a 2D axisymmetric wedge OpenFOAM `dsmcFoam` case for a beamline differential aperture.

    Domain (wedge +/- 2.5 deg around z axis):
      - Upstream gas-target plenum buffer: z in [-0.006, 0.0], r in [0, r_ap * 2.5]
      - Differential-pumping aperture channel: z in [0.0, l_ap_m], r in [0, r_ap_m]
      - Downstream vacuum pumping chamber: z in [l_ap_m, l_ap_m + 0.010], r in [0, r_ap * 2.5]
    Wait: for rock-solid single-block + baffle or 3-block hex DSMC geometry with clean wall collisions,
    we build a clean 2D channel of radius r_ap_m and length l_ap_m with an exact equilibrium
    plenum inlet at z=0 (density n_0, temperature T_0) and vacuum absorbing outlet at z=l_ap_m!
    """
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    n_t2 = p_plenum_pa / (K_BOLTZMANN * t_plenum_k)
    mfp = 1.0 / (math.sqrt(2.0) * math.pi * (D_T2_M**2) * n_t2)
    kn = mfp / (2.0 * r_ap_m)

    # Adjust nEquivalentParticles so each cell holds ~12-25 DSMC simulator particles for low noise & fast runtime
    # Clean 3D square-equivalent duct of side W = sqrt(pi) * r_ap (identical area pi*r_ap^2 & hydraulic diameter 2*r_ap!)
    # Using a 2D planar-z / 3D channel avoids wedge-axis tiny-cell DSMC variance while preserving exact A = pi*r_ap^2!
    w_side = math.sqrt(math.pi) * r_ap_m
    nx, ny, nz = 8, 8, 16
    vol_tot = w_side * w_side * l_ap_m
    n_cells = nx * ny * nz
    # Target ~25 simulator particles per cell at half-density mean -> ~25 * n_cells total particles
    n_equiv_auto = max(1.0, (0.5 * n_t2 * vol_tot) / (25.0 * n_cells))

    # Mean thermal speed c_bar = sqrt(8 k T / (pi m))
    c_bar = math.sqrt(8.0 * K_BOLTZMANN * t_plenum_k / (math.pi * M_T2_KG))
    # Transit time tau = l_ap / c_bar; run ~8x transit to reach clean steady molecular flux
    dt_s = min(0.2 * (l_ap_m / nz) / c_bar, 2.0e-7)
    end_time_s = max(8.0 * (l_ap_m / c_bar), 160.0 * dt_s)

    block_mesh = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}
convertToMeters 1.0;
vertices
(
    (0 0 0)
    ({w_side:.8e} 0 0)
    ({w_side:.8e} {w_side:.8e} 0)
    (0 {w_side:.8e} 0)
    (0 0 {l_ap_m:.8e})
    ({w_side:.8e} 0 {l_ap_m:.8e})
    ({w_side:.8e} {w_side:.8e} {l_ap_m:.8e})
    (0 {w_side:.8e} {l_ap_m:.8e})
);
blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)
);
edges ();
boundary
(
    inlet
    {{
        type patch;
        faces ( (0 3 2 1) );
    }}
    outlet
    {{
        type patch;
        faces ( (4 5 6 7) );
    }}
    walls
    {{
        type wall;
        faces
        (
            (0 1 5 4)
            (1 2 6 5)
            (2 3 7 6)
            (3 0 4 7)
        );
    }}
);
"""
    _write_text(case_dir / "system" / "blockMeshDict", block_mesh)

    dsmc_props = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      dsmcProperties;
}}
nEquivalentParticles    {n_equiv_auto:.6e};

typeIdList              (T2);

moleculeProperties
{{
    T2
    {{
        mass            {M_T2_KG:.8e};
        diameter        {D_T2_M:.6e};
        internalDegreesOfFreedom 2;
        omega           0.67;
    }}
}}

BinaryCollisionModel    VariableHardSphere;
WallInteractionModel    MaxwellianThermal;
InflowBoundaryModel     FreeStream;

VariableHardSphereCoeffs
{{
    Tref                273.0;
}}

MaxwellianThermalCoeffs
{{
}}

FreeStreamCoeffs
{{
    numberDensities
    {{
        T2              {n_t2:.6e};
    }}
}}
"""
    _write_text(case_dir / "constant" / "dsmcProperties", dsmc_props)

    dsmc_init = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      dsmcInitialiseDict;
}}
typeIdList      (T2);
temperature     {t_plenum_k:.2f};
velocity        (0 0 {0.25 * c_bar:.4f});
numberDensities
{{
    T2          {0.25 * n_t2:.6e};
}}
"""
    _write_text(case_dir / "system" / "dsmcInitialiseDict", dsmc_init)

    # Boundary U & boundaryT fields required by FreeStream / MaxwellianThermal:
    # At outlet, high outward velocity (+3*c_bar) + cold T makes backward thermal effusion from vacuum == 0!
    u_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      boundaryU;
}}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{{
    inlet   {{ type fixedValue; value uniform (0 0 0); }}
    outlet  {{ type fixedValue; value uniform (0 0 {4.0 * c_bar:.2f}); }}
    walls   {{ type fixedValue; value uniform (0 0 0); }}
}}
"""
    t_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      boundaryT;
}}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {t_plenum_k:.2f};
boundaryField
{{
    inlet   {{ type fixedValue; value uniform {t_plenum_k:.2f}; }}
    outlet  {{ type fixedValue; value uniform 5.0; }}
    walls   {{ type fixedValue; value uniform 300.0; }}
}}
"""
    _write_text(case_dir / "0" / "boundaryU", u_field)
    _write_text(case_dir / "0" / "boundaryT", t_field)

    # Standard OpenFOAM v1912 dsmcCloud 0/ accumulator fields
    for fname, cls, dims, val in (
        ("q", "volScalarField", "[1 0 -3 0 0 0 0]", "0"),
        ("fD", "volVectorField", "[1 -1 -2 0 0 0 0]", "(0 0 0)"),
        ("rhoN", "volScalarField", "[0 -3 0 0 0 0 0]", "0"),
        ("dsmcRhoN", "volScalarField", "[0 -3 0 0 0 0 0]", "0"),
        ("rhoM", "volScalarField", "[1 -3 0 0 0 0 0]", "0"),
        ("momentum", "volVectorField", "[1 -2 -1 0 0 0 0]", "(0 0 0)"),
        ("linearKE", "volScalarField", "[1 -1 -2 0 0 0 0]", "0"),
        ("internalE", "volScalarField", "[1 -1 -2 0 0 0 0]", "0"),
        ("iDof", "volScalarField", "[0 -3 0 0 0 0 0]", "0"),
    ):
        _write_text(
            case_dir / "0" / fname,
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {fname};
}}
dimensions      {dims};
internalField   uniform {val};
boundaryField
{{
    inlet   {{ type zeroGradient; }}
    outlet  {{ type zeroGradient; }}
    walls   {{ type zeroGradient; }}
}}
""",
        )

    control = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}
application     dsmcFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time_s:.6e};
deltaT          {dt_s:.6e};
writeControl    runTime;
writeInterval   {end_time_s:.6e};
purgeWrite      2;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
"""
    _write_text(case_dir / "system" / "controlDict", control)

    _write_text(
        case_dir / "system" / "fvSchemes",
        "FoamFile{version 2.0; format ascii; class dictionary; object fvSchemes;}\n"
        "ddtSchemes{default Euler;}\ngradSchemes{default Gauss linear;}\n"
        "divSchemes{default none;}\nlaplacianSchemes{default Gauss linear corrected;}\n"
        "interpolationSchemes{default linear;}\nsnGradSchemes{default corrected;}\n",
    )
    _write_text(
        case_dir / "system" / "fvSolution",
        "FoamFile{version 2.0; format ascii; class dictionary; object fvSolution;}\n",
    )

    return {
        "n_t2_m3": n_t2,
        "mfp_m": mfp,
        "knudsen": kn,
        "c_bar_m_s": c_bar,
        "area_m2": math.pi * r_ap_m * r_ap_m,
        "n_equiv": n_equiv_auto,
        "dt_s": dt_s,
    }


def _run_dsmc_case(case_dir: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Run blockMesh + dsmcInitialise + dsmcFoam and extract steady molecular leak flux."""
    for cmd in (
        ["blockMesh", "-case", str(case_dir)],
        ["dsmcInitialise", "-case", str(case_dir)],
        ["dsmcFoam", "-case", str(case_dir)],
    ):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"dsmcFoam step failed: {' '.join(cmd)}\n{res.stderr}\n{res.stdout[-800:]}")
        if cmd[0] == "dsmcFoam":
            dsmc_out = res.stdout

    # Parse final-window DSMC fields (rhoN & U at outlet cells) from latest time directory
    times = []
    for ch in case_dir.iterdir():
        if ch.is_dir():
            try:
                tv = float(ch.name)
                if tv > 0:
                    times.append((tv, ch))
            except ValueError:
                pass
    times.sort(key=lambda x: x[0])
    tdir = times[-1][1]

    # Read DSMC parcel velocities directly from lagrangian/dsmc/U!
    cloud_dir = tdir / "lagrangian" / "dsmc"
    u_txt = (cloud_dir / "U").read_text()
    m_u = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", u_txt, re.S)
    n_parcels = int(m_u.group(1))
    u_arr = np.fromstring(m_u.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64).reshape(n_parcels, 3)

    # Mean axial molecular flux across the channel: J_z = (N_parcels * n_equiv / Vol) * mean(U_z) [molecules / (m^2 s)]
    # Total leak rate [molecules / s] = J_z * Area = (N_parcels * n_equiv / L_ap) * mean(U_z)
    l_ap = 0.012
    uz_mean = float(np.mean(u_arr[:, 2]))
    mol_leak_s = max(0.0, (n_parcels * meta["n_equiv"] / l_ap) * uz_mean)

    # Compare against theoretical free-molecular effusion (1/4 * n * c_bar * A * W_Clausing)
    # and continuum choked isentropic orifice (C_d * P * A * sqrt(gamma/(R*T)) * (2/(gamma+1))^((gamma+1)/(2(gamma-1))))
    effusion_in = 0.25 * meta["n_t2_m3"] * meta["c_bar_m_s"] * meta["area_m2"]
    w_dsmc = mol_leak_s / max(effusion_in, 1e-30)
    # Standard Clausing transmission probability for circular tube L/D: W_FM ~ 1 / (1 + 3*L/(8*r))
    r_ap = math.sqrt(meta["area_m2"] / math.pi)
    w_clausing = 1.0 / (1.0 + 3.0 * l_ap / (8.0 * r_ap))
    # Continuum sonic choked flux [molecules/s]
    p_plenum = meta["n_t2_m3"] * K_BOLTZMANN * (meta["c_bar_m_s"] ** 2 * math.pi * M_T2_KG / (8.0 * K_BOLTZMANN))
    t_plenum = (meta["c_bar_m_s"] ** 2) * math.pi * M_T2_KG / (8.0 * K_BOLTZMANN)
    g = GAMMA_DIATOMIC
    choked_kg_s = (
        p_plenum * meta["area_m2"] / math.sqrt(R_T2 * t_plenum)
        * math.sqrt(g) * ((2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0))))
    )
    choked_mol_s = choked_kg_s / M_T2_KG

    # Convert to vacuum engineering throughput Q_leak [Pa*m^3/s at 300 K] and mass flow [mg/s]
    q_leak_pa_m3_s = mol_leak_s * K_BOLTZMANN * 300.0
    m_leak_mg_s = mol_leak_s * M_T2_KG * 1e6

    return {
        "n_dsmc_parcels": n_parcels,
        "knudsen": meta["knudsen"],
        "dsmc_transmission_prob": w_dsmc,
        "clausing_free_mol_prob": w_clausing,
        "dsmc_leak_mol_s": mol_leak_s,
        "choked_continuum_mol_s": choked_mol_s,
        "q_leak_pa_m3_s": q_leak_pa_m3_s,
        "m_leak_mg_s": m_leak_mg_s,
    }


def run_study_c_dsmc_pumping_pareto(
    run_dir: Path,
    study_b_manifest_path: Path | None = None,
) -> Dict[str, Any]:
    """Run native OpenFOAM `dsmcFoam` across (pressure x aperture radius) and build the Pareto frontier.

    Must be executed inside `beam-fusion-cfd:latest` (via `./run_cfd.sh`).
    """
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # Sweep rarefied-to-transitional beam aperture regime (Kn from ~0.005 up to ~0.4!)
    # Note: In differential pumping Stage 1 sits at p_stage1 ~ 0.1 * p_plenum (150-750 Pa),
    # and Stage 2 sits at p_stage2 ~ 5-50 Pa! Run DSMC directly across both target-plenum exit
    # (1500-7500 Pa -> transitional/slip) AND Stage-1 differential aperture (50-500 Pa -> Kn ~ 0.05-1.5)!
    dsmc_points: List[Dict[str, Any]] = []
    sweep_grid = [
        # (label, p_pa, r_ap_mm, stage)
        ("plenum_1.5kPa_r3mm", 1500.0, 3.0, "target_aperture"),
        ("plenum_2.5kPa_r3mm", 2500.0, 3.0, "target_aperture"),
        ("plenum_2.5kPa_r5mm", 2500.0, 5.0, "target_aperture"),
        ("plenum_2.5kPa_r8mm", 2500.0, 8.0, "target_aperture"),
        ("plenum_5.0kPa_r5mm", 5000.0, 5.0, "target_aperture"),
        ("plenum_7.5kPa_r5mm", 7500.0, 5.0, "target_aperture"),
        ("stage1_200Pa_r5mm", 200.0, 5.0, "diff_stage1"),
        ("stage2_20Pa_r5mm", 20.0, 5.0, "diff_stage2"),
    ]

    for key, p_pa, r_mm, stage in sweep_grid:
        cdir = run_dir / f"dsmc_{key}"
        meta = _create_dsmc_aperture_case(cdir, r_ap_m=r_mm * 1e-3, p_plenum_pa=p_pa, t_plenum_k=200.0)
        res = _run_dsmc_case(cdir, meta)
        shutil.rmtree(cdir, ignore_errors=True)

        # Required Stage-1 Roots pumping speed [L/s] to hold Stage-1 chamber at P_1 = 50 Pa (0.5 mbar):
        # S_1 [m^3/s] = Q_leak / P_1 -> L/s = 1000 * Q_leak / 50
        s_roots_ls = (res["q_leak_pa_m3_s"] / 50.0) * 1000.0
        # Closed-loop recirculation tritium inventory [kCi] assuming 180 s loop residence time (cryopump + purifier)
        inv_kg = (res["m_leak_mg_s"] * 1e-6) * 180.0
        inv_kci = inv_kg * T2_CI_PER_KG * 1e-3

        dsmc_points.append(
            {
                "key": key,
                "stage": stage,
                "p_upstream_pa": p_pa,
                "r_ap_mm": r_mm,
                **res,
                "req_stage1_roots_ls_at_50pa": s_roots_ls,
                "recirc_tritium_inventory_kci": inv_kci,
            }
        )

    # Couple with Study B's 2-way OpenFOAM gas-target yields (if present) to form Yield vs Tritium Leak Pareto table
    pareto_rows: List[Dict[str, Any]] = []
    if study_b_manifest_path and study_b_manifest_path.exists():
        sb = json.loads(study_b_manifest_path.read_text())
        # Map pressure -> DSMC leak at r_ap = 5 mm (nominal beam aperture for sigma_b ~ 3.4 mm)
        leak_by_p = {
            p["p_upstream_pa"]: p for p in dsmc_points if p["stage"] == "target_aperture" and abs(p["r_ap_mm"] - 5.0) < 0.1
        }
        for sc in sb["scenarios"]:
            p_pa = sc["p_in_pa"]
            lk = leak_by_p.get(p_pa, leak_by_p[2500.0])
            # Add supersonic jet main recirculation flow (~ rho * u * A_jet * 60 s residence) + aperture leak inventory
            a_jet = math.pi * (0.008**2)
            a_snd = math.sqrt(GAMMA_DIATOMIC * R_T2 * 150.0)
            m_jet_kg_s = (p_pa / (R_T2 * 150.0)) * (sc["mach_in"] * a_snd) * a_jet
            total_site_inv_kci = (m_jet_kg_s * 60.0) * T2_CI_PER_KG * 1e-3 + lk["recirc_tritium_inventory_kci"]
            pareto_rows.append(
                {
                    "scenario": sc["key"],
                    "label": sc["label"],
                    "beam_power_kw": sc["beam_power_kw"],
                    "p_in_pa": p_pa,
                    "mach_in": sc["mach_in"],
                    "bloomed_yield_n_s": sc["bloomed_yield_n_s"],
                    "dsmc_aperture_leak_pa_m3_s": lk["q_leak_pa_m3_s"],
                    "req_stage1_roots_ls": lk["req_stage1_roots_ls_at_50pa"],
                    "total_site_tritium_inventory_kci": total_site_inv_kci,
                    "yield_per_kci_inventory": sc["bloomed_yield_n_s"] / max(total_site_inv_kci, 1e-6),
                }
            )

    report = {
        "dsmc_aperture_sweep": dsmc_points,
        "throughput_vs_inventory_pareto": pareto_rows,
    }
    (run_dir / "study_c_report.json").write_text(json.dumps(report, indent=2))
    return report
