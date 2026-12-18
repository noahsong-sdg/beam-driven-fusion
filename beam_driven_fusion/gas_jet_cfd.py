"""Track 2: Industrial OpenFOAM 2-way coupled supersonic T2 gas-jet thermal blooming.

Runs native OpenFOAM (`rhoPimpleFoam` with `transonic yes` + built-in
`scalarSemiImplicitSource` volumetric beam heating zones on a 2D axisymmetric wedge
with an open non-reflecting pressure farfield) coupled iteratively via under-relaxed
Picard iteration to 3D Monte Carlo deuteron stopping (`beam_source.py`).

Quantifies:
1. Beam-induced gas rarefaction ("thermal blooming") & axial Bragg-peak shift
2. Exact 1D Rayleigh thermal-choking power limit (Q_choke) & T2 <-> 2T dissociation
   threshold (T_max < 2,500 K for constant-Cp ideal-gas validity)
3. Global mass-flow & total-enthalpy conservation error (%) at steady state
4. Local Knudsen number Kn(r,z) continuum-validity map across the supersonic jet
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .beam_source import BeamSpec, make_t2_gas_target, simulate_beam_target_mc
from .constants import GAMMA_DIATOMIC, MOLAR_MASS_T2, R_T2

# T2 molecular hard-sphere kinetic diameter [m] for mean-free-path / Knudsen calculation
D_T2_M = 2.92e-10
CP_T2 = (GAMMA_DIATOMIC / (GAMMA_DIATOMIC - 1.0)) * R_T2  # ~4824.3 J/(kg K)
MU_T2_REF = 1.15e-5  # Pa*s at ~200-300 K
PR_T2 = 0.70

# Constant-Cp ideal-gas T2 validity ceiling (< ~2% thermal dissociation of T2 <-> 2T)
T_DISSOCIATION_LIMIT_K = 2500.0
RAYLEIGH_SAFE_FRACTION = 0.70


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def compute_rayleigh_and_plenum_limits(
    p_exit_pa: float,
    t_in_k: float,
    mach_in: float,
    beam_core_r_m: float,
    radius_m: float,
) -> Dict[str, float]:
    """Compute exact isentropic stagnation plenum pressure and 1D Rayleigh choking limits.

    Explicitly distinguishes static nozzle-exit pressure (`p_exit_pa`) from upstream
    isentropic stagnation plenum pressure (`p0_plenum_pa`).
    """
    g = GAMMA_DIATOMIC
    a_in = math.sqrt(g * R_T2 * t_in_k)
    u_in = mach_in * a_in
    rho_in = p_exit_pa / (R_T2 * t_in_k)

    stag_factor = 1.0 + 0.5 * (g - 1.0) * (mach_in**2)
    t0_in_k = t_in_k * stag_factor
    p0_plenum_pa = p_exit_pa * (stag_factor ** (g / (g - 1.0)))

    # Exact 1D frictionless constant-area Rayleigh choking stagnation temperature:
    # T0* = T_in * (1 + gamma * M^2)^2 / (2 * (gamma + 1) * M^2)
    t0_choke_k = t_in_k * ((1.0 + g * (mach_in**2)) ** 2) / (2.0 * (g + 1.0) * (mach_in**2))
    delta_t0_choke_k = max(0.0, t0_choke_k - t0_in_k)

    area_core = math.pi * (beam_core_r_m**2)
    area_jet = math.pi * (radius_m**2)
    mdot_core_kg_s = rho_in * u_in * area_core
    mdot_jet_kg_s = rho_in * u_in * area_jet
    q_choke_core_w = mdot_core_kg_s * CP_T2 * delta_t0_choke_k
    q_choke_jet_w = mdot_jet_kg_s * CP_T2 * delta_t0_choke_k

    return {
        "p_exit_pa": float(p_exit_pa),
        "p0_plenum_pa": float(p0_plenum_pa),
        "t_in_k": float(t_in_k),
        "t0_in_k": float(t0_in_k),
        "t0_choke_k": float(t0_choke_k),
        "mach_in": float(mach_in),
        "u_in_m_s": float(u_in),
        "rho_in_kg_m3": float(rho_in),
        "mdot_core_kg_s": float(mdot_core_kg_s),
        "mdot_jet_kg_s": float(mdot_jet_kg_s),
        "q_choke_core_w": float(q_choke_core_w),
        "q_choke_core_kw": float(q_choke_core_w * 1e-3),
        "q_choke_jet_kw": float(q_choke_jet_w * 1e-3),
        "t_dissociation_limit_k": float(T_DISSOCIATION_LIMIT_K),
    }


def _create_supersonic_t2_case(
    case_dir: Path,
    p_in_pa: float = 8000.0,
    t_in_k: float = 150.0,
    mach_in: float = 3.0,
    length_m: float = 0.25,
    radius_m: float = 0.030,
    beam_core_r_m: float = 0.015,
    n_axial_zones: int = 10,
    zone_powers_w: Sequence[float] | None = None,
    zone_powers_2d_w: np.ndarray | Sequence[Sequence[float]] | None = None,
    r_zone_edges_m: Sequence[float] | None = None,
    end_time_s: float | None = None,
    min_flow_through_times: float = 7.5,
) -> Dict[str, Any]:
    """Generate a complete OpenFOAM 1912 axisymmetric wedge case for a free supersonic T2 jet.

    Uses a 3-radial-block axisymmetric 5-degree wedge with an open non-reflecting
    `waveTransmissive` + `inletOutlet` farfield at `r = radius_m` (no rigid duct wall),
    and radially + axially resolved `beamZone_{ir}_{iz}` heating zones so outer beam-halo
    power is deposited at its physical radius rather than dumped into the core.
    """
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    limits = compute_rayleigh_and_plenum_limits(
        p_exit_pa=p_in_pa,
        t_in_k=t_in_k,
        mach_in=mach_in,
        beam_core_r_m=beam_core_r_m,
        radius_m=radius_m,
    )
    u_in = limits["u_in_m_s"]
    rho_in = limits["rho_in_kg_m3"]

    tau_flow_s = length_m / max(u_in, 1.0)
    if end_time_s is None:
        end_time_eff = max(1.0e-3, min_flow_through_times * tau_flow_s)
    else:
        end_time_eff = max(float(end_time_s), min_flow_through_times * tau_flow_s)

    # 2D axisymmetric 5-degree wedge (+/- 2.5 deg around z axis; radial axis = x, wedge thickness = y)
    wedge_deg = 5.0
    half_ang = math.radians(0.5 * wedge_deg)
    cos_a = math.cos(half_ang)
    sin_a = math.sin(half_ang)

    # Three radial blocks aligned with radial heating zones:
    #   Block 0: [r0, r_inner]      (inner half of beam core)
    #   Block 1: [r_inner, r_core]  (outer half of beam core)
    #   Block 2: [r_core, radius_m] (outer free-jet buffer / halo zone out to open farfield)
    r0 = 2.0e-4
    r_inner = 0.5 * beam_core_r_m
    r_core = beam_core_r_m
    r_outer = max(radius_m, 1.5 * beam_core_r_m)
    nx_0, nx_1, nx_2 = 8, 8, 12
    nz = 60  # divisible by n_axial_zones=10 (6 cells/zone)

    if r_zone_edges_m is None:
        r_edges = np.array([0.0, r_inner, r_core, r_outer], dtype=np.float64)
    else:
        r_edges = np.asarray(r_zone_edges_m, dtype=np.float64)
    z_edges = np.linspace(0.0, length_m, n_axial_zones + 1)

    def v(r: float, sgn: int, z: float) -> str:
        return f"({r * cos_a:.8e} {sgn * r * sin_a:.8e} {z:.8e})"

    # Vertices:
    # z=0 plane:
    #   0:(r0,-), 1:(r_inner,-), 2:(r_core,-), 3:(r_outer,-)
    #   4:(r0,+), 5:(r_inner,+), 6:(r_core,+), 7:(r_outer,+)
    # z=L plane:
    #   8:(r0,-), 9:(r_inner,-), 10:(r_core,-), 11:(r_outer,-)
    #  12:(r0,+), 13:(r_inner,+), 14:(r_core,+), 15:(r_outer,+)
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
    {v(r0, -1, 0.0)}
    {v(r_inner, -1, 0.0)}
    {v(r_core, -1, 0.0)}
    {v(r_outer, -1, 0.0)}
    {v(r0, +1, 0.0)}
    {v(r_inner, +1, 0.0)}
    {v(r_core, +1, 0.0)}
    {v(r_outer, +1, 0.0)}
    {v(r0, -1, length_m)}
    {v(r_inner, -1, length_m)}
    {v(r_core, -1, length_m)}
    {v(r_outer, -1, length_m)}
    {v(r0, +1, length_m)}
    {v(r_inner, +1, length_m)}
    {v(r_core, +1, length_m)}
    {v(r_outer, +1, length_m)}
);

blocks
(
    hex (0 1 5 4 8 9 13 12) ({nx_0} 1 {nz}) simpleGrading (1 1 1)
    hex (1 2 6 5 9 10 14 13) ({nx_1} 1 {nz}) simpleGrading (1 1 1)
    hex (2 3 7 6 10 11 15 14) ({nx_2} 1 {nz}) simpleGrading (1.5 1 1)
);

edges ();

boundary
(
    inlet
    {{
        type patch;
        faces
        (
            (0 4 5 1)
            (1 5 6 2)
            (2 6 7 3)
        );
    }}
    outlet
    {{
        type patch;
        faces
        (
            (8 9 13 12)
            (9 10 14 13)
            (10 11 15 14)
        );
    }}
    farfield
    {{
        type patch;
        faces
        (
            (3 7 15 11)
        );
    }}
    axis
    {{
        type symmetryPlane;
        faces
        (
            (0 8 12 4)
        );
    }}
    front
    {{
        type wedge;
        faces
        (
            (4 12 13 5)
            (5 13 14 6)
            (6 14 15 7)
        );
    }}
    back
    {{
        type wedge;
        faces
        (
            (0 1 9 8)
            (1 2 10 9)
            (2 3 11 10)
        );
    }}
);
"""
    _write_text(case_dir / "system" / "blockMeshDict", block_mesh)

    # Normalize power array to 2D shape (nr_zones, n_axial_zones)
    if zone_powers_2d_w is not None:
        p2d = np.asarray(zone_powers_2d_w, dtype=np.float64)
        nr_zones = p2d.shape[0]
    elif zone_powers_w is not None:
        # Backward-compatible 1D axial powers applied strictly inside [0, beam_core_r_m]
        p1d = np.asarray(zone_powers_w, dtype=np.float64)
        r_edges = np.array([0.0, beam_core_r_m], dtype=np.float64)
        p2d = p1d[None, :]
        nr_zones = 1
    else:
        p2d = np.zeros((len(r_edges) - 1, n_axial_zones), dtype=np.float64)
        nr_zones = p2d.shape[0]

    # Build topoSetDict and fvOptions for every active (ir, iz) cellZone
    wedge_frac = wedge_deg / 360.0
    topo_actions: List[str] = []
    fv_entries: List[str] = []
    total_injected_w = 0.0

    for ir in range(nr_zones):
        x_lo = -1.0e-3 if ir == 0 else float(r_edges[ir]) * cos_a
        x_hi = float(r_edges[ir + 1]) * cos_a + (1.0e-3 if ir == nr_zones - 1 and r_edges[ir + 1] >= r_outer - 1e-9 else 0.0)
        for iz in range(n_axial_zones):
            p_full_w = float(p2d[ir, iz])
            z0, z1 = float(z_edges[iz]), float(z_edges[iz + 1])
            zname = f"beamZone_{ir}_{iz}"
            topo_actions.append(
                f"""    {{
        name    {zname};
        type    cellSet;
        action  new;
        source  boxToCell;
        sourceInfo
        {{
            box ({x_lo:.8f} -1.0 {z0:.8f}) ({x_hi:.8f} 1.0 {z1:.8f});
        }}
    }}
    {{
        name    {zname};
        type    cellZoneSet;
        action  new;
        source  setToCellZone;
        sourceInfo
        {{
            set {zname};
        }}
    }}"""
            )
            if p_full_w > 1.0e-3:
                total_injected_w += p_full_w
                p_wedge_w = p_full_w * wedge_frac
                fv_entries.append(
                    f"""beamHeat_{ir}_{iz}
{{
    type            scalarSemiImplicitSource;
    active          true;
    scalarSemiImplicitSourceCoeffs
    {{
        selectionMode   cellZone;
        cellZone        {zname};
        volumeMode      absolute;
        injectionRateSuSp
        {{
            e           ({p_wedge_w:.8e} 0);
        }}
    }}
}}"""
                )

    topo_dict = (
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      topoSetDict;
}
actions
(
"""
        + "\n".join(topo_actions)
        + "\n);\n"
    )
    _write_text(case_dir / "system" / "topoSetDict", topo_dict)

    fv_options = (
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvOptions;
}
"""
        + "\n".join(fv_entries)
        + "\n"
    )
    _write_text(case_dir / "constant" / "fvOptions", fv_options)

    # Thermophysical properties for molecular T2 (molWeight = 6.0321 g/mol, Cp = 4824.3 J/(kg K))
    thermo = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      thermophysicalProperties;
}}
thermoType
{{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}}
mixture
{{
    specie
    {{
        molWeight       {MOLAR_MASS_T2 * 1e3:.4f};
    }}
    thermodynamics
    {{
        Cp              {CP_T2:.2f};
        Hf              0;
    }}
    transport
    {{
        mu              {MU_T2_REF:.6e};
        Pr              {PR_T2:.3f};
    }}
}}
"""
    _write_text(case_dir / "constant" / "thermophysicalProperties", thermo)

    turb = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}
simulationType laminar;
"""
    _write_text(case_dir / "constant" / "turbulenceProperties", turb)

    # Initial & boundary fields:
    # - inlet: supersonic nozzle-exit state (p_exit, T_in, U_in)
    # - outlet: supersonic characteristic outflow (zeroGradient)
    # - farfield: open non-reflecting pressure boundary (waveTransmissive -> p_exit ambient)
    #             + inletOutlet for U and T so heated gas and acoustic waves expand freely!
    p_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}}
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform {p_in_pa:.4f};
boundaryField
{{
    inlet   {{ type fixedValue; value uniform {p_in_pa:.4f}; }}
    outlet  {{ type zeroGradient; }}
    farfield
    {{
        type        waveTransmissive;
        field       p;
        phi         phi;
        rho         rho;
        psi         thermo:psi;
        gamma       {GAMMA_DIATOMIC:.4f};
        fieldInf    {p_in_pa:.4f};
        lInf        0.05;
        value       uniform {p_in_pa:.4f};
    }}
    axis    {{ type symmetryPlane; }}
    front   {{ type wedge; }}
    back    {{ type wedge; }}
}}
"""
    t_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      T;
}}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {t_in_k:.4f};
boundaryField
{{
    inlet   {{ type fixedValue; value uniform {t_in_k:.4f}; }}
    outlet  {{ type zeroGradient; }}
    farfield
    {{
        type        inletOutlet;
        inletValue  uniform {t_in_k:.4f};
        value       uniform {t_in_k:.4f};
    }}
    axis    {{ type symmetryPlane; }}
    front   {{ type wedge; }}
    back    {{ type wedge; }}
}}
"""
    u_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 {u_in:.4f});
boundaryField
{{
    inlet   {{ type fixedValue; value uniform (0 0 {u_in:.4f}); }}
    outlet  {{ type zeroGradient; }}
    farfield
    {{
        type        inletOutlet;
        inletValue  uniform (0 0 {u_in:.4f});
        value       uniform (0 0 {u_in:.4f});
    }}
    axis    {{ type symmetryPlane; }}
    front   {{ type wedge; }}
    back    {{ type wedge; }}
}}
"""
    _write_text(case_dir / "0" / "p", p_field)
    _write_text(case_dir / "0" / "T", t_field)
    _write_text(case_dir / "0" / "U", u_field)

    control_dict = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}
application     rhoPimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time_eff:.6e};
deltaT          2.0e-7;
writeControl    adjustableRunTime;
writeInterval   {end_time_eff:.6e};
purgeWrite      2;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
adjustTimeStep  yes;
maxCo           0.55;
maxDeltaT       5.0e-6;
"""
    _write_text(case_dir / "system" / "controlDict", control_dict)

    fv_schemes = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      Gauss limitedLinearV 1;
    div(phi,e)      Gauss limitedLinear 1;
    div(phi,K)      Gauss limitedLinear 1;
    div(phid,p)     Gauss upwind;
    div(phiv,p)     Gauss upwind;
    div(phi,Ekp)    Gauss limitedLinear 1;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
"""
    _write_text(case_dir / "system" / "fvSchemes", fv_schemes)

    fv_solution = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}
solvers
{
    "rho.*"
    {
        solver          diagonal;
    }
    "p.*"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-8;
        relTol          0.005;
    }
    "(U|e|h).*"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-8;
        relTol          0.005;
    }
}
PIMPLE
{
    transonic           yes;
    nOuterCorrectors    2;
    nCorrectors         2;
    nNonOrthogonalCorrectors 0;
}
relaxationFactors
{
    fields { ".*" 1.0; }
    equations { ".*" 1.0; }
}
"""
    _write_text(case_dir / "system" / "fvSolution", fv_solution)

    return {
        **limits,
        "p_in_pa": p_in_pa,
        "end_time_s": end_time_eff,
        "flow_through_times": end_time_eff / max(tau_flow_s, 1e-12),
        "total_injected_w": total_injected_w,
        "r_edges_m": r_edges.tolist(),
        "z_edges_m": z_edges.tolist(),
    }


def _parse_openfoam_scalar_field(path: Path) -> np.ndarray:
    """Parse ASCII OpenFOAM internalField (uniform or nonuniform List<scalar>)."""
    txt = path.read_text()
    m_uni = re.search(r"internalField\s+uniform\s+([0-9eE.+-]+)\s*;", txt)
    if m_uni:
        return np.array([float(m_uni.group(1))], dtype=np.float64)
    m_non = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;", txt, re.S)
    if not m_non:
        raise RuntimeError(f"Could not parse scalar field {path}")
    vals = np.fromstring(m_non.group(2), sep="\n", dtype=np.float64)
    return vals


def _parse_openfoam_vector_field(path: Path) -> np.ndarray:
    """Parse ASCII OpenFOAM internalField List<vector> -> shape (N, 3)."""
    txt = path.read_text()
    m_uni = re.search(r"internalField\s+uniform\s+\(([^)]+)\)\s*;", txt)
    if m_uni:
        vec = np.fromstring(m_uni.group(1), sep=" ", dtype=np.float64)
        return vec[None, :]
    m_non = re.search(r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;", txt, re.S)
    if not m_non:
        raise RuntimeError(f"Could not parse vector field {path}")
    raw = m_non.group(2).replace("(", " ").replace(")", " ")
    vals = np.fromstring(raw, sep=" ", dtype=np.float64)
    return vals.reshape(-1, 3)


def _parse_openfoam_boundary(case_dir: Path) -> Dict[str, Tuple[int, int]]:
    """Parse constant/polyMesh/boundary -> {patch_name: (startFace, nFaces)}."""
    txt = (case_dir / "constant" / "polyMesh" / "boundary").read_text()
    patches: Dict[str, Tuple[int, int]] = {}
    for m in re.finditer(r"([A-Za-z0-9_.-]+)\s*\{([^{}]*)\}", txt, re.S):
        name, body = m.group(1), m.group(2)
        m_n = re.search(r"\bnFaces\s+(\d+)\s*;", body)
        m_s = re.search(r"\bstartFace\s+(\d+)\s*;", body)
        if m_n and m_s:
            patches[name] = (int(m_s.group(1)), int(m_n.group(1)))
    return patches


def _parse_openfoam_owner(case_dir: Path) -> np.ndarray:
    """Parse constant/polyMesh/owner face-owner cell indices."""
    txt = (case_dir / "constant" / "polyMesh" / "owner").read_text()
    m = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", txt, re.S)
    if not m:
        raise RuntimeError(f"Cannot parse polyMesh/owner in {case_dir}")
    return np.fromstring(m.group(2), sep="\n", dtype=np.int64)


def _extract_patch_block(txt: str, patch_name: str) -> str | None:
    bf_idx = txt.find("boundaryField")
    if bf_idx < 0:
        return None
    sub = txt[bf_idx:]
    m = re.search(rf"\b{re.escape(patch_name)}\s*\{{([^{{}}]*)\}}", sub, re.S)
    return m.group(1) if m else None


def _parse_openfoam_patch_scalar(
    path: Path,
    patch_name: str,
    n_faces: int,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Parse scalar patch values from boundaryField (supports uniform, nonuniform, or zeroGradient fallback)."""
    block = _extract_patch_block(path.read_text(), patch_name)
    if block is not None:
        m_non = re.search(r"\bvalue\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;", block, re.S)
        if m_non:
            return np.fromstring(m_non.group(2), sep="\n", dtype=np.float64)
        m_uni = re.search(r"\bvalue\s+uniform\s+([0-9eE.+-]+)\s*;", block)
        if m_uni:
            return np.full(n_faces, float(m_uni.group(1)), dtype=np.float64)
    if fallback is not None:
        return np.asarray(fallback, dtype=np.float64)
    return np.zeros(n_faces, dtype=np.float64)


def _parse_openfoam_patch_vector(
    path: Path,
    patch_name: str,
    n_faces: int,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Parse vector patch values from boundaryField -> shape (n_faces, 3)."""
    block = _extract_patch_block(path.read_text(), patch_name)
    if block is not None:
        m_non = re.search(r"\bvalue\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;", block, re.S)
        if m_non:
            raw = m_non.group(2).replace("(", " ").replace(")", " ")
            return np.fromstring(raw, sep=" ", dtype=np.float64).reshape(-1, 3)
        m_uni = re.search(r"\bvalue\s+uniform\s+\(([^)]+)\)\s*;", block)
        if m_uni:
            vec = np.fromstring(m_uni.group(1), sep=" ", dtype=np.float64)
            return np.broadcast_to(vec, (n_faces, 3)).copy()
    if fallback is not None:
        return np.asarray(fallback, dtype=np.float64)
    return np.zeros((n_faces, 3), dtype=np.float64)


def _compute_openfoam_conservation(
    case_dir: Path,
    tdir: Path,
    fields: Dict[str, np.ndarray],
    q_dep_full_w: float,
    wedge_deg: float = 5.0,
) -> Dict[str, float]:
    """Compute exact global mass-flow and total-enthalpy conservation from OpenFOAM boundary fluxes."""
    patches = _parse_openfoam_boundary(case_dir)
    owner = _parse_openfoam_owner(case_dir)
    scale_full = 360.0 / wedge_deg

    phi_path = tdir / "phi"
    t_path = tdir / "T"
    u_path = tdir / "U"

    mdot_by_patch: Dict[str, float] = {}
    hdot_by_patch: Dict[str, float] = {}

    for pname in ("inlet", "outlet", "farfield"):
        if pname not in patches:
            continue
        start, n_f = patches[pname]
        own = owner[start : start + n_f]
        phi_p = _parse_openfoam_patch_scalar(phi_path, pname, n_f)
        t_p = _parse_openfoam_patch_scalar(t_path, pname, n_f, fallback=fields["T"][own])
        u_p = _parse_openfoam_patch_vector(u_path, pname, n_f, fallback=fields["U"][own])
        h0_p = CP_T2 * t_p + 0.5 * np.sum(u_p * u_p, axis=1)
        mdot_by_patch[pname] = float(np.sum(phi_p)) * scale_full
        hdot_by_patch[pname] = float(np.sum(phi_p * h0_p)) * scale_full

    # OpenFOAM outward normal convention: inlet flux is negative, exit fluxes are positive
    mdot_in = -mdot_by_patch.get("inlet", 0.0)
    mdot_outlet = mdot_by_patch.get("outlet", 0.0)
    mdot_farfield = mdot_by_patch.get("farfield", 0.0)
    mdot_out_total = mdot_outlet + mdot_farfield
    mass_err_pct = 100.0 * abs(mdot_out_total - mdot_in) / max(abs(mdot_in), 1e-30)

    hdot_in = -hdot_by_patch.get("inlet", 0.0)
    hdot_out_total = hdot_by_patch.get("outlet", 0.0) + hdot_by_patch.get("farfield", 0.0)
    delta_h_w = hdot_out_total - hdot_in
    if q_dep_full_w > 1.0:
        energy_err_pct = 100.0 * abs(delta_h_w - q_dep_full_w) / q_dep_full_w
    else:
        energy_err_pct = 100.0 * abs(delta_h_w) / max(abs(hdot_in), 1e-30)

    return {
        "mdot_in_kg_s": float(mdot_in),
        "mdot_outlet_kg_s": float(mdot_outlet),
        "mdot_farfield_kg_s": float(mdot_farfield),
        "mdot_out_total_kg_s": float(mdot_out_total),
        "mass_conservation_error_pct": float(mass_err_pct),
        "hdot_in_w": float(hdot_in),
        "hdot_out_total_w": float(hdot_out_total),
        "delta_total_enthalpy_w": float(delta_h_w),
        "q_injected_w": float(q_dep_full_w),
        "energy_balance_error_pct": float(energy_err_pct),
    }


def _latest_time_dir(case_dir: Path) -> Path:
    times = []
    for child in case_dir.iterdir():
        if child.is_dir():
            try:
                t = float(child.name)
                if t > 0:
                    times.append((t, child))
            except ValueError:
                pass
    if not times:
        raise RuntimeError(f"No OpenFOAM time directories found in {case_dir}")
    times.sort(key=lambda x: x[0])
    return times[-1][1]


def _read_openfoam_cell_centres(case_dir: Path) -> np.ndarray:
    """Compute exact cell centers directly from ASCII constant/polyMesh/{points,faces,owner,neighbour}."""
    pm = case_dir / "constant" / "polyMesh"

    # Parse points: N ( (x y z) ... )
    pt_txt = (pm / "points").read_text()
    m_pt = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", pt_txt, re.S)
    if not m_pt:
        raise RuntimeError(f"Cannot parse polyMesh/points in {case_dir}")
    n_pts = int(m_pt.group(1))
    pts = np.fromstring(m_pt.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64).reshape(n_pts, 3)

    # Parse faces: N ( k(i0 i1 ...) ... )
    fa_txt = (pm / "faces").read_text()
    m_fa = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", fa_txt, re.S)
    if not m_fa:
        raise RuntimeError(f"Cannot parse polyMesh/faces in {case_dir}")
    face_matches = re.findall(r"\d+\(([^)]+)\)", m_fa.group(2))
    face_centres = np.empty((len(face_matches), 3), dtype=np.float64)
    for idx, f_str in enumerate(face_matches):
        v_ids = np.fromstring(f_str, sep=" ", dtype=np.int64)
        face_centres[idx] = np.mean(pts[v_ids], axis=0)

    def _parse_int_list(path: Path) -> np.ndarray:
        txt = path.read_text()
        m = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", txt, re.S)
        if not m:
            raise RuntimeError(f"Cannot parse {path}")
        return np.fromstring(m.group(2), sep="\n", dtype=np.int64)

    owner = _parse_int_list(pm / "owner")
    neighbour = _parse_int_list(pm / "neighbour")
    n_cells = int(max(owner.max(), neighbour.max() if neighbour.size else 0)) + 1

    cc_sum = np.zeros((n_cells, 3), dtype=np.float64)
    cc_cnt = np.zeros(n_cells, dtype=np.float64)
    np.add.at(cc_sum, owner, face_centres[: len(owner)])
    np.add.at(cc_cnt, owner, 1.0)
    if neighbour.size:
        np.add.at(cc_sum, neighbour, face_centres[: len(neighbour)])
        np.add.at(cc_cnt, neighbour, 1.0)
    return cc_sum / np.maximum(cc_cnt[:, None], 1.0)


def _run_openfoam_case(case_dir: Path, q_dep_full_w: float = 0.0) -> Dict[str, Any]:
    """Execute blockMesh + topoSet + rhoPimpleFoam inside the CFD container."""
    for cmd in (
        ["blockMesh", "-case", str(case_dir)],
        ["topoSet", "-case", str(case_dir)],
        ["rhoPimpleFoam", "-case", str(case_dir)],
    ):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"OpenFOAM command failed: {' '.join(cmd)}\n{res.stderr}\n{res.stdout[-800:]}")

    tdir = _latest_time_dir(case_dir)
    cc = _read_openfoam_cell_centres(case_dir)
    p = _parse_openfoam_scalar_field(tdir / "p")
    temp = _parse_openfoam_scalar_field(tdir / "T")
    rho = _parse_openfoam_scalar_field(tdir / "rho")
    vel = _parse_openfoam_vector_field(tdir / "U")

    # Broadcast uniform fields if needed
    n = len(cc)
    if len(p) == 1:
        p = np.full(n, p[0])
    if len(temp) == 1:
        temp = np.full(n, temp[0])
    if len(rho) == 1:
        rho = np.full(n, rho[0])
    if len(vel) == 1:
        vel = np.broadcast_to(vel, (n, 3)).copy()

    out: Dict[str, Any] = {"C": cc, "p": p, "T": temp, "rho": rho, "U": vel}
    out["conservation"] = _compute_openfoam_conservation(case_dir, tdir, out, q_dep_full_w=q_dep_full_w)
    return out


def _mc_zone_powers_2d(
    mc_res,
    r_edges: np.ndarray,
    z_edges: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Compute exact 2D (nr, nz) deposited zone powers [W] without dumping outer halo into core.

    Returns (powers_2d_w, capture_fraction_of_deposited_power).
    """
    dr_area = math.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    dz_len = z_edges[1:] - z_edges[:-1]
    vol = np.outer(dr_area, dz_len)
    p2d = np.maximum(0.0, mc_res.q_vol_w_m3 * vol)
    total_grid_w = float(np.sum(p2d))
    cap_frac = total_grid_w / max(float(mc_res.deposited_power_w), 1e-12)
    return p2d, cap_frac


def run_supersonic_gas_jet_blooming(
    run_dir: Path,
    beam_powers_kw: Tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0),
    beam_energy_kev: float = 300.0,
    p_in_pa: float = 8000.0,
    t_in_k: float = 150.0,
    mach_in: float = 3.0,
    length_m: float = 0.25,
    radius_m: float = 0.030,
    beam_core_r_m: float = 0.015,
    n_axial_zones: int = 10,
    max_picard_iters: int = 6,
    relax_omega: float = 0.55,
    picard_tol: float = 0.015,
) -> Dict[str, Any]:
    """Run 2-way coupled OpenFOAM supersonic T2 gas-jet thermal blooming power sweep.

    Operates inside the physically valid unchoked (Q_dep < 0.7 * Q_choke) and
    sub-dissociation (T_max < 2,500 K) constant-Cp supersonic regime.
    Must be executed inside `beam-fusion-cfd:latest` (via `./run_cfd.sh`).
    """
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    limits = compute_rayleigh_and_plenum_limits(
        p_exit_pa=p_in_pa,
        t_in_k=t_in_k,
        mach_in=mach_in,
        beam_core_r_m=beam_core_r_m,
        radius_m=radius_m,
    )
    rho_nom = limits["rho_in_kg_m3"]
    z_edges = np.linspace(0.0, length_m, n_axial_zones + 1)
    r_edges = np.array([0.0, 0.5 * beam_core_r_m, beam_core_r_m, radius_m], dtype=np.float64)

    # Helper to build 2D density-scale interpolator rho(r,z) / rho_nom from OpenFOAM cell centers
    def _make_density_fn(fields: Dict[str, Any]):
        cc = fields["C"]
        r_cc = np.hypot(cc[:, 0], cc[:, 1])
        z_cc = cc[:, 2]
        rho_cc = fields["rho"]

        r_grid = np.linspace(0.0, radius_m, 20)
        z_grid = np.linspace(0.0, length_m, 40)
        rho_table = np.full((len(r_grid) - 1, len(z_grid) - 1), rho_nom, dtype=np.float64)
        for ir in range(len(r_grid) - 1):
            rm = (r_cc >= r_grid[ir]) & (r_cc < r_grid[ir + 1] + 1e-9)
            for iz in range(len(z_grid) - 1):
                zm = rm & (z_cc >= z_grid[iz]) & (z_cc < z_grid[iz + 1] + 1e-9)
                if np.any(zm):
                    rho_table[ir, iz] = float(np.mean(rho_cc[zm]))

        def _scale(r_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
            ir = np.clip(np.searchsorted(r_grid, r_arr) - 1, 0, rho_table.shape[0] - 1)
            iz = np.clip(np.searchsorted(z_grid, z_arr) - 1, 0, rho_table.shape[1] - 1)
            return rho_table[ir, iz] / rho_nom

        return _scale, r_grid, z_grid, rho_table

    # 1. Cold baseline (0 kW)
    cold_dir = run_dir / "case_0kW"
    cold_meta = _create_supersonic_t2_case(
        cold_dir,
        p_in_pa=p_in_pa,
        t_in_k=t_in_k,
        mach_in=mach_in,
        length_m=length_m,
        radius_m=radius_m,
        beam_core_r_m=beam_core_r_m,
        n_axial_zones=n_axial_zones,
        zone_powers_2d_w=np.zeros((len(r_edges) - 1, n_axial_zones), dtype=np.float64),
        r_zone_edges_m=r_edges,
    )
    cold_fields = _run_openfoam_case(cold_dir, q_dep_full_w=0.0)
    cold_scale_fn, _, _, _ = _make_density_fn(cold_fields)

    def _summarize_cfd(fields: Dict[str, Any], q_dep_w: float, flow_through_times: float) -> Dict[str, Any]:
        cc = fields["C"]
        r_cc = np.hypot(cc[:, 0], cc[:, 1])
        z_cc = cc[:, 2]
        rho = fields["rho"]
        temp = fields["T"]
        vel = fields["U"]
        speed = np.linalg.norm(vel, axis=1)
        a_loc = np.sqrt(GAMMA_DIATOMIC * R_T2 * np.maximum(temp, 1.0))
        mach = speed / np.maximum(a_loc, 1e-6)

        # Knudsen number Kn = lambda / D_jet where lambda = 1 / (sqrt(2)*pi*d^2*n_T2)
        n_t2 = rho / (MOLAR_MASS_T2 / 6.02214076e23)
        mfp = 1.0 / (math.sqrt(2.0) * math.pi * (D_T2_M**2) * np.maximum(n_t2, 1.0))
        d_jet = 2.0 * beam_core_r_m
        kn = mfp / d_jet

        core = r_cc <= beam_core_r_m
        z_prof_edges = np.linspace(0.0, length_m, 21)
        z_prof_mid = 0.5 * (z_prof_edges[:-1] + z_prof_edges[1:])
        rho_ax, t_ax, mach_ax, kn_ax = [], [], [], []
        for k in range(20):
            m = core & (z_cc >= z_prof_edges[k]) & (z_cc < z_prof_edges[k + 1] + 1e-9)
            if np.any(m):
                rho_ax.append(float(np.mean(rho[m])))
                t_ax.append(float(np.mean(temp[m])))
                mach_ax.append(float(np.mean(mach[m])))
                kn_ax.append(float(np.mean(kn[m])))
            else:
                rho_ax.append(rho_nom)
                t_ax.append(t_in_k)
                mach_ax.append(mach_in)
                kn_ax.append(0.0)

        max_temp_k = float(np.max(temp[core]))
        min_mach = float(np.min(mach[core]))
        q_ratio = q_dep_w / max(limits["q_choke_core_w"], 1e-12)
        rayleigh_ok = bool((q_ratio < RAYLEIGH_SAFE_FRACTION) and (min_mach > 1.0))
        dissoc_ok = bool(max_temp_k < T_DISSOCIATION_LIMIT_K)
        cons = fields["conservation"]

        return {
            "core_min_rho_ratio": float(np.min(rho[core]) / rho_nom),
            "core_mean_rho_ratio": float(np.mean(rho[core]) / rho_nom),
            "core_max_temp_k": max_temp_k,
            "core_min_mach": min_mach,
            "core_max_kn": float(np.max(kn[core])),
            "continuum_valid_fraction_kn_lt_0_05": float(np.mean(kn[core] < 0.05)),
            "q_choke_core_kw": limits["q_choke_core_kw"],
            "q_dep_over_q_choke": float(q_ratio),
            "rayleigh_unchoked_valid": rayleigh_ok,
            "dissociation_valid": dissoc_ok,
            "constant_cp_model_valid": bool(rayleigh_ok and dissoc_ok),
            "flow_through_times": float(flow_through_times),
            "mass_conservation_error_pct": cons["mass_conservation_error_pct"],
            "energy_balance_error_pct": cons["energy_balance_error_pct"],
            "conservation": cons,
            "z_m": z_prof_mid.tolist(),
            "rho_core_kg_m3": rho_ax,
            "temp_core_k": t_ax,
            "mach_core": mach_ax,
            "kn_core": kn_ax,
        }

    sweep_results: List[Dict[str, Any]] = []
    cold_summary = _summarize_cfd(cold_fields, q_dep_w=0.0, flow_through_times=cold_meta["flow_through_times"])

    for idx_p, p_kw in enumerate(beam_powers_kw):
        if p_kw <= 0.0:
            sweep_results.append(
                {
                    "beam_power_kw": 0.0,
                    "beam_current_ma": 0.0,
                    "picard_iterations": 0,
                    "final_residual": 0.0,
                    "one_way_yield_n_s": 0.0,
                    "two_way_yield_n_s": 0.0,
                    "yield_blooming_drop_pct": 0.0,
                    "one_way_range_cm": 0.0,
                    "two_way_range_cm": 0.0,
                    "deposited_power_kw": 0.0,
                    "zone_power_capture_fraction": 1.0,
                    "burnthrough_fraction": 0.0,
                    "dissociation_valid": True,
                    "rayleigh_unchoked_valid": True,
                    "cfd": cold_summary,
                }
            )
            continue

        current_ma = (p_kw * 1e3) / beam_energy_kev  # mA = W / keV
        beam = BeamSpec(
            energy_kev=beam_energy_kev,
            current_ma=current_ma,
            sigma_x_m=beam_core_r_m * 0.40,
            sigma_y_m=beam_core_r_m * 0.40,
            divergence_rad=0.004,
        )

        # Distinct deterministic seeds per power point; CRN inside Picard loop for smooth convergence
        seed_one_way = 3000 + 20 * idx_p + 1
        seed_picard = 3000 + 20 * idx_p + 2

        # 1-way (frozen cold density) reference
        t_cold = make_t2_gas_target(p_in_pa, t_in_k, length_m=length_m, density_scale_fn=cold_scale_fn)
        mc_one_way = simulate_beam_target_mc(
            beam,
            t_cold,
            n_ions=6_000,
            n_neutrons_export=2_000,
            seed=seed_one_way,
            r_edges_m=r_edges,
            z_edges_m=z_edges,
        )

        q_cur, cap_frac = _mc_zone_powers_2d(mc_one_way, r_edges, z_edges)
        residual = 1.0
        n_iters = 0
        fields = cold_fields
        mc_coupled = mc_one_way
        last_meta = cold_meta

        # 2-way under-relaxed Picard loop: 2D MC heating -> OpenFOAM rho(r,z) -> MC heating
        for it in range(1, max_picard_iters + 1):
            n_iters = it
            cdir = run_dir / f"case_{int(round(p_kw))}kW_it{it}"
            last_meta = _create_supersonic_t2_case(
                cdir,
                p_in_pa=p_in_pa,
                t_in_k=t_in_k,
                mach_in=mach_in,
                length_m=length_m,
                radius_m=radius_m,
                beam_core_r_m=beam_core_r_m,
                n_axial_zones=n_axial_zones,
                zone_powers_2d_w=q_cur,
                r_zone_edges_m=r_edges,
            )
            fields = _run_openfoam_case(cdir, q_dep_full_w=float(last_meta["total_injected_w"]))
            scale_fn, _, _, _ = _make_density_fn(fields)
            t_hot = make_t2_gas_target(p_in_pa, t_in_k, length_m=length_m, density_scale_fn=scale_fn)
            mc_coupled = simulate_beam_target_mc(
                beam,
                t_hot,
                n_ions=6_000,
                n_neutrons_export=2_000,
                seed=seed_picard,
                r_edges_m=r_edges,
                z_edges_m=z_edges,
            )
            q_new, cap_frac = _mc_zone_powers_2d(mc_coupled, r_edges, z_edges)
            residual = float(
                np.linalg.norm(q_new - q_cur) / max(float(np.linalg.norm(q_new)), 1e-12)
            )
            q_cur = (1.0 - relax_omega) * q_cur + relax_omega * q_new
            if it < max_picard_iters and residual >= picard_tol:
                shutil.rmtree(cdir, ignore_errors=True)
            if residual < picard_tol:
                break

        burnthrough = max(0.0, 1.0 - mc_coupled.deposited_power_w / max(mc_coupled.beam_power_w, 1e-12))
        y_drop_pct = 100.0 * (mc_coupled.total_yield_n_s - mc_one_way.total_yield_n_s) / max(
            mc_one_way.total_yield_n_s, 1e-30
        )
        cfd_sum = _summarize_cfd(
            fields,
            q_dep_w=float(last_meta["total_injected_w"]),
            flow_through_times=float(last_meta["flow_through_times"]),
        )

        sweep_results.append(
            {
                "beam_power_kw": p_kw,
                "beam_current_ma": current_ma,
                "picard_iterations": n_iters,
                "final_residual": residual,
                "one_way_yield_n_s": mc_one_way.total_yield_n_s,
                "two_way_yield_n_s": mc_coupled.total_yield_n_s,
                "yield_blooming_drop_pct": y_drop_pct,
                "one_way_range_cm": mc_one_way.mean_range_m * 100.0,
                "two_way_range_cm": mc_coupled.mean_range_m * 100.0,
                "deposited_power_kw": mc_coupled.deposited_power_w * 1e-3,
                "zone_power_capture_fraction": float(cap_frac),
                "burnthrough_fraction": burnthrough,
                "dissociation_valid": cfd_sum["dissociation_valid"],
                "rayleigh_unchoked_valid": cfd_sum["rayleigh_unchoked_valid"],
                "zone_powers_kw": (np.sum(q_cur, axis=0) * 1e-3).tolist(),
                "zone_powers_2d_kw": (q_cur * 1e-3).tolist(),
                "cfd": cfd_sum,
            }
        )

    report = {
        "inlet_specs": {
            "p_exit_pa": p_in_pa,
            "p_in_pa": p_in_pa,  # alias for static nozzle-exit pressure
            "p0_plenum_pa": limits["p0_plenum_pa"],
            "t_in_k": t_in_k,
            "t0_in_k": limits["t0_in_k"],
            "t0_choke_k": limits["t0_choke_k"],
            "mach_in": mach_in,
            "u_in_m_s": limits["u_in_m_s"],
            "rho_in_kg_m3": rho_nom,
            "mdot_core_kg_s": limits["mdot_core_kg_s"],
            "mdot_jet_kg_s": limits["mdot_jet_kg_s"],
            "q_choke_core_kw": limits["q_choke_core_kw"],
            "q_choke_jet_kw": limits["q_choke_jet_kw"],
            "t_dissociation_limit_k": T_DISSOCIATION_LIMIT_K,
            "beam_energy_kev": beam_energy_kev,
            "length_m": length_m,
            "jet_radius_m": radius_m,
            "beam_core_r_m": beam_core_r_m,
            "relax_omega": relax_omega,
            "outer_boundary": "open_farfield_waveTransmissive_inletOutlet",
        },
        "power_sweep": sweep_results,
    }
    (run_dir / "gas_jet_blooming_report.json").write_text(json.dumps(report, indent=2))
    return report
