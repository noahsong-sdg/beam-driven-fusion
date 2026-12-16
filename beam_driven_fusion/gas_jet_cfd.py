"""Track 2: Industrial OpenFOAM 2-way coupled supersonic T2 gas-jet thermal blooming.

Runs native OpenFOAM (`rhoPimpleFoam` with `transonic yes` + built-in
`scalarSemiImplicitSource` volumetric beam heating zones on a 2D axisymmetric wedge)
coupled iteratively via under-relaxed Picard iteration to 3D Monte Carlo deuteron
stopping (`beam_source.py`).

Quantifies:
1. Beam-induced gas rarefaction ("thermal blooming") & axial Bragg-peak shift
2. 1-way (frozen cold density) vs 2-way coupled neutron yield & burn-through cliff
3. Local Knudsen number Kn(r,z) continuum-validity map across the supersonic jet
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

from .beam_source import BeamSpec, make_t2_gas_target, simulate_beam_target_mc
from .constants import GAMMA_DIATOMIC, K_BOLTZMANN, M_T_U, MOLAR_MASS_T2, R_T2

# T2 molecular hard-sphere kinetic diameter [m] for mean-free-path / Knudsen calculation
D_T2_M = 2.92e-10
CP_T2 = (GAMMA_DIATOMIC / (GAMMA_DIATOMIC - 1.0)) * R_T2  # ~4824.3 J/(kg K)
MU_T2_REF = 1.15e-5  # Pa*s at ~200-300 K
PR_T2 = 0.70


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _create_supersonic_t2_case(
    case_dir: Path,
    p_in_pa: float = 2500.0,
    t_in_k: float = 150.0,
    mach_in: float = 3.0,
    length_m: float = 0.25,
    radius_m: float = 0.024,
    beam_core_r_m: float = 0.008,
    n_axial_zones: int = 10,
    zone_powers_w: List[float] | None = None,
    end_time_s: float = 4.5e-4,
) -> Dict[str, Any]:
    """Generate a complete OpenFOAM 1912 axisymmetric wedge case for a supersonic T2 jet."""
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    a_in = math.sqrt(GAMMA_DIATOMIC * R_T2 * t_in_k)
    u_in = mach_in * a_in
    rho_in = p_in_pa / (R_T2 * t_in_k)

    # 2D axisymmetric 5-degree wedge (+/- 2.5 deg around z axis; radial axis = x, wedge thickness = y)
    half_ang = math.radians(2.5)
    cos_a = math.cos(half_ang)
    sin_a = math.sin(half_ang)
    # Two radial blocks: inner beam core [0, beam_core_r_m] and outer jet [beam_core_r_m, radius_m]
    # Use a small centerline radius r0 = 1e-4 m (axis patch) to keep clean hex cells
    r0 = 2.0e-4
    r1 = beam_core_r_m
    r2 = radius_m
    nx_core = 12
    nx_outer = 14
    nz = 60

    def v(r: float, sgn: int, z: float) -> str:
        return f"({r * cos_a:.8e} {sgn * r * sin_a:.8e} {z:.8e})"

    # Vertices:
    # z=0 plane: 0:(r0,-), 1:(r1,-), 2:(r2,-), 3:(r0,+), 4:(r1,+), 5:(r2,+)
    # z=L plane: 6:(r0,-), 7:(r1,-), 8:(r2,-), 9:(r0,+), 10:(r1,+), 11:(r2,+)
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
    {v(r1, -1, 0.0)}
    {v(r2, -1, 0.0)}
    {v(r0, +1, 0.0)}
    {v(r1, +1, 0.0)}
    {v(r2, +1, 0.0)}
    {v(r0, -1, length_m)}
    {v(r1, -1, length_m)}
    {v(r2, -1, length_m)}
    {v(r0, +1, length_m)}
    {v(r1, +1, length_m)}
    {v(r2, +1, length_m)}
);

blocks
(
    hex (0 1 4 3 6 7 10 9) ({nx_core} 1 {nz}) simpleGrading (1 1 1)
    hex (1 2 5 4 7 8 11 10) ({nx_outer} 1 {nz}) simpleGrading (1.4 1 1)
);

edges ();

boundary
(
    inlet
    {{
        type patch;
        faces
        (
            (0 3 4 1)
            (1 4 5 2)
        );
    }}
    outlet
    {{
        type patch;
        faces
        (
            (6 7 10 9)
            (7 8 11 10)
        );
    }}
    wall
    {{
        type wall;
        faces
        (
            (2 5 11 8)
        );
    }}
    axis
    {{
        type symmetryPlane;
        faces
        (
            (0 6 9 3)
        );
    }}
    front
    {{
        type wedge;
        faces
        (
            (3 9 10 4)
            (4 10 11 5)
        );
    }}
    back
    {{
        type wedge;
        faces
        (
            (0 1 7 6)
            (1 2 8 7)
        );
    }}
);
"""
    _write_text(case_dir / "system" / "blockMeshDict", block_mesh)

    # topoSetDict creating axial heating zones inside beam core r <= beam_core_r_m
    z_edges = np.linspace(0.0, length_m, n_axial_zones + 1)
    topo_actions = []
    for k in range(n_axial_zones):
        z0, z1 = z_edges[k], z_edges[k + 1]
        topo_actions.append(
            f"""    {{
        name    beamZone_{k};
        type    cellSet;
        action  new;
        source  boxToCell;
        sourceInfo
        {{
            box (-1e-3 -1.0 {z0:.8f}) ({beam_core_r_m:.8f} 1.0 {z1:.8f});
        }}
    }}
    {{
        name    beamZone_{k};
        type    cellZoneSet;
        action  new;
        source  setToCellZone;
        sourceInfo
        {{
            set beamZone_{k};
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

    # fvOptions: wedge spans 5 deg = 5/360 of full 360 deg cylinder!
    wedge_frac = 5.0 / 360.0
    powers = zone_powers_w or [0.0] * n_axial_zones
    fv_entries = []
    for k, p_full_w in enumerate(powers):
        if p_full_w <= 1e-6:
            continue
        p_wedge_w = p_full_w * wedge_frac
        fv_entries.append(
            f"""beamHeat_{k}
{{
    type            scalarSemiImplicitSource;
    active          true;
    scalarSemiImplicitSourceCoeffs
    {{
        selectionMode   cellZone;
        cellZone        beamZone_{k};
        volumeMode      absolute;
        injectionRateSuSp
        {{
            e           ({p_wedge_w:.8e} 0);
        }}
    }}
}}"""
        )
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

    # Initial/boundary fields: supersonic fixedValue inlet, zeroGradient supersonic outlet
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
    wall    {{ type zeroGradient; }}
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
    wall    {{ type zeroGradient; }}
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
    wall    {{ type slip; }}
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
endTime         {end_time_s:.6e};
deltaT          2.0e-7;
writeControl    adjustableRunTime;
writeInterval   {end_time_s:.6e};
purgeWrite      2;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
adjustTimeStep  yes;
maxCo           0.6;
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
        tolerance       1e-7;
        relTol          0.01;
    }
    "(U|e|h).*"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-7;
        relTol          0.01;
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
        "p_in_pa": p_in_pa,
        "t_in_k": t_in_k,
        "mach_in": mach_in,
        "u_in_m_s": u_in,
        "rho_in_kg_m3": rho_in,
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


def _run_openfoam_case(case_dir: Path) -> Dict[str, np.ndarray]:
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

    return {"C": cc, "p": p, "T": temp, "rho": rho, "U": vel}


def run_supersonic_gas_jet_blooming(
    run_dir: Path,
    beam_powers_kw: Tuple[float, ...] = (0.0, 5.0, 15.0, 30.0, 60.0, 100.0),
    beam_energy_kev: float = 300.0,
    p_in_pa: float = 2500.0,
    t_in_k: float = 150.0,
    mach_in: float = 3.0,
    length_m: float = 0.25,
    radius_m: float = 0.024,
    beam_core_r_m: float = 0.008,
    n_axial_zones: int = 10,
    max_picard_iters: int = 6,
    relax_omega: float = 0.55,
    picard_tol: float = 0.02,
) -> Dict[str, Any]:
    """Run 2-way coupled OpenFOAM supersonic T2 gas-jet thermal blooming power sweep.

    Must be executed inside `beam-fusion-cfd:latest` (via `./run_cfd.sh`).
    """
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    rho_nom = p_in_pa / (R_T2 * t_in_k)
    z_edges = np.linspace(0.0, length_m, n_axial_zones + 1)
    r_edges = np.array([0.0, beam_core_r_m, radius_m], dtype=np.float64)

    # Helper to build 2D density-scale interpolator rho(r,z) / rho_nom from OpenFOAM cell centers
    def _make_density_fn(fields: Dict[str, np.ndarray]):
        cc = fields["C"]
        r_cc = np.hypot(cc[:, 0], cc[:, 1])
        z_cc = cc[:, 2]
        rho_cc = fields["rho"]

        # Bin onto clean (r, z) lookup table matching mesh resolution
        r_grid = np.linspace(0.0, radius_m, 16)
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
    _create_supersonic_t2_case(
        cold_dir,
        p_in_pa=p_in_pa,
        t_in_k=t_in_k,
        mach_in=mach_in,
        length_m=length_m,
        radius_m=radius_m,
        beam_core_r_m=beam_core_r_m,
        n_axial_zones=n_axial_zones,
        zone_powers_w=[0.0] * n_axial_zones,
    )
    cold_fields = _run_openfoam_case(cold_dir)
    cold_scale_fn, r_grid, z_grid, cold_rho_table = _make_density_fn(cold_fields)

    def _summarize_cfd(fields: Dict[str, np.ndarray]) -> Dict[str, Any]:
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
        # Axial profile along beam core in 20 bins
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

        return {
            "core_min_rho_ratio": float(np.min(rho[core]) / rho_nom),
            "core_mean_rho_ratio": float(np.mean(rho[core]) / rho_nom),
            "core_max_temp_k": float(np.max(temp[core])),
            "core_min_mach": float(np.min(mach[core])),
            "core_max_kn": float(np.max(kn[core])),
            "continuum_valid_fraction_kn_lt_0_05": float(np.mean(kn[core] < 0.05)),
            "z_m": z_prof_mid.tolist(),
            "rho_core_kg_m3": rho_ax,
            "temp_core_k": t_ax,
            "mach_core": mach_ax,
            "kn_core": kn_ax,
        }

    sweep_results: List[Dict[str, Any]] = []
    cold_summary = _summarize_cfd(cold_fields)

    for p_kw in beam_powers_kw:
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
                    "burnthrough_fraction": 0.0,
                    "cfd": cold_summary,
                }
            )
            continue

        current_ma = (p_kw * 1e3) / beam_energy_kev  # mA = W / keV
        beam = BeamSpec(
            energy_kev=beam_energy_kev,
            current_ma=current_ma,
            sigma_x_m=beam_core_r_m * 0.42,
            sigma_y_m=beam_core_r_m * 0.42,
            divergence_rad=0.004,
        )

        # 1-way (frozen cold density) reference
        t_cold = make_t2_gas_target(p_in_pa, t_in_k, length_m=length_m, density_scale_fn=cold_scale_fn)
        mc_one_way = simulate_beam_target_mc(
            beam,
            t_cold,
            n_ions=4_000,
            n_neutrons_export=2_000,
            seed=301,
            r_edges_m=r_edges,
            z_edges_m=z_edges,
        )

        # Convert MC q_vol [W/m^3] on (nr=2, nz=n_axial_zones) to total zone powers [W]
        def _mc_zone_powers(mc_res) -> np.ndarray:
            dr_area = math.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
            dz_len = z_edges[1:] - z_edges[:-1]
            vol = np.outer(dr_area, dz_len)
            # Sum inner + outer radially into axial core heating (beam core carries >95%)
            return np.sum(mc_res.q_vol_w_m3 * vol, axis=0)

        q_prev = _mc_zone_powers(mc_one_way)
        q_cur = q_prev.copy()
        residual = 1.0
        n_iters = 0
        fields = cold_fields
        mc_coupled = mc_one_way

        # 2-way under-relaxed Picard loop: MC heating -> OpenFOAM rho(r,z) -> MC heating
        for it in range(1, max_picard_iters + 1):
            n_iters = it
            cdir = run_dir / f"case_{int(round(p_kw))}kW_it{it}"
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
            )
            fields = _run_openfoam_case(cdir)
            scale_fn, _, _, _ = _make_density_fn(fields)
            t_hot = make_t2_gas_target(p_in_pa, t_in_k, length_m=length_m, density_scale_fn=scale_fn)
            mc_coupled = simulate_beam_target_mc(
                beam,
                t_hot,
                n_ions=4_000,
                n_neutrons_export=2_000,
                seed=301 + it,
                r_edges_m=r_edges,
                z_edges_m=z_edges,
            )
            q_new = _mc_zone_powers(mc_coupled)
            residual = float(
                np.linalg.norm(q_new - q_cur) / max(float(np.linalg.norm(q_new)), 1e-12)
            )
            q_cur = (1.0 - relax_omega) * q_cur + relax_omega * q_new
            # Remove intermediate iteration directories to keep disk clean (keep final)
            if it < max_picard_iters and residual >= picard_tol:
                shutil.rmtree(cdir, ignore_errors=True)
            if residual < picard_tol:
                break

        burnthrough = max(0.0, 1.0 - mc_coupled.deposited_power_w / max(mc_coupled.beam_power_w, 1e-12))
        y_drop_pct = 100.0 * (mc_coupled.total_yield_n_s - mc_one_way.total_yield_n_s) / max(
            mc_one_way.total_yield_n_s, 1e-30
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
                "burnthrough_fraction": burnthrough,
                "zone_powers_kw": (q_cur * 1e-3).tolist(),
                "cfd": _summarize_cfd(fields),
            }
        )

    report = {
        "inlet_specs": {
            "p_in_pa": p_in_pa,
            "t_in_k": t_in_k,
            "mach_in": mach_in,
            "rho_in_kg_m3": rho_nom,
            "beam_energy_kev": beam_energy_kev,
            "length_m": length_m,
            "beam_core_r_m": beam_core_r_m,
            "relax_omega": relax_omega,
        },
        "power_sweep": sweep_results,
    }
    (run_dir / "gas_jet_blooming_report.json").write_text(json.dumps(report, indent=2))
    return report
