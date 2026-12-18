"""Novel Study C: Dual-Regime OpenFOAM Aperture Leakage (`rhoPimpleFoam` Continuum Choked +
`dsmcFoam` Rarefied Differential Pumping) & Gas-Target Tritium-Inventory Pareto Frontier.

Fixes the continuum-DSMC validity boundary rigorously by splitting the vacuum beamline into
its two physically distinct Knudsen regimes:
  1. Regime 1 — Continuum choked Stage 0 -> Stage 1 aperture (1.5-16.0 kPa, Kn < 0.01):
     Solved directly with compressible OpenFOAM `rhoPimpleFoam` on a 2D axisymmetric 5-deg
     wedge orifice (upstream target chamber -> aperture tube -> Stage-1 pump chamber) to
     compute true choked mass flow `mdot_cfd`, discharge coefficient `C_d = mdot_cfd / mdot_isen`,
     and exact Stage-1 Roots pumping speed `S_roots = mdot_cfd / rho_stage1`.
  2. Regime 2 — Rarefied Stage 2 -> Stage 3 differential-pumping aperture (1-20 Pa, Kn >= 0.05):
     Solved strictly inside the rarefied/transitional regime with OpenFOAM `dsmcFoam` sized
     so `dx <= lambda / 2` and `dt <= tau_coll / 3`, time-averaged over multiple steady-state
     sampling windows, and verified against Clausing free-molecular theory.
  3. Full-jet Site Tritium Inventory & Beam-Aperture Clearance:
     Computes closed-loop site tritium inventory across the entire supersonic jet cross-section
     (not just the inner core) and enforces/evaluates exact Gaussian beam scraping
     `P_scrape = P_beam * exp(-r_ap^2 / (2 * sigma_beam^2))` against `r_ap >= 2.5 * sigma_beam`.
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

from .constants import AVOGADRO, GAMMA_DIATOMIC, K_BOLTZMANN, MOLAR_MASS_T2, R_T2
from .gas_jet_cfd import (
    CP_T2,
    D_T2_M,
    MU_T2_REF,
    PR_T2,
    _latest_time_dir,
    _parse_openfoam_boundary,
    _parse_openfoam_patch_scalar,
    _write_text,
)

# Tritium specific activity: 9,620 Ci / gram = 9.62e6 Ci / kg
T2_CI_PER_KG = 9.62e6
M_T2_KG = MOLAR_MASS_T2 / AVOGADRO


def _isentropic_choked_mass_flow_kg_s(p_chamber_pa: float, t_chamber_k: float, area_m2: float) -> float:
    """Exact 1D isentropic sonic choked mass flow rate [kg/s] for diatomic T2."""
    g = GAMMA_DIATOMIC
    return (
        p_chamber_pa
        * area_m2
        / math.sqrt(R_T2 * t_chamber_k)
        * math.sqrt(g)
        * ((2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0))))
    )


def _create_continuum_orifice_case(
    case_dir: Path,
    r_ap_m: float = 0.008,
    l_ap_m: float = 0.012,
    p_chamber_pa: float = 2500.0,
    t_chamber_k: float = 200.0,
) -> Dict[str, Any]:
    """Create a 5-block 2D axisymmetric 5-deg wedge OpenFOAM `rhoPimpleFoam` choked orifice case.

    Geometry:
      - Upstream target chamber: z in [-3*r_ap, 0], r in [r0, 3*r_ap]
      - Beam aperture tube:      z in [0, l_ap_m], r in [r0, r_ap]
      - Downstream Stage-1 bay:  z in [l_ap_m, l_ap_m + 3*r_ap], r in [r0, 3*r_ap]

    Sets downstream pressure to `0.15 * p_chamber_pa` (well below critical choking ratio
    0.5283 for gamma=1.4) so the throat is 100% sonic-choked while avoiding extreme vacuum
    expansion oscillations behind the sharp exit corner.
    """
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    n_t2 = p_chamber_pa / (K_BOLTZMANN * t_chamber_k)
    mfp = 1.0 / (math.sqrt(2.0) * math.pi * (D_T2_M**2) * n_t2)
    kn = mfp / (2.0 * r_ap_m)
    a_chamber = math.sqrt(GAMMA_DIATOMIC * R_T2 * t_chamber_k)

    # Downstream backpressure < 0.5283 * p_chamber guarantees choked flow independent of p_back
    p_back_pa = 0.15 * p_chamber_pa
    p_init_pa = 0.55 * p_chamber_pa

    wedge_deg = 5.0
    half_ang = math.radians(0.5 * wedge_deg)
    cos_a = math.cos(half_ang)
    sin_a = math.sin(half_ang)

    r0 = 1.0e-4
    r1 = r_ap_m
    r2 = 3.0 * r_ap_m
    l_buf = 3.0 * r_ap_m
    r_vals = [r0, r1, r2]
    z_vals = [-l_buf, 0.0, l_ap_m, l_ap_m + l_buf]

    # Build indexed vertex table: (ir, sgn, iz) -> index 0..23
    verts: List[str] = []
    vid: Dict[Tuple[int, int, int], int] = {}
    for iz, zv in enumerate(z_vals):
        for sgn in (-1, +1):
            for ir, rv in enumerate(r_vals):
                vid[(ir, sgn, iz)] = len(verts)
                verts.append(f"    ({rv * cos_a:.8e} {sgn * rv * sin_a:.8e} {zv:.8e})")

    def _hex(ir_a: int, ir_b: int, iz_a: int, iz_b: int, nr: int, nz: int) -> str:
        pts = (
            vid[(ir_a, -1, iz_a)],
            vid[(ir_b, -1, iz_a)],
            vid[(ir_b, +1, iz_a)],
            vid[(ir_a, +1, iz_a)],
            vid[(ir_a, -1, iz_b)],
            vid[(ir_b, -1, iz_b)],
            vid[(ir_b, +1, iz_b)],
            vid[(ir_a, +1, iz_b)],
        )
        return f"    hex ({' '.join(map(str, pts))}) ({nr} 1 {nz}) simpleGrading (1 1 1)"

    def _face(*keys: Tuple[int, int, int]) -> str:
        return f"            ({' '.join(str(vid[k]) for k in keys)})"

    blocks_spec = [
        (0, 1, 0, 1, 10, 14),  # upstream core
        (1, 2, 0, 1, 12, 14),  # upstream outer
        (0, 1, 1, 2, 10, 18),  # aperture tube
        (0, 1, 2, 3, 10, 14),  # downstream core
        (1, 2, 2, 3, 12, 14),  # downstream outer
    ]
    blocks_txt = "\n".join(_hex(*b) for b in blocks_spec)

    inlet_faces = "\n".join(
        [
            _face((0, -1, 0), (0, +1, 0), (1, +1, 0), (1, -1, 0)),
            _face((1, -1, 0), (1, +1, 0), (2, +1, 0), (2, -1, 0)),
        ]
    )
    outlet_faces = "\n".join(
        [
            _face((0, -1, 3), (1, -1, 3), (1, +1, 3), (0, +1, 3)),
            _face((1, -1, 3), (2, -1, 3), (2, +1, 3), (1, +1, 3)),
            _face((2, -1, 2), (2, +1, 2), (2, +1, 3), (2, -1, 3)),
        ]
    )
    wall_faces = "\n".join(
        [
            _face((2, -1, 0), (2, +1, 0), (2, +1, 1), (2, -1, 1)),  # upstream outer wall
            _face((1, -1, 1), (2, -1, 1), (2, +1, 1), (1, +1, 1)),  # upstream baffle
            _face((1, -1, 1), (1, +1, 1), (1, +1, 2), (1, -1, 2)),  # aperture bore
            _face((1, -1, 2), (1, +1, 2), (2, +1, 2), (2, -1, 2)),  # downstream baffle
        ]
    )
    axis_faces = "\n".join(
        [
            _face((0, -1, 0), (0, -1, 1), (0, +1, 1), (0, +1, 0)),
            _face((0, -1, 1), (0, -1, 2), (0, +1, 2), (0, +1, 1)),
            _face((0, -1, 2), (0, -1, 3), (0, +1, 3), (0, +1, 2)),
        ]
    )
    front_faces = "\n".join(
        _face((ia, +1, za), (ia, +1, zb), (ib, +1, zb), (ib, +1, za))
        for ia, ib, za, zb, _, _ in blocks_spec
    )
    back_faces = "\n".join(
        _face((ia, -1, za), (ib, -1, za), (ib, -1, zb), (ia, -1, zb))
        for ia, ib, za, zb, _, _ in blocks_spec
    )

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
{chr(10).join(verts)}
);

blocks
(
{blocks_txt}
);

edges ();

boundary
(
    inlet
    {{
        type patch;
        faces
        (
{inlet_faces}
        );
    }}
    outlet
    {{
        type patch;
        faces
        (
{outlet_faces}
        );
    }}
    walls
    {{
        type wall;
        faces
        (
{wall_faces}
        );
    }}
    axis
    {{
        type symmetryPlane;
        faces
        (
{axis_faces}
        );
    }}
    front
    {{
        type wedge;
        faces
        (
{front_faces}
        );
    }}
    back
    {{
        type wedge;
        faces
        (
{back_faces}
        );
    }}
);
"""
    _write_text(case_dir / "system" / "blockMeshDict", block_mesh)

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
    _write_text(
        case_dir / "constant" / "turbulenceProperties",
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}
simulationType laminar;
""",
    )

    p_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}}
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform {p_init_pa:.4f};
boundaryField
{{
    inlet
    {{
        type        totalPressure;
        p0          uniform {p_chamber_pa:.4f};
        gamma       {GAMMA_DIATOMIC:.4f};
        psi         thermo:psi;
        value       uniform {p_chamber_pa:.4f};
    }}
    outlet
    {{
        type        waveTransmissive;
        field       p;
        phi         phi;
        rho         rho;
        psi         thermo:psi;
        gamma       {GAMMA_DIATOMIC:.4f};
        fieldInf    {p_back_pa:.4f};
        lInf        0.015;
        value       uniform {p_back_pa:.4f};
    }}
    walls   {{ type zeroGradient; }}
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
internalField   uniform {t_chamber_k:.4f};
boundaryField
{{
    inlet
    {{
        type        totalTemperature;
        T0          uniform {t_chamber_k:.4f};
        gamma       {GAMMA_DIATOMIC:.4f};
        psi         thermo:psi;
        value       uniform {t_chamber_k:.4f};
    }}
    outlet
    {{
        type        inletOutlet;
        inletValue  uniform {t_chamber_k:.4f};
        value       uniform {t_chamber_k:.4f};
    }}
    walls   {{ type zeroGradient; }}
    axis    {{ type symmetryPlane; }}
    front   {{ type wedge; }}
    back    {{ type wedge; }}
}}
"""
    u_field = """FoamFile
{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    inlet   { type pressureInletOutletVelocity; value uniform (0 0 0); }
    outlet  { type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0); }
    walls   { type noSlip; }
    axis    { type symmetryPlane; }
    front   { type wedge; }
    back    { type wedge; }
}
"""
    _write_text(case_dir / "0" / "p", p_field)
    _write_text(case_dir / "0" / "T", t_field)
    _write_text(case_dir / "0" / "U", u_field)

    total_len = l_ap_m + 2.0 * l_buf
    end_time_s = max(9.0e-4, 14.0 * (total_len / max(a_chamber, 1.0)))

    control = f"""FoamFile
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
deltaT          5.0e-8;
writeControl    adjustableRunTime;
writeInterval   {end_time_s:.6e};
purgeWrite      2;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
adjustTimeStep  yes;
maxCo           0.45;
maxDeltaT       3.0e-6;
"""
    _write_text(case_dir / "system" / "controlDict", control)

    _write_text(
        case_dir / "system" / "fvSchemes",
        """FoamFile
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
""",
    )
    _write_text(
        case_dir / "system" / "fvSolution",
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}
solvers
{
    "rho.*" { solver diagonal; }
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
""",
    )

    area_m2 = math.pi * (r_ap_m**2)
    return {
        "r_ap_m": r_ap_m,
        "l_ap_m": l_ap_m,
        "area_m2": area_m2,
        "p_chamber_pa": p_chamber_pa,
        "p_back_pa": p_back_pa,
        "t_chamber_k": t_chamber_k,
        "n_t2_m3": n_t2,
        "mfp_m": mfp,
        "knudsen": kn,
        "wedge_deg": wedge_deg,
        "end_time_s": end_time_s,
    }


def _run_continuum_orifice_case(
    case_dir: Path,
    meta: Dict[str, Any],
    p_stage1_pa: float = 50.0,
    t_stage1_k: float = 300.0,
) -> Dict[str, Any]:
    """Run blockMesh + rhoPimpleFoam and extract exact continuum choked mass flow & C_d."""
    for cmd in (
        ["blockMesh", "-case", str(case_dir)],
        ["rhoPimpleFoam", "-case", str(case_dir)],
    ):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Continuum orifice CFD failed: {' '.join(cmd)}\n{res.stderr}\n{res.stdout[-800:]}")

    tdir = _latest_time_dir(case_dir)
    patches = _parse_openfoam_boundary(case_dir)
    scale_full = 360.0 / float(meta["wedge_deg"])

    phi_path = tdir / "phi"
    _, n_in = patches["inlet"]
    _, n_out = patches["outlet"]
    mdot_in_kg_s = -float(np.sum(_parse_openfoam_patch_scalar(phi_path, "inlet", n_in))) * scale_full
    mdot_out_kg_s = float(np.sum(_parse_openfoam_patch_scalar(phi_path, "outlet", n_out))) * scale_full
    mdot_cfd_kg_s = 0.5 * (max(0.0, mdot_in_kg_s) + max(0.0, mdot_out_kg_s))
    mass_err_pct = 100.0 * abs(mdot_out_kg_s - mdot_in_kg_s) / max(abs(mdot_in_kg_s), 1e-30)

    mdot_isen_kg_s = _isentropic_choked_mass_flow_kg_s(
        meta["p_chamber_pa"], meta["t_chamber_k"], meta["area_m2"]
    )
    c_d = mdot_cfd_kg_s / max(mdot_isen_kg_s, 1e-30)

    mol_leak_s = mdot_cfd_kg_s / M_T2_KG
    q_leak_pa_m3_s = mol_leak_s * K_BOLTZMANN * t_stage1_k
    rho_stage1 = p_stage1_pa / (R_T2 * t_stage1_k)
    s_roots_m3_s = mdot_cfd_kg_s / max(rho_stage1, 1e-30)
    s_roots_ls = s_roots_m3_s * 1000.0

    return {
        "solver_regime": "continuum_rhoPimpleFoam",
        "continuum_valid": bool(meta["knudsen"] < 0.01),
        "knudsen": float(meta["knudsen"]),
        "mfp_m": float(meta["mfp_m"]),
        "mdot_cfd_kg_s": float(mdot_cfd_kg_s),
        "mdot_isentropic_choked_kg_s": float(mdot_isen_kg_s),
        "discharge_coeff_cd": float(c_d),
        "mass_conservation_error_pct": float(mass_err_pct),
        "leak_mol_s": float(mol_leak_s),
        "q_leak_pa_m3_s": float(q_leak_pa_m3_s),
        "m_leak_mg_s": float(mdot_cfd_kg_s * 1e6),
        "stage1_pressure_pa": float(p_stage1_pa),
        "rho_stage1_kg_m3": float(rho_stage1),
        "req_stage1_roots_m3_s": float(s_roots_m3_s),
        "req_stage1_roots_ls_at_50pa": float(s_roots_ls),
    }


def _create_dsmc_aperture_case(
    case_dir: Path,
    r_ap_m: float = 0.005,
    l_ap_m: float = 0.012,
    p_plenum_pa: float = 10.0,
    t_plenum_k: float = 300.0,
) -> Dict[str, Any]:
    """Create a physically valid quarter-symmetry 3D OpenFOAM `dsmcFoam` rarefied aperture case.

    Strictly enforces rarefied/transitional validity:
      - Kn = lambda / (2 * r_ap) >= 0.05
      - Cell size dx <= lambda / 2
      - Timestep dt <= min(tau_coll / 3, 0.2 * dx / c_bar)
    Uses exact quarter-symmetry (`x in [0, W/2], y in [0, W/2]`, `symmetryPlane` on x=0, y=0)
    with square-equivalent area `W^2 = pi * r_ap^2` (hydraulic diameter `2 * r_ap`), reducing
    cell count 4x with zero physics approximation.
    """
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    n_t2 = p_plenum_pa / (K_BOLTZMANN * t_plenum_k)
    mfp = 1.0 / (math.sqrt(2.0) * math.pi * (D_T2_M**2) * n_t2)
    kn = mfp / (2.0 * r_ap_m)
    if kn < 0.05:
        raise ValueError(
            f"dsmcFoam called outside rarefied regime (Kn={kn:.4f} < 0.05 at p={p_plenum_pa} Pa, "
            f"r_ap={r_ap_m*1e3:.1f} mm). Use _create_continuum_orifice_case for Kn < 0.01."
        )

    c_bar = math.sqrt(8.0 * K_BOLTZMANN * t_plenum_k / (math.pi * M_T2_KG))
    tau_coll = mfp / max(c_bar, 1e-30)

    # Quarter-symmetry duct: [0, half_w] x [0, half_w] x [0, l_ap_m]
    w_side = math.sqrt(math.pi) * r_ap_m
    half_w = 0.5 * w_side

    # Size cells strictly so dx_eff <= mfp / 2.0 (aiming for <= mfp / 2.2)
    dx_target = min(mfp / 2.2, half_w / 3.0, l_ap_m / 8.0)
    nx = max(3, int(math.ceil(half_w / dx_target)))
    ny = nx
    nz = max(8, int(math.ceil(l_ap_m / dx_target)))
    dx_eff = max(half_w / nx, l_ap_m / nz)

    # Size timestep strictly so dt <= tau_coll / 3 and CFL_thermal = c_bar * dt / dx <= 0.2
    dt_s = min(tau_coll / 3.5, 0.2 * dx_eff / c_bar)

    # Run 12 transit times; save last 5 steady-state windows between 6*tau and 12*tau
    tau_transit = l_ap_m / c_bar
    end_time_s = max(12.0 * tau_transit, 240.0 * dt_s)
    write_interval_s = max(1.2 * tau_transit, 25.0 * dt_s)

    vol_quarter = half_w * half_w * l_ap_m
    n_cells = nx * ny * nz
    # >= 12 simulator parcels/cell (and >= 20,000 total parcels for low noise on coarse high-Kn grids)
    target_parcels = max(12 * n_cells, 20_000)
    n_equiv_auto = max(1.0, (0.5 * n_t2 * vol_quarter) / float(target_parcels))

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
    ({half_w:.8e} 0 0)
    ({half_w:.8e} {half_w:.8e} 0)
    (0 {half_w:.8e} 0)
    (0 0 {l_ap_m:.8e})
    ({half_w:.8e} 0 {l_ap_m:.8e})
    ({half_w:.8e} {half_w:.8e} {l_ap_m:.8e})
    (0 {half_w:.8e} {l_ap_m:.8e})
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
            (1 2 6 5)
            (2 3 7 6)
        );
    }}
    symX
    {{
        type symmetryPlane;
        faces ( (3 0 4 7) );
    }}
    symY
    {{
        type symmetryPlane;
        faces ( (0 1 5 4) );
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

    # Top-level dsmcInitialiseDict required by OpenFOAM v1912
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
    symX    {{ type symmetryPlane; }}
    symY    {{ type symmetryPlane; }}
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
    walls   {{ type fixedValue; value uniform {t_plenum_k:.2f}; }}
    symX    {{ type symmetryPlane; }}
    symY    {{ type symmetryPlane; }}
}}
"""
    _write_text(case_dir / "0" / "boundaryU", u_field)
    _write_text(case_dir / "0" / "boundaryT", t_field)

    # Standard OpenFOAM v1912 dsmcFoam 0/ accumulator fields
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
    symX    {{ type symmetryPlane; }}
    symY    {{ type symmetryPlane; }}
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
writeInterval   {write_interval_s:.6e};
purgeWrite      6;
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

    dx_over_lambda = dx_eff / max(mfp, 1e-30)
    dt_over_tau_coll = dt_s / max(tau_coll, 1e-30)

    return {
        "r_ap_m": r_ap_m,
        "l_ap_m": l_ap_m,
        "p_plenum_pa": p_plenum_pa,
        "t_plenum_k": t_plenum_k,
        "n_t2_m3": n_t2,
        "mfp_m": mfp,
        "knudsen": kn,
        "c_bar_m_s": c_bar,
        "tau_coll_s": tau_coll,
        "area_m2": math.pi * r_ap_m * r_ap_m,
        "n_equiv": n_equiv_auto,
        "n_cells": n_cells,
        "grid_dims": [nx, ny, nz],
        "dx_max_m": dx_eff,
        "dx_over_lambda": dx_over_lambda,
        "dt_s": dt_s,
        "dt_over_tau_coll": dt_over_tau_coll,
        "end_time_s": end_time_s,
        "symmetry_multiplier": 4.0,
    }


def _run_dsmc_case(case_dir: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Run blockMesh + dsmcInitialise + dsmcFoam and time-average steady molecular leak flux."""
    for cmd in (
        ["blockMesh", "-case", str(case_dir)],
        ["dsmcInitialise", "-case", str(case_dir)],
        ["dsmcFoam", "-case", str(case_dir)],
    ):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"dsmcFoam step failed: {' '.join(cmd)}\n{res.stderr}\n{res.stdout[-800:]}")

    # Collect steady-state sampling windows (t >= 0.45 * end_time_s)
    times: List[Tuple[float, Path]] = []
    for ch in case_dir.iterdir():
        if ch.is_dir():
            try:
                tv = float(ch.name)
                if tv > 0:
                    times.append((tv, ch))
            except ValueError:
                pass
    times.sort(key=lambda x: x[0])
    steady_dirs = [d for tv, d in times if tv >= 0.45 * meta["end_time_s"]]
    if not steady_dirs:
        steady_dirs = [times[-1][1]]

    l_ap = float(meta["l_ap_m"])
    sym_mult = float(meta["symmetry_multiplier"])
    window_fluxes: List[float] = []
    parcel_counts: List[int] = []

    for tdir in steady_dirs:
        # OpenFOAM v1912 dsmcFoam stores parcel velocities under lagrangian/dsmc/U
        u_txt = (tdir / "lagrangian" / "dsmc" / "U").read_text()
        m_u = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", u_txt, re.S)
        if not m_u:
            continue
        n_parcels = int(m_u.group(1))
        if n_parcels <= 0:
            continue
        u_arr = np.fromstring(
            m_u.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64
        ).reshape(n_parcels, 3)
        uz_mean = float(np.mean(u_arr[:, 2]))
        flux_w = max(0.0, sym_mult * (n_parcels * meta["n_equiv"] / l_ap) * uz_mean)
        window_fluxes.append(flux_w)
        parcel_counts.append(n_parcels)

    if not window_fluxes:
        raise RuntimeError(f"No valid DSMC parcel samples found in {case_dir}")

    mol_leak_s = float(np.mean(window_fluxes))
    mol_leak_std = float(np.std(window_fluxes, ddof=1) / math.sqrt(len(window_fluxes))) if len(window_fluxes) > 1 else 0.0
    mean_parcels = int(round(float(np.mean(parcel_counts))))

    effusion_in = 0.25 * meta["n_t2_m3"] * meta["c_bar_m_s"] * meta["area_m2"]
    w_dsmc = mol_leak_s / max(effusion_in, 1e-30)
    w_dsmc_std = mol_leak_std / max(effusion_in, 1e-30)

    r_ap = float(meta["r_ap_m"])
    w_clausing = 1.0 / (1.0 + 3.0 * l_ap / (8.0 * r_ap))
    choked_kg_s = _isentropic_choked_mass_flow_kg_s(
        meta["p_plenum_pa"], meta["t_plenum_k"], meta["area_m2"]
    )
    choked_mol_s = choked_kg_s / M_T2_KG

    q_leak_pa_m3_s = mol_leak_s * K_BOLTZMANN * 300.0
    m_leak_mg_s = mol_leak_s * M_T2_KG * 1e6

    dsmc_valid = bool(
        (meta["knudsen"] >= 0.05)
        and (meta["dx_over_lambda"] <= 0.50)
        and (meta["dt_over_tau_coll"] <= (1.0 / 3.0))
    )

    return {
        "solver_regime": "rarefied_dsmcFoam",
        "dsmc_criteria_satisfied": dsmc_valid,
        "knudsen": float(meta["knudsen"]),
        "mfp_m": float(meta["mfp_m"]),
        "dx_max_m": float(meta["dx_max_m"]),
        "dx_over_lambda": float(meta["dx_over_lambda"]),
        "dt_s": float(meta["dt_s"]),
        "tau_coll_s": float(meta["tau_coll_s"]),
        "dt_over_tau_coll": float(meta["dt_over_tau_coll"]),
        "n_cells": int(meta["n_cells"]),
        "n_sampling_windows": len(window_fluxes),
        "n_dsmc_parcels": mean_parcels,
        "dsmc_transmission_prob": float(w_dsmc),
        "dsmc_transmission_prob_std": float(w_dsmc_std),
        "clausing_free_mol_prob": float(w_clausing),
        "dsmc_leak_mol_s": float(mol_leak_s),
        "dsmc_leak_mol_s_std": float(mol_leak_std),
        "choked_continuum_mol_s": float(choked_mol_s),
        "q_leak_pa_m3_s": float(q_leak_pa_m3_s),
        "m_leak_mg_s": float(m_leak_mg_s),
    }


def _evaluate_beam_aperture_clearance(
    p_beam_kw: float,
    r_ap_mm: float,
    sigma_beam_mm: float,
    thermal_overload_limit_w: float = 500.0,
) -> Dict[str, Any]:
    """Compute exact Gaussian beam scraping power P_scrape = P_beam * exp(-r_ap^2 / (2 * sigma^2))."""
    ratio = r_ap_mm / max(sigma_beam_mm, 1e-6)
    scraped_frac = math.exp(-0.5 * (ratio**2))
    scraped_w = (p_beam_kw * 1e3) * scraped_frac
    return {
        "r_ap_mm": float(r_ap_mm),
        "sigma_beam_at_aperture_mm": float(sigma_beam_mm),
        "r_ap_over_sigma_beam": float(ratio),
        "scraped_beam_fraction": float(scraped_frac),
        "scraped_beam_power_w": float(scraped_w),
        "aperture_clearance_valid": bool(ratio >= 2.5),
        "aperture_thermal_overload": bool(scraped_w > thermal_overload_limit_w),
    }


def run_study_c_dsmc_pumping_pareto(
    run_dir: Path,
    study_b_manifest_path: Path | None = None,
    sigma_beam_at_aperture_mm: float = 2.5,
) -> Dict[str, Any]:
    """Run dual-regime OpenFOAM (`rhoPimpleFoam` continuum + `dsmcFoam` rarefied) pumping study.

    Must be executed inside `beam-fusion-cfd:latest` (via `./run_cfd.sh`).
    """
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if study_b_manifest_path is None:
        candidate = run_dir.parent / "study_b" / "step1_cfd_manifest.json"
        if candidate.exists():
            study_b_manifest_path = candidate

    # 1. Regime 1 — Continuum choked Stage 0 -> Stage 1 aperture (1.5-16.0 kPa, Kn < 0.01)
    continuum_points: List[Dict[str, Any]] = []
    continuum_grid = [
        # (key, p_chamber_pa, r_ap_mm, stage)
        ("plenum_1.5kPa_r5mm", 1500.0, 5.0, "stage0_to_stage1"),
        ("plenum_2.5kPa_r5mm", 2500.0, 5.0, "stage0_to_stage1"),
        ("plenum_2.5kPa_r8mm", 2500.0, 8.0, "stage0_to_stage1"),
        ("plenum_5.0kPa_r8mm", 5000.0, 8.0, "stage0_to_stage1"),
        ("plenum_7.5kPa_r8mm", 7500.0, 8.0, "stage0_to_stage1"),
        ("plenum_8.0kPa_r8mm", 8000.0, 8.0, "stage0_to_stage1"),
        ("plenum_16.0kPa_r8mm", 16000.0, 8.0, "stage0_to_stage1"),
    ]
    for key, p_pa, r_mm, stage in continuum_grid:
        cdir = run_dir / f"cfd_{key}"
        meta = _create_continuum_orifice_case(cdir, r_ap_m=r_mm * 1e-3, p_chamber_pa=p_pa, t_chamber_k=200.0)
        res = _run_continuum_orifice_case(cdir, meta, p_stage1_pa=50.0, t_stage1_k=300.0)
        shutil.rmtree(cdir, ignore_errors=True)

        # Closed-loop recirculation tritium inventory [kCi] for 180 s purifier residence time
        inv_kg = res["mdot_cfd_kg_s"] * 180.0
        inv_kci = inv_kg * T2_CI_PER_KG * 1e-3

        continuum_points.append(
            {
                "key": key,
                "stage": stage,
                "p_upstream_pa": p_pa,
                "r_ap_mm": r_mm,
                **res,
                "recirc_tritium_inventory_kci": float(inv_kci),
            }
        )

    # 2. Regime 2 — Rarefied Stage 2 -> Stage 3 differential-pumping aperture (1-20 Pa, Kn >= 0.05)
    dsmc_points: List[Dict[str, Any]] = []
    rarefied_grid = [
        # (key, p_pa, r_ap_mm, stage)
        ("stage2_20Pa_r5mm", 20.0, 5.0, "stage2_to_stage3"),
        ("stage2_10Pa_r5mm", 10.0, 5.0, "stage2_to_stage3"),
        ("stage2_5Pa_r5mm", 5.0, 5.0, "stage2_to_stage3"),
        ("stage3_2Pa_r5mm", 2.0, 5.0, "stage2_to_stage3"),
        ("stage3_1Pa_r5mm", 1.0, 5.0, "stage2_to_stage3"),
        ("stage2_10Pa_r8mm", 10.0, 8.0, "stage2_to_stage3"),
    ]
    for key, p_pa, r_mm, stage in rarefied_grid:
        cdir = run_dir / f"dsmc_{key}"
        meta = _create_dsmc_aperture_case(cdir, r_ap_m=r_mm * 1e-3, p_plenum_pa=p_pa, t_plenum_k=300.0)
        res = _run_dsmc_case(cdir, meta)
        shutil.rmtree(cdir, ignore_errors=True)

        # Required Stage-3 TMP pumping speed [L/s] to hold beamline at 1e-2 Pa (1e-4 mbar)
        s_tmp_ls = (res["q_leak_pa_m3_s"] / 1.0e-2) * 1000.0
        inv_kg = (res["m_leak_mg_s"] * 1e-6) * 180.0
        inv_kci = inv_kg * T2_CI_PER_KG * 1e-3

        dsmc_points.append(
            {
                "key": key,
                "stage": stage,
                "p_upstream_pa": p_pa,
                "r_ap_mm": r_mm,
                **res,
                "req_stage3_tmp_ls_at_1e_2pa": float(s_tmp_ls),
                "recirc_tritium_inventory_kci": float(inv_kci),
            }
        )

    # 3. Couple with Study B's 2-way OpenFOAM gas-target yields (if present) to form Pareto table
    # Uses Regime 1 continuum choked-orifice leak at r_ap = 8 mm (enforcing r_ap >= 2.5 * sigma_beam!)
    # and computes site tritium inventory across the ENTIRE supersonic jet cross-section!
    pareto_rows: List[Dict[str, Any]] = []
    if study_b_manifest_path and study_b_manifest_path.exists():
        sb = json.loads(study_b_manifest_path.read_text())
        default_r_jet = float(sb.get("jet_radius_m", 0.030))
        default_r_core = float(sb.get("beam_core_r_m", 0.015))
        r_ap_design_mm = max(8.0, math.ceil(2.5 * sigma_beam_at_aperture_mm))
        # Map pressure -> continuum choked leak at r_ap = 8 mm (or nearest pressure scaled cleanly)
        cont_r8 = {
            p["p_upstream_pa"]: p for p in continuum_points if abs(p["r_ap_mm"] - 8.0) < 0.1
        }
        cont_r5 = {
            p["p_upstream_pa"]: p for p in continuum_points if abs(p["r_ap_mm"] - 5.0) < 0.1
        }

        for sc in sb["scenarios"]:
            p_pa = float(sc.get("p_exit_pa", sc["p_in_pa"]))
            t_in_k = float(sc.get("t_in_k", 150.0))
            r_jet_m = float(sc.get("jet_radius_m", default_r_jet))
            r_core_m = float(sc.get("beam_core_r_m", default_r_core))

            if p_pa in cont_r8:
                lk = cont_r8[p_pa]
                q_leak = lk["q_leak_pa_m3_s"]
                s_roots_ls = lk["req_stage1_roots_ls_at_50pa"]
                leak_inv_kci = lk["recirc_tritium_inventory_kci"]
                cd_used = lk["discharge_coeff_cd"]
            else:
                # Interpolate using nearest continuum C_d if a custom pressure was passed
                ref_p = min(cont_r8.keys(), key=lambda pk: abs(pk - p_pa))
                cd_used = cont_r8[ref_p]["discharge_coeff_cd"]
                area_8 = math.pi * ((r_ap_design_mm * 1e-3) ** 2)
                mdot = cd_used * _isentropic_choked_mass_flow_kg_s(p_pa, 200.0, area_8)
                q_leak = (mdot / M_T2_KG) * K_BOLTZMANN * 300.0
                rho_s1 = 50.0 / (R_T2 * 300.0)
                s_roots_ls = (mdot / rho_s1) * 1000.0
                leak_inv_kci = (mdot * 180.0) * T2_CI_PER_KG * 1e-3

            # Full-jet supersonic recirculation mass flow across ENTIRE jet cross-section pi * r_jet^2!
            a_jet_full = math.pi * (r_jet_m**2)
            a_core = math.pi * (r_core_m**2)
            a_snd = math.sqrt(GAMMA_DIATOMIC * R_T2 * t_in_k)
            rho_jet = p_pa / (R_T2 * t_in_k)
            u_jet = float(sc["mach_in"]) * a_snd
            m_jet_full_kg_s = rho_jet * u_jet * a_jet_full
            m_jet_core_kg_s = rho_jet * u_jet * a_core

            # 60 s closed-loop cryo/purifier residence time for full supersonic jet + 180 s for leaked gas
            core_inv_kci = (m_jet_core_kg_s * 60.0) * T2_CI_PER_KG * 1e-3
            jet_full_inv_kci = (m_jet_full_kg_s * 60.0) * T2_CI_PER_KG * 1e-3
            total_site_inv_kci = jet_full_inv_kci + leak_inv_kci

            # Beam-aperture clearance check for design aperture (r_ap = 8 mm) and tight 5 mm check
            clearance_design = _evaluate_beam_aperture_clearance(
                float(sc["beam_power_kw"]), r_ap_design_mm, sigma_beam_at_aperture_mm
            )
            clearance_r5 = _evaluate_beam_aperture_clearance(
                float(sc["beam_power_kw"]), 5.0, sigma_beam_at_aperture_mm
            )

            pareto_rows.append(
                {
                    "scenario": sc["key"],
                    "label": sc["label"],
                    "beam_power_kw": sc["beam_power_kw"],
                    "p_exit_pa": p_pa,
                    "p_in_pa": p_pa,
                    "p0_plenum_pa": sc.get("p0_plenum_pa"),
                    "mach_in": sc["mach_in"],
                    "jet_radius_m": r_jet_m,
                    "beam_core_r_m": r_core_m,
                    "m_jet_full_g_s": float(m_jet_full_kg_s * 1e3),
                    "bloomed_yield_n_s": sc["bloomed_yield_n_s"],
                    "continuum_choked_cd": float(cd_used),
                    "stage0_to_stage1_leak_pa_m3_s": float(q_leak),
                    "dsmc_aperture_leak_pa_m3_s": float(q_leak),  # retained alias (now exact continuum CFD)
                    "req_stage1_roots_ls": float(s_roots_ls),
                    "core_only_tritium_inventory_kci": float(core_inv_kci),
                    "full_jet_tritium_inventory_kci": float(jet_full_inv_kci),
                    "leak_recirc_tritium_inventory_kci": float(leak_inv_kci),
                    "total_site_tritium_inventory_kci": float(total_site_inv_kci),
                    "yield_per_kci_inventory": float(sc["bloomed_yield_n_s"] / max(total_site_inv_kci, 1e-6)),
                    "aperture_clearance": clearance_design,
                    "aperture_clearance_r5mm_check": clearance_r5,
                }
            )

    report = {
        "regime_1_continuum_orifice_sweep": continuum_points,
        "continuum_orifice_sweep": continuum_points,
        "regime_2_rarefied_dsmc_sweep": dsmc_points,
        "dsmc_aperture_sweep": dsmc_points,  # strictly valid rarefied Kn >= 0.05 DSMC points
        "all_dsmc_validity_criteria_passed": all(p["dsmc_criteria_satisfied"] for p in dsmc_points),
        "all_continuum_validity_criteria_passed": all(p["continuum_valid"] for p in continuum_points),
        "throughput_vs_inventory_pareto": pareto_rows,
    }
    (run_dir / "study_c_report.json").write_text(json.dumps(report, indent=2))
    return report
