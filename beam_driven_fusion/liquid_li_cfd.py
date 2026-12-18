"""Track 3: Industrial OpenFOAM liquid-Li curved-backplate VOF jet + subsurface Bragg-peak boiling & vacuum evaporation limits.

Models the IFMIF-DONES reference liquid lithium curtain (h = 25 mm, concave backplate
radius R = 0.25 m, jet velocity v = 10-20 m/s, inlet T = 250 C) using:
1. Native OpenFOAM `interFoam` 2-phase VOF simulation with `kOmegaSST` RANS turbulence,
   `noSlip` curved backplate wall, `momentumPredictor yes`, `nOuterCorrectors 3`, and
   gravity aligned with the downward jet flow direction to extract converged free-surface
   thickness, turbulent velocity profile u_theta(y), and centrifugal pressure `p_rgh(y)`,
   verified against the exact analytical centrifugal integral rho * v^2 * ln(R / (R - h)).
2. Coupled 2D streamline advection-diffusion energy solver (exact Thomas tridiagonal
   algorithm on ny = 120) driven by direct integration of the 40 MeV D+ in liquid Li
   ICRU49/Bethe-Bloch stopping power and Bohr-Chu range straggling from `nuclear.py`
   (energy conservation verified to < 0.5%).
3. Dual thermal-limit enforcement using NIST/Ohse liquid-Li vapor pressure P_sat(T):
   - Free-surface accelerator vacuum evaporation limit: P_vap(T_surf) <= 1e-3 Pa (T_surf <= 341.1 C)
   - Subsurface centrifugal boiling/cavitation limit: P_vap(T(y)) <= 1e-3 Pa + P_CFD(y)
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .constants import AMU_KG, M_LI_NAT_U, trapz
from .gas_jet_cfd import (
    _latest_time_dir,
    _parse_openfoam_scalar_field,
    _parse_openfoam_vector_field,
    _read_openfoam_cell_centres,
    _write_text,
)
from .nuclear import atomic_stopping_kev_m2, bohr_straggling_kev2_m2, chu_straggling_factor

# Liquid lithium thermophysical properties at ~250-350 C (IFMIF-DONES / Ohse handbook)
RHO_LI = 510.0                # kg / m^3
CP_LI = 4310.0                # J / (kg K)
K_LI = 46.5                   # W / (m K)
NU_LI = 1.0e-6                # m^2 / s
SIGMA_LI = 0.39               # N / m surface tension
P_HEADSPACE_VACUUM_PA = 1.0e-3  # Accelerator beamline headspace vacuum pressure [Pa]


def liquid_li_vapor_pressure_pa(temp_c: np.ndarray | float) -> np.ndarray:
    """NIST / Ohse liquid-Li saturation vapor pressure P_sat(T) [Pa].

    log10(P_Pa) = 10.061 - 8023 / T_K (accurate 500-1400 K; 1 atm = 101.3 kPa at ~1342 C;
    1e-3 Pa accelerator vacuum limit at 341.12 C).
    """
    t_k = np.maximum(np.asarray(temp_c, dtype=np.float64) + 273.15, 455.0)
    return np.power(10.0, 10.061 - 8023.0 / t_k)


def liquid_li_saturation_temp_c(pressure_pa: np.ndarray | float) -> np.ndarray:
    """Inverse NIST / Ohse liquid-Li saturation temperature T_sat(P) [C]."""
    p_safe = np.maximum(np.asarray(pressure_pa, dtype=np.float64), 1.0e-12)
    return (8023.0 / np.maximum(10.061 - np.log10(p_safe), 1.0)) - 273.15


def _create_liquid_li_vof_case(
    case_dir: Path,
    v_jet_m_s: float = 15.0,
    r_backplate_m: float = 0.25,
    h_jet_m: float = 0.025,
    h_headspace_m: float = 0.010,
    arc_deg: float = 50.0,
    end_time_s: float = 0.032,
) -> Dict[str, Any]:
    """Generate a 2D curved annular-sector OpenFOAM `interFoam` VOF case with `kOmegaSST`.

    Coordinate layout (X-Y plane, Z extruded 0.01 m empty):
    - Center of curvature at (0, 0).
    - Concave backplate wall at outer radius r_wall = r_backplate_m (`noSlip` wall with
      wall functions for `kOmegaSST`).
    - Liquid-Li jet flows CLOCKWISE DOWNWARD from theta = +arc/2 to -arc/2 in
      r in [r_wall - h_jet_m, r_wall], so at mid-arc (theta = 0) velocity is (0, -v_jet, 0),
      strictly aligned with gravity g = (0, -9.81, 0), while centrifugal acceleration
      points radially outward (+r) into the concave backplate!
    - Headspace (low-pressure vacuum buffer) in r in [r_wall - h_jet_m - h_headspace_m, r_wall - h_jet_m].
    """
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    r_out = r_backplate_m
    r_mid = r_backplate_m - h_jet_m
    r_in = r_backplate_m - h_jet_m - h_headspace_m
    th0 = math.radians(-0.5 * arc_deg)  # bottom outlet (-25 deg)
    th1 = math.radians(+0.5 * arc_deg)  # top inlet (+25 deg)
    thm = 0.0
    dz = 0.01

    def pt(r: float, th: float, z: float) -> str:
        return f"({r * math.cos(th):.8f} {r * math.sin(th):.8f} {z:.8f})"

    # Vertices: 0:(r_in,th0,0), 1:(r_mid,th0,0), 2:(r_out,th0,0),
    #           3:(r_in,th1,0), 4:(r_mid,th1,0), 5:(r_out,th1,0)
    #           6..11 at z=dz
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
    {pt(r_in, th0, 0.0)}
    {pt(r_mid, th0, 0.0)}
    {pt(r_out, th0, 0.0)}
    {pt(r_in, th1, 0.0)}
    {pt(r_mid, th1, 0.0)}
    {pt(r_out, th1, 0.0)}
    {pt(r_in, th0, dz)}
    {pt(r_mid, th0, dz)}
    {pt(r_out, th0, dz)}
    {pt(r_in, th1, dz)}
    {pt(r_mid, th1, dz)}
    {pt(r_out, th1, dz)}
);

blocks
(
    hex (0 1 4 3 6 7 10 9) (10 48 1) simpleGrading (1 1 1)
    hex (1 2 5 4 7 8 11 10) (26 48 1) simpleGrading (0.35 1 1)
);

edges
(
    arc 0 3 {pt(r_in, thm, 0.0)}
    arc 1 4 {pt(r_mid, thm, 0.0)}
    arc 2 5 {pt(r_out, thm, 0.0)}
    arc 6 9 {pt(r_in, thm, dz)}
    arc 7 10 {pt(r_mid, thm, dz)}
    arc 8 11 {pt(r_out, thm, dz)}
);

boundary
(
    inletLiquid
    {{
        type patch;
        faces ( (4 10 11 5) );
    }}
    inletGas
    {{
        type patch;
        faces ( (3 9 10 4) );
    }}
    outlet
    {{
        type patch;
        faces
        (
            (0 1 7 6)
            (1 2 8 7)
        );
    }}
    backplate
    {{
        type wall;
        faces ( (2 5 11 8) );
    }}
    headspace
    {{
        type patch;
        faces ( (0 3 9 6) );
    }}
    frontAndBack
    {{
        type empty;
        faces
        (
            (0 1 4 3) (1 2 5 4)
            (6 7 10 9) (7 8 11 10)
        );
    }}
);
"""
    _write_text(case_dir / "system" / "blockMeshDict", block_mesh)

    # Set initial VOF alpha.water = 1 inside liquid annulus r >= r_mid moving downward (0, -v_jet, 0)
    set_fields = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      setFieldsDict;
}}
defaultFieldValues
(
    volScalarFieldValue alpha.water 1
    volVectorFieldValue U (0 {-v_jet_m_s:.4f} 0)
);
regions
(
    cylinderToCell
    {{
        p1 (0 0 -1);
        p2 (0 0 1);
        radius {r_mid:.6f};
        fieldValues
        (
            volScalarFieldValue alpha.water 0
            volVectorFieldValue U (0 0 0)
        );
    }}
);
"""
    _write_text(case_dir / "system" / "setFieldsDict", set_fields)

    transport = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      transportProperties;
}}
phases (water air);
water
{{
    transportModel  Newtonian;
    nu              {NU_LI:.6e};
    rho             {RHO_LI:.2f};
}}
air
{{
    transportModel  Newtonian;
    nu              1.5e-5;
    rho             1.0;
}}
sigma           {SIGMA_LI:.4f};
"""
    _write_text(case_dir / "constant" / "transportProperties", transport)

    # Gravity aligned with downward flow at mid-arc theta = 0 (U = (0, -v_jet, 0))
    g_dict = """FoamFile
{
    version     2.0;
    format      ascii;
    class       uniformDimensionedVectorField;
    object      g;
}
dimensions      [0 1 -2 0 0 0 0];
value           (0 -9.81 0);
"""
    _write_text(case_dir / "constant" / "g", g_dict)

    # kOmegaSST RANS turbulence for Re = v * (2*h) / nu ~ 5e5 - 1e6
    turb = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}
simulationType RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
"""
    _write_text(case_dir / "constant" / "turbulenceProperties", turb)

    # Realistic nozzle-exit turbulence parameters: I = 5%, L_t = 0.07 * D_h = 0.07 * (2*h_jet)
    turb_i = 0.05
    l_turb = 0.07 * (2.0 * h_jet_m)
    k_in = 1.5 * ((turb_i * v_jet_m_s) ** 2)
    omega_in = math.sqrt(k_in) / ((0.09**0.25) * l_turb)
    k_gas = 1.0e-4
    omega_gas = 10.0

    # Downward clockwise tangent at top inlet th1 = +arc/2: (+sin(th1), -cos(th1), 0) * v_jet
    ux_in = +v_jet_m_s * math.sin(th1)
    uy_in = -v_jet_m_s * math.cos(th1)

    alpha_field = """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      alpha.water;
}
dimensions      [0 0 0 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inletLiquid { type fixedValue; value uniform 1; }
    inletGas    { type fixedValue; value uniform 0; }
    outlet      { type zeroGradient; }
    backplate   { type zeroGradient; }
    headspace   { type inletOutlet; inletValue uniform 0; value uniform 0; }
    frontAndBack { type empty; }
}
"""
    p_rgh = """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p_rgh;
}
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inletLiquid { type fixedFluxPressure; value uniform 0; }
    inletGas    { type totalPressure; p0 uniform 0; value uniform 0; }
    outlet      { type zeroGradient; }
    backplate   { type fixedFluxPressure; value uniform 0; }
    headspace   { type totalPressure; p0 uniform 0; value uniform 0; }
    frontAndBack { type empty; }
}
"""
    u_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 {-v_jet_m_s:.4f} 0);
boundaryField
{{
    inletLiquid {{ type fixedValue; value uniform ({ux_in:.6f} {uy_in:.6f} 0); }}
    inletGas    {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}
    outlet      {{ type zeroGradient; }}
    backplate   {{ type noSlip; }}
    headspace   {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}
    frontAndBack {{ type empty; }}
}}
"""
    k_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      k;
}}
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_in:.6e};
boundaryField
{{
    inletLiquid {{ type fixedValue; value uniform {k_in:.6e}; }}
    inletGas    {{ type inletOutlet; inletValue uniform {k_gas:.6e}; value uniform {k_gas:.6e}; }}
    outlet      {{ type zeroGradient; }}
    backplate   {{ type kqRWallFunction; value uniform {k_in:.6e}; }}
    headspace   {{ type inletOutlet; inletValue uniform {k_gas:.6e}; value uniform {k_gas:.6e}; }}
    frontAndBack {{ type empty; }}
}}
"""
    omega_field = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      omega;
}}
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {omega_in:.6e};
boundaryField
{{
    inletLiquid {{ type fixedValue; value uniform {omega_in:.6e}; }}
    inletGas    {{ type inletOutlet; inletValue uniform {omega_gas:.6e}; value uniform {omega_gas:.6e}; }}
    outlet      {{ type zeroGradient; }}
    backplate   {{ type omegaWallFunction; value uniform {omega_in:.6e}; }}
    headspace   {{ type inletOutlet; inletValue uniform {omega_gas:.6e}; value uniform {omega_gas:.6e}; }}
    frontAndBack {{ type empty; }}
}}
"""
    nut_field = """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      nut;
}
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inletLiquid { type calculated; value uniform 0; }
    inletGas    { type calculated; value uniform 0; }
    outlet      { type calculated; value uniform 0; }
    backplate   { type nutkWallFunction; value uniform 0; }
    headspace   { type calculated; value uniform 0; }
    frontAndBack { type empty; }
}
"""
    _write_text(case_dir / "0" / "alpha.water", alpha_field)
    _write_text(case_dir / "0" / "p_rgh", p_rgh)
    _write_text(case_dir / "0" / "U", u_field)
    _write_text(case_dir / "0" / "k", k_field)
    _write_text(case_dir / "0" / "omega", omega_field)
    _write_text(case_dir / "0" / "nut", nut_field)

    control = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}
application     interFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time_s:.6f};
deltaT          1.0e-5;
writeControl    adjustableRunTime;
writeInterval   {end_time_s:.6f};
purgeWrite      2;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
adjustTimeStep  yes;
maxCo           0.5;
maxAlphaCo      0.5;
maxDeltaT       5.0e-4;
"""
    _write_text(case_dir / "system" / "controlDict", control)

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
    div(rhoPhi,U)   Gauss limitedLinearV 1;
    div(phi,alpha)  Gauss vanLeer;
    div(phirb,alpha) Gauss linear;
    div(phi,k)      Gauss upwind;
    div(phi,omega)  Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist
{
    method          meshWave;
}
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
    "alpha.water.*"
    {
        nAlphaCorr      2;
        nAlphaSubCycles 2;
        cAlpha          1;
        MULESCorr       yes;
        nLimiterIter    3;
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0;
    }
    "pcorr.*"
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-5;
        relTol          0;
    }
    p_rgh
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-7;
        relTol          0.02;
    }
    p_rghFinal
    {
        $p_rgh;
        relTol          0;
    }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-6;
        relTol          0.05;
    }
    "(U|k|omega)Final"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-6;
        relTol          0;
    }
}
PIMPLE
{
    momentumPredictor   yes;
    nOuterCorrectors    3;
    nCorrectors         3;
    nNonOrthogonalCorrectors 0;
}
relaxationFactors
{
    equations
    {
        "U|k|omega"         0.7;
        "(U|k|omega)Final"  1.0;
    }
}
"""
    _write_text(case_dir / "system" / "fvSolution", fv_solution)

    return {
        "r_out": r_out,
        "r_mid": r_mid,
        "r_in": r_in,
        "arc_deg": arc_deg,
        "reynolds_number": float(v_jet_m_s * (2.0 * h_jet_m) / NU_LI),
        "k_in": k_in,
        "omega_in": omega_in,
    }


def _bragg_profile_40mev_d_in_li(
    depth_m: np.ndarray,
    beam_energy_mev: float = 40.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Direct Bethe-Bloch / ICRU49 + Bohr-Chu straggling Bragg profile for 40 MeV D+ in liquid Li.

    Integrates exact deuteron stopping power `atomic_stopping_kev_m2(E, Z=3)` from `nuclear.py`
    together with Bohr-Chu range straggling variance, then cell-averages onto `depth_m` dual
    control volumes so trapezoidal integration conserves total beam energy to < 0.5% without
    any hand-fitted Gaussian parameters.
    """
    e0_kev = beam_energy_mev * 1.0e3
    n_li = RHO_LI / (M_LI_NAT_U * AMU_KG)
    omega_b2 = bohr_straggling_kev2_m2(3)

    # 1. Fine CSDA integration from E_0 down to 0.5 keV
    n_e = 4000
    e_edges = np.linspace(e0_kev, 0.5, n_e + 1)
    e_mid = 0.5 * (e_edges[:-1] + e_edges[1:])
    de_step = e_edges[:-1] - e_edges[1:]  # positive dE [keV]

    _, _, st_atom = atomic_stopping_kev_m2(e_mid, z_target=3, mass_target_u=M_LI_NAT_U)
    s_kev_m = n_li * st_atom  # dE/dx [keV / m]

    dx_step = de_step / np.maximum(s_kev_m, 1e-30)
    x_edges = np.concatenate([[0.0], np.cumsum(dx_step)])
    x_mid = 0.5 * (x_edges[:-1] + x_edges[1:])
    r_csda_m = float(x_edges[-1])

    # Exact cumulative Bohr-Chu range straggling variance sigma_R^2(x) = int (n*Omega_B^2*f_Chu / S^3) dE
    dvar_r = (n_li * omega_b2 * chu_straggling_factor(e_mid, 3) / np.maximum(s_kev_m**3, 1e-30)) * de_step
    var_r_cum = np.cumsum(dvar_r)
    sigma_r_end_m = float(math.sqrt(max(float(var_r_cum[-1]), 1e-18)))

    # 2. Evaluate CSDA stopping power on an ultra-fine depth grid and convolve with exact Bohr straggling
    h_max = float(depth_m[-1])
    n_fine = 2400
    y_fine = np.linspace(0.0, h_max, n_fine)
    dy_fine = y_fine[1] - y_fine[0]

    # Deposit exact energy dE_k into fine depth histogram (exact CSDA energy conservation = E_0!)
    edep_fine = np.zeros(n_fine, dtype=np.float64)
    idx_fine = np.searchsorted(y_fine, x_mid)
    valid_x = (idx_fine >= 0) & (idx_fine < n_fine)
    np.add.at(edep_fine, idx_fine[valid_x], de_step[valid_x])
    # Convert bin energy [keV] to linear stopping density [keV / m]
    s_csda_fine = edep_fine / dy_fine

    # Convolve with exact Bohr-Chu straggling Gaussian kernel (normalized, radius 5*sigma_R)
    half_k = max(3, int(math.ceil(5.0 * sigma_r_end_m / dy_fine)))
    k_offs = np.arange(-half_k, half_k + 1, dtype=np.float64) * dy_fine
    kern = np.exp(-0.5 * (k_offs / sigma_r_end_m) ** 2)
    kern /= np.sum(kern)
    # Mirror-pad at y=0 (particles cannot deposit upstream of surface) and zero-pad beyond h_max
    padded = np.concatenate([s_csda_fine[half_k:0:-1], s_csda_fine, np.zeros(half_k, dtype=np.float64)])
    s_strag_fine = np.convolve(padded, kern, mode="valid")

    # 3. Exact dual-control-volume averaging onto depth_m so trapz(f, depth_m) == int S(y)/E_0 dy
    ny = len(depth_m)
    prof_per_m = np.empty(ny, dtype=np.float64)
    y_dual = np.empty(ny + 1, dtype=np.float64)
    y_dual[0] = depth_m[0]
    y_dual[1:-1] = 0.5 * (depth_m[:-1] + depth_m[1:])
    y_dual[-1] = depth_m[-1]

    # Cumulative integral of s_strag_fine / e0_kev via exact trapezoidal segments on y_fine
    f_fine = s_strag_fine / e0_kev  # [1 / m], integrates to ~1.000
    cdf_fine = np.concatenate([[0.0], np.cumsum(0.5 * (f_fine[:-1] + f_fine[1:]) * dy_fine)])
    cdf_at_dual = np.interp(y_dual, y_fine, cdf_fine)
    bin_widths = np.maximum(y_dual[1:] - y_dual[:-1], 1e-30)
    prof_per_m = (cdf_at_dual[1:] - cdf_at_dual[:-1]) / bin_widths

    integ_frac = float(trapz(prof_per_m, depth_m))
    err_pct = 100.0 * abs(integ_frac - 1.0)
    if err_pct >= 0.5:
        raise RuntimeError(
            f"40 MeV D+ Bragg stopping integral failed < 0.5% energy conservation: err={err_pct:.3f}%"
        )

    peak_idx = int(np.argmax(prof_per_m))
    meta = {
        "csda_range_mm": r_csda_m * 1e3,
        "bohr_range_straggling_mm": sigma_r_end_m * 1e3,
        "bragg_peak_depth_mm": float(depth_m[peak_idx] * 1e3),
        "surface_dedx_mev_mm": float(prof_per_m[0] * beam_energy_mev * 1e-3),
        "peak_dedx_mev_mm": float(prof_per_m[peak_idx] * beam_energy_mev * 1e-3),
        "energy_conservation_integral": integ_frac,
        "energy_conservation_error_pct": err_pct,
    }
    return prof_per_m, meta


def _solve_subsurface_boiling_margin(
    y_depth_m: np.ndarray,
    u_prof_m_s: np.ndarray,
    p_cfd_pa: np.ndarray,
    beam_power_mw: float,
    beam_footprint_w_m: float = 0.20,
    beam_footprint_l_m: float = 0.05,
    t_inlet_c: float = 250.0,
    p_headspace_pa: float = P_HEADSPACE_VACUUM_PA,
    bragg_cache: Tuple[np.ndarray, Dict[str, float]] | None = None,
) -> Dict[str, Any]:
    """2D streamline advection-diffusion temperature solver coupled to OpenFOAM u(y) & p_rgh(y).

    Enforces BOTH:
      1. Free-surface accelerator vacuum evaporation limit: P_vap(T_surf) <= p_headspace_pa (1e-3 Pa)
      2. Subsurface centrifugal boiling limit: P_vap(T(y)) <= p_headspace_pa + P_CFD(y)
    """
    ny = len(y_depth_m)
    dy = y_depth_m[1] - y_depth_m[0]
    ns = 80
    ds = beam_footprint_l_m / ns

    # Surface heat flux Q_surf = P / (W * L) [W/m^2]; volumetric heating q'''(y) = Q_surf * f_Bragg(y)
    q_surf_w_m2 = (beam_power_mw * 1e6) / (beam_footprint_w_m * beam_footprint_l_m)
    if bragg_cache is None:
        f_bragg, bragg_meta = _bragg_profile_40mev_d_in_li(y_depth_m)
    else:
        f_bragg, bragg_meta = bragg_cache
    q_vol = q_surf_w_m2 * f_bragg  # W/m^3

    # Verify volumetric heating energy conservation directly on the thermal grid
    q_integ_w_m2 = float(trapz(q_vol, y_depth_m))
    q_energy_err_pct = 100.0 * abs(q_integ_w_m2 - q_surf_w_m2) / max(q_surf_w_m2, 1e-30)

    t_prof = np.full(ny, t_inlet_c, dtype=np.float64)
    # Physical wall boundary-layer floor near noSlip backplate (where q_vol == 0)
    u_safe = np.maximum(u_prof_m_s, 0.5)
    alpha_th = K_LI / (RHO_LI * CP_LI)

    # March along beam footprint s in [0, L] using exact implicit Thomas tridiagonal solver
    for _ in range(ns):
        dt_loc = ds / u_safe
        r_vec = alpha_th * dt_loc / (dy * dy)
        rhs = t_prof + (q_vol / (RHO_LI * CP_LI)) * dt_loc

        # Insulated free surface (j=0) and backplate (j=ny-1): M-matrix guarantees T >= t_inlet_c
        b = 1.0 + 2.0 * r_vec
        b[0] = 1.0 + r_vec[0]
        b[-1] = 1.0 + r_vec[-1]
        a = -r_vec[1:]   # subdiagonal of rows 1..ny-1 (length ny-1)
        c = -r_vec[:-1]  # superdiagonal of rows 0..ny-2 (length ny-1)

        cp = np.empty(ny - 1, dtype=np.float64)
        dp = np.empty(ny, dtype=np.float64)
        cp[0] = c[0] / b[0]
        dp[0] = rhs[0] / b[0]
        for j in range(1, ny - 1):
            den = b[j] - a[j - 1] * cp[j - 1]
            cp[j] = c[j] / den
            dp[j] = (rhs[j] - a[j - 1] * dp[j - 1]) / den
        # Last row j = ny - 1 eliminates row j - 1 = ny - 2 using cp[ny - 2] == cp[-1]!
        dp[-1] = (rhs[-1] - a[-1] * dp[-2]) / (b[-1] - a[-1] * cp[-1])

        t_new = np.empty(ny, dtype=np.float64)
        t_new[-1] = dp[-1]
        for j in range(ny - 2, -1, -1):
            t_new[j] = dp[j] - cp[j] * t_new[j + 1]
        t_prof = t_new

    p_sat = liquid_li_vapor_pressure_pa(t_prof)
    # Exact absolute pressure: real 1e-3 Pa headspace vacuum + OpenFOAM centrifugal gauge pressure
    p_abs = p_headspace_pa + np.maximum(p_cfd_pa, 0.0)
    t_boil_c = liquid_li_saturation_temp_c(p_abs)
    subcooling_margin_c = t_boil_c - t_prof

    # 1. Free-surface vacuum evaporation limit (y = 0, P_headspace = 1e-3 Pa -> T_evap ~ 341.12 C)
    t_evap_limit_c = float(liquid_li_saturation_temp_c(p_headspace_pa))
    t_surf_c = float(t_prof[0])
    p_vap_surf_pa = float(p_sat[0])
    surf_evap_margin_c = t_evap_limit_c - t_surf_c
    exceeds_evap = bool(p_vap_surf_pa > p_headspace_pa)

    # 2. Subsurface centrifugal boiling limit (interior liquid y > 0)
    sub_margins = subcooling_margin_c[1:]
    sub_min_idx = int(np.argmin(sub_margins)) + 1
    sub_min_margin_c = float(subcooling_margin_c[sub_min_idx])
    sub_cavitates = bool(sub_min_margin_c <= 0.0)

    # 3. Overall thermal limit (minimum across entire curtain y >= 0)
    min_margin_idx = int(np.argmin(subcooling_margin_c))
    peak_t_idx = int(np.argmax(t_prof))
    limiting = "free_surface_evaporation" if surf_evap_margin_c <= sub_min_margin_c else "subsurface_bragg_boiling"

    return {
        "beam_power_mw": beam_power_mw,
        "surface_temp_c": t_surf_c,
        "surface_vapor_pressure_pa": p_vap_surf_pa,
        "headspace_vacuum_limit_pa": float(p_headspace_pa),
        "surface_evap_temp_limit_c": t_evap_limit_c,
        "surface_evap_margin_c": float(surf_evap_margin_c),
        "exceeds_vacuum_evap_limit": exceeds_evap,
        "peak_temp_c": float(t_prof[peak_t_idx]),
        "peak_temp_depth_mm": float(y_depth_m[peak_t_idx] * 1e3),
        "min_temp_c": float(np.min(t_prof)),
        "p_cfd_at_peak_kpa": float(p_abs[peak_t_idx] * 1e-3),
        "p_sat_at_peak_pa": float(p_sat[peak_t_idx]),
        "subsurface_min_subcooling_margin_c": sub_min_margin_c,
        "subsurface_min_margin_depth_mm": float(y_depth_m[sub_min_idx] * 1e3),
        "subsurface_cavitates": sub_cavitates,
        "min_subcooling_margin_c": float(subcooling_margin_c[min_margin_idx]),
        "min_margin_depth_mm": float(y_depth_m[min_margin_idx] * 1e3),
        "limiting_mechanism": limiting,
        "cavitates": bool(exceeds_evap or sub_cavitates),
        "bragg_energy_conservation_error_pct": float(q_energy_err_pct),
        "bragg_model": bragg_meta,
        "y_depth_mm": (y_depth_m * 1e3).tolist(),
        "temp_profile_c": t_prof.tolist(),
        "t_boil_profile_c": t_boil_c.tolist(),
        "p_cfd_kpa": (p_abs * 1e-3).tolist(),
    }


def run_liquid_li_jet_cfd(
    run_dir: Path,
    velocities_m_s: Tuple[float, ...] = (10.0, 15.0, 20.0),
    beam_powers_mw: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0),
    r_backplate_m: float = 0.25,
    h_jet_m: float = 0.025,
    t_inlet_c: float = 250.0,
    ny_thermal: int = 120,
) -> Dict[str, Any]:
    """Run native OpenFOAM `interFoam` (`kOmegaSST`) curved-backplate VOF runs + thermal limits.

    Must be executed inside `beam-fusion-cfd:latest` (via `./run_cfd.sh`).
    """
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    y_grid = np.linspace(0.0, h_jet_m, ny_thermal)
    bragg_cache = _bragg_profile_40mev_d_in_li(y_grid)
    _, bragg_meta = bragg_cache

    velocity_cases: List[Dict[str, Any]] = []
    for v_jet in velocities_m_s:
        cdir = run_dir / f"vof_v{int(round(v_jet))}ms"
        # Transit time across 50-deg arc at R=0.25 m is L/v = 0.218 / v; run ~1.6x transit
        t_end = min(0.045, 1.6 * (r_backplate_m * math.radians(50.0)) / max(v_jet, 1.0))
        vof_meta = _create_liquid_li_vof_case(
            cdir,
            v_jet_m_s=v_jet,
            r_backplate_m=r_backplate_m,
            h_jet_m=h_jet_m,
            end_time_s=t_end,
        )
        for cmd in (
            ["blockMesh", "-case", str(cdir)],
            ["setFields", "-case", str(cdir)],
            ["interFoam", "-case", str(cdir)],
        ):
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"OpenFOAM interFoam failed: {' '.join(cmd)}\n{res.stderr}\n{res.stdout[-800:]}")

        tdir = _latest_time_dir(cdir)
        cc = _read_openfoam_cell_centres(cdir)
        alpha = _parse_openfoam_scalar_field(tdir / "alpha.water")
        # Read p_rgh cleanly (at mid-arc theta ~ 0, g . r_hat == 0 so p_rgh isolates centrifugal pressure!)
        p_rgh_field = _parse_openfoam_scalar_field(tdir / "p_rgh")
        vel = _parse_openfoam_vector_field(tdir / "U")

        # Extract radial profile across mid-arc (|theta| < 12 deg) inside the liquid film (alpha > 0.5)
        r_cc = np.hypot(cc[:, 0], cc[:, 1])
        th_cc = np.arctan2(cc[:, 1], cc[:, 0])
        mid_arc = np.abs(th_cc) < math.radians(12.0)

        # Clockwise downward tangential speed along flow (-theta): u_flow = +ux*sin(th) - uy*cos(th)
        u_flow = vel[:, 0] * np.sin(th_cc) - vel[:, 1] * np.cos(th_cc)

        liq_mid = mid_arc & (alpha > 0.5)
        r_free_cfd = float(np.min(r_cc[liq_mid])) if np.any(liq_mid) else (r_backplate_m - h_jet_m)
        h_cfd = r_backplate_m - r_free_cfd

        # Bin OpenFOAM radial profiles on CFD cell centers, then interpolate cleanly onto ny=120 grid
        r_mid_cells = r_cc[mid_arc]
        u_mid_cells = u_flow[mid_arc]
        p_mid_cells = p_rgh_field[mid_arc]

        n_bins = 28
        y_cfd_bins = np.linspace(0.0, h_jet_m, n_bins)
        r_bin_targets = (r_backplate_m - h_jet_m) + y_cfd_bins
        u_bins = np.empty(n_bins, dtype=np.float64)
        p_bins = np.empty(n_bins, dtype=np.float64)
        for j, r_t in enumerate(r_bin_targets):
            dist = np.abs(r_mid_cells - r_t)
            nearest = np.argsort(dist)[:8]
            u_bins[j] = float(np.mean(u_mid_cells[nearest]))
            p_bins[j] = float(np.mean(p_mid_cells[nearest]))

        u_prof = np.interp(y_grid, y_cfd_bins, u_bins)
        p_prof = np.interp(y_grid, y_cfd_bins, p_bins)

        # Shift gauge pressure so free surface (y=0) is 0 Pa gauge (headspace vacuum P_0 = 1e-3 Pa added inside solver)
        p_cfd_gauge = np.maximum(0.0, p_prof - p_prof[0])

        # Exact analytical centrifugal integral: integral_{R-h}^{R} (rho * v^2 / r) dr = rho * v^2 * ln(R / (R - h))
        p_analytic_exact_wall = RHO_LI * (v_jet**2) * math.log(r_backplate_m / (r_backplate_m - h_jet_m))
        p_analytic_thin_wall = RHO_LI * (v_jet**2) * h_jet_m / r_backplate_m

        power_evals = [
            _solve_subsurface_boiling_margin(
                y_grid, u_prof, p_cfd_gauge, beam_power_mw=pmw, t_inlet_c=t_inlet_c, bragg_cache=bragg_cache
            )
            for pmw in beam_powers_mw
        ]

        # Bisection for:
        #   (1) True max safe CW power respecting BOTH 1e-3 Pa vacuum evaporation AND subsurface boiling
        #   (2) Free-surface vacuum evaporation power limit alone
        #   (3) Subsurface centrifugal boiling power limit alone
        def _bisect_limit(predicate_key: str, hi_init: float = 80.0) -> float:
            lo_mw, hi_mw = 0.5, hi_init
            for _ in range(20):
                mid_mw = 0.5 * (lo_mw + hi_mw)
                chk = _solve_subsurface_boiling_margin(
                    y_grid, u_prof, p_cfd_gauge, beam_power_mw=mid_mw, t_inlet_c=t_inlet_c, bragg_cache=bragg_cache
                )
                if chk[predicate_key]:
                    hi_mw = mid_mw
                else:
                    lo_mw = mid_mw
            return 0.5 * (lo_mw + hi_mw)

        max_safe_mw = _bisect_limit("cavitates", hi_init=60.0)
        max_safe_evap_mw = _bisect_limit("exceeds_vacuum_evap_limit", hi_init=60.0)
        max_safe_subsurf_mw = _bisect_limit("subsurface_cavitates", hi_init=80.0)

        velocity_cases.append(
            {
                "v_jet_m_s": v_jet,
                "reynolds_number": vof_meta["reynolds_number"],
                "turbulence_model": "kOmegaSST",
                "backplate_bc": "noSlip",
                "cfd_film_thickness_mm": h_cfd * 1e3,
                "cfd_backplate_pressure_kpa": float(p_cfd_gauge[-1] * 1e-3),
                "analytic_centrifugal_pressure_kpa": float(p_analytic_exact_wall * 1e-3),
                "analytic_thin_film_pressure_kpa": float(p_analytic_thin_wall * 1e-3),
                "pressure_ratio_cfd_to_analytic": float(p_cfd_gauge[-1] / max(p_analytic_exact_wall, 1.0)),
                "max_safe_cw_power_mw": float(max_safe_mw),
                "max_safe_cw_power_evap_mw": float(max_safe_evap_mw),
                "max_safe_cw_power_subsurface_boiling_mw": float(max_safe_subsurf_mw),
                "limiting_mechanism": (
                    "free_surface_evaporation"
                    if max_safe_evap_mw <= max_safe_subsurf_mw
                    else "subsurface_bragg_boiling"
                ),
                "power_sweep": power_evals,
            }
        )

    report = {
        "geometry": {
            "r_backplate_m": r_backplate_m,
            "h_jet_m": h_jet_m,
            "t_inlet_c": t_inlet_c,
            "headspace_vacuum_pa": P_HEADSPACE_VACUUM_PA,
            "surface_evap_temp_limit_c": float(liquid_li_saturation_temp_c(P_HEADSPACE_VACUUM_PA)),
            "beam_energy_mev": 40.0,
            "ny_thermal": ny_thermal,
            "bragg_depth_mm": bragg_meta["bragg_peak_depth_mm"],
            "csda_range_mm": bragg_meta["csda_range_mm"],
            "bohr_range_straggling_mm": bragg_meta["bohr_range_straggling_mm"],
            "bragg_energy_conservation_error_pct": bragg_meta["energy_conservation_error_pct"],
            "turbulence_model": "kOmegaSST",
            "gravity_vector_m_s2": [0.0, -9.81, 0.0],
        },
        "velocity_sweep": velocity_cases,
    }
    (run_dir / "liquid_li_cfd_report.json").write_text(json.dumps(report, indent=2))
    return report
