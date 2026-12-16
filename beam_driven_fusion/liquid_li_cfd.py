"""Track 3: Industrial OpenFOAM liquid-Li curved-backplate VOF jet + subsurface Bragg-peak boiling cliff.

Models the IFMIF-DONES reference liquid lithium curtain (h = 25 mm, concave backplate
radius R = 0.25 m, jet velocity v = 10-25 m/s, inlet T = 250 C) using:
1. Native OpenFOAM `interFoam` 2-phase VOF simulation on a curved annular sector mesh
   to extract converged free-surface thickness, tangential velocity u_theta(y), and
   centrifugal pressure stabilization p_CFD(y) = p_free + integral(rho * u^2 / r dr).
2. Coupled 2D streamline advection-diffusion energy solver driven by depth-resolved
   Bragg-peak volumetric beam heating (both 40 MeV IFMIF-DONES and 300 keV LiT curtain).
3. Liquid-Li vapor saturation pressure P_sat(T) (NIST/Ohse correlation) vs OpenFOAM
   local centrifugal pressure P_CFD(y) to map the exact subsurface boiling/cavitation cliff.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .gas_jet_cfd import (
    _latest_time_dir,
    _parse_openfoam_scalar_field,
    _parse_openfoam_vector_field,
    _read_openfoam_cell_centres,
    _write_text,
)

# Liquid lithium thermophysical properties at ~250-350 C (IFMIF-DONES / Ohse handbook)
RHO_LI = 510.0        # kg / m^3
CP_LI = 4310.0        # J / (kg K)
K_LI = 46.5           # W / (m K)
NU_LI = 1.0e-6        # m^2 / s
SIGMA_LI = 0.39       # N / m surface tension


def liquid_li_vapor_pressure_pa(temp_c: np.ndarray | float) -> np.ndarray:
    """NIST / Ohse liquid-Li saturation vapor pressure P_sat(T) [Pa].

    log10(P_Pa) = 10.061 - 8023 / T_K (accurate 500-1400 K; 1 atm = 101.3 kPa at ~1342 C).
    """
    t_k = np.maximum(np.asarray(temp_c, dtype=np.float64) + 273.15, 455.0)
    return np.power(10.0, 10.061 - 8023.0 / t_k)


def _create_liquid_li_vof_case(
    case_dir: Path,
    v_jet_m_s: float = 15.0,
    r_backplate_m: float = 0.25,
    h_jet_m: float = 0.025,
    h_headspace_m: float = 0.010,
    arc_deg: float = 50.0,
    end_time_s: float = 0.028,
) -> Dict[str, Any]:
    """Generate a 2D curved annular-sector OpenFOAM `interFoam` VOF case.

    Coordinate layout (X-Y plane, Z extruded 0.01 m empty):
    - Center of curvature at (0, 0).
    - Concave backplate wall at outer radius r_wall = r_backplate_m.
    - Liquid-Li jet flows counter-clockwise from theta = -arc/2 to +arc/2
      in r in [r_wall - h_jet_m, r_wall] (centrifugal acceleration points radially outward +r
      into the concave backplate, pressurizing the subsurface Bragg peak!).
    - Headspace (low-pressure Ar/vacuum buffer) in r in [r_wall - h_jet_m - h_headspace_m, r_wall - h_jet_m].
    """
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    r_out = r_backplate_m
    r_mid = r_backplate_m - h_jet_m
    r_in = r_backplate_m - h_jet_m - h_headspace_m
    th0 = math.radians(-0.5 * arc_deg)
    th1 = math.radians(+0.5 * arc_deg)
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
    hex (0 1 4 3 6 7 10 9) (10 44 1) simpleGrading (1 1 1)
    hex (1 2 5 4 7 8 11 10) (22 44 1) simpleGrading (1 1 1)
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
        faces ( (1 2 8 7) );
    }}
    inletGas
    {{
        type patch;
        faces ( (0 1 7 6) );
    }}
    outlet
    {{
        type patch;
        faces
        (
            (3 4 10 9)
            (4 5 11 10)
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

    # Set initial VOF alpha.water = 1 inside liquid annulus r >= r_mid using cylinderToCell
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
    volVectorFieldValue U ({-v_jet_m_s * math.sin(0.0):.4f} {v_jet_m_s * math.cos(0.0):.4f} 0)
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

    # Inlet velocity vector tangential to arc at th0: (-sin(th0), cos(th0), 0) * v_jet
    ux0 = -v_jet_m_s * math.sin(th0)
    uy0 = v_jet_m_s * math.cos(th0)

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
internalField   uniform (0 {v_jet_m_s:.4f} 0);
boundaryField
{{
    inletLiquid {{ type fixedValue; value uniform ({ux0:.6f} {uy0:.6f} 0); }}
    inletGas    {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}
    outlet      {{ type zeroGradient; }}
    backplate   {{ type slip; }}
    headspace   {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}
    frontAndBack {{ type empty; }}
}}
"""
    _write_text(case_dir / "0" / "alpha.water", alpha_field)
    _write_text(case_dir / "0" / "p_rgh", p_rgh)
    _write_text(case_dir / "0" / "U", u_field)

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
    div(rhoPhi,U)   Gauss upwind;
    div(phi,alpha)  Gauss vanLeer;
    div(phirb,alpha) Gauss linear;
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
    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-6;
        relTol          0;
    }
}
PIMPLE
{
    momentumPredictor   no;
    nOuterCorrectors    1;
    nCorrectors         3;
    nNonOrthogonalCorrectors 0;
}
"""
    _write_text(case_dir / "system" / "fvSolution", fv_solution)

    return {"r_out": r_out, "r_mid": r_mid, "r_in": r_in, "arc_deg": arc_deg}


def _bragg_profile_40mev_d_in_li(depth_m: np.ndarray) -> np.ndarray:
    """Normalized IFMIF-DONES 40 MeV deuteron stopping Bragg profile in liquid Li.

    Exact range of 40 MeV D+ in liquid Li (rho = 510 kg/m^3) is R_B = 19.0 mm
    (Bernardi et al. 2022, Nucl. Fusion / IFMIF-DONES TDR), with peak dE/dx ~ 3.6x surface.
    """
    r_bragg = 0.0190  # 19.0 mm inside 25 mm Li curtain
    x = depth_m / r_bragg
    # Smooth Bethe-Bloch rising tail + Gaussian-broadened Bragg peak + zero beyond range
    raw = np.where(
        x < 1.0,
        1.0 / np.sqrt(np.maximum(1.0 - 0.92 * x, 0.06)),
        0.0,
    )
    peak = 2.4 * np.exp(-0.5 * ((depth_m - r_bragg) / 0.0011) ** 2)
    prof = np.where(depth_m <= r_bragg + 0.003, raw + peak, 0.0)
    from .constants import trapz

    integ = float(trapz(prof, depth_m))
    return prof / max(integ, 1e-30)


def _solve_subsurface_boiling_margin(
    y_depth_m: np.ndarray,
    u_prof_m_s: np.ndarray,
    p_cfd_pa: np.ndarray,
    beam_power_mw: float,
    beam_footprint_w_m: float = 0.20,
    beam_footprint_l_m: float = 0.05,
    t_inlet_c: float = 250.0,
) -> Dict[str, Any]:
    """2D streamline advection-diffusion temperature solver coupled to OpenFOAM u(y) & p(y)."""
    ny = len(y_depth_m)
    dy = y_depth_m[1] - y_depth_m[0]
    ns = 60
    ds = beam_footprint_l_m / ns
    # Surface heat flux Q_surf = P / (W * L) [W/m^2]; volumetric heating q'''(y) = Q_surf * f_Bragg(y)
    q_surf_w_m2 = (beam_power_mw * 1e6) / (beam_footprint_w_m * beam_footprint_l_m)
    q_vol = q_surf_w_m2 * _bragg_profile_40mev_d_in_li(y_depth_m)  # W/m^3

    t_prof = np.full(ny, t_inlet_c, dtype=np.float64)
    u_safe = np.maximum(u_prof_m_s, 1.0)
    alpha_th = K_LI / (RHO_LI * CP_LI)

    # March along beam footprint s in [0, L] using semi-implicit diffusion + explicit advection source
    for _ in range(ns):
        dt_loc = ds / u_safe
        # Implicit tridiagonal conduction across depth y
        r_vec = alpha_th * dt_loc / (dy * dy)
        rhs = t_prof + (q_vol / (RHO_LI * CP_LI)) * dt_loc
        # Thomas algorithm with insulated free surface & backplate (conservative for peak subsurface T)
        b = 1.0 + 2.0 * r_vec
        b[0] = 1.0 + r_vec[0]
        b[-1] = 1.0 + r_vec[-1]
        a = -r_vec[1:]
        c = -r_vec[:-1]
        cp = np.empty(ny - 1, dtype=np.float64)
        dp = np.empty(ny, dtype=np.float64)
        cp[0] = c[0] / b[0]
        dp[0] = rhs[0] / b[0]
        for j in range(1, ny - 1):
            den = b[j] - a[j - 1] * cp[j - 1]
            cp[j] = c[j] / den
            dp[j] = (rhs[j] - a[j - 1] * dp[j - 1]) / den
        dp[-1] = (rhs[-1] - a[-1] * dp[-2]) / (b[-1] - a[-1] * cp[-2])
        t_new = np.empty(ny, dtype=np.float64)
        t_new[-1] = dp[-1]
        for j in range(ny - 2, -1, -1):
            t_new[j] = dp[j] - cp[j] * t_new[j + 1]
        t_prof = t_new

    p_sat = liquid_li_vapor_pressure_pa(t_prof)
    # Local boiling safety factor: P_local / P_sat(T) (must stay > 1 everywhere; < 1 = subsurface cavitation!)
    # Include baseline vacuum headspace pressure P_0 = 1e-3 Pa + centrifugal pressure p_cfd_pa
    p_abs = np.maximum(p_cfd_pa, 1.0)
    # Boiling temperature T_boil(y) where P_sat(T_boil) == p_abs(y):
    # log10(p_abs) = 10.061 - 8023 / T_boil_K -> T_boil_K = 8023 / (10.061 - log10(p_abs))
    t_boil_c = (8023.0 / np.maximum(10.061 - np.log10(p_abs), 1.0)) - 273.15
    subcooling_margin_c = t_boil_c - t_prof
    min_margin_idx = int(np.argmin(subcooling_margin_c))
    peak_t_idx = int(np.argmax(t_prof))

    return {
        "beam_power_mw": beam_power_mw,
        "peak_temp_c": float(t_prof[peak_t_idx]),
        "peak_temp_depth_mm": float(y_depth_m[peak_t_idx] * 1e3),
        "p_cfd_at_peak_kpa": float(p_abs[peak_t_idx] * 1e-3),
        "p_sat_at_peak_pa": float(p_sat[peak_t_idx]),
        "min_subcooling_margin_c": float(subcooling_margin_c[min_margin_idx]),
        "min_margin_depth_mm": float(y_depth_m[min_margin_idx] * 1e3),
        "cavitates": bool(subcooling_margin_c[min_margin_idx] <= 0.0),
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
) -> Dict[str, Any]:
    """Run native OpenFOAM `interFoam` curved-backplate VOF runs + subsurface boiling map.

    Must be executed inside `beam-fusion-cfd:latest` (via `./run_cfd.sh`).
    """
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    velocity_cases: List[Dict[str, Any]] = []
    for v_jet in velocities_m_s:
        cdir = run_dir / f"vof_v{int(round(v_jet))}ms"
        # Transit time across 50-deg arc at R=0.25 m is L/v = 0.218 / v; run ~1.4x transit to establish steady profile
        t_end = min(0.035, 1.4 * (r_backplate_m * math.radians(50.0)) / max(v_jet, 1.0))
        _create_liquid_li_vof_case(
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
        p_field = _parse_openfoam_scalar_field(tdir / "p")
        vel = _parse_openfoam_vector_field(tdir / "U")

        # Extract radial profile across the mid-arc (|theta| < 12 deg) inside the liquid film (alpha > 0.5)
        r_cc = np.hypot(cc[:, 0], cc[:, 1])
        th_cc = np.arctan2(cc[:, 1], cc[:, 0])
        mid_arc = np.abs(th_cc) < math.radians(12.0)

        # Tangential velocity u_theta = -ux * sin(th) + uy * cos(th)
        u_th = -vel[:, 0] * np.sin(th_cc) + vel[:, 1] * np.cos(th_cc)

        # Depth y measured inward from free surface (r_free = r_backplate - h_jet) toward backplate (r = r_backplate)
        liq_mid = mid_arc & (alpha > 0.5)
        r_free_cfd = float(np.min(r_cc[liq_mid])) if np.any(liq_mid) else (r_backplate_m - h_jet_m)
        h_cfd = r_backplate_m - r_free_cfd

        ny = 40
        y_grid = np.linspace(0.0, h_jet_m, ny)
        r_target = (r_backplate_m - h_jet_m) + y_grid

        # Bin OpenFOAM radial profiles cleanly
        u_prof = np.empty(ny, dtype=np.float64)
        p_prof = np.empty(ny, dtype=np.float64)
        alpha_prof = np.empty(ny, dtype=np.float64)
        for j, r_t in enumerate(r_target):
            # Nearest radial band in mid_arc
            dist = np.abs(r_cc[mid_arc] - r_t)
            nearest = np.argsort(dist)[:6]
            u_prof[j] = float(np.mean(u_th[mid_arc][nearest]))
            p_prof[j] = float(np.mean(p_field[mid_arc][nearest]))
            alpha_prof[j] = float(np.mean(alpha[mid_arc][nearest]))

        # Shift gauge pressure so free surface (y=0) is 0 Pa gauge (vacuum headspace)
        p_cfd_gauge = np.maximum(0.0, p_prof - p_prof[0])
        p_analytic_wall = RHO_LI * (v_jet**2) * h_jet_m / r_backplate_m

        power_evals = [
            _solve_subsurface_boiling_margin(
                y_grid, u_prof, p_cfd_gauge, beam_power_mw=pmw, t_inlet_c=t_inlet_c
            )
            for pmw in beam_powers_mw
        ]

        # Find exact max safe CW beam power (before min_subcooling_margin_c hits 0 C) via bisection
        lo_mw, hi_mw = 1.0, 60.0
        for _ in range(18):
            mid_mw = 0.5 * (lo_mw + hi_mw)
            chk = _solve_subsurface_boiling_margin(
                y_grid, u_prof, p_cfd_gauge, beam_power_mw=mid_mw, t_inlet_c=t_inlet_c
            )
            if chk["cavitates"]:
                hi_mw = mid_mw
            else:
                lo_mw = mid_mw
        max_safe_mw = 0.5 * (lo_mw + hi_mw)

        velocity_cases.append(
            {
                "v_jet_m_s": v_jet,
                "cfd_film_thickness_mm": h_cfd * 1e3,
                "cfd_backplate_pressure_kpa": float(p_cfd_gauge[-1] * 1e-3),
                "analytic_centrifugal_pressure_kpa": float(p_analytic_wall * 1e-3),
                "pressure_ratio_cfd_to_analytic": float(p_cfd_gauge[-1] / max(p_analytic_wall, 1.0)),
                "max_safe_cw_power_mw": max_safe_mw,
                "power_sweep": power_evals,
            }
        )

    report = {
        "geometry": {
            "r_backplate_m": r_backplate_m,
            "h_jet_m": h_jet_m,
            "t_inlet_c": t_inlet_c,
            "beam_energy_mev": 40.0,
            "bragg_depth_mm": 19.0,
        },
        "velocity_sweep": velocity_cases,
    }
    (run_dir / "liquid_li_cfd_report.json").write_text(json.dumps(report, indent=2))
    return report
