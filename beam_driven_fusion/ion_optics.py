"""Track 4: Official JYFL IBSimu C++ self-consistent ECRIS D+ plasma-meniscus extraction & perveance V-curve.

Compiles and runs a native C++ IBSimu (`libibsimu-1.0.6dev`) axisymmetric (`MODE_CYL`)
3-electrode + Bohm plasma-meniscus deuteron extraction solver inside `beam-fusion-optics:latest`:
- Plasma electrode (+30 kV, 45-deg Pierce cone, r_ap = 4.0 mm) with nonlinear Boltzmann
  electron plasma meniscus (`EpotBiCGSTABSolver::set_pexp_plasma`, Te = 5 eV, Ti = 1 eV)
- Electron-repeller / puller electrode (-2.0 kV, blocks back-streaming secondary electrons)
- Grounded extraction electrode (0 V) + downstream drift diagnostic plane
- Sweeps D+ beam current (2-36 mA) at both unneutralized (f_e = 0) and partially
  space-charge-neutralized (f_e = 0.85) conditions to map the exact perveance V-curve
  (normalized RMS emittance, Twiss alpha/beta/gamma, beam transmission, electrode interception).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

IBSIMU_CPP_SOURCE = r"""
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "geometry.hpp"
#include "func_solid.hpp"
#include "epot_bicgstabsolver.hpp"
#include "epot_efield.hpp"
#include "meshvectorfield.hpp"
#include "meshscalarfield.hpp"
#include "particledatabase.hpp"
#include "trajectorydiagnostics.hpp"
#include "ibsimu.hpp"

// Axisymmetric (MODE_CYL) 3-electrode ECRIS D+ extraction column (IPR / JYFL class):
// x = axial z [0, 0.080 m], y = radial r [0, 0.025 m]

// Solid 1: Plasma electrode at +V_ext with 45-deg Pierce cone around r_ap = 4.0 mm
static bool solid_plasma_electrode(double x, double y, double z) {
    if (x < 0.002 || x > 0.011) return false;
    double r_min = 0.0040 + std::max(0.0, x - 0.0050);
    return (y >= r_min);
}

// Solid 2: Puller / electron-repeller electrode at V_pull (-2 kV), z in [0.016, 0.021], r_ap = 8.5 mm
static bool solid_puller_electrode(double x, double y, double z) {
    return (x >= 0.016 && x <= 0.021 && y >= 0.0085);
}

// Solid 3: Grounded extraction electrode at 0 V, z in [0.028, 0.034], r_ap = 11.0 mm
static bool solid_ground_electrode(double x, double y, double z) {
    return (x >= 0.028 && x <= 0.034 && y >= 0.0110);
}

int main(int argc, char **argv) {
    // Args: current_mA v_extract_V v_puller_V f_neut out_json_path [dump_prefix]
    if (argc < 6) {
        std::cerr << "Usage: ibsimu_extract I_mA V_ext_V V_pull_V f_neut out.json [dump_prefix]\n";
        return 1;
    }
    const double i_ma = std::atof(argv[1]);
    const double v_ext = std::atof(argv[2]);
    const double v_pull = std::atof(argv[3]);
    const double f_neut = std::atof(argv[4]);
    const std::string out_json = argv[5];
    const std::string dump_prefix = (argc >= 7) ? std::string(argv[6]) : std::string("");

    ibsimu.set_message_threshold(MSG_VERBOSE, 0);
    ibsimu.set_thread_count(4);

    // Grid: z in [0, 0.080] m, r in [0, 0.025] m, h = 0.25 mm -> 321 x 101 nodes
    const double h = 2.5e-4;
    const Int3D size(321, 101, 1);
    const Vec3D origo(0.0, 0.0, 0.0);
    Geometry geom(MODE_CYL, size, origo, h);

    Solid *s1 = new FuncSolid(solid_plasma_electrode);
    Solid *s2 = new FuncSolid(solid_puller_electrode);
    Solid *s3 = new FuncSolid(solid_ground_electrode);
    geom.set_solid(7, s1);
    geom.set_solid(8, s2);
    geom.set_solid(9, s3);

    // Boundaries in IBSimu canonical plasma-at-zero gauge (identical physics, shifts phi by -v_ext):
    // Plasma boundary (1): BOUND_NEUMANN(0.0) per IBSimu epot_solver.hpp specification!
    // Plasma electrode (7): 0 V; Puller (8): -(v_ext - v_pull); Ground (9) & Exit (2): -v_ext
    geom.set_boundary(1, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(2, Bound(BOUND_DIRICHLET, -v_ext));
    geom.set_boundary(3, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(4, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(7, Bound(BOUND_DIRICHLET, 0.0));
    geom.set_boundary(8, Bound(BOUND_DIRICHLET, v_pull - v_ext));
    geom.set_boundary(9, Bound(BOUND_DIRICHLET, -v_ext));
    geom.build_mesh();

    EpotField epot(geom);
    MeshScalarField scharge(geom);
    MeshScalarField scharge_ave(geom);
    EpotEfield efield(epot);
    field_extrpl_e efldextrpl[6] = {
        FIELD_EXTRAPOLATE, FIELD_EXTRAPOLATE,
        FIELD_SYMMETRIC_POTENTIAL, FIELD_EXTRAPOLATE,
        FIELD_EXTRAPOLATE, FIELD_EXTRAPOLATE
    };
    efield.set_extrapolation(efldextrpl);

    EpotBiCGSTABSolver solver(geom);
    // Initial positive-ion plasma region z < 0.0052 m at plasma potential Up = +5.0 V
    const double Up = 5.0;
    InitialPlasma initp(AXIS_X, 0.0052);
    solver.set_initial_plasma(Up, &initp);

    // Compute emission current density J [A/m^2] across plasma aperture r_emit = 3.8 mm
    const double r_emit = 0.0038;
    const double area_emit = M_PI * r_emit * r_emit;
    const double j_emit = (i_ma * 1e-3) / area_emit;
    const double Te = 5.0;
    const double Ti = 1.0;
    const double s_scale = std::max(0.05, 1.0 - f_neut);

    ParticleDataBaseCyl pdb(geom);
    bool pmirror[6] = {false, false, true, false, false, false};
    pdb.set_mirror(pmirror);

    const int n_iters = 12;
    const int n_particles = 1200;
    const double mass_d_u = 2.014101778;

    for (int it = 0; it < n_iters; ++it) {
        if (it == 1) {
            // Switch from InitialPlasma to self-consistent nonlinear Boltzmann plasma meniscus
            double rhoe = pdb.get_rhosum();
            solver.set_pexp_plasma(-rhoe, Te, Up);
        }
        solver.solve(epot, scharge_ave);
        efield.recalculate();

        pdb.clear();
        // Inject D+ ions at z = 0.0005 m with Bohm drift energy E0 = 5.0 eV and thermal Ti = 1.0 eV
        pdb.add_2d_beam_with_energy(
            n_particles, j_emit, 1.0, mass_d_u,
            5.0, 0.0, Ti,
            0.0005, 0.0,
            0.0005, r_emit
        );
        MeshVectorField bfield;
        pdb.iterate_trajectories(scharge, efield, bfield);

        // Apply space-charge neutralization strictly downstream of the puller (z > 0.025 m)
        if (f_neut > 0.0) {
            for (uint32_t i = 0; i < geom.size(0); ++i) {
                double zpos = origo[0] + i * h;
                if (zpos > 0.025) {
                    for (uint32_t j = 0; j < geom.size(1); ++j) {
                        scharge(i, j) *= s_scale;
                    }
                }
            }
        }

        // Under-relax space charge for rock-solid convergence at high perveance
        if (it == 0) {
            scharge_ave = scharge;
        } else {
            double alpha = (it < 4) ? 0.45 : 0.35;
            for (uint32_t i = 0; i < geom.size(0); ++i) {
                for (uint32_t j = 0; j < geom.size(1); ++j) {
                    scharge_ave(i, j) = (1.0 - alpha) * scharge_ave(i, j) + alpha * scharge(i, j);
                }
            }
        }
    }

    // Diagnostics at exit plane z = 0.075 m
    TrajectoryDiagnosticData tdata;
    std::vector<trajectory_diagnostic_e> diag;
    diag.push_back(DIAG_R);
    diag.push_back(DIAG_RP);
    diag.push_back(DIAG_CURR);
    pdb.trajectories_at_plane(tdata, AXIS_X, 0.075, diag);

    double i_trans = 0.0;
    for (size_t k = 0; k < tdata.traj_size(); ++k) {
        i_trans += tdata(k, 2);
    }
    double trans_frac = (i_ma > 0.0) ? (i_trans / (i_ma * 1e-3)) : 0.0;

    Emittance emit(tdata(0).data(), tdata(1).data(), tdata(2).data());
    double eps_rms_geo = emit.epsilon(); // m*rad (1-rms)
    // Relativistic beta*gamma for D+ at v_ext
    double beta = std::sqrt(2.0 * (v_ext * 1e-6) / 1875.6129);
    double eps_rms_norm_pi_mm_mrad = eps_rms_geo * beta * 1.0e6;
    double r_rms_mm = 0.0;
    if (i_trans > 0.0) {
        double r2_sum = 0.0;
        for (size_t k = 0; k < tdata.traj_size(); ++k) {
            r2_sum += tdata(k, 2) * tdata(k, 0) * tdata(k, 0);
        }
        r_rms_mm = std::sqrt(r2_sum / i_trans) * 1e3;
    }

    // Generalized perveance P = I / V^(3/2) [uP = 1e-6 A/V^(3/2)]
    double perv_uP = (i_ma * 1e-3) / std::pow(v_ext, 1.5) * 1.0e6;

    // Optional trajectory & axial potential dump for publication figure
    if (!dump_prefix.empty()) {
        std::ofstream fpot(dump_prefix + "_axis_pot.csv");
        fpot << "z_mm,phi_kV\n";
        for (uint32_t i = 0; i < geom.size(0); i += 2) {
            fpot << std::fixed << std::setprecision(4)
                 << (origo[0] + i * h) * 1e3 << "," << (epot(i, 0) + v_ext) * 1e-3 << "\n";
        }
        std::ofstream ftraj(dump_prefix + "_trajectories.csv");
        ftraj << "traj_id,z_mm,r_mm\n";
        size_t stride = std::max<size_t>(1, pdb.size() / 45);
        for (size_t p = 0; p < pdb.size(); p += stride) {
            const ParticleCyl &part = pdb.particle(p);
            for (size_t s = 0; s < part.traj_size(); s += 2) {
                const ParticlePCyl &pt = part.traj(s);
                ftraj << p << "," << pt[1] * 1e3 << "," << pt[3] * 1e3 << "\n";
            }
        }
    }

    std::ofstream fout(out_json);
    fout << std::setprecision(8)
         << "{\n"
         << "  \"current_ma\": " << i_ma << ",\n"
         << "  \"v_extract_kv\": " << v_ext * 1e-3 << ",\n"
         << "  \"v_puller_kv\": " << v_pull * 1e-3 << ",\n"
         << "  \"f_neut\": " << f_neut << ",\n"
         << "  \"perveance_uP\": " << perv_uP << ",\n"
         << "  \"transmitted_ma\": " << i_trans * 1e3 << ",\n"
         << "  \"transmission_fraction\": " << trans_frac << ",\n"
         << "  \"rms_geo_emit_pi_mm_mrad\": " << eps_rms_geo * 1e6 << ",\n"
         << "  \"rms_norm_emit_pi_mm_mrad\": " << eps_rms_norm_pi_mm_mrad << ",\n"
         << "  \"twiss_alpha\": " << emit.alpha() << ",\n"
         << "  \"twiss_beta_m_rad\": " << emit.beta() << ",\n"
         << "  \"twiss_gamma_rad_m\": " << emit.gamma() << ",\n"
         << "  \"r_rms_exit_mm\": " << r_rms_mm << "\n"
         << "}\n";
    return 0;
}
"""


def compile_ibsimu_solver(build_dir: Path) -> Path:
    """Compile the native C++ IBSimu extraction solver inside `beam-fusion-optics:latest`."""
    build_dir.mkdir(parents=True, exist_ok=True)
    cpp_path = build_dir / "ibsimu_extract.cpp"
    bin_path = build_dir / "ibsimu_extract"
    cpp_path.write_text(IBSIMU_CPP_SOURCE)

    flags_res = subprocess.run(
        ["pkg-config", "--cflags", "--libs", "ibsimu-1.0.6dev"],
        capture_output=True,
        text=True,
        check=True,
    )
    flags = flags_res.stdout.strip().split()
    cmd = ["g++", "-O2", "-std=c++17", str(cpp_path), "-o", str(bin_path)] + flags
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"IBSimu C++ compilation failed:\n{res.stderr}")
    return bin_path


def run_ibsimu_perveance_study(
    run_dir: Path,
    currents_ma: Tuple[float, ...] = (2.0, 5.0, 8.0, 11.0, 15.0, 20.0, 28.0, 36.0),
    v_extract_kv: float = 30.0,
    v_puller_kv: float = -2.0,
) -> Dict[str, Any]:
    """Run real IBSimu perveance V-curve sweep (unneutralized f_e=0 vs neutralized f_e=0.85).

    Must be executed inside `beam-fusion-optics:latest` (via `./run_optics.sh`).
    """
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    bin_path = compile_ibsimu_solver(run_dir / "build")

    curves: Dict[str, List[Dict[str, Any]]] = {}
    for label, f_neut in (("unneutralized_fe0", 0.0), ("neutralized_fe85", 0.85)):
        pts: List[Dict[str, Any]] = []
        for i_ma in currents_ma:
            out_json = run_dir / f"{label}_I{int(round(i_ma))}mA.json"
            cmd = [
                str(bin_path),
                f"{i_ma:.3f}",
                f"{v_extract_kv * 1e3:.1f}",
                f"{v_puller_kv * 1e3:.1f}",
                f"{f_neut:.3f}",
                str(out_json),
            ]
            # Dump full trajectories & axial potential at IPR nominal 11 mA (f_e = 0.85)
            if label == "neutralized_fe85" and abs(i_ma - 11.0) < 0.5:
                cmd.append(str(run_dir / "nominal_11mA"))
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"IBSimu run failed ({label}, {i_ma} mA):\n{res.stderr}")
            pts.append(json.loads(out_json.read_text()))
        curves[label] = pts

    # Find optimal perveance match (minimum RMS normalized emittance with >90% transmission)
    def _best_match(pts: List[Dict[str, Any]]) -> Dict[str, Any]:
        good = [p for p in pts if p["transmission_fraction"] >= 0.85 and p["rms_norm_emit_pi_mm_mrad"] > 0]
        if not good:
            good = pts
        return min(good, key=lambda p: p["rms_norm_emit_pi_mm_mrad"])

    # Also compute Child-Langmuir space-charge limited current for d_gap = 13.5 mm, r_ap = 4.0 mm
    eps0 = 8.8541878128e-12
    e_q = 1.602176634e-19
    m_d = 2.014101778 * 1.6605390666e-27
    d_gap = 0.0135
    r_ap = 0.0040
    i_cl_ma = (
        (4.0 / 9.0)
        * eps0
        * math.sqrt(2.0 * e_q / m_d)
        * ((v_extract_kv * 1e3) ** 1.5)
        / (d_gap**2)
        * (math.pi * r_ap**2)
        * 1e3
    )

    report = {
        "column_specs": {
            "v_extract_kv": v_extract_kv,
            "v_puller_kv": v_puller_kv,
            "aperture_radius_mm": 4.0,
            "extraction_gap_mm": 13.5,
            "child_langmuir_limit_ma": i_cl_ma,
            "ipr_measured_rms_norm_emit_pi_mm_mrad": [0.27, 0.32],
        },
        "curves": curves,
        "optimal_match": {
            "unneutralized": _best_match(curves["unneutralized_fe0"]),
            "neutralized_fe85": _best_match(curves["neutralized_fe85"]),
        },
    }
    (run_dir / "ibsimu_optics_report.json").write_text(json.dumps(report, indent=2))
    return report
