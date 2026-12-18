"""Track 4: Official JYFL IBSimu C++ self-consistent ECRIS D+ plasma-meniscus extraction & perveance V-curve.

Compiles and runs a native C++ IBSimu (`libibsimu-1.0.6dev`) axisymmetric (`MODE_CYL`)
4-electrode accel-decel + Bohm plasma-meniscus deuteron extraction solver inside
`beam-fusion-optics:latest`:
- Enclosed plasma chamber (`z in [0, 3.5 mm], r_chamber = 8.0 mm`, `BOUND_NEUMANN` at `z = 0`)
  and Plasma Electrode (`V = 0 V` plasma gauge / `+30 kV` lab, `0.5 mm` lip at `z = 3.5..4.0 mm`
  with `r_ap = 4.0 mm`, `45 deg` Pierce cone to `z = 6.0 mm`) with nonlinear Boltzmann
  electron plasma meniscus (`EpotBiCGSTABSolver::set_pexp_plasma`, `Ep = 5 eV`, `Ti = 2 eV`,
  `Te = 5 eV`, `Up = +5 V`)
- Extraction / Puller electrode (`-32 kV` plasma gauge / `-2 kV` lab, `z in [16, 20 mm]`,
  `r_ap = 6.5 mm`, extraction gap `d_gap = 12.0 mm`, `V_gap = 32 kV`)
- Electron Suppressor electrode (`-34 kV` plasma gauge / `-4 kV` lab, `z in [26, 30 mm]`,
  `r_ap = 8.0 mm`, blocks back-streaming secondary electrons)
- Grounded electrode (`-30 kV` plasma gauge / `0 V` lab, `z in [36, 42 mm]`, `r_ap = 9.0 mm`)
  followed by field-free drift (`z in [42, 65 mm]`, diagnostic plane at `z = 60 mm`)
- Decaying axial 2.45 GHz ECRIS solenoid magnetic field (`B_z(z) = 87.5 mT * exp(-(z/25 mm)^2)`
  with divergence-free paraxial `B_r(r, z) = -(r/2) dB_z/dz`) via `VectorField`
- True cylindrical-to-Cartesian `(x, x')` RMS emittance via `EmittanceConv` (`DIAG_R`,
  `DIAG_RP`, `DIAG_AP`, `DIAG_CURR`) folding Busch azimuthal rotation into emittance
- Space-charge compensation (`f_e = 0.85`) applied strictly downstream of the ground
  electrode (`z > 42 mm`), never inside the accel-decel extraction gaps
- 20 self-consistent Vlasov-Poisson iterations with `0.5` space-charge under-relaxation
  and logged final-iteration potential convergence residuals.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .constants import AMU_KG, E_CHARGE, EPS0, M_D_U, PI

# Exact column geometry constants (shared between C++ solver, Child-Langmuir check, and JSON metadata)
DOMAIN_Z_MIN_M = 0.0
DOMAIN_Z_MAX_M = 0.0650
DOMAIN_R_MIN_M = 0.0
DOMAIN_R_MAX_M = 0.0240
MESH_H_M = 0.000125  # 0.125 mm -> 521 x 193 = 100,553 nodes (exact integer alignment on all electrodes)
GRID_NZ = 521
GRID_NR = 193

PE_Z_MIN_M = 0.0
PE_Z_LIP_START_M = 0.0035
PE_Z_LIP_END_M = 0.0040
PE_Z_MAX_M = 0.0060
PE_R_CHAMBER_M = 0.0080
PE_R_AP_M = 0.0040
PE_R_CHAMFER_END_M = 0.0060

PULLER_Z_MIN_M = 0.0160
PULLER_Z_MAX_M = 0.0200
PULLER_R_AP_M = 0.0065

SUPPRESSOR_Z_MIN_M = 0.0260
SUPPRESSOR_Z_MAX_M = 0.0300
SUPPRESSOR_R_AP_M = 0.0080

GROUND_Z_MIN_M = 0.0360
GROUND_Z_MAX_M = 0.0420
GROUND_R_AP_M = 0.0090

DIAG_EXTRACTION_Z_M = 0.0065
DIAG_EXIT_Z_M = 0.0600
NEUT_START_Z_M = GROUND_Z_MAX_M  # 0.0420 m: strictly downstream of ground electrode

# Exact extraction gap from plasma electrode extraction lip (z = 4.0 mm) to puller front face (z = 16.0 mm)
EXTRACTION_GAP_M = PULLER_Z_MIN_M - PE_Z_LIP_END_M  # 0.0120 m (12.0 mm)

ECRIS_B0_TESLA = 0.0875  # 87.5 mT (2.45 GHz ECR resonance field)
ECRIS_B_DECAY_LEN_M = 0.0250  # 25.0 mm axial Gaussian decay length

IBSIMU_CPP_SOURCE = r"""
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "geometry.hpp"
#include "func_solid.hpp"
#include "epot_bicgstabsolver.hpp"
#include "epot_efield.hpp"
#include "meshscalarfield.hpp"
#include "vectorfield.hpp"
#include "particledatabase.hpp"
#include "trajectorydiagnostics.hpp"
#include "ibsimu.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kElementaryCharge = 1.602176634e-19;
constexpr double kAmuKg = 1.66053906660e-27;
constexpr double kMassDeuteronU = 2.014101778;
constexpr double kMassDeuteronMeV = 1875.61294257;

// Axisymmetric (MODE_CYL) 4-electrode accel-decel ECRIS D+ extraction column:
// x = axial z in [0, 0.065 m], y = radial r in [0, 0.024 m], h = 0.125 mm (521 x 193)

// Solid 7: Plasma electrode at 0 V (plasma gauge, +30 kV lab).
// Extends back to z = 0.0 enclosing the plasma chamber (r_chamber = 8.0 mm for z < 3.5 mm),
// steps to thin extraction lip r_ap = 4.0 mm (z in [3.5, 4.0 mm]), and opens at a 45-deg
// Pierce chamfer to r = 6.0 mm at z = 6.0 mm.
static bool solid_plasma_electrode(double x, double y, double z) {
    (void)z;
    if (x > 0.0060) return false;
    if (x < 0.0035) return (y >= 0.0080);
    double r_min = 0.0040 + std::max(0.0, x - 0.0040);
    return (y >= r_min);
}

// Solid 8: Extraction / Puller electrode at -32 kV (plasma gauge, -2 kV lab),
// z in [0.0160, 0.0200 m], r_ap = 6.5 mm.
static bool solid_puller_electrode(double x, double y, double z) {
    (void)z;
    return (x >= 0.0160 && x <= 0.0200 && y >= 0.0065);
}

// Solid 9: Electron Suppressor electrode at -34 kV (plasma gauge, -4 kV lab),
// z in [0.0260, 0.0300 m], r_ap = 8.0 mm.
static bool solid_suppressor_electrode(double x, double y, double z) {
    (void)z;
    return (x >= 0.0260 && x <= 0.0300 && y >= 0.0080);
}

// Solid 10: Grounded electrode at -30 kV (plasma gauge, 0 V lab),
// z in [0.0360, 0.0420 m], r_ap = 9.0 mm.
static bool solid_ground_electrode(double x, double y, double z) {
    (void)z;
    return (x >= 0.0360 && x <= 0.0420 && y >= 0.0090);
}

// Analytical divergence-free paraxial ECRIS solenoid fringe field:
// B_z(z) = B_0 * exp(-(z / L_B)^2), B_r(r, z) = -(r/2) dB_z/dz = (r * z / L_B^2) * B_z(z).
class SolenoidBField : public VectorField {
    double _b0;
    double _lb;

public:
    SolenoidBField(double b0_tesla, double decay_len_m)
        : _b0(b0_tesla), _lb(decay_len_m) {}
    virtual ~SolenoidBField() {}

    virtual const Vec3D operator()(const Vec3D &x) const override {
        // MODE_CYL: x[0] = axial z, x[1] = radial r; returns (B_z, B_r, B_theta)
        const double z_ax = x[0];
        const double r_rad = x[1];
        const double u = z_ax / _lb;
        const double bz = _b0 * std::exp(-u * u);
        const double br = (r_rad * z_ax / (_lb * _lb)) * bz;
        return Vec3D(bz, br, 0.0);
    }
};

} // namespace

int main(int argc, char **argv) {
    // Args: current_mA v_extract_V v_puller_V v_suppressor_V f_neut b0_tesla out_json_path [dump_prefix]
    if (argc < 8) {
        std::cerr << "Usage: ibsimu_extract I_mA V_ext_V V_pull_V V_supp_V f_neut B0_T out.json [dump_prefix]\n";
        return 1;
    }
    const double i_ma = std::atof(argv[1]);
    const double v_ext = std::atof(argv[2]);    // +30000 V (final beam acceleration voltage)
    const double v_pull = std::atof(argv[3]);   // -2000 V lab (-32000 V plasma gauge)
    const double v_supp = std::atof(argv[4]);   // -4000 V lab (-34000 V plasma gauge)
    const double f_neut = std::atof(argv[5]);   // downstream neutralization fraction (z > 0.042 m)
    const double b0_tesla = std::atof(argv[6]); // 0.0875 T (2.45 GHz ECR resonance field)
    const std::string out_json = argv[7];
    const std::string dump_prefix = (argc >= 9) ? std::string(argv[8]) : std::string("");

    ibsimu.set_message_threshold(MSG_VERBOSE, 0);
    ibsimu.set_thread_count(4);

    // Grid: z in [0, 0.065] m, r in [0, 0.024] m, h = 0.125 mm -> 521 x 193 = 100,553 nodes
    const double h = 1.25e-4;
    const Int3D size(521, 193, 1);
    const Vec3D origo(0.0, 0.0, 0.0);
    Geometry geom(MODE_CYL, size, origo, h);

    Solid *s1 = new FuncSolid(solid_plasma_electrode);
    Solid *s2 = new FuncSolid(solid_puller_electrode);
    Solid *s3 = new FuncSolid(solid_suppressor_electrode);
    Solid *s4 = new FuncSolid(solid_ground_electrode);
    geom.set_solid(7, s1);
    geom.set_solid(8, s2);
    geom.set_solid(9, s3);
    geom.set_solid(10, s4);

    // Boundaries in IBSimu canonical plasma-at-zero gauge (shifts lab phi by -v_ext):
    // Boundary 1 (z = 0, plasma inlet r < 8 mm): BOUND_NEUMANN(0.0)
    // Boundary 2 (z = 0.065 m, grounded exit):   BOUND_DIRICHLET(-v_ext)
    // Boundary 3 (r = 0, symmetry axis):         BOUND_NEUMANN(0.0)
    // Boundary 4 (r = 0.024 m, outer radial):    BOUND_NEUMANN(0.0)
    // Solid 7 (Plasma electrode):                0.0 V
    // Solid 8 (Puller):                          v_pull - v_ext (-32,000 V)
    // Solid 9 (Electron suppressor):             v_supp - v_ext (-34,000 V)
    // Solid 10 (Ground):                         -v_ext         (-30,000 V)
    geom.set_boundary(1, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(2, Bound(BOUND_DIRICHLET, -v_ext));
    geom.set_boundary(3, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(4, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(7, Bound(BOUND_DIRICHLET, 0.0));
    geom.set_boundary(8, Bound(BOUND_DIRICHLET, v_pull - v_ext));
    geom.set_boundary(9, Bound(BOUND_DIRICHLET, v_supp - v_ext));
    geom.set_boundary(10, Bound(BOUND_DIRICHLET, -v_ext));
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

    SolenoidBField bfield(b0_tesla, 0.025);

    EpotBiCGSTABSolver solver(geom);
    // Initial positive-ion plasma boundary right at extraction lip z = 4.0 mm, Up = +5.0 V
    const double Up = 5.0;
    const double Ep = 5.0;  // Bohm drift energy [eV] (>= Te/2 = 2.5 eV)
    const double Tp = 0.0;  // Longitudinal temperature [eV] (exact Bohm v_0 per plasmacyl)
    const double Ti = 2.0;  // Transverse ion temperature [eV]
    const double Te = 5.0;  // Plasma electron temperature [eV]
    InitialPlasma initp(AXIS_X, 0.0040);
    solver.set_initial_plasma(Up, &initp);

    // Emission current density J [A/m^2] normalized to extraction aperture r_ap = 4.0 mm.
    // Beam is emitted across the full enclosed plasma chamber (r in [0, 7.9375 mm]) right at
    // z = 0.0 (BOUND_NEUMANN boundary) for exact Liouville thermal replenishment at the lip
    // and zero unneutralized gap behind the emission plane.
    const double r_ap = 0.0040;
    const double r_emit = 0.0080 - 0.5 * h;
    const double area_ap = kPi * r_ap * r_ap;
    const double j_emit = (i_ma * 1e-3) / area_ap;
    const double m_d_kg = kMassDeuteronU * kAmuKg;
    const double v_0 = std::sqrt(2.0 * kElementaryCharge * Ep / m_d_kg);
    const double rho_bg_analytic = j_emit / v_0; // Exact ion charge density J / v_0 [C/m^3]
    const double s_scale = std::max(0.0, 1.0 - f_neut);

    ParticleDataBaseCyl pdb(geom);
    bool pmirror[6] = {false, false, true, false, false, false};
    pdb.set_mirror(pmirror);

    const int n_iters = 20;
    const uint32_t n_particles = 8000;
    const uint32_t nx = geom.size(0);
    const uint32_t ny = geom.size(1);
    std::vector<double> epot_prev(static_cast<size_t>(nx) * ny, 0.0);

    double rho_bg_used = rho_bg_analytic;
    double final_max_dphi = 0.0;
    double final_rms_dphi = 0.0;
    const double v_gap = std::abs(v_ext - v_pull); // 32,000 V extraction gap

    for (int it = 0; it < n_iters; ++it) {
        if (it == 1) {
            // Switch from InitialPlasma to self-consistent nonlinear Boltzmann plasma meniscus
            const double rho_pdb = pdb.get_rhosum();
            rho_bg_used = (rho_pdb > 0.0) ? rho_pdb : rho_bg_analytic;
            solver.set_pexp_plasma(-rho_bg_used, Te, Up);
        }

        for (uint32_t i = 0; i < nx; ++i) {
            for (uint32_t j = 0; j < ny; ++j) {
                epot_prev[static_cast<size_t>(i) * ny + j] = epot(i, j);
            }
        }

        solver.solve(epot, scharge_ave);

        double max_dphi = 0.0;
        double sum_sq_dphi = 0.0;
        for (uint32_t i = 0; i < nx; ++i) {
            for (uint32_t j = 0; j < ny; ++j) {
                double diff = std::abs(epot(i, j) - epot_prev[static_cast<size_t>(i) * ny + j]);
                if (diff > max_dphi) max_dphi = diff;
                sum_sq_dphi += diff * diff;
            }
        }
        final_max_dphi = max_dphi;
        final_rms_dphi = std::sqrt(sum_sq_dphi / static_cast<double>(static_cast<size_t>(nx) * ny));

        efield.recalculate();

        pdb.clear();
        // Inject D+ ions right on z = 0.0 plasma boundary across enclosed chamber r in [0, r_emit]
        pdb.add_2d_beam_with_energy(
            n_particles, j_emit, 1.0, kMassDeuteronU,
            Ep, Tp, Ti,
            0.0, 0.0,
            0.0, r_emit
        );
        pdb.iterate_trajectories(scharge, efield, bfield);

        // Apply space-charge compensation STRICTLY downstream of ground electrode (z > 0.0420 m)
        if (f_neut > 0.0) {
            for (uint32_t i = 0; i < nx; ++i) {
                double zpos = origo[0] + i * h;
                if (zpos > 0.0420) {
                    for (uint32_t j = 0; j < ny; ++j) {
                        scharge(i, j) *= s_scale;
                    }
                }
            }
        }

        // Smooth 0.5 under-relaxation on space charge for self-consistent meniscus convergence
        if (it == 0) {
            scharge_ave = scharge;
        } else {
            const double alpha = 0.5;
            for (uint32_t i = 0; i < nx; ++i) {
                for (uint32_t j = 0; j < ny; ++j) {
                    scharge_ave(i, j) = (1.0 - alpha) * scharge_ave(i, j) + alpha * scharge(i, j);
                }
            }
        }
    }

    // Check for backward-reflected trajectories terminating near z = 0
    size_t n_back_reflected = 0;
    for (size_t p = 0; p < pdb.size(); ++p) {
        const ParticleCyl &part = pdb.particle(p);
        if (part.traj_size() > 1) {
            const ParticlePCyl &end_pt = part.traj(part.traj_size() - 1);
            if (end_pt[1] <= 0.0005) {
                ++n_back_reflected;
            }
        }
    }
    const double back_reflected_frac = (pdb.size() > 0)
        ? static_cast<double>(n_back_reflected) / static_cast<double>(pdb.size())
        : 0.0;

    // Extraction-aperture exit diagnostic plane at z = 0.0065 m (just downstream of plasma electrode)
    TrajectoryDiagnosticData tdata_ext;
    std::vector<trajectory_diagnostic_e> diag_ext;
    diag_ext.push_back(DIAG_CURR);
    pdb.trajectories_at_plane(tdata_ext, AXIS_X, 0.0065, diag_ext);
    double i_extracted = 0.0;
    for (size_t k = 0; k < tdata_ext.traj_size(); ++k) {
        i_extracted += tdata_ext(k, 0);
    }

    // Exit drift diagnostic plane at z = 0.060 m (downstream of ground electrode z = 0.036..0.042 m)
    TrajectoryDiagnosticData tdata;
    std::vector<trajectory_diagnostic_e> diag;
    diag.push_back(DIAG_R);
    diag.push_back(DIAG_RP);
    diag.push_back(DIAG_AP);
    diag.push_back(DIAG_CURR);
    pdb.trajectories_at_plane(tdata, AXIS_X, 0.0600, diag);

    double i_trans = 0.0;
    for (size_t k = 0; k < tdata.traj_size(); ++k) {
        i_trans += tdata(k, 3);
    }
    const double trans_frac = (i_extracted > 0.0) ? (i_trans / i_extracted) : 0.0;
    const double ext_vs_nom = (i_ma > 0.0) ? (i_extracted / (i_ma * 1e-3)) : 0.0;

    // True cylindrical-to-Cartesian (x, x') RMS emittance via EmittanceConv (includes skew DIAG_AP)
    double eps_rms_geo = 0.0;
    double twiss_alpha = 0.0;
    double twiss_beta = 0.0;
    double twiss_gamma = 0.0;
    if (tdata.traj_size() >= 2 && i_trans > 0.0) {
        EmittanceConv emit(
            100, 100,
            tdata(0).data(), tdata(1).data(), tdata(2).data(), tdata(3).data()
        );
        eps_rms_geo = emit.epsilon(); // true Cartesian x-x' 1-rms unnormalized emittance [m*rad]
        twiss_alpha = emit.alpha();
        twiss_beta = emit.beta();
        twiss_gamma = emit.gamma();
    }

    // Exact relativistic beta*gamma for D+ at final kinetic energy v_ext
    const double gamma_rel = 1.0 + (v_ext * 1e-6) / kMassDeuteronMeV;
    const double beta_gamma = std::sqrt(std::max(0.0, gamma_rel * gamma_rel - 1.0));
    const double eps_rms_norm_pi_mm_mrad = eps_rms_geo * beta_gamma * 1.0e6;

    double r_rms_mm = 0.0;
    if (i_trans > 0.0) {
        double r2_sum = 0.0;
        for (size_t k = 0; k < tdata.traj_size(); ++k) {
            r2_sum += tdata(k, 3) * tdata(k, 0) * tdata(k, 0);
        }
        r_rms_mm = std::sqrt(r2_sum / i_trans) * 1e3;
    }
    const double x_rms_mm = r_rms_mm / std::sqrt(2.0);

    // Generalized extraction perveance P = I_extracted / V_gap^(3/2) [uP = 1e-6 A / V^(3/2)]
    const double perv_uP = (i_extracted > 0.0 ? i_extracted : i_ma * 1e-3) / std::pow(v_gap, 1.5) * 1.0e6;

    // Optional trajectory & axial potential dump for publication figure
    if (!dump_prefix.empty()) {
        std::ofstream fpot(dump_prefix + "_axis_pot.csv");
        fpot << "z_mm,phi_kV\n";
        for (uint32_t i = 0; i < nx; i += 2) {
            fpot << std::fixed << std::setprecision(4)
                 << (origo[0] + i * h) * 1e3 << "," << (epot(i, 0) + v_ext) * 1e-3 << "\n";
        }
        // Collect extracted beam trajectories (passing plasma electrode z >= 0.0065 m)
        std::vector<size_t> extracted_ids;
        extracted_ids.reserve(pdb.size() / 3);
        for (size_t p = 0; p < pdb.size(); ++p) {
            const ParticleCyl &part = pdb.particle(p);
            if (part.traj_size() > 1 && part.traj(part.traj_size() - 1)[1] >= 0.0065) {
                extracted_ids.push_back(p);
            }
        }
        std::ofstream ftraj(dump_prefix + "_trajectories.csv");
        ftraj << "traj_id,z_mm,r_mm\n";
        const size_t stride = std::max<size_t>(1, extracted_ids.size() / 48);
        for (size_t idx = 0; idx < extracted_ids.size(); idx += stride) {
            const size_t p = extracted_ids[idx];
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
         << "  \"extracted_ma\": " << i_extracted * 1e3 << ",\n"
         << "  \"extraction_efficiency_vs_nominal\": " << ext_vs_nom << ",\n"
         << "  \"v_extract_kv\": " << v_ext * 1e-3 << ",\n"
         << "  \"v_puller_kv\": " << v_pull * 1e-3 << ",\n"
         << "  \"v_suppressor_kv\": " << v_supp * 1e-3 << ",\n"
         << "  \"v_gap_kv\": " << v_gap * 1e-3 << ",\n"
         << "  \"f_neut\": " << f_neut << ",\n"
         << "  \"b0_tesla\": " << b0_tesla << ",\n"
         << "  \"n_iters\": " << n_iters << ",\n"
         << "  \"n_particles\": " << n_particles << ",\n"
         << "  \"rho_bg_c_m3\": " << rho_bg_used << ",\n"
         << "  \"rho_bg_analytic_c_m3\": " << rho_bg_analytic << ",\n"
         << "  \"final_max_dphi_v\": " << final_max_dphi << ",\n"
         << "  \"final_rms_dphi_v\": " << final_rms_dphi << ",\n"
         << "  \"final_rel_dphi\": " << (final_max_dphi / std::max(1.0, v_gap)) << ",\n"
         << "  \"back_reflected_fraction\": " << back_reflected_frac << ",\n"
         << "  \"perveance_uP\": " << perv_uP << ",\n"
         << "  \"transmitted_ma\": " << i_trans * 1e3 << ",\n"
         << "  \"transmission_fraction\": " << trans_frac << ",\n"
         << "  \"rms_geo_emit_pi_mm_mrad\": " << eps_rms_geo * 1e6 << ",\n"
         << "  \"rms_norm_emit_pi_mm_mrad\": " << eps_rms_norm_pi_mm_mrad << ",\n"
         << "  \"twiss_alpha\": " << twiss_alpha << ",\n"
         << "  \"twiss_beta_m_rad\": " << twiss_beta << ",\n"
         << "  \"twiss_gamma_rad_m\": " << twiss_gamma << ",\n"
         << "  \"r_rms_exit_mm\": " << r_rms_mm << ",\n"
         << "  \"x_rms_exit_mm\": " << x_rms_mm << "\n"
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


def child_langmuir_limit_ma(
    v_gap_kv: float,
    d_gap_m: float = EXTRACTION_GAP_M,
    r_ap_m: float = PE_R_AP_M,
) -> float:
    """Analytical Child-Langmuir space-charge-limited D+ current [mA] for circular aperture."""
    m_d = M_D_U * AMU_KG
    v_gap_v = abs(v_gap_kv) * 1e3
    return (
        (4.0 / 9.0)
        * EPS0
        * math.sqrt(2.0 * E_CHARGE / m_d)
        * (v_gap_v**1.5)
        / (d_gap_m**2)
        * (PI * r_ap_m**2)
        * 1e3
    )


def select_optimal_perveance_match(
    pts: List[Dict[str, Any]],
    min_transmission: float = 0.90,
) -> Dict[str, Any]:
    """Select minimum Cartesian RMS normalized emittance strictly among high-transmission points.

    Never falls back to heavily scraped low-transmission cases; explicitly reports failure
    metadata if no sweep point meets `transmission_fraction >= min_transmission`.
    """
    good = [
        p
        for p in pts
        if p["transmission_fraction"] >= min_transmission
        and p["rms_norm_emit_pi_mm_mrad"] > 0.0
    ]
    if not good:
        best_trans = max(pts, key=lambda p: p["transmission_fraction"])
        return {
            "matched": False,
            "status": f"no_point_meets_transmission_ge_{int(round(min_transmission * 100))}pct",
            "min_transmission_threshold": min_transmission,
            "max_achieved_transmission_fraction": best_trans["transmission_fraction"],
            "highest_transmission_point": best_trans,
        }
    best = dict(min(good, key=lambda p: p["rms_norm_emit_pi_mm_mrad"]))
    best["matched"] = True
    best["status"] = "matched"
    best["min_transmission_threshold"] = min_transmission
    return best


def run_ibsimu_perveance_study(
    run_dir: Path,
    currents_ma: Tuple[float, ...] = (2.0, 5.0, 8.0, 11.0, 15.0, 20.0, 28.0, 36.0, 48.0, 60.0),
    v_extract_kv: float = 30.0,
    v_puller_kv: float = -2.0,
    v_suppressor_kv: float = -4.0,
    b0_tesla: float = ECRIS_B0_TESLA,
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
                f"{v_suppressor_kv * 1e3:.1f}",
                f"{f_neut:.3f}",
                f"{b0_tesla:.6f}",
                str(out_json),
            ]
            # Dump full extracted trajectories & axial potential at IPR nominal 11 mA (f_e = 0.85)
            if label == "neutralized_fe85" and abs(i_ma - 11.0) < 0.5:
                cmd.append(str(run_dir / "nominal_11mA"))
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"IBSimu run failed ({label}, {i_ma} mA):\n{res.stderr}")
            pts.append(json.loads(out_json.read_text()))
        curves[label] = pts

    # Exact extraction-gap voltage (plasma electrode 0 V -> puller -32 kV => 32.0 kV)
    v_gap_kv = v_extract_kv - v_puller_kv
    i_cl_ma = child_langmuir_limit_ma(v_gap_kv=v_gap_kv, d_gap_m=EXTRACTION_GAP_M, r_ap_m=PE_R_AP_M)

    pe_puller_face_gap_mm = (PULLER_Z_MIN_M - PE_Z_MAX_M) * 1e3
    puller_supp_gap_mm = (SUPPRESSOR_Z_MIN_M - PULLER_Z_MAX_M) * 1e3
    supp_gnd_gap_mm = (GROUND_Z_MIN_M - SUPPRESSOR_Z_MAX_M) * 1e3

    report = {
        "column_specs": {
            "v_extract_kv": v_extract_kv,
            "v_puller_kv": v_puller_kv,
            "v_suppressor_kv": v_suppressor_kv,
            "v_gap_kv": v_gap_kv,
            "aperture_radius_mm": PE_R_AP_M * 1e3,
            "extraction_gap_mm": EXTRACTION_GAP_M * 1e3,
            "child_langmuir_limit_ma": i_cl_ma,
            "b0_ecris_tesla": b0_tesla,
            "b_decay_length_mm": ECRIS_B_DECAY_LEN_M * 1e3,
            "plasma_params_ev": {
                "Ep_bohm": 5.0,
                "Tp_parallel": 0.0,
                "Ti_transverse": 2.0,
                "Te_electron": 5.0,
                "Up_plasma_potential_v": 5.0,
            },
            "emittance_method": "IBSimu EmittanceConv (cylindrical r,r',ap -> Cartesian x,x' 1-rms)",
            "neutralization_region_z_gt_mm": NEUT_START_Z_M * 1e3,
            "inter_electrode_fields_kv_mm": {
                "plasma_electrode_to_puller_face": abs(v_gap_kv) / pe_puller_face_gap_mm,
                "puller_to_suppressor": abs(v_suppressor_kv - v_puller_kv) / puller_supp_gap_mm,
                "suppressor_to_ground": abs(v_suppressor_kv) / supp_gnd_gap_mm,
            },
            "domain": {
                "z_min_mm": DOMAIN_Z_MIN_M * 1e3,
                "z_max_mm": DOMAIN_Z_MAX_M * 1e3,
                "r_min_mm": DOMAIN_R_MIN_M * 1e3,
                "r_max_mm": DOMAIN_R_MAX_M * 1e3,
                "mesh_h_mm": MESH_H_M * 1e3,
                "grid_nz": GRID_NZ,
                "grid_nr": GRID_NR,
                "diagnostic_extraction_z_mm": DIAG_EXTRACTION_Z_M * 1e3,
                "diagnostic_exit_z_mm": DIAG_EXIT_Z_M * 1e3,
                "neutralization_start_z_mm": NEUT_START_Z_M * 1e3,
            },
            "electrodes": {
                "plasma_electrode": {
                    "name": "Plasma Electrode",
                    "z_min_mm": PE_Z_MIN_M * 1e3,
                    "z_lip_start_mm": PE_Z_LIP_START_M * 1e3,
                    "z_lip_end_mm": PE_Z_LIP_END_M * 1e3,
                    "z_max_mm": PE_Z_MAX_M * 1e3,
                    "r_chamber_mm": PE_R_CHAMBER_M * 1e3,
                    "r_ap_mm": PE_R_AP_M * 1e3,
                    "r_chamfer_end_mm": PE_R_CHAMFER_END_M * 1e3,
                    "pierce_angle_deg": 45.0,
                    "v_lab_kv": v_extract_kv,
                    "v_plasma_gauge_kv": 0.0,
                    "polygon_upper_zr_mm": [
                        [PE_Z_MIN_M * 1e3, PE_R_CHAMBER_M * 1e3],
                        [PE_Z_LIP_START_M * 1e3, PE_R_CHAMBER_M * 1e3],
                        [PE_Z_LIP_START_M * 1e3, PE_R_AP_M * 1e3],
                        [PE_Z_LIP_END_M * 1e3, PE_R_AP_M * 1e3],
                        [PE_Z_MAX_M * 1e3, PE_R_CHAMFER_END_M * 1e3],
                        [PE_Z_MAX_M * 1e3, DOMAIN_R_MAX_M * 1e3],
                        [PE_Z_MIN_M * 1e3, DOMAIN_R_MAX_M * 1e3],
                    ],
                },
                "puller": {
                    "name": "Puller",
                    "z_min_mm": PULLER_Z_MIN_M * 1e3,
                    "z_max_mm": PULLER_Z_MAX_M * 1e3,
                    "r_ap_mm": PULLER_R_AP_M * 1e3,
                    "v_lab_kv": v_puller_kv,
                    "v_plasma_gauge_kv": v_puller_kv - v_extract_kv,
                },
                "suppressor": {
                    "name": "Suppressor",
                    "z_min_mm": SUPPRESSOR_Z_MIN_M * 1e3,
                    "z_max_mm": SUPPRESSOR_Z_MAX_M * 1e3,
                    "r_ap_mm": SUPPRESSOR_R_AP_M * 1e3,
                    "v_lab_kv": v_suppressor_kv,
                    "v_plasma_gauge_kv": v_suppressor_kv - v_extract_kv,
                },
                "ground": {
                    "name": "Ground",
                    "z_min_mm": GROUND_Z_MIN_M * 1e3,
                    "z_max_mm": GROUND_Z_MAX_M * 1e3,
                    "r_ap_mm": GROUND_R_AP_M * 1e3,
                    "v_lab_kv": 0.0,
                    "v_plasma_gauge_kv": -v_extract_kv,
                },
            },
            "ipr_measured_rms_norm_emit_pi_mm_mrad": [0.27, 0.32],
        },
        "curves": curves,
        "optimal_match": {
            "unneutralized": select_optimal_perveance_match(curves["unneutralized_fe0"], min_transmission=0.90),
            "neutralized_fe85": select_optimal_perveance_match(curves["neutralized_fe85"], min_transmission=0.90),
        },
    }
    (run_dir / "ibsimu_optics_report.json").write_text(json.dumps(report, indent=2))
    return report
