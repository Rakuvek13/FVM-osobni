#pragma once

#include "fvm/core/convergence.hpp"
#include "fvm/core/field.hpp"
#include "fvm/core/mpi_context.hpp"
#include "fvm/core/types.hpp"
#include "fvm/mesh/mesh_generator.hpp"
#include "fvm/mesh/structured_mesh.hpp"
#include "fvm/mesh/unstructured_mesh.hpp"
#include "fvm/solvers/structured_solver.hpp"
#include "fvm/solvers/unstructured_solver.hpp"

#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fvm::bench {

inline std::vector<Index> parse_index_list(const std::string& s) {
    std::vector<Index> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(static_cast<Index>(std::stoul(item)));
        }
    }
    return out;
}

struct SolverSelection {
    bool structured = true;
    bool unstructured = true;
};

inline SolverSelection parse_solver_selection(const std::string& s) {
    if (s == "all" || s == "both") return {true, true};
    if (s == "structured" || s == "struct") return {true, false};
    if (s == "unstructured" || s == "unstruct") return {false, true};
    throw std::invalid_argument(
        "Unknown --solver mode (expected structured|unstructured|all): " + s);
}

struct StructuredSchemeConfig {
    solvers::ReconstructionScheme scheme = solvers::ReconstructionScheme::FirstOrder;
    solvers::TVDSlopeLimiter limiter = solvers::TVDSlopeLimiter::MC;
    int eno_order = 3;
    int weno_order = 5;
    time::RKMethod rk = time::RKMethod::RK5;
    std::string label;
    std::string tag;
};

inline StructuredSchemeConfig make_structured_scheme_config(
    const solvers::SchemeSpec& spec,
    solvers::TVDSlopeLimiter tvd_limiter,
    time::RKMethod rk_method) {
    StructuredSchemeConfig cfg;
    cfg.scheme = spec.scheme;
    cfg.limiter = tvd_limiter;
    cfg.rk = rk_method;
    if (spec.scheme == solvers::ReconstructionScheme::FirstOrder) {
        cfg.label = "1st-Order";
        cfg.tag = "first";
    } else if (spec.scheme == solvers::ReconstructionScheme::TVD) {
        cfg.label = "TVD-" + solvers::to_string(tvd_limiter);
        cfg.tag = "tvd";
    } else if (spec.scheme == solvers::ReconstructionScheme::ENO) {
        cfg.eno_order = spec.order;
        cfg.label = (cfg.eno_order == 2) ? "ENO2" : "ENO3";
        cfg.tag = (cfg.eno_order == 2) ? "eno2" : "eno3";
    } else {
        cfg.weno_order = spec.order;
        cfg.label = (cfg.weno_order == 3) ? "WENO3-z" : "WENO5-z";
        cfg.tag = (cfg.weno_order == 3) ? "weno3" : "weno5";
    }
    return cfg;
}

struct UnstructuredSchemeConfig {
    solvers::ReconstructionScheme scheme = solvers::ReconstructionScheme::FirstOrder;
    solvers::UnstructuredLimiter limiter = solvers::UnstructuredLimiter::BarthJespersen;
    int eno_order = 3;
    int weno_order = 3;
    time::RKMethod rk = time::RKMethod::RK5;
    std::string label;
    std::string tag;
};

inline UnstructuredSchemeConfig make_unstructured_scheme_config(
    const solvers::SchemeSpec& spec,
    solvers::UnstructuredLimiter tvd_limiter,
    time::RKMethod rk_method) {
    UnstructuredSchemeConfig cfg;
    cfg.scheme = spec.scheme;
    cfg.limiter = tvd_limiter;
    cfg.rk = rk_method;
    if (spec.scheme == solvers::ReconstructionScheme::FirstOrder) {
        cfg.label = "1st-Order";
        cfg.tag = "first";
    } else if (spec.scheme == solvers::ReconstructionScheme::TVD) {
        cfg.label = (tvd_limiter == solvers::UnstructuredLimiter::Venkatakrishnan)
            ? "TVD-vk" : "TVD-bj";
        cfg.tag = "tvd";
    } else if (spec.scheme == solvers::ReconstructionScheme::ENO) {
        cfg.eno_order = spec.order;
        cfg.label = (cfg.eno_order == 2) ? "ENO2" : "ENO3";
        cfg.tag = (cfg.eno_order == 2) ? "eno2" : "eno3";
    } else {
        cfg.weno_order = spec.order;
        cfg.label = (cfg.weno_order == 3) ? "WENO3-z" : "WENO5-z";
        cfg.tag = (cfg.weno_order == 3) ? "weno3" : "weno5";
    }
    return cfg;
}

/// Builds a descriptive run identifier visible in ParaView's Pipeline Browser:
///   <problem>_<structured|unstructured>[_<mesh_mode>]_<scheme>
inline std::string make_paraview_id(const std::string& problem_tag,
                                    const std::string& solver_tag,
                                    const std::string& scheme_tag,
                                    const std::string& mesh_suffix = "") {
    return problem_tag + "_" + solver_tag + mesh_suffix + "_" + scheme_tag;
}

inline void configure_structured_vtk(solvers::SolverRunOptions& opts,
                                     const std::string& solver_out_dir,
                                     const std::string& run_id) {
    opts.pvd_dir = solver_out_dir;
    opts.pvd_name = run_id + ".pvd";
    opts.vtk_dir = solver_out_dir + "/" + run_id;
    opts.snapshot_prefix = run_id;
}

inline void configure_unstructured_vtk(solvers::UnstructuredRunOptions& opts,
                                       const std::string& solver_out_dir,
                                       const std::string& run_id) {
    opts.pvd_dir = solver_out_dir;
    opts.pvd_name = run_id + ".pvd";
    opts.vtk_dir = solver_out_dir + "/" + run_id;
    opts.snapshot_prefix = run_id;
}

inline bool try_parse_lloyd_arg(int& i, int argc, char** argv, int& lloyd_iters) {
    const std::string arg = argv[i];
    if (arg == "--lloyd") {
        if (i + 1 < argc) {
            const std::string next = argv[i + 1];
            if (next == "on" || next == "true" || next == "1") {
                lloyd_iters = 5;
                ++i;
                return true;
            }
            if (next == "off" || next == "false" || next == "0") {
                lloyd_iters = 0;
                ++i;
                return true;
            }
        }
        lloyd_iters = 5;
        return true;
    }
    if (arg == "--no-lloyd") {
        lloyd_iters = 0;
        return true;
    }
    if ((arg == "--lloyd-iters" || arg == "--tri-smooth") && i + 1 < argc) {
        lloyd_iters = std::max(0, std::stoi(argv[++i]));
        return true;
    }
    return false;
}

inline void print_mesh_quality_summary(std::ostream& os,
                                       const std::vector<UnstructuredMesh2D>& meshes,
                                       const std::vector<Index>& ref_levels) {
    os << "  Mesh quality:\n";
    for (Index ref : ref_levels) {
        const auto& m = meshes.at(ref);
        os << "    [ref=" << ref << "] cells=" << m.num_cells()
           << " | h_eff=" << m.h_eff()
           << " | h_diam=" << m.h_max_diam()
           << " | q_min=" << m.min_quality()
           << " q_mean=" << m.mean_quality()
           << " | AR_max=" << m.max_aspect_ratio()
           << " | area_jump=" << m.max_area_ratio() << "\n";
    }
}

inline std::string format_stencil_diag(const solvers::UnstructuredFVSolver& solver) {
    if (solver.scheme() == solvers::ReconstructionScheme::FirstOrder) {
        return "";
    }
    const auto& sd = solver.stencil_diagnostics();
    std::ostringstream oss;
    oss << std::setprecision(4) << " | cond=" << sd.max_primary_cond;
    const bool has_sec =
        (solver.scheme() == solvers::ReconstructionScheme::ENO) ||
        (solver.scheme() == solvers::ReconstructionScheme::WENO);
    if (has_sec) {
        oss << " sec>=" << sd.min_sectors
            << "(avg=" << std::fixed << std::setprecision(2) << sd.mean_sectors
            << ",zero=" << sd.zero_sector_cells << ")";
    }
    return oss.str();
}

inline std::vector<UnstructuredMesh2D> build_mesh_hierarchy(
    Real xmin, Real xmax, Real ymin, Real ymax,
    Index base_nx, Index base_ny,
    Index max_ref,
    Real jitter,
    int lloyd_iters,
    unsigned int base_seed) {
    std::vector<UnstructuredMesh2D> meshes;
    meshes.reserve(max_ref + 1);
    for (Index r = 0; r <= max_ref; ++r) {
        const Index scale = Index{1} << r;
        meshes.push_back(generate_unstructured_tri_mesh(
            xmin, xmax, ymin, ymax,
            base_nx * scale, base_ny * scale,
            jitter, lloyd_iters,
            static_cast<unsigned int>(base_seed + 101 + 37 * r)));
    }
    return meshes;
}

}  // namespace fvm::bench
