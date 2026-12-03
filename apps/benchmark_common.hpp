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

inline std::vector<UnstructuredMesh2D> build_mesh_hierarchy(
    Real xmin, Real xmax, Real ymin, Real ymax,
    Index base_nx, Index base_ny,
    Index max_ref,
    const std::string& mesh_mode,
    Real eff_jitter, int eff_smooth,
    unsigned int base_seed) {
    std::vector<UnstructuredMesh2D> meshes;
    meshes.reserve(max_ref + 1);
    if (mesh_mode == "nested") {
        meshes.push_back(generate_unstructured_tri_mesh(
            xmin, xmax, ymin, ymax, base_nx, base_ny, eff_jitter, eff_smooth, base_seed));
        for (Index r = 0; r < max_ref; ++r) {
            meshes.push_back(meshes.back().refine_uniform());
        }
    } else if (mesh_mode == "irregular") {
        for (Index r = 0; r <= max_ref; ++r) {
            const Index scale = Index{1} << r;
            meshes.push_back(generate_unstructured_tri_mesh(
                xmin, xmax, ymin, ymax, base_nx * scale, base_ny * scale,
                eff_jitter, eff_smooth, static_cast<unsigned int>(base_seed + 59 + 37 * r)));
        }
    } else if (mesh_mode == "structured_tri") {
        meshes.push_back(generate_structured_tri_mesh(
            xmin, xmax, ymin, ymax, base_nx, base_ny, StructuredTriPattern::Alternating));
        for (Index r = 0; r < max_ref; ++r) {
            meshes.push_back(meshes.back().refine_uniform());
        }
    } else {
        throw std::invalid_argument(
            "Unknown --mesh mode (expected nested|irregular|structured_tri): " + mesh_mode);
    }
    return meshes;
}

/// Conservative area-weighted restriction from nested fine mesh (level r_fine)
/// to coarse parent mesh (level r_coarse), exploiting exact 1-to-4 child ordering.
inline std::vector<Real> restrict_nested_field(const std::vector<Real>& fine_u,
                                               const UnstructuredMesh2D& fine_mesh,
                                               const UnstructuredMesh2D& coarse_mesh,
                                               Index level_diff) {
    const Index children_per_cell = Index{1} << (2 * level_diff);
    if (fine_mesh.num_cells() != coarse_mesh.num_cells() * children_per_cell) {
        throw std::invalid_argument("restrict_nested_field: non-nested cell count mismatch");
    }
    const auto& fine_areas = fine_mesh.cell_areas();
    const auto& coarse_areas = coarse_mesh.cell_areas();
    std::vector<Real> out(coarse_mesh.num_cells(), 0.0);
    for (Index c = 0; c < coarse_mesh.num_cells(); ++c) {
        Real mass = 0.0;
        const Index base = c * children_per_cell;
        for (Index k = 0; k < children_per_cell; ++k) {
            mass += fine_u[base + k] * fine_areas[base + k];
        }
        out[c] = mass / coarse_areas[c];
    }
    return out;
}

}  // namespace fvm::bench
