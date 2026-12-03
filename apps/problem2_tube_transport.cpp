#include "benchmark_common.hpp"
#include "fvm/mesh/geometry_exact.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace fvm;

constexpr const char* kProblemTag = "tube_transport";

struct TubeSmearingStats {
    Real mass_total = 0.0;
    Real cross_stream_leakage = 0.0;
    Real streamwise_spill = 0.0;
    Real sigma_x = 0.0;
    Real sigma_y = 0.0;
};

TubeSmearingStats compute_structured_tube_smearing(const StructuredMesh2D& mesh,
                                                   const StructuredField2D& u,
                                                   Real x_min_patch, Real x_max_patch,
                                                   Real y_min_patch, Real y_max_patch) {
    TubeSmearingStats st;
    Real mx = 0.0, my = 0.0;
    const Real dx = mesh.dx();
    const Real dy = mesh.dy();
    const Real area = mesh.cell_area();
    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real y0 = mesh.ymin() + static_cast<Real>(j) * dy;
        const Real y1 = y0 + dy;
        const SignedIndex js = static_cast<SignedIndex>(j);
        for (Index i = 0; i < mesh.nx(); ++i) {
            const Real x0 = mesh.xmin() + static_cast<Real>(i) * dx;
            const Real x1 = x0 + dx;
            const SignedIndex is = static_cast<SignedIndex>(i);
            const Real val = u(is, js);
            const Vec2 xc = mesh.cell_center(is, js);
            const Real cell_mass = val * area;
            st.mass_total += cell_mass;
            mx += cell_mass * xc.x;
            my += cell_mass * xc.y;

            const std::vector<Vec2> poly = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
            const Real strip_area = geom::intersection_area_box(poly, 0.0, 4.0, y_min_patch, y_max_patch);
            const Real patch_area = geom::intersection_area_box(
                poly, x_min_patch, x_max_patch, y_min_patch, y_max_patch);
            st.cross_stream_leakage += val * std::max(0.0, area - strip_area);
            st.streamwise_spill += val * std::max(0.0, strip_area - patch_area);
        }
    }

    if (st.mass_total > 1.0e-30) {
        const Real mean_x = mx / st.mass_total;
        const Real mean_y = my / st.mass_total;
        Real var_x = 0.0, var_y = 0.0;
        for (Index j = 0; j < mesh.ny(); ++j) {
            const SignedIndex js = static_cast<SignedIndex>(j);
            for (Index i = 0; i < mesh.nx(); ++i) {
                const SignedIndex is = static_cast<SignedIndex>(i);
                const Real w = u(is, js) * area / st.mass_total;
                const Vec2 xc = mesh.cell_center(is, js);
                const Real rx = xc.x - mean_x;
                const Real ry = xc.y - mean_y;
                var_x += w * rx * rx;
                var_y += w * ry * ry;
            }
        }
        st.sigma_x = std::sqrt(std::max(0.0, var_x));
        st.sigma_y = std::sqrt(std::max(0.0, var_y));
    }
    return st;
}

TubeSmearingStats compute_unstructured_tube_smearing(const UnstructuredMesh2D& mesh,
                                                     const std::vector<Real>& u,
                                                     Real x_min_patch, Real x_max_patch,
                                                     Real y_min_patch, Real y_max_patch) {
    TubeSmearingStats st;
    Real mx = 0.0, my = 0.0;
    const auto& cells = mesh.cells();
    for (Index c = 0; c < cells.size(); ++c) {
        const Real area = cells[c].area;
        const Real cell_mass = u[c] * area;
        st.mass_total += cell_mass;
        mx += cell_mass * cells[c].centroid.x;
        my += cell_mass * cells[c].centroid.y;

        const auto poly = mesh.cell_polygon(c);
        const Real strip_area = geom::intersection_area_box(poly, 0.0, 4.0, y_min_patch, y_max_patch);
        const Real patch_area = geom::intersection_area_box(
            poly, x_min_patch, x_max_patch, y_min_patch, y_max_patch);
        st.cross_stream_leakage += u[c] * std::max(0.0, area - strip_area);
        st.streamwise_spill += u[c] * std::max(0.0, strip_area - patch_area);
    }

    if (st.mass_total > 1.0e-30) {
        const Real mean_x = mx / st.mass_total;
        const Real mean_y = my / st.mass_total;
        Real var_x = 0.0, var_y = 0.0;
        for (Index c = 0; c < cells.size(); ++c) {
            const Real w = u[c] * cells[c].area / st.mass_total;
            const Real rx = cells[c].centroid.x - mean_x;
            const Real ry = cells[c].centroid.y - mean_y;
            var_x += w * rx * rx;
            var_y += w * ry * ry;
        }
        st.sigma_x = std::sqrt(std::max(0.0, var_x));
        st.sigma_y = std::sqrt(std::max(0.0, var_y));
    }
    return st;
}

void write_structured_tube_slices(const StructuredMesh2D& mesh,
                                  const StructuredField2D& u,
                                  const StructuredField2D& u_exact,
                                  Real x_cross,
                                  const std::string& prefix) {
    std::filesystem::create_directories(std::filesystem::path(prefix).parent_path());
    Index j_best = 0;
    Real best_dy = std::numeric_limits<Real>::infinity();
    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real d = std::abs(mesh.cell_center(0, static_cast<SignedIndex>(j)).y - 0.5);
        if (d < best_dy) {
            best_dy = d;
            j_best = j;
        }
    }
    Index i_best = 0;
    Real best_dx = std::numeric_limits<Real>::infinity();
    for (Index i = 0; i < mesh.nx(); ++i) {
        const Real d = std::abs(mesh.cell_center(static_cast<SignedIndex>(i), 0).x - x_cross);
        if (d < best_dx) {
            best_dx = d;
            i_best = i;
        }
    }

    {
        std::ofstream out(prefix + "_streamwise_y0.5.csv");
        out << std::setprecision(15) << "x,y,u,u_exact\n";
        const SignedIndex js = static_cast<SignedIndex>(j_best);
        for (Index i = 0; i < mesh.nx(); ++i) {
            const SignedIndex is = static_cast<SignedIndex>(i);
            const Vec2 xc = mesh.cell_center(is, js);
            out << xc.x << ',' << xc.y << ',' << u(is, js) << ',' << u_exact(is, js) << '\n';
        }
    }
    {
        std::ofstream out(prefix + "_cross_x2.75.csv");
        out << std::setprecision(15) << "x,y,u,u_exact\n";
        const SignedIndex is = static_cast<SignedIndex>(i_best);
        for (Index j = 0; j < mesh.ny(); ++j) {
            const SignedIndex js = static_cast<SignedIndex>(j);
            const Vec2 xc = mesh.cell_center(is, js);
            out << xc.x << ',' << xc.y << ',' << u(is, js) << ',' << u_exact(is, js) << '\n';
        }
    }
}

void write_unstructured_tube_slices(const UnstructuredMesh2D& mesh,
                                    const std::vector<Real>& u,
                                    const std::vector<Real>& u_exact,
                                    Real x_cross,
                                    const std::string& prefix) {
    std::filesystem::create_directories(std::filesystem::path(prefix).parent_path());
    std::vector<std::pair<Real, Index>> stream_pts;
    std::vector<std::pair<Real, Index>> cross_pts;
    const Real band_tol = 0.75 * mesh.h_max_diam();
    for (Index c = 0; c < mesh.num_cells(); ++c) {
        const Vec2& p = mesh.cells()[c].centroid;
        if (std::abs(p.y - 0.5) <= band_tol) stream_pts.emplace_back(p.x, c);
        if (std::abs(p.x - x_cross) <= band_tol) cross_pts.emplace_back(p.y, c);
    }
    std::sort(stream_pts.begin(), stream_pts.end());
    std::sort(cross_pts.begin(), cross_pts.end());

    {
        std::ofstream out(prefix + "_streamwise_y0.5.csv");
        out << std::setprecision(15) << "x,y,u,u_exact\n";
        for (auto [coord, c] : stream_pts) {
            const Vec2& p = mesh.cells()[c].centroid;
            out << p.x << ',' << p.y << ',' << u[c] << ',' << u_exact[c] << '\n';
        }
    }
    {
        std::ofstream out(prefix + "_cross_x2.75.csv");
        out << std::setprecision(15) << "x,y,u,u_exact\n";
        for (auto [coord, c] : cross_pts) {
            const Vec2& p = mesh.cells()[c].centroid;
            out << p.x << ',' << p.y << ',' << u[c] << ',' << u_exact[c] << '\n';
        }
    }
}

void init_structured_tube_patch(const StructuredMesh2D& mesh, Real t_now,
                                Real sx0, Real sx1, Real sy0, Real sy1,
                                StructuredField2D& f) {
    const Real dx = mesh.dx();
    const Real dy = mesh.dy();
    const Real area = mesh.cell_area();
    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real y0 = mesh.ymin() + static_cast<Real>(j) * dy;
        const Real y1 = y0 + dy;
        for (Index i = 0; i < mesh.nx(); ++i) {
            const Real x0 = mesh.xmin() + static_cast<Real>(i) * dx;
            const Real x1 = x0 + dx;
            const std::vector<Vec2> poly = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
            f(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) =
                geom::intersection_area_box(poly, sx0 + t_now, sx1 + t_now, sy0, sy1) / area;
        }
    }
}

void init_unstructured_tube_patch(const UnstructuredMesh2D& m, Real t_now,
                                  Real sx0, Real sx1, Real sy0, Real sy1,
                                  std::vector<Real>& field) {
    field.resize(m.num_cells());
    for (Index c = 0; c < m.num_cells(); ++c) {
        const Real box_area = geom::intersection_area_box(
            m.cell_polygon(c), sx0 + t_now, sx1 + t_now, sy0, sy1);
        field[c] = box_area / m.cells()[c].area;
    }
}

void run_structured(const std::vector<solvers::SchemeSpec>& specs,
                    const std::vector<Index>& ny_grids,
                    solvers::TVDSlopeLimiter tvd_limiter,
                    time::RKMethod rk_method,
                    Real cfl, Real t_end,
                    const std::string& out_dir,
                    const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);
    const Real lx = 4.0, ly = 1.0;
    const Real sx0 = 0.5, sx1 = 1.0, sy0 = 0.25, sy1 = 0.75;
    const Real x_cross = 0.5 * (sx0 + sx1) + t_end;

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletExact;
    bc.left.value = [](Real, Real, Real) { return 0.0; };
    bc.bottom = bc.left;
    bc.top = bc.left;
    bc.right.type = StructuredBCType::ZeroGradient;

    const auto law = solvers::make_linear_advection_law(1.0, 0.0);

    if (is_root) {
        std::filesystem::create_directories(out_dir);
        std::cout << "=== Problem 2 [tube_transport | structured]: Tube Transport on (0,4)x(0,1) ===\n"
                  << "  a=(1,0), T=" << t_end << ", CFL=" << cfl
                  << ", RK=" << time::to_string(rk_method)
                  << ", ranks=" << mpi_guard.size() << "\n"
                  << "  Exact patch at T=" << t_end << ": [" << sx0 + t_end << "," << sx1 + t_end
                  << "] x [" << sy0 << "," << sy1 << "], mass=0.25, sigma_x=sigma_y="
                  << 0.5 / std::sqrt(12.0) << "\n";
    }

    std::vector<ConvergenceRow> rows;
    for (const auto spec : specs) {
        const auto cfg = bench::make_structured_scheme_config(spec, tvd_limiter, rk_method);
        if (is_root) std::cout << "\n[" << cfg.label << "]\n";

        for (Index idx = 0; idx < ny_grids.size(); ++idx) {
            const Index ny = ny_grids[idx];
            const Index nx = 4 * ny;
            const auto decomp = mpi::CartDecomp2D::create(nx, ny, false, false);
            StructuredMesh2D mesh = decomp.make_local_mesh(0.0, lx, 0.0, ly, 3);
            auto u = mesh.create_field();
            auto u_exact = mesh.create_field();
            init_structured_tube_patch(mesh, 0.0, sx0, sx1, sy0, sy1, u);
            init_structured_tube_patch(mesh, t_end, sx0, sx1, sy0, sy1, u_exact);

            solvers::StructuredFVSolver solver(
                mesh, bc, law, cfg.scheme,
                cfg.limiter, cfg.eno_order, solvers::WENOWeightType::WENO_Z,
                &decomp, cfg.weno_order);

            solvers::SolverRunOptions opts;
            opts.scheme = cfg.scheme;
            opts.tvd_limiter = cfg.limiter;
            opts.eno_order = cfg.eno_order;
            opts.weno_order = cfg.weno_order;
            opts.weno_type = solvers::WENOWeightType::WENO_Z;
            opts.rk_method = cfg.rk;
            opts.cfl = cfl;
            opts.t_end = t_end;
            opts.output_interval = t_end / 10.0;
            if (idx + 1 == ny_grids.size()) {
                const std::string run_id = bench::make_paraview_id(kProblemTag, "structured", cfg.tag);
                bench::configure_structured_vtk(opts, out_dir, run_id);
            }

            auto exact_diag = [&](Real t_now, const StructuredMesh2D& m, const StructuredField2D& num,
                                  StructuredField2D& ex_out, StructuredField2D& err_out) {
                init_structured_tube_patch(m, t_now, sx0, sx1, sy0, sy1, ex_out);
                for (Index j = 0; j < m.ny(); ++j) {
                    for (Index i = 0; i < m.nx(); ++i) {
                        const SignedIndex is = static_cast<SignedIndex>(i);
                        const SignedIndex js = static_cast<SignedIndex>(j);
                        err_out(is, js) = std::abs(num(is, js) - ex_out(is, js));
                    }
                }
            };

            const auto summary = solver.run(u, opts, exact_diag);
            const auto norms = mpi::compute_error_norms(u, u_exact, mesh.cell_area(), decomp);
            const auto u_global = mpi::gather_structured_field(u, decomp);
            const auto u_exact_global = mpi::gather_structured_field(u_exact, decomp);

            if (is_root) {
                StructuredMesh2D global_mesh(0.0, lx, 0.0, ly, nx, ny, 0);
                const auto smear = compute_structured_tube_smearing(
                    global_mesh, u_global, sx0 + t_end, sx1 + t_end, sy0, sy1);
                const auto smear_ex = compute_structured_tube_smearing(
                    global_mesh, u_exact_global, sx0 + t_end, sx1 + t_end, sy0, sy1);
                const Real excess_cross_leak =
                    smear.cross_stream_leakage - smear_ex.cross_stream_leakage;

                if (idx + 1 == ny_grids.size()) {
                    write_structured_tube_slices(
                        global_mesh, u_global, u_exact_global, x_cross,
                        out_dir + "/slice_" + cfg.tag + "_N" + std::to_string(ny));
                }

                std::cout << "  N=" << nx << "x" << ny
                          << " | steps=" << summary.steps
                          << " | u in [" << summary.final_stats.min_val << ", "
                          << summary.final_stats.max_val << "]"
                          << " | E1=" << norms.l1
                          << " | cross_leak=" << smear.cross_stream_leakage
                          << " (excess=" << excess_cross_leak << ")"
                          << " | stream_spill=" << smear.streamwise_spill
                          << " | sig=(" << smear.sigma_x << "," << smear.sigma_y << ")"
                          << " | max_RM=" << summary.max_conservation_residual << "\n";

                rows.push_back({
                    cfg.label,
                    global_mesh.num_cells(),
                    global_mesh.dx(),
                    norms,
                    0.0, 0.0, 0.0,
                    summary.max_conservation_residual,
                    summary.runtime_sec
                });
            }
        }
    }

    if (is_root) {
        populate_eoc(rows);
        std::cout << "\n";
        print_convergence_table(std::cout, rows);
        write_convergence_csv(out_dir + "/convergence.csv", rows);
        std::cout << "Saved structured tube_transport outputs to " << out_dir << "/\n\n";
    }
}

void run_unstructured(const std::vector<solvers::SchemeSpec>& specs,
                      const std::string& mesh_mode,
                      Real eff_jitter, int eff_smooth,
                      const std::vector<Index>& ref_levels,
                      Index base_nx, Index base_ny,
                      solvers::UnstructuredLimiter tvd_limiter,
                      time::RKMethod rk_method,
                      Real cfl, Real t_end,
                      const std::string& out_dir,
                      const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);
    const Real lx = 4.0, ly = 1.0;
    const Real sx0 = 0.5, sx1 = 1.0, sy0 = 0.25, sy1 = 0.75;
    const Real x_cross = 0.5 * (sx0 + sx1) + t_end;

    const Index max_ref = *std::max_element(ref_levels.begin(), ref_levels.end());
    const auto meshes = bench::build_mesh_hierarchy(
        0.0, lx, 0.0, ly, base_nx, base_ny, max_ref, mesh_mode, eff_jitter, eff_smooth, 42);
    const std::string mesh_suffix = (mesh_mode == "nested") ? "" : ("_" + mesh_mode);

    const auto law = solvers::make_unstructured_advection_law(
        [](Real, Real) -> Vec2 { return {1.0, 0.0}; });
    auto bc_val = [](Real, Real, Real, int) -> Real { return 0.0; };
    auto bc_type = [](int tag) -> solvers::UnstructuredBCType {
        return (tag == 2)
            ? solvers::UnstructuredBCType::Outflow
            : solvers::UnstructuredBCType::Dirichlet;
    };

    if (is_root) {
        std::filesystem::create_directories(out_dir);
        std::cout << "=== Problem 2 [tube_transport | unstructured]: Tube Transport on Triangles ===\n"
                  << "  mesh=" << mesh_mode << " [base=" << base_nx << "x" << base_ny
                  << ", jitter=" << eff_jitter << ", smooth=" << eff_smooth << "]"
                  << ", a=(1,0), T=" << t_end << ", CFL=" << cfl
                  << ", RK=" << time::to_string(rk_method)
                  << ", ranks=" << mpi_guard.size() << "\n"
                  << "  Exact patch at T=" << t_end << ": [" << sx0 + t_end << "," << sx1 + t_end
                  << "] x [" << sy0 << "," << sy1 << "], mass=0.25, sigma_x=sigma_y="
                  << 0.5 / std::sqrt(12.0) << "\n";
    }

    std::vector<ConvergenceRow> rows;
    for (const auto spec : specs) {
        const auto cfg = bench::make_unstructured_scheme_config(spec, tvd_limiter, rk_method);
        if (is_root) std::cout << "\n[" << cfg.label << "]\n";

        for (Index ridx = 0; ridx < ref_levels.size(); ++ridx) {
            const Index ref = ref_levels[ridx];
            const auto& mesh = meshes.at(ref);
            if (is_root) mesh.verify_geometry();

            std::vector<Real> u, u_exact;
            init_unstructured_tube_patch(mesh, 0.0, sx0, sx1, sy0, sy1, u);
            init_unstructured_tube_patch(mesh, t_end, sx0, sx1, sy0, sy1, u_exact);

            const auto u_decomp = mpi::UnstructuredDecomp::create(mesh);
            solvers::UnstructuredFVSolver solver(
                mesh, law, bc_val, cfg.scheme, 3,
                cfg.limiter, cfg.eno_order, solvers::WENOWeightType::WENO_Z,
                &u_decomp, cfg.weno_order, bc_type);

            solvers::UnstructuredRunOptions opts;
            opts.scheme = cfg.scheme;
            opts.limiter = cfg.limiter;
            opts.eno_order = cfg.eno_order;
            opts.weno_order = cfg.weno_order;
            opts.weno_type = solvers::WENOWeightType::WENO_Z;
            opts.rk_method = cfg.rk;
            opts.cfl = cfl;
            opts.t_end = t_end;
            opts.output_interval = t_end / 10.0;
            if (ridx + 1 == ref_levels.size()) {
                const std::string run_id =
                    bench::make_paraview_id(kProblemTag, "unstructured", cfg.tag, mesh_suffix);
                bench::configure_unstructured_vtk(opts, out_dir, run_id);
            }

            auto exact_diag = [&](Real t_now, const UnstructuredMesh2D& m,
                                  const std::vector<Real>& num,
                                  std::vector<Real>& ex_out, std::vector<Real>& err_out) {
                init_unstructured_tube_patch(m, t_now, sx0, sx1, sy0, sy1, ex_out);
                err_out.resize(num.size());
                for (Index c = 0; c < num.size(); ++c) {
                    err_out[c] = std::abs(num[c] - ex_out[c]);
                }
            };

            const auto summary = solver.run(u, opts, exact_diag);
            if (is_root) {
                const auto norms = compute_error_norms(u, u_exact, mesh.cell_areas());
                const auto smear = compute_unstructured_tube_smearing(
                    mesh, u, sx0 + t_end, sx1 + t_end, sy0, sy1);
                const auto smear_ex = compute_unstructured_tube_smearing(
                    mesh, u_exact, sx0 + t_end, sx1 + t_end, sy0, sy1);
                const Real excess_cross_leak =
                    smear.cross_stream_leakage - smear_ex.cross_stream_leakage;

                if (ridx + 1 == ref_levels.size()) {
                    write_unstructured_tube_slices(
                        mesh, u, u_exact, x_cross,
                        out_dir + "/slice_" + cfg.tag + mesh_suffix + "_ref" + std::to_string(ref));
                }

                std::cout << "  [ref=" << ref << "] cells=" << mesh.num_cells()
                          << " | steps=" << summary.steps
                          << " | h_diam=" << mesh.h_max_diam()
                          << " | q_min=" << mesh.min_quality()
                          << " | u in [" << summary.final_stats.min_val << ", "
                          << summary.final_stats.max_val << "]"
                          << " | E1=" << norms.l1
                          << " | cross_leak=" << smear.cross_stream_leakage
                          << " (excess=" << excess_cross_leak << ")"
                          << " | stream_spill=" << smear.streamwise_spill
                          << " | sig=(" << smear.sigma_x << "," << smear.sigma_y << ")"
                          << " | max_RM=" << summary.max_conservation_residual << "\n";

                rows.push_back({
                    cfg.label,
                    mesh.num_cells(),
                    mesh.h_max_diam(),
                    norms,
                    0.0, 0.0, 0.0,
                    summary.max_conservation_residual,
                    summary.runtime_sec
                });
            }
        }
    }

    if (is_root) {
        populate_eoc(rows);
        std::cout << "\n";
        print_convergence_table(std::cout, rows);
        write_convergence_csv(out_dir + "/convergence" + mesh_suffix + ".csv", rows);
        std::cout << "Saved unstructured tube_transport outputs to " << out_dir << "/\n\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    mpi::MpiGuard mpi_guard(argc, argv);

    std::string solver_arg = "all";
    std::string scheme_arg = "all";
    std::string mesh_mode = "nested";
    std::string struct_lim_arg = "auto";
    std::string unstruct_lim_arg = "auto";
    time::RKMethod rk_method = time::RKMethod::RK5;
    Real t_end = 2.0;
    Real cfl = 0.45;
    std::vector<Index> ny_grids = {16, 32, 64, 128};  // nx = 4*ny -> 64x16 .. 512x128
    std::vector<Index> refs = {0, 1, 2, 3};
    Index base_nx = 22;
    Index base_ny = 6;
    Real tri_jitter = -1.0;
    int tri_smooth = -1;
    std::string out_dir = "output/tube_transport";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--solver" && i + 1 < argc) solver_arg = argv[++i];
        else if (arg == "--scheme" && i + 1 < argc) scheme_arg = argv[++i];
        else if (arg == "--mesh" && i + 1 < argc) mesh_mode = argv[++i];
        else if (arg == "--struct-limiter" && i + 1 < argc) struct_lim_arg = argv[++i];
        else if (arg == "--unstruct-limiter" && i + 1 < argc) unstruct_lim_arg = argv[++i];
        else if (arg == "--rk" && i + 1 < argc) rk_method = time::parse_rk_method(argv[++i]);
        else if (arg == "--t" && i + 1 < argc) t_end = std::stod(argv[++i]);
        else if (arg == "--cfl" && i + 1 < argc) cfl = std::stod(argv[++i]);
        else if (arg == "--grids" && i + 1 < argc) ny_grids = bench::parse_index_list(argv[++i]);
        else if (arg == "--refs" && i + 1 < argc) refs = bench::parse_index_list(argv[++i]);
        else if (arg == "--base-nx" && i + 1 < argc) base_nx = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--base-ny" && i + 1 < argc) base_ny = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--tri-jitter" && i + 1 < argc) tri_jitter = std::stod(argv[++i]);
        else if (arg == "--tri-smooth" && i + 1 < argc) tri_smooth = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            if (mpi_guard.rank() == 0) {
                std::cout << "Usage: problem2 (tube_transport) [options]\n"
                          << "  --solver structured|unstructured|all        (default: all)\n"
                          << "  --scheme first|tvd|eno2|eno3|eno|weno3|weno5|weno|all (default: all)\n"
                          << "  --rk euler|ssp_rk2|ssp_rk3|rk4|rk5          (default: rk5)\n"
                          << "  --cfl val                                   (default: 0.45)\n"
                          << "  --t val                                     (default: 2.0)\n"
                          << "  --grids ny1,ny2,...                         (structured nx=4*ny, default: 16,32,64,128)\n"
                          << "  --refs r0,r1,...                            (unstructured, default: 0,1,2,3)\n"
                          << "  --mesh nested|irregular|structured_tri      (default: nested)\n"
                          << "  --base-nx N --base-ny M                     (default: 22x6)\n"
                          << "  --struct-limiter auto|minmod|mc|vanleer|superbee (default: mc)\n"
                          << "  --unstruct-limiter auto|bj|venkat           (default: bj)\n"
                          << "  --tri-jitter val --tri-smooth n             (Delaunay mesh options)\n"
                          << "  --out dir                                   (default: output/tube_transport)\n";
            }
            return 0;
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    const auto sel = bench::parse_solver_selection(solver_arg);
    const auto specs = solvers::parse_scheme_specs(scheme_arg);
    const auto struct_lim = (struct_lim_arg == "auto")
        ? solvers::TVDSlopeLimiter::MC
        : solvers::parse_tvd_limiter(struct_lim_arg);
    const auto unstruct_lim = (unstruct_lim_arg == "auto")
        ? solvers::UnstructuredLimiter::BarthJespersen
        : solvers::parse_unstructured_limiter(unstruct_lim_arg);
    const Real eff_jitter = (tri_jitter >= 0.0) ? tri_jitter : (mesh_mode == "irregular" ? 0.45 : 0.35);
    const int eff_smooth = (tri_smooth >= 0) ? tri_smooth : (mesh_mode == "irregular" ? 0 : 5);

    if (sel.structured) {
        run_structured(specs, ny_grids, struct_lim, rk_method, cfl, t_end,
                       out_dir + "/structured", mpi_guard);
    }
    if (sel.unstructured) {
        run_unstructured(specs, mesh_mode, eff_jitter, eff_smooth, refs, base_nx, base_ny,
                         unstruct_lim, rk_method, cfl, t_end,
                         out_dir + "/unstructured", mpi_guard);
    }
    return 0;
}
