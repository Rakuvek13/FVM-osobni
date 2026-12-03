#include "benchmark_common.hpp"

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

constexpr const char* kProblemTag = "smooth_rotation";

struct RotationMetrics {
    Real peak_abs = 0.0;
    Real exact_peak_abs = 0.0;
    Real peak_retention = 0.0;
    Real l2_norm = 0.0;
    Real exact_l2_norm = 0.0;
    Real l2_retention = 0.0;
};

RotationMetrics analyze_structured_rotation(const StructuredMesh2D& mesh,
                                            const StructuredField2D& u,
                                            const StructuredField2D& u_exact,
                                            Real y_slice,
                                            const std::string& csv_path) {
    RotationMetrics m;
    Real sum_u2 = 0.0;
    Real sum_ex2 = 0.0;
    const Index nx = mesh.nx();
    const Index ny = mesh.ny();
    for (Index j = 0; j < ny; ++j) {
        const SignedIndex js = static_cast<SignedIndex>(j);
        for (Index i = 0; i < nx; ++i) {
            const SignedIndex is = static_cast<SignedIndex>(i);
            const Real val = u(is, js);
            const Real ex = u_exact(is, js);
            m.peak_abs = std::max(m.peak_abs, std::abs(val));
            m.exact_peak_abs = std::max(m.exact_peak_abs, std::abs(ex));
            sum_u2 += val * val;
            sum_ex2 += ex * ex;
        }
    }
    const Real area = mesh.cell_area();
    m.l2_norm = std::sqrt(sum_u2 * area);
    m.exact_l2_norm = std::sqrt(sum_ex2 * area);
    m.peak_retention = (m.exact_peak_abs > 0.0) ? (m.peak_abs / m.exact_peak_abs) : 0.0;
    m.l2_retention = (m.exact_l2_norm > 0.0) ? (m.l2_norm / m.exact_l2_norm) : 0.0;

    if (!csv_path.empty()) {
        std::filesystem::create_directories(std::filesystem::path(csv_path).parent_path());
        std::ofstream out(csv_path);
        out << std::setprecision(15) << "x,y,u,u_exact\n";
        Index j_best = 0;
        Real best_dy = std::numeric_limits<Real>::infinity();
        for (Index j = 0; j < ny; ++j) {
            const Real y = mesh.cell_center(0, static_cast<SignedIndex>(j)).y;
            const Real d = std::abs(y - y_slice);
            if (d < best_dy) {
                best_dy = d;
                j_best = j;
            }
        }
        const SignedIndex js = static_cast<SignedIndex>(j_best);
        for (Index i = 0; i < nx; ++i) {
            const SignedIndex is = static_cast<SignedIndex>(i);
            const Vec2 xc = mesh.cell_center(is, js);
            out << xc.x << ',' << xc.y << ',' << u(is, js) << ',' << u_exact(is, js) << '\n';
        }
    }
    return m;
}

RotationMetrics analyze_unstructured_rotation(const UnstructuredMesh2D& mesh,
                                              const std::vector<Real>& u,
                                              const std::vector<Real>& u_exact,
                                              Real y_slice,
                                              const std::string& csv_path) {
    RotationMetrics m;
    Real sum_u2 = 0.0, sum_ex2 = 0.0;
    const auto& cells = mesh.cells();
    for (Index c = 0; c < cells.size(); ++c) {
        const Real val = u[c];
        const Real ex = u_exact[c];
        const Real area = cells[c].area;
        m.peak_abs = std::max(m.peak_abs, std::abs(val));
        m.exact_peak_abs = std::max(m.exact_peak_abs, std::abs(ex));
        sum_u2 += area * val * val;
        sum_ex2 += area * ex * ex;
    }
    m.l2_norm = std::sqrt(sum_u2);
    m.exact_l2_norm = std::sqrt(sum_ex2);
    m.peak_retention = (m.exact_peak_abs > 0.0) ? (m.peak_abs / m.exact_peak_abs) : 0.0;
    m.l2_retention = (m.exact_l2_norm > 0.0) ? (m.l2_norm / m.exact_l2_norm) : 0.0;

    if (!csv_path.empty()) {
        std::filesystem::create_directories(std::filesystem::path(csv_path).parent_path());
        std::vector<std::pair<Real, Index>> pts;
        const Real band_tol = 0.75 * mesh.h_max_diam();
        for (Index c = 0; c < cells.size(); ++c) {
            const Vec2& p = cells[c].centroid;
            if (std::abs(p.y - y_slice) <= band_tol) {
                pts.emplace_back(p.x, c);
            }
        }
        std::sort(pts.begin(), pts.end());
        std::ofstream out(csv_path);
        out << std::setprecision(15) << "x,y,u,u_exact\n";
        for (auto [x, c] : pts) {
            const Vec2& p = cells[c].centroid;
            out << p.x << ',' << p.y << ',' << u[c] << ',' << u_exact[c] << '\n';
        }
    }
    return m;
}

void run_structured(const std::vector<solvers::SchemeSpec>& specs,
                    const std::vector<Index>& grids,
                    solvers::TVDSlopeLimiter tvd_limiter,
                    time::RKMethod rk_method,
                    Real cfl, Real t_end,
                    Real sigma, Real k_wave,
                    const std::string& out_dir,
                    const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);
    const Real x0 = 0.5;
    const Real y0 = 0.70;
    const Real inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
    auto u0_fn = [x0, y0, inv_2sig2, k_wave](Real x, Real y) -> Real {
        const Real dx = x - x0;
        const Real dy = y - y0;
        return std::exp(-(dx * dx + dy * dy) * inv_2sig2) * std::cos(k_wave * dx);
    };
    auto u_exact_fn = [u0_fn](Real x, Real y, Real t) -> Real {
        const Real theta = 2.0 * PI * t;
        const Real c = std::cos(theta);
        const Real s = std::sin(theta);
        const Real xr = x - 0.5;
        const Real yr = y - 0.5;
        const Real xp = 0.5 + xr * c + yr * s;
        const Real yp = 0.5 - xr * s + yr * c;
        return u0_fn(xp, yp);
    };

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletCellAvg;
    bc.left.value = u_exact_fn;
    bc.right = bc.left;
    bc.bottom = bc.left;
    bc.top = bc.left;

    solvers::StructuredConservationLaw law;
    law.fx = [](Real, Real y, Real u) { return -2.0 * PI * (y - 0.5) * u; };
    law.fy = [](Real x, Real, Real u) { return 2.0 * PI * (x - 0.5) * u; };
    law.alpha_x = [](Real, Real y, Real, Real) { return std::abs(-2.0 * PI * (y - 0.5)); };
    law.alpha_y = [](Real x, Real, Real, Real) { return std::abs(2.0 * PI * (x - 0.5)); };
    law.max_speeds = [](const StructuredField2D&, Real& max_ax, Real& max_ay) {
        max_ax = PI;
        max_ay = PI;
    };

    std::vector<ConvergenceRow> rows;
    if (is_root) {
        std::filesystem::create_directories(out_dir);
        std::cout << "=== Problem 4 [smooth_rotation | structured]: Smooth Solid-Body Rotation ===\n"
                  << "  v=(-2*pi*(y-0.5), 2*pi*(x-0.5)), center=(0.5,0.70), sigma=" << sigma
                  << ", k=" << k_wave / PI << "*pi, T=" << t_end << ", CFL=" << cfl
                  << ", RK=" << time::to_string(rk_method)
                  << ", ranks=" << mpi_guard.size() << "\n";
    }

    for (const auto spec : specs) {
        const auto cfg = bench::make_structured_scheme_config(spec, tvd_limiter, rk_method);
        if (is_root) std::cout << "\n[" << cfg.label << "]\n";

        for (Index idx = 0; idx < grids.size(); ++idx) {
            const Index n = grids[idx];
            const auto decomp = mpi::CartDecomp2D::create(n, n, false, false);
            StructuredMesh2D mesh = decomp.make_local_mesh(0.0, 1.0, 0.0, 1.0, 3);
            auto u = mesh.create_field();
            auto u_exact = mesh.create_field();
            mesh.initialize_cell_averages(u, u0_fn, 5);
            mesh.initialize_cell_averages(
                u_exact, [&](Real x, Real y) { return u_exact_fn(x, y, t_end); }, 5);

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
            if (idx + 1 == grids.size()) {
                const std::string run_id = bench::make_paraview_id(kProblemTag, "structured", cfg.tag);
                bench::configure_structured_vtk(opts, out_dir, run_id);
            }

            auto exact_diag = [&](Real t_now, const StructuredMesh2D& m, const StructuredField2D& num,
                                  StructuredField2D& ex_out, StructuredField2D& err_out) {
                m.initialize_cell_averages(
                    ex_out, [&](Real x, Real y) { return u_exact_fn(x, y, t_now); }, 5);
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
                StructuredMesh2D global_mesh(0.0, 1.0, 0.0, 1.0, n, n, 0);
                const auto metrics = analyze_structured_rotation(
                    global_mesh, u_global, u_exact_global, y0,
                    out_dir + "/profile_" + cfg.tag + "_N" + std::to_string(n) + ".csv");

                std::cout << "  N=" << n << "x" << n
                          << " | steps=" << summary.steps
                          << " | u in [" << summary.final_stats.min_val << ", " << summary.final_stats.max_val << "]"
                          << " | R_peak=" << metrics.peak_retention
                          << " | R_L2=" << metrics.l2_retention
                          << " | E1=" << norms.l1
                          << " | Einf=" << norms.linf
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
        std::cout << "Saved structured smooth_rotation outputs to " << out_dir << "/\n\n";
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
                      Real sigma, Real k_wave,
                      const std::string& out_dir,
                      const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);
    const Real x0 = 0.5, y0 = 0.70;
    const Real inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
    auto u0_fn = [x0, y0, inv_2sig2, k_wave](Real x, Real y) -> Real {
        const Real dx = x - x0;
        const Real dy = y - y0;
        return std::exp(-(dx * dx + dy * dy) * inv_2sig2) * std::cos(k_wave * dx);
    };
    auto u_exact_fn = [u0_fn](Real x, Real y, Real t) -> Real {
        const Real theta = 2.0 * PI * t;
        const Real c = std::cos(theta);
        const Real s = std::sin(theta);
        const Real xr = x - 0.5;
        const Real yr = y - 0.5;
        const Real xp = 0.5 + xr * c + yr * s;
        const Real yp = 0.5 - xr * s + yr * c;
        return u0_fn(xp, yp);
    };

    const auto law = solvers::make_unstructured_advection_law(
        [](Real x, Real y) -> Vec2 {
            return {-2.0 * PI * (y - 0.5), 2.0 * PI * (x - 0.5)};
        });
    auto bc_val = [u_exact_fn](Real x, Real y, Real t, int) -> Real {
        return u_exact_fn(x, y, t);
    };

    const Index max_ref = *std::max_element(ref_levels.begin(), ref_levels.end());
    const auto meshes = bench::build_mesh_hierarchy(
        0.0, 1.0, 0.0, 1.0, base_nx, base_ny, max_ref, mesh_mode, eff_jitter, eff_smooth, 42);
    const std::string mesh_suffix = (mesh_mode == "nested") ? "" : ("_" + mesh_mode);

    if (is_root) {
        std::filesystem::create_directories(out_dir);
        std::cout << "=== Problem 4 [smooth_rotation | unstructured]: Smooth Solid-Body Rotation on Triangles ===\n"
                  << "  mesh=" << mesh_mode << " [base=" << base_nx << "x" << base_ny
                  << ", jitter=" << eff_jitter << ", smooth=" << eff_smooth << "]"
                  << ", sigma=" << sigma << ", k=" << k_wave / PI << "*pi"
                  << ", T=" << t_end << ", CFL=" << cfl
                  << ", RK=" << time::to_string(rk_method)
                  << ", ranks=" << mpi_guard.size() << "\n";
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
            mesh.initialize_cell_averages(u, u0_fn, 8);
            mesh.initialize_cell_averages(
                u_exact, [&](Real x, Real y) { return u_exact_fn(x, y, t_end); }, 8);

            const auto u_decomp = mpi::UnstructuredDecomp::create(mesh);
            solvers::UnstructuredFVSolver solver(
                mesh, law, bc_val, cfg.scheme, 3,
                cfg.limiter, cfg.eno_order, solvers::WENOWeightType::WENO_Z,
                &u_decomp, cfg.weno_order);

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
                m.initialize_cell_averages(
                    ex_out, [&](Real x, Real y) { return u_exact_fn(x, y, t_now); }, 8);
                err_out.resize(num.size());
                for (Index c = 0; c < num.size(); ++c) {
                    err_out[c] = std::abs(num[c] - ex_out[c]);
                }
            };

            const auto summary = solver.run(u, opts, exact_diag);
            if (is_root) {
                const auto norms = compute_error_norms(u, u_exact, mesh.cell_areas());
                const auto metrics = analyze_unstructured_rotation(
                    mesh, u, u_exact, y0,
                    out_dir + "/profile_" + cfg.tag + mesh_suffix + "_ref" + std::to_string(ref) + ".csv");

                std::cout << "  [ref=" << ref << "] cells=" << mesh.num_cells()
                          << " | steps=" << summary.steps
                          << " | h_diam=" << mesh.h_max_diam()
                          << " | u in [" << summary.final_stats.min_val << ", "
                          << summary.final_stats.max_val << "]"
                          << " | R_peak=" << metrics.peak_retention
                          << " | R_L2=" << metrics.l2_retention
                          << " | E1=" << norms.l1
                          << " | Einf=" << norms.linf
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
        std::cout << "Saved unstructured smooth_rotation outputs to " << out_dir << "/\n\n";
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
    Real t_end = 1.0;
    Real cfl = 0.45;
    Real sigma = 0.06;
    Real k_wave = 6.0 * PI;
    std::vector<Index> grids = {40, 80, 160, 320};
    std::vector<Index> refs = {0, 1, 2, 3};
    Index base_nx = 14;
    Index base_ny = 14;
    Real tri_jitter = -1.0;
    int tri_smooth = -1;
    std::string out_dir = "output/smooth_rotation";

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
        else if (arg == "--sigma" && i + 1 < argc) sigma = std::stod(argv[++i]);
        else if (arg == "--k" && i + 1 < argc) k_wave = std::stod(argv[++i]);
        else if (arg == "--grids" && i + 1 < argc) grids = bench::parse_index_list(argv[++i]);
        else if (arg == "--refs" && i + 1 < argc) refs = bench::parse_index_list(argv[++i]);
        else if (arg == "--base-nx" && i + 1 < argc) base_nx = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--base-ny" && i + 1 < argc) base_ny = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--tri-jitter" && i + 1 < argc) tri_jitter = std::stod(argv[++i]);
        else if (arg == "--tri-smooth" && i + 1 < argc) tri_smooth = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            if (mpi_guard.rank() == 0) {
                std::cout << "Usage: problem4 (smooth_rotation) [options]\n"
                          << "  --solver structured|unstructured|all        (default: all)\n"
                          << "  --scheme first|tvd|eno2|eno3|eno|weno3|weno5|weno|all (default: all)\n"
                          << "  --rk euler|ssp_rk2|ssp_rk3|rk4|rk5          (default: rk5)\n"
                          << "  --cfl val                                   (default: 0.45)\n"
                          << "  --t val                                     (default: 1.0)\n"
                          << "  --sigma val --k val                         (wave packet, default: 0.06, 6*pi)\n"
                          << "  --grids n1,n2,...                           (structured, default: 40,80,160,320)\n"
                          << "  --refs r0,r1,...                            (unstructured, default: 0,1,2,3)\n"
                          << "  --mesh nested|irregular|structured_tri      (default: nested)\n"
                          << "  --base-nx N --base-ny M                     (default: 14x14)\n"
                          << "  --struct-limiter auto|minmod|mc|vanleer|superbee (default: mc)\n"
                          << "  --unstruct-limiter auto|bj|venkat           (default: venkat)\n"
                          << "  --tri-jitter val --tri-smooth n             (Delaunay mesh options)\n"
                          << "  --out dir                                   (default: output/smooth_rotation)\n";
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
        ? solvers::UnstructuredLimiter::Venkatakrishnan
        : solvers::parse_unstructured_limiter(unstruct_lim_arg);
    const Real eff_jitter = (tri_jitter >= 0.0) ? tri_jitter : (mesh_mode == "irregular" ? 0.45 : 0.35);
    const int eff_smooth = (tri_smooth >= 0) ? tri_smooth : (mesh_mode == "irregular" ? 0 : 5);

    if (sel.structured) {
        run_structured(specs, grids, struct_lim, rk_method, cfl, t_end, sigma, k_wave,
                       out_dir + "/structured", mpi_guard);
    }
    if (sel.unstructured) {
        run_unstructured(specs, mesh_mode, eff_jitter, eff_smooth, refs, base_nx, base_ny,
                         unstruct_lim, rk_method, cfl, t_end, sigma, k_wave,
                         out_dir + "/unstructured", mpi_guard);
    }
    return 0;
}
