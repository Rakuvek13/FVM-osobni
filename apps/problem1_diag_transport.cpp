#include "benchmark_common.hpp"
#include "fvm/mesh/geometry_exact.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace fvm;

constexpr const char* kProblemTag = "diag_transport";

struct NormalProfileMetrics {
    Real peak_mid = 0.0;
    Real peak_loss = 0.0;
    Real thickness_10_90_mid = -1.0;    // along x + y = 1.0
    Real thickness_10_90_early = -1.0;  // along x + y = 0.5
};

Real measure_10_90_from_ordered(const std::vector<Real>& eta,
                                const std::vector<Real>& val,
                                Real w,
                                Real& peak_out) {
    peak_out = 0.0;
    const Real half_band_eta = 0.5 * w / std::sqrt(2.0);
    for (Index k = 0; k < eta.size(); ++k) {
        if (std::abs(eta[k]) < half_band_eta) {
            peak_out = std::max(peak_out, val[k]);
        }
    }

    Real eta_90 = -1.0, eta_10 = -1.0;
    bool found_90 = false, found_10 = false;
    for (Index k = 0; k + 1 < eta.size(); ++k) {
        if (eta[k] < 0.0 && eta[k + 1] < 0.0) continue;
        const Real u0 = val[k], u1 = val[k + 1];
        if (!found_90 && u0 >= 0.9 && u1 < 0.9) {
            eta_90 = eta[k] + ((0.9 - u0) / (u1 - u0)) * (eta[k + 1] - eta[k]);
            found_90 = true;
        }
        if (!found_10 && u0 >= 0.1 && u1 < 0.1) {
            eta_10 = eta[k] + ((0.1 - u0) / (u1 - u0)) * (eta[k + 1] - eta[k]);
            found_10 = true;
        }
    }
    return (found_90 && found_10 && eta_10 >= eta_90) ? (eta_10 - eta_90) : -1.0;
}

Real measure_10_90_along_antidiag(const StructuredMesh2D& mesh,
                                  const StructuredField2D& u,
                                  Index sum_ij,
                                  Real w,
                                  Real& peak_out) {
    const Index N = mesh.nx();
    std::vector<Real> eta;
    std::vector<Real> val;

    const Index i_max = std::min(sum_ij, N - 1);
    const Index i_min = (sum_ij >= N - 1) ? (sum_ij - (N - 1)) : 0;
    for (Index ii = i_max + 1; ii > i_min; --ii) {
        const Index i = ii - 1;
        const Index j = sum_ij - i;
        const Vec2 xc = mesh.cell_center(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j));
        eta.push_back((xc.y - xc.x) / std::sqrt(2.0));
        val.push_back(u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)));
    }
    return measure_10_90_from_ordered(eta, val, w, peak_out);
}

NormalProfileMetrics analyze_structured_profile(const StructuredMesh2D& mesh,
                                                const StructuredField2D& u,
                                                const StructuredField2D& u_exact,
                                                Real w,
                                                const std::string& csv_path) {
    const Index N = mesh.nx();
    NormalProfileMetrics m;
    Real peak_early = 0.0;
    m.thickness_10_90_early = measure_10_90_along_antidiag(mesh, u, N / 2 - 1, w, peak_early);
    m.thickness_10_90_mid = measure_10_90_along_antidiag(mesh, u, N - 1, w, m.peak_mid);

    if (!csv_path.empty()) {
        std::filesystem::create_directories(std::filesystem::path(csv_path).parent_path());
        std::ofstream out(csv_path);
        out << std::setprecision(15) << "eta,u,u_exact\n";
        for (Index k = 0; k < N; ++k) {
            const SignedIndex i = static_cast<SignedIndex>(N - 1 - k);
            const SignedIndex j = static_cast<SignedIndex>(k);
            const Vec2 xc = mesh.cell_center(i, j);
            const Real e = (xc.y - xc.x) / std::sqrt(2.0);
            out << e << ',' << u(i, j) << ',' << u_exact(i, j) << '\n';
        }
    }

    m.peak_loss = 1.0 - m.peak_mid;
    return m;
}

NormalProfileMetrics analyze_unstructured_profile(const UnstructuredMesh2D& mesh,
                                                  const std::vector<Real>& u,
                                                  const std::vector<Real>& u_exact,
                                                  Real w,
                                                  const std::string& csv_path) {
    auto extract_slice = [&](Real x_plus_y_target,
                             std::vector<Real>& eta_out,
                             std::vector<Real>& u_out,
                             std::vector<Real>& ex_out) {
        std::vector<std::pair<Real, Index>> pts;
        const Real band_tol = 0.75 * mesh.h_max_diam();
        const auto& cells = mesh.cells();
        for (Index c = 0; c < cells.size(); ++c) {
            const Vec2& p = cells[c].centroid;
            if (std::abs((p.x + p.y) - x_plus_y_target) <= band_tol) {
                pts.emplace_back((p.y - p.x) / std::sqrt(2.0), c);
            }
        }
        std::sort(pts.begin(), pts.end());
        eta_out.clear();
        u_out.clear();
        ex_out.clear();
        eta_out.reserve(pts.size());
        u_out.reserve(pts.size());
        ex_out.reserve(pts.size());
        for (auto [e, c] : pts) {
            eta_out.push_back(e);
            u_out.push_back(u[c]);
            ex_out.push_back(u_exact[c]);
        }
    };

    NormalProfileMetrics m;
    std::vector<Real> eta_early, u_early, ex_early;
    extract_slice(0.5, eta_early, u_early, ex_early);
    Real peak_early = 0.0;
    m.thickness_10_90_early = measure_10_90_from_ordered(eta_early, u_early, w, peak_early);

    std::vector<Real> eta_mid, u_mid, ex_mid;
    extract_slice(1.0, eta_mid, u_mid, ex_mid);
    m.thickness_10_90_mid = measure_10_90_from_ordered(eta_mid, u_mid, w, m.peak_mid);
    m.peak_loss = 1.0 - m.peak_mid;

    if (!csv_path.empty()) {
        std::filesystem::create_directories(std::filesystem::path(csv_path).parent_path());
        std::ofstream out(csv_path);
        out << std::setprecision(15) << "eta,u,u_exact\n";
        for (Index k = 0; k < eta_mid.size(); ++k) {
            out << eta_mid[k] << ',' << u_mid[k] << ',' << ex_mid[k] << '\n';
        }
    }
    return m;
}

std::string fmt_thick(Real d) {
    if (d < 0.0) return "merged(<0.9)";
    std::ostringstream oss;
    oss << std::setprecision(5) << d;
    return oss.str();
}

void init_structured_band(const StructuredMesh2D& mesh, Real w, StructuredField2D& f) {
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
                geom::intersection_area_diagonal_band(poly, w) / area;
        }
    }
}

void init_unstructured_band(const UnstructuredMesh2D& mesh, Real w, std::vector<Real>& f) {
    f.resize(mesh.num_cells());
    for (Index c = 0; c < mesh.num_cells(); ++c) {
        f[c] = geom::intersection_area_diagonal_band(mesh.cell_polygon(c), w) / mesh.cells()[c].area;
    }
}

void run_structured(const std::vector<solvers::SchemeSpec>& specs,
                    const std::vector<Index>& grids,
                    solvers::TVDSlopeLimiter tvd_limiter,
                    time::RKMethod rk_method,
                    Real cfl, Real t_end, Real w,
                    const std::string& out_dir,
                    const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletFaceAvg;
    bc.left.face_avg = [w](Real y0, Real y1, Real) {
        return geom::interval_overlap_fraction(y0, y1, 0.0, w);
    };
    bc.bottom.type = StructuredBCType::DirichletFaceAvg;
    bc.bottom.face_avg = [w](Real x0, Real x1, Real) {
        return geom::interval_overlap_fraction(x0, x1, 0.0, w);
    };
    bc.right.type = StructuredBCType::ZeroGradient;
    bc.top.type = StructuredBCType::ZeroGradient;

    const auto law = solvers::make_linear_advection_law(1.0, 1.0);
    std::vector<ConvergenceRow> rows;
    if (is_root) {
        std::filesystem::create_directories(out_dir);
        std::cout << "=== Problem 1 [diag_transport | structured]: Diagonal Band on (0,1)^2 ===\n"
                  << "  a=(1,1), w=" << w << ", T=" << t_end << ", CFL=" << cfl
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
            init_structured_band(mesh, w, u);
            init_structured_band(mesh, w, u_exact);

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

            auto exact_diag = [w](Real, const StructuredMesh2D& m, const StructuredField2D& num,
                                  StructuredField2D& exact_out, StructuredField2D& err_out) {
                init_structured_band(m, w, exact_out);
                for (Index j = 0; j < m.ny(); ++j) {
                    for (Index i = 0; i < m.nx(); ++i) {
                        const SignedIndex is = static_cast<SignedIndex>(i);
                        const SignedIndex js = static_cast<SignedIndex>(j);
                        err_out(is, js) = std::abs(num(is, js) - exact_out(is, js));
                    }
                }
            };

            const auto summary = solver.run(u, opts, exact_diag);
            const auto norms = mpi::compute_error_norms(u, u_exact, mesh.cell_area(), decomp);
            const auto u_global = mpi::gather_structured_field(u, decomp);

            if (is_root) {
                StructuredMesh2D global_mesh(0.0, 1.0, 0.0, 1.0, n, n, 0);
                auto u_exact_global = global_mesh.create_field();
                init_structured_band(global_mesh, w, u_exact_global);
                const auto prof = analyze_structured_profile(
                    global_mesh, u_global, u_exact_global, w,
                    out_dir + "/profile_" + cfg.tag + "_N" + std::to_string(n) + ".csv");

                std::cout << "  N=" << n << "x" << n
                          << " | steps=" << summary.steps
                          << " | u in [" << summary.final_stats.min_val << ", " << summary.final_stats.max_val << "]"
                          << " | peak_mid=" << prof.peak_mid << " (loss=" << prof.peak_loss << ")"
                          << " | d10_90(x+y=0.5)=" << fmt_thick(prof.thickness_10_90_early)
                          << " | d10_90(x+y=1.0)=" << fmt_thick(prof.thickness_10_90_mid)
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
        std::cout << "Saved structured diag_transport outputs to " << out_dir << "/\n\n";
    }
}

void run_unstructured(const std::vector<solvers::SchemeSpec>& specs,
                      const std::string& mesh_mode,
                      Real eff_jitter, int eff_smooth,
                      const std::vector<Index>& ref_levels,
                      Index base_nx, Index base_ny,
                      solvers::UnstructuredLimiter tvd_limiter,
                      time::RKMethod rk_method,
                      Real cfl, Real t_end, Real w,
                      const std::string& out_dir,
                      const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);
    const Index max_ref = *std::max_element(ref_levels.begin(), ref_levels.end());
    const auto meshes = bench::build_mesh_hierarchy(
        0.0, 1.0, 0.0, 1.0, base_nx, base_ny, max_ref, mesh_mode, eff_jitter, eff_smooth, 42);
    const std::string mesh_suffix = (mesh_mode == "nested") ? "" : ("_" + mesh_mode);

    const auto law = solvers::make_unstructured_advection_law(
        [](Real, Real) -> Vec2 { return {1.0, 1.0}; });
    auto bc_val = [w](Real x, Real y, Real, int) -> Real {
        return (std::abs(y - x) < w) ? 1.0 : 0.0;
    };
    auto bc_type = [](int tag) -> solvers::UnstructuredBCType {
        return (tag == 2 || tag == 4)
            ? solvers::UnstructuredBCType::Outflow
            : solvers::UnstructuredBCType::Dirichlet;
    };

    if (is_root) {
        std::filesystem::create_directories(out_dir);
        std::cout << "=== Problem 1 [diag_transport | unstructured]: Diagonal Band on Triangles ===\n"
                  << "  mesh=" << mesh_mode << " [base=" << base_nx << "x" << base_ny
                  << ", jitter=" << eff_jitter << ", smooth=" << eff_smooth << "]"
                  << ", a=(1,1), w=" << w << ", T=" << t_end << ", CFL=" << cfl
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
            init_unstructured_band(mesh, w, u);
            init_unstructured_band(mesh, w, u_exact);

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

            auto exact_diag = [w](Real, const UnstructuredMesh2D& m, const std::vector<Real>& num,
                                  std::vector<Real>& ex_out, std::vector<Real>& err_out) {
                init_unstructured_band(m, w, ex_out);
                err_out.resize(num.size());
                for (Index c = 0; c < num.size(); ++c) {
                    err_out[c] = std::abs(num[c] - ex_out[c]);
                }
            };

            const auto summary = solver.run(u, opts, exact_diag);
            if (is_root) {
                const auto norms = compute_error_norms(u, u_exact, mesh.cell_areas());
                const auto prof = analyze_unstructured_profile(
                    mesh, u, u_exact, w,
                    out_dir + "/profile_" + cfg.tag + mesh_suffix + "_ref" + std::to_string(ref) + ".csv");

                std::cout << "  [ref=" << ref << "] cells=" << mesh.num_cells()
                          << " | steps=" << summary.steps
                          << " | h_diam=" << mesh.h_max_diam()
                          << " | u in [" << summary.final_stats.min_val << ", " << summary.final_stats.max_val << "]"
                          << " | peak_mid=" << prof.peak_mid << " (loss=" << prof.peak_loss << ")"
                          << " | d10_90(x+y=1.0)=" << fmt_thick(prof.thickness_10_90_mid)
                          << " | E1=" << norms.l1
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
        std::cout << "Saved unstructured diag_transport outputs to " << out_dir << "/\n\n";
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
    Real w = 0.2;
    std::vector<Index> grids = {40, 80, 160, 320};
    std::vector<Index> refs = {0, 1, 2, 3};
    Index base_nx = 15;
    Index base_ny = 15;
    Real tri_jitter = -1.0;
    int tri_smooth = -1;
    std::string out_dir = "output/diag_transport";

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
        else if (arg == "--w" && i + 1 < argc) w = std::stod(argv[++i]);
        else if (arg == "--grids" && i + 1 < argc) grids = bench::parse_index_list(argv[++i]);
        else if (arg == "--refs" && i + 1 < argc) refs = bench::parse_index_list(argv[++i]);
        else if (arg == "--base-nx" && i + 1 < argc) base_nx = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--base-ny" && i + 1 < argc) base_ny = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--tri-jitter" && i + 1 < argc) tri_jitter = std::stod(argv[++i]);
        else if (arg == "--tri-smooth" && i + 1 < argc) tri_smooth = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            if (mpi_guard.rank() == 0) {
                std::cout << "Usage: problem1 (diag_transport) [options]\n"
                          << "  --solver structured|unstructured|all        (default: all)\n"
                          << "  --scheme first|tvd|eno2|eno3|eno|weno3|weno5|weno|all (default: all)\n"
                          << "  --rk euler|ssp_rk2|ssp_rk3|rk4|rk5          (default: rk5)\n"
                          << "  --cfl val                                   (default: 0.45)\n"
                          << "  --t val                                     (default: 1.0)\n"
                          << "  --w val                                     (default: 0.2)\n"
                          << "  --grids n1,n2,...                           (structured, default: 40,80,160,320)\n"
                          << "  --refs r0,r1,...                            (unstructured, default: 0,1,2,3)\n"
                          << "  --mesh nested|irregular|structured_tri      (default: nested)\n"
                          << "  --base-nx N --base-ny M                     (default: 15x15)\n"
                          << "  --struct-limiter auto|minmod|mc|vanleer|superbee (default: mc)\n"
                          << "  --unstruct-limiter auto|bj|venkat           (default: bj)\n"
                          << "  --tri-jitter val --tri-smooth n             (Delaunay mesh options)\n"
                          << "  --out dir                                   (default: output/diag_transport)\n";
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
        run_structured(specs, grids, struct_lim, rk_method, cfl, t_end, w,
                       out_dir + "/structured", mpi_guard);
    }
    if (sel.unstructured) {
        run_unstructured(specs, mesh_mode, eff_jitter, eff_smooth, refs, base_nx, base_ny,
                         unstruct_lim, rk_method, cfl, t_end, w,
                         out_dir + "/unstructured", mpi_guard);
    }
    return 0;
}
