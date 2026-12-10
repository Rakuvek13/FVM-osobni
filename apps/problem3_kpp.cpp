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

constexpr const char* kProblemTag = "kpp";

StructuredField2D restrict_by_averaging(const StructuredField2D& fine, Index nx, Index ny) {
    const Index rx = fine.nx() / nx;
    const Index ry = fine.ny() / ny;
    StructuredField2D coarse(nx, ny, 0, 0.0);
    const Real inv_factor = 1.0 / static_cast<Real>(rx * ry);
    for (Index j = 0; j < ny; ++j) {
        for (Index i = 0; i < nx; ++i) {
            Real sum = 0.0;
            for (Index sj = 0; sj < ry; ++sj) {
                for (Index si = 0; si < rx; ++si) {
                    sum += fine(static_cast<SignedIndex>(i * rx + si),
                                static_cast<SignedIndex>(j * ry + sj));
                }
            }
            coarse(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = sum * inv_factor;
        }
    }
    return coarse;
}

void init_structured_kpp(const StructuredMesh2D& mesh,
                         StructuredField2D& u,
                         Real u_in, Real u_out) {
    const Real dx = mesh.dx();
    const Real dy = mesh.dy();
    const Real area = mesh.cell_area();
    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real y0 = mesh.ymin() + static_cast<Real>(j) * dy;
        const Real y1 = y0 + dy;
        for (Index i = 0; i < mesh.nx(); ++i) {
            const Real x0 = mesh.xmin() + static_cast<Real>(i) * dx;
            const Real x1 = x0 + dx;
            const Real disk_area = geom::disk_intersection_area_rect(x0, x1, y0, y1, 1.0);
            const Real frac = disk_area / area;
            u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) =
                u_out + (u_in - u_out) * frac;
        }
    }
}

void init_unstructured_kpp(const UnstructuredMesh2D& mesh,
                           std::vector<Real>& u,
                           Real u_in, Real u_out) {
    u.resize(mesh.num_cells());
    for (Index c = 0; c < mesh.num_cells(); ++c) {
        const Real disk_area = geom::disk_intersection_area_polygon(mesh.cell_polygon(c), 1.0);
        const Real frac = std::clamp(disk_area / mesh.cells()[c].area, 0.0, 1.0);
        u[c] = u_out + (u_in - u_out) * frac;
    }
}

void write_structured_kpp_cut_csv(const StructuredMesh2D& mesh,
                                  const StructuredField2D& u,
                                  Real y_cut,
                                  const std::string& path) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    Index j_best = 0;
    Real best_dy = std::numeric_limits<Real>::infinity();
    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real d = std::abs(mesh.cell_center(0, static_cast<SignedIndex>(j)).y - y_cut);
        if (d < best_dy) {
            best_dy = d;
            j_best = j;
        }
    }
    const SignedIndex js = static_cast<SignedIndex>(j_best);
    std::ofstream out(path);
    out << std::setprecision(15) << "x,y,u\n";
    for (Index i = 0; i < mesh.nx(); ++i) {
        const SignedIndex is = static_cast<SignedIndex>(i);
        const Vec2 xc = mesh.cell_center(is, js);
        out << xc.x << ',' << xc.y << ',' << u(is, js) << '\n';
    }
}

void write_unstructured_kpp_cut_csv(const UnstructuredMesh2D& mesh,
                                    const std::vector<Real>& u,
                                    Real y_cut,
                                    const std::string& path) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::vector<std::pair<Real, Index>> pts;
    const Real band_tol = 0.75 * mesh.h_max_diam();
    const auto& cells = mesh.cells();
    for (Index c = 0; c < cells.size(); ++c) {
        const Vec2& p = cells[c].centroid;
        if (std::abs(p.y - y_cut) <= band_tol) {
            pts.emplace_back(p.x, c);
        }
    }
    std::sort(pts.begin(), pts.end());
    std::ofstream out(path);
    out << std::setprecision(15) << "x,y,u\n";
    for (auto [x, c] : pts) {
        const Vec2& p = cells[c].centroid;
        out << p.x << ',' << p.y << ',' << u[c] << '\n';
    }
}

void run_structured(const std::vector<solvers::SchemeSpec>& specs,
                    const std::vector<Index>& grids,
                    Index ref_n,
                    solvers::TVDSlopeLimiter tvd_limiter,
                    time::RKMethod rk_method,
                    Real cfl, Real t_end,
                    const std::string& out_dir,
                    const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);
    const Real domain_half = 2.5;
    const Real u_in = 3.5 * PI;
    const Real u_out = 0.25 * PI;

    solvers::StructuredConservationLaw law;
    law.fx = [](Real, Real, Real u) { return std::sin(u); };
    law.fy = [](Real, Real, Real u) { return std::cos(u); };
    law.alpha_x = [](Real, Real, Real, Real) { return 1.0; };
    law.alpha_y = [](Real, Real, Real, Real) { return 1.0; };
    law.max_speeds = [](const StructuredField2D&, Real& max_ax, Real& max_ay) {
        max_ax = 1.0;
        max_ay = 1.0;
    };

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletExact;
    bc.left.value = [u_out](Real, Real, Real) { return u_out; };
    bc.right = bc.left;
    bc.bottom = bc.left;
    bc.top = bc.left;

    StructuredField2D ref_field;
    bool has_ref = false;
    if (ref_n > 0) {
        if (is_root) {
            std::cout << "Computing structured KPP monotone reference on " << ref_n << "x" << ref_n
                      << " grid (ranks=" << mpi_guard.size() << ")...\n";
        }
        const auto ref_decomp = mpi::CartDecomp2D::create(ref_n, ref_n, false, false);
        StructuredMesh2D ref_mesh = ref_decomp.make_local_mesh(
            -domain_half, domain_half, -domain_half, domain_half, 1);
        auto local_ref = ref_mesh.create_field();
        init_structured_kpp(ref_mesh, local_ref, u_in, u_out);
        solvers::StructuredFVSolver ref_solver(
            ref_mesh, bc, law, solvers::ReconstructionScheme::FirstOrder,
            solvers::TVDSlopeLimiter::Minmod, 3, solvers::WENOWeightType::WENO_Z, &ref_decomp);
        solvers::SolverRunOptions ref_opts;
        ref_opts.rk_method = time::RKMethod::Euler;
        ref_opts.cfl = cfl;
        ref_opts.t_end = t_end;
        const auto ref_sum = ref_solver.run(local_ref, ref_opts);
        ref_field = mpi::gather_structured_field(local_ref, ref_decomp);
        has_ref = true;
        if (is_root) {
            std::cout << "  Reference done: steps=" << ref_sum.steps
                      << ", time=" << ref_sum.runtime_sec << "s"
                      << ", u in [" << ref_sum.final_stats.min_val << ", " << ref_sum.final_stats.max_val << "]"
                      << ", max_RM=" << ref_sum.max_conservation_residual << "\n";
        }
    }

    std::vector<ConvergenceRow> rows;
    if (is_root) {
        std::filesystem::create_directories(out_dir);
        std::cout << "=== Problem 3 [kpp | structured]: KPP Rotating Wave on (-2.5,2.5)^2 ===\n"
                  << "  T=" << t_end << ", CFL=" << cfl << ", alpha=1, u_out=pi/4"
                  << ", RK=" << time::to_string(rk_method)
                  << ", ranks=" << mpi_guard.size() << "\n";
    }

    for (const auto spec : specs) {
        const auto cfg = bench::make_structured_scheme_config(spec, tvd_limiter, rk_method);
        if (is_root) std::cout << "\n[" << cfg.label << "]\n";

        for (Index idx = 0; idx < grids.size(); ++idx) {
            const Index n = grids[idx];
            const auto decomp = mpi::CartDecomp2D::create(n, n, false, false);
            StructuredMesh2D mesh = decomp.make_local_mesh(
                -domain_half, domain_half, -domain_half, domain_half, 3);
            auto u = mesh.create_field();
            init_structured_kpp(mesh, u, u_in, u_out);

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

            const auto summary = solver.run(u, opts);

            ErrorNorms norms;
            const bool is_self_ref =
                (cfg.scheme == solvers::ReconstructionScheme::FirstOrder && has_ref && n == ref_n);
            const bool can_compare_ref = has_ref && !is_self_ref && ref_n % n == 0 && ref_n >= n;
            if (can_compare_ref) {
                StructuredField2D ref_coarse_glob;
                if (is_root) {
                    ref_coarse_glob = (ref_n == n) ? ref_field : restrict_by_averaging(ref_field, n, n);
                }
                auto local_ref_coarse = mesh.create_field();
                mpi::scatter_structured_field(ref_coarse_glob, local_ref_coarse, decomp);
                norms = mpi::compute_error_norms(u, local_ref_coarse, mesh.cell_area(), decomp);
            }

            if (idx + 1 == grids.size()) {
                const auto u_global = mpi::gather_structured_field(u, decomp);
                if (is_root) {
                    StructuredMesh2D global_mesh(
                        -domain_half, domain_half, -domain_half, domain_half, n, n, 0);
                    write_structured_kpp_cut_csv(
                        global_mesh, u_global, 0.6344,
                        out_dir + "/cut_" + cfg.tag + "_N" + std::to_string(n) + ".csv");
                }
            }

            if (is_root) {
                std::cout << "  N=" << n << "x" << n
                          << " | steps=" << summary.steps
                          << " | u in [" << summary.final_stats.min_val << ", " << summary.final_stats.max_val << "]";
                if (is_self_ref) {
                    std::cout << " | (reference grid)";
                } else if (can_compare_ref) {
                    std::cout << " | E1_vs_ref=" << norms.l1
                              << " | Einf_vs_ref=" << norms.linf;
                }
                std::cout << " | max_RM=" << summary.max_conservation_residual << "\n";

                if (can_compare_ref) {
                    rows.push_back({
                        cfg.label,
                        n * n,
                        mesh.dx(),
                        norms,
                        0.0, 0.0, 0.0,
                        summary.max_conservation_residual,
                        summary.runtime_sec
                    });
                }
            }
        }
    }

    if (is_root) {
        populate_eoc(rows);
        std::cout << "\n";
        print_convergence_table(std::cout, rows);
        write_convergence_csv(out_dir + "/convergence.csv", rows);
        std::cout << "Saved structured kpp outputs to " << out_dir << "/\n\n";
    }
}

void run_unstructured(const std::vector<solvers::SchemeSpec>& specs,
                      Real tri_jitter, int lloyd_iters,
                      const std::vector<Index>& ref_levels,
                      Index base_nx, Index base_ny,
                      solvers::UnstructuredLimiter tvd_limiter,
                      time::RKMethod rk_method,
                      Real cfl, Real t_end,
                      const std::string& out_dir,
                      const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);
    const Real half = 2.5;
    const Real u_in = 3.5 * PI;
    const Real u_out = 0.25 * PI;

    const Index max_run_ref = *std::max_element(ref_levels.begin(), ref_levels.end());
    const auto meshes = bench::build_mesh_hierarchy(
        -half, half, -half, half, base_nx, base_ny, max_run_ref, tri_jitter, lloyd_iters, 42);
    const std::string mesh_suffix = (lloyd_iters > 0) ? "_lloyd" : "";

    const auto law = solvers::make_unstructured_kpp_law();
    auto bc_val = [u_out](Real, Real, Real, int) -> Real { return u_out; };

    if (is_root) {
        std::filesystem::create_directories(out_dir);
        std::cout << "=== Problem 3 [kpp | unstructured]: KPP Rotating Wave on Triangles ===\n"
                  << "  mesh=perturbed [base=" << base_nx << "x" << base_ny
                  << ", jitter=" << tri_jitter << ", lloyd=" << lloyd_iters << "]"
                  << ", domain=[-2.5,2.5]^2, T=" << t_end << ", CFL=" << cfl
                  << ", alpha=1, RK=" << time::to_string(rk_method)
                  << ", ranks=" << mpi_guard.size() << "\n";
        bench::print_mesh_quality_summary(std::cout, meshes, ref_levels);
    }

    for (const auto spec : specs) {
        const auto cfg = bench::make_unstructured_scheme_config(spec, tvd_limiter, rk_method);
        if (is_root) std::cout << "\n[" << cfg.label << "]\n";

        for (Index ridx = 0; ridx < ref_levels.size(); ++ridx) {
            const Index ref = ref_levels[ridx];
            const auto& mesh = meshes.at(ref);
            if (is_root) mesh.verify_geometry();

            std::vector<Real> u;
            init_unstructured_kpp(mesh, u, u_in, u_out);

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

            const auto summary = solver.run(u, opts);
            if (is_root) {
                if (ridx + 1 == ref_levels.size()) {
                    write_unstructured_kpp_cut_csv(
                        mesh, u, 0.6344,
                        out_dir + "/cut_" + cfg.tag + mesh_suffix + "_ref" + std::to_string(ref) + ".csv");
                }

                std::cout << "  [ref=" << ref << "] cells=" << mesh.num_cells()
                          << " | steps=" << summary.steps
                          << " | h=" << mesh.h_eff()
                          << " | u in [" << summary.final_stats.min_val << ", "
                          << summary.final_stats.max_val << "]"
                          << " | max_RM=" << summary.max_conservation_residual
                          << " | time=" << summary.runtime_sec << "s"
                          << bench::format_stencil_diag(solver) << "\n";
            }
        }
    }

    if (is_root) {
        std::cout << "\nSaved unstructured kpp outputs to " << out_dir << "/\n\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    mpi::MpiGuard mpi_guard(argc, argv);

    std::string solver_arg = "all";
    std::string scheme_arg = "all";
    std::string struct_lim_arg = "auto";
    std::string unstruct_lim_arg = "auto";
    time::RKMethod rk_method = time::RKMethod::RK5;
    Real t_end = 1.0;
    Real cfl = 0.45;
    std::vector<Index> grids = {100, 200, 400, 800};
    Index ref_n = 1600;
    std::vector<Index> refs = {1, 2, 3};
    Index base_nx = 20;
    Index base_ny = 20;
    Real tri_jitter = 0.40;
    int lloyd_iters = 0;
    std::string out_dir = "output/kpp";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--solver" && i + 1 < argc) solver_arg = argv[++i];
        else if (arg == "--scheme" && i + 1 < argc) scheme_arg = argv[++i];
        else if (arg == "--struct-limiter" && i + 1 < argc) struct_lim_arg = argv[++i];
        else if (arg == "--unstruct-limiter" && i + 1 < argc) unstruct_lim_arg = argv[++i];
        else if (arg == "--rk" && i + 1 < argc) rk_method = time::parse_rk_method(argv[++i]);
        else if (arg == "--t" && i + 1 < argc) t_end = std::stod(argv[++i]);
        else if (arg == "--cfl" && i + 1 < argc) cfl = std::stod(argv[++i]);
        else if (arg == "--grids" && i + 1 < argc) grids = bench::parse_index_list(argv[++i]);
        else if (arg == "--ref" && i + 1 < argc) ref_n = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--refs" && i + 1 < argc) refs = bench::parse_index_list(argv[++i]);
        else if (arg == "--base-nx" && i + 1 < argc) base_nx = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--base-ny" && i + 1 < argc) base_ny = static_cast<Index>(std::stoul(argv[++i]));
        else if (arg == "--tri-jitter" && i + 1 < argc) tri_jitter = std::stod(argv[++i]);
        else if (bench::try_parse_lloyd_arg(i, argc, argv, lloyd_iters)) {}
        else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            if (mpi_guard.rank() == 0) {
                std::cout << "Usage: problem3 (kpp) [options]\n"
                          << "  --solver structured|unstructured|all        (default: all)\n"
                          << "  --scheme first|tvd|eno2|eno3|eno|weno3|weno5|weno|all (default: all)\n"
                          << "  --rk euler|ssp_rk2|ssp_rk3|rk4|rk5          (default: rk5)\n"
                          << "  --cfl val                                   (default: 0.45)\n"
                          << "  --t val                                     (default: 1.0)\n"
                          << "  --grids n1,n2,...                           (structured, default: 100,200,400,800)\n"
                          << "  --ref N                                     (structured monotone ref; 0 disables, default: 1600)\n"
                          << "  --refs r0,r1,...                            (unstructured, default: 1,2,3)\n"
                          << "  --base-nx N --base-ny M                     (default: 20x20)\n"
                          << "  --tri-jitter val                            (vertex perturbation in [0,0.46], default: 0.40)\n"
                          << "  --lloyd [on|off] / --no-lloyd               (Lloyd smoothing on/off, default: off)\n"
                          << "  --lloyd-iters n                             (explicit Lloyd iteration count, default: 0; 5 when --lloyd)\n"
                          << "  --struct-limiter auto|minmod|mc|vanleer|superbee (default: minmod)\n"
                          << "  --unstruct-limiter auto|bj|venkat           (default: bj)\n"
                          << "  --out dir                                   (default: output/kpp)\n";
            }
            return 0;
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    const auto sel = bench::parse_solver_selection(solver_arg);
    const auto specs = solvers::parse_scheme_specs(scheme_arg);
    const auto struct_lim = (struct_lim_arg == "auto")
        ? solvers::TVDSlopeLimiter::Minmod
        : solvers::parse_tvd_limiter(struct_lim_arg);
    const auto unstruct_lim = (unstruct_lim_arg == "auto")
        ? solvers::UnstructuredLimiter::BarthJespersen
        : solvers::parse_unstructured_limiter(unstruct_lim_arg);

    if (sel.structured) {
        run_structured(specs, grids, ref_n, struct_lim, rk_method, cfl, t_end,
                       out_dir + "/structured", mpi_guard);
    }
    if (sel.unstructured) {
        run_unstructured(specs, tri_jitter, lloyd_iters, refs, base_nx, base_ny,
                         unstruct_lim, rk_method, cfl, t_end,
                         out_dir + "/unstructured", mpi_guard);
    }
    return 0;
}
