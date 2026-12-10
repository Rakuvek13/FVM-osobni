#include "fvm/core/convergence.hpp"
#include "fvm/core/field.hpp"
#include "fvm/core/mpi_context.hpp"
#include "fvm/core/types.hpp"
#include "fvm/mesh/geometry_exact.hpp"
#include "fvm/mesh/mesh_generator.hpp"
#include "fvm/mesh/structured_mesh.hpp"
#include "fvm/mesh/unstructured_mesh.hpp"
#include "fvm/solvers/structured_solver.hpp"
#include "fvm/solvers/unstructured_solver.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using namespace fvm;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

void test_diagonal_band_and_aligned_control() {
    // Aligned control: horizontal band |y - 0.5| < 0.2 with a = (1, 0) must stay exact (E1 ~ 0)
    // when w aligns with faces (N = 40 -> dy = 0.025, 0.3 and 0.7 are exact multiples!).
    const Real w = 0.2;
    const Index N = 40;
    StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, N, N, 1);
    auto u = mesh.create_field();
    for (Index j = 0; j < N; ++j) {
        const Real y0 = static_cast<Real>(j) * mesh.dy();
        const Real y1 = y0 + mesh.dy();
        const Real frac = geom::interval_overlap_fraction(y0, y1, 0.5 - w, 0.5 + w);
        for (Index i = 0; i < N; ++i) {
            u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
        }
    }
    const auto u_init = u;

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletFaceAvg;
    bc.left.face_avg = [w](Real y0, Real y1, Real) {
        return geom::interval_overlap_fraction(y0, y1, 0.5 - w, 0.5 + w);
    };
    bc.right.type = StructuredBCType::ZeroGradient;
    bc.bottom.type = StructuredBCType::ZeroGradient;
    bc.top.type = StructuredBCType::ZeroGradient;

    solvers::StructuredFVSolver solver(
        mesh, bc, solvers::make_linear_advection_law(1.0, 0.0),
        solvers::ReconstructionScheme::FirstOrder);
    solvers::SolverRunOptions opts;
    opts.rk_method = time::RKMethod::Euler;
    opts.cfl = 0.45;
    opts.t_end = 1.0;
    const auto sum = solver.run(u, opts);
    const auto norms = compute_error_norms(u, u_init, mesh.cell_area());
    check(norms.l1 < 1.0e-14, "Aligned grid control has zero crosswind diffusion");
    check(sum.max_conservation_residual < 1.0e-13, "Problem 1 aligned conservation residual");

    // Diagonal smooth stationary band EOC test
    auto smooth_band = [w](Real x, Real y) {
        const Real d = (y - x) / w;
        return std::exp(-d * d);
    };
    auto run_diag = [&](Index n) {
        StructuredMesh2D m(0.0, 1.0, 0.0, 1.0, n, n, 1);
        auto f = m.create_field();
        auto f_ex = m.create_field();
        m.initialize_cell_averages(f, smooth_band, 4);
        m.initialize_cell_averages(f_ex, smooth_band, 4);
        StructuredBoundaryConfig dbc;
        dbc.left.type = StructuredBCType::DirichletExact;
        dbc.left.value = [&](Real x, Real y, Real) { return smooth_band(x, y); };
        dbc.bottom.type = StructuredBCType::DirichletExact;
        dbc.bottom.value = [&](Real x, Real y, Real) { return smooth_band(x, y); };
        dbc.right.type = StructuredBCType::ZeroGradient;
        dbc.top.type = StructuredBCType::ZeroGradient;

        solvers::StructuredFVSolver s(
            m, dbc, solvers::make_linear_advection_law(1.0, 1.0),
            solvers::ReconstructionScheme::FirstOrder);
        solvers::SolverRunOptions o;
        o.cfl = 0.45;
        o.t_end = 1.0;
        const auto res = s.run(f, o);
        check(res.max_conservation_residual < 1.0e-13, "Diagonal smooth conservation residual");
        return compute_error_norms(f, f_ex, m.cell_area());
    };
    const auto e1 = run_diag(40);
    const auto e2 = run_diag(80);
    const Real eoc = experimental_order(e1.l1, e2.l1, 1.0 / 40.0, 1.0 / 80.0);
    check(eoc > 0.55 && eoc < 1.1, "Diagonal stationary smooth band 1st-order EOC");
    std::cout << "[PASS] diagonal_band_and_aligned_control (smooth EOC_L1=" << eoc << ")\n";
}

void test_kpp_pdf4_bounds_and_conservation() {
    StructuredMesh2D mesh(-2.5, 2.5, -2.5, 2.5, 100, 100, 1);
    auto u = mesh.create_field();
    const Real u_in = 3.5 * PI;
    const Real u_out = 0.25 * PI;

    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real y0 = mesh.ymin() + static_cast<Real>(j) * mesh.dy();
        for (Index i = 0; i < mesh.nx(); ++i) {
            const Real x0 = mesh.xmin() + static_cast<Real>(i) * mesh.dx();
            const Real frac = geom::disk_intersection_area_rect(
                                  x0, x0 + mesh.dx(), y0, y0 + mesh.dy(), 1.0) /
                              mesh.cell_area();
            u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) =
                u_out + (u_in - u_out) * frac;
        }
    }

    solvers::StructuredConservationLaw law;
    law.fx = [](Real, Real, Real v) { return std::sin(v); };
    law.fy = [](Real, Real, Real v) { return std::cos(v); };
    law.alpha_x = [](Real, Real, Real, Real) { return 1.0; };
    law.alpha_y = [](Real, Real, Real, Real) { return 1.0; };
    law.max_speeds = [](const StructuredField2D&, Real& ax, Real& ay) { ax = 1.0; ay = 1.0; };

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletExact;
    bc.left.value = [u_out](Real, Real, Real) { return u_out; };
    bc.right = bc.left;
    bc.bottom = bc.left;
    bc.top = bc.left;

    solvers::StructuredFVSolver solver(mesh, bc, law, solvers::ReconstructionScheme::FirstOrder);
    solvers::SolverRunOptions opts;
    opts.cfl = 0.45;
    opts.t_end = 1.0;
    const auto sum = solver.run(u, opts);

    check(sum.final_stats.min_val >= u_out - 1.0e-12, "KPP min >= pi/4");
    check(sum.final_stats.max_val <= u_in + 1.0e-12, "KPP max <= 7pi/2");
    check(sum.max_conservation_residual < 1.0e-12, "KPP conservation residual R_M^n ~ 0");
    std::cout << "[PASS] kpp_pdf4_bounds_and_conservation (max_RM="
              << sum.max_conservation_residual << ")\n";
}

void test_structured_tvd_and_eoc() {
    // 1. Aligned stationary band stays machine-exact under TVD + SSP_RK2
    {
        StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, 40, 40, 2);
        auto u = mesh.create_field();
        auto u_exact = mesh.create_field();
        for (Index j = 0; j < mesh.ny(); ++j) {
            const Real y0 = static_cast<Real>(j) * mesh.dy();
            const Real y1 = y0 + mesh.dy();
            const Real frac = geom::interval_overlap_fraction(y0, y1, 0.3, 0.7);
            for (Index i = 0; i < mesh.nx(); ++i) {
                u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
                u_exact(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
            }
        }
        StructuredBoundaryConfig bc;
        bc.left.type = StructuredBCType::DirichletFaceAvg;
        bc.left.face_avg = [](Real y0, Real y1, Real) {
            return geom::interval_overlap_fraction(y0, y1, 0.3, 0.7);
        };
        bc.right.type = StructuredBCType::ZeroGradient;
        bc.bottom.type = StructuredBCType::ZeroGradient;
        bc.top.type = StructuredBCType::ZeroGradient;

        solvers::StructuredFVSolver solver(
            mesh, bc, solvers::make_linear_advection_law(1.0, 0.0),
            solvers::ReconstructionScheme::TVD, solvers::TVDSlopeLimiter::MC);
        solvers::SolverRunOptions opts;
        opts.scheme = solvers::ReconstructionScheme::TVD;
        opts.rk_method = time::RKMethod::SSP_RK2;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        const auto err = compute_error_norms(u, u_exact, mesh.cell_area());
        check(err.l1 < 1.0e-13, "TVD aligned control exact E1 < 1e-13");
        check(sum.max_conservation_residual < 1.0e-13, "TVD aligned conservation R_M^n ~ 0");
    }

    // 2. Smooth periodic diagonal sine wave achieves ~2nd-order EOC and TVD bounds
    auto smooth_periodic_fn = [](Real x, Real y) -> Real {
        return 0.5 + 0.5 * std::sin(2.0 * PI * (y - x));
    };
    const auto bc_per = StructuredBoundaryConfig::all_periodic();
    const auto law_diag = solvers::make_linear_advection_law(1.0, 1.0);

    auto eval_periodic = [&](Index n, solvers::ReconstructionScheme scheme) -> Real {
        StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, n, n, 2);
        auto u = mesh.create_field();
        auto u_exact = mesh.create_field();
        mesh.initialize_cell_averages(u, smooth_periodic_fn, 4);
        u_exact = u;
        solvers::StructuredFVSolver solver(mesh, bc_per, law_diag, scheme, solvers::TVDSlopeLimiter::MC);
        solvers::SolverRunOptions opts;
        opts.scheme = scheme;
        opts.rk_method = (scheme == solvers::ReconstructionScheme::TVD)
            ? time::RKMethod::SSP_RK2 : time::RKMethod::Euler;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        check(sum.max_conservation_residual < 1.0e-12, "Structured TVD conservation residual ~ 0");
        check(sum.final_stats.min_val >= -1.0e-12, "Structured TVD min >= 0");
        check(sum.final_stats.max_val <= 1.0 + 1.0e-12, "Structured TVD max <= 1");
        return compute_error_norms(u, u_exact, mesh.cell_area()).l1;
    };

    const Real e1_first_40 = eval_periodic(40, solvers::ReconstructionScheme::FirstOrder);
    const Real e1_tvd_40 = eval_periodic(40, solvers::ReconstructionScheme::TVD);
    const Real e1_tvd_80 = eval_periodic(80, solvers::ReconstructionScheme::TVD);
    const Real eoc_tvd = experimental_order(e1_tvd_40, e1_tvd_80, 1.0 / 40.0, 1.0 / 80.0);
    check(e1_tvd_40 < 0.25 * e1_first_40, "Structured TVD beats 1st-order by >4x at N=40");
    check(eoc_tvd > 1.75, "Structured TVD smooth periodic EOC_L1 > 1.75");

    std::cout << "[PASS] structured_tvd_and_eoc (E1_40: 1st=" << e1_first_40
              << ", TVD=" << e1_tvd_40 << ", EOC_L1=" << eoc_tvd << ")\n";
}

void test_kpp_tvd() {
    const Real u_in = 3.5 * PI;
    const Real u_out = 0.25 * PI;
    StructuredMesh2D mesh(-2.5, 2.5, -2.5, 2.5, 100, 100, 2);
    auto u = mesh.create_field();
    const Real dx = mesh.dx(), dy = mesh.dy(), area = mesh.cell_area();
    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real y0 = mesh.ymin() + static_cast<Real>(j) * dy;
        for (Index i = 0; i < mesh.nx(); ++i) {
            const Real x0 = mesh.xmin() + static_cast<Real>(i) * dx;
            const Real frac = geom::disk_intersection_area_rect(x0, x0 + dx, y0, y0 + dy, 1.0) / area;
            u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = u_out + (u_in - u_out) * frac;
        }
    }

    solvers::StructuredConservationLaw law;
    law.fx = [](Real, Real, Real v) { return std::sin(v); };
    law.fy = [](Real, Real, Real v) { return std::cos(v); };
    law.alpha_x = [](Real, Real, Real, Real) { return 1.0; };
    law.alpha_y = [](Real, Real, Real, Real) { return 1.0; };
    law.max_speeds = [](const StructuredField2D&, Real& ax, Real& ay) { ax = 1.0; ay = 1.0; };

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletExact;
    bc.left.value = [u_out](Real, Real, Real) { return u_out; };
    bc.right = bc.left;
    bc.bottom = bc.left;
    bc.top = bc.left;

    solvers::StructuredFVSolver solver(
        mesh, bc, law, solvers::ReconstructionScheme::TVD, solvers::TVDSlopeLimiter::Minmod);
    solvers::SolverRunOptions opts;
    opts.scheme = solvers::ReconstructionScheme::TVD;
    opts.rk_method = time::RKMethod::SSP_RK2;
    opts.cfl = 0.45;
    opts.t_end = 1.0;
    const auto sum = solver.run(u, opts);
    check(sum.final_stats.min_val >= u_out - 1.0e-12, "KPP TVD min >= pi/4");
    check(sum.final_stats.max_val <= u_in + 1.0e-12, "KPP TVD max <= 7pi/2");
    check(sum.max_conservation_residual < 1.0e-12, "KPP TVD conservation residual R_M^n ~ 0");

    std::cout << "[PASS] kpp_tvd (max_RM=" << sum.max_conservation_residual << ")\n";
}

void test_structured_eno_and_eoc() {
    // 1. Aligned stationary band stays exact under ENO3 + SSP_RK3
    {
        StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, 40, 40, 3);
        auto u = mesh.create_field();
        auto u_exact = mesh.create_field();
        for (Index j = 0; j < mesh.ny(); ++j) {
            const Real y0 = static_cast<Real>(j) * mesh.dy();
            const Real y1 = y0 + mesh.dy();
            const Real frac = geom::interval_overlap_fraction(y0, y1, 0.3, 0.7);
            for (Index i = 0; i < mesh.nx(); ++i) {
                u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
                u_exact(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
            }
        }
        StructuredBoundaryConfig bc;
        bc.left.type = StructuredBCType::DirichletFaceAvg;
        bc.left.face_avg = [](Real y0, Real y1, Real) {
            return geom::interval_overlap_fraction(y0, y1, 0.3, 0.7);
        };
        bc.right.type = StructuredBCType::ZeroGradient;
        bc.bottom.type = StructuredBCType::ZeroGradient;
        bc.top.type = StructuredBCType::ZeroGradient;

        solvers::StructuredFVSolver solver(
            mesh, bc, solvers::make_linear_advection_law(1.0, 0.0),
            solvers::ReconstructionScheme::ENO, solvers::TVDSlopeLimiter::MC, 3);
        solvers::SolverRunOptions opts;
        opts.scheme = solvers::ReconstructionScheme::ENO;
        opts.eno_order = 3;
        opts.rk_method = time::RKMethod::SSP_RK3;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        const auto err = compute_error_norms(u, u_exact, mesh.cell_area());
        check(err.l1 < 1.0e-13, "ENO3 aligned control exact E1 < 1e-13");
        check(sum.max_conservation_residual < 1.0e-13, "ENO3 aligned conservation R_M^n ~ 0");
    }

    // 2. Smooth periodic diagonal wave: verify 2nd-order ENO2 and 3rd-order ENO3 in L1, L2, Linf
    auto smooth_periodic_fn = [](Real x, Real y) -> Real {
        return 0.5 + 0.5 * std::sin(2.0 * PI * (y - x));
    };
    const auto bc_per = StructuredBoundaryConfig::all_periodic();
    const auto law_diag = solvers::make_linear_advection_law(1.0, 1.0);

    auto eval_periodic = [&](Index n, int order) -> ErrorNorms {
        StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, n, n, 3);
        auto u = mesh.create_field();
        auto u_exact = mesh.create_field();
        mesh.initialize_cell_averages(u, smooth_periodic_fn, 4);
        u_exact = u;
        solvers::StructuredFVSolver solver(
            mesh, bc_per, law_diag, solvers::ReconstructionScheme::ENO,
            solvers::TVDSlopeLimiter::MC, order);
        solvers::SolverRunOptions opts;
        opts.scheme = solvers::ReconstructionScheme::ENO;
        opts.eno_order = order;
        opts.rk_method = (order == 2) ? time::RKMethod::SSP_RK2 : time::RKMethod::SSP_RK3;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        check(sum.max_conservation_residual < 1.0e-12, "Structured ENO conservation residual ~ 0");
        return compute_error_norms(u, u_exact, mesh.cell_area());
    };

    const auto err2_40 = eval_periodic(40, 2);
    const auto err2_80 = eval_periodic(80, 2);
    const Real eoc2_l1 = experimental_order(err2_40.l1, err2_80.l1, 1.0 / 40.0, 1.0 / 80.0);
    const Real eoc2_linf = experimental_order(err2_40.linf, err2_80.linf, 1.0 / 40.0, 1.0 / 80.0);

    const auto err3_40 = eval_periodic(40, 3);
    const auto err3_80 = eval_periodic(80, 3);
    const Real eoc3_l1 = experimental_order(err3_40.l1, err3_80.l1, 1.0 / 40.0, 1.0 / 80.0);
    const Real eoc3_linf = experimental_order(err3_40.linf, err3_80.linf, 1.0 / 40.0, 1.0 / 80.0);
    check(eoc2_l1 > 1.25, "ENO2 smooth periodic EOC_L1 > 1.25");
    check(eoc2_linf > 1.15, "ENO2 smooth periodic EOC_Linf > 1.15");
    check(err3_80.l1 < err2_80.l1, "ENO3 improves over ENO2 on smooth periodic wave");
    check(eoc3_l1 > 2.75, "ENO3 smooth periodic EOC_L1 > 2.75");
    check(eoc3_linf > 2.5, "ENO3 smooth periodic EOC_Linf > 2.5");

    // 3. Nonlinear 2D KPP smooth short-time test (verifies 2D face Gauss quadrature retains O(h^3))
    {
        auto smooth_nl_ic = [](Real x, Real y) -> Real {
            return 1.0 + 0.25 * std::sin(2.0 * PI * x) * std::sin(2.0 * PI * y);
        };
        solvers::StructuredConservationLaw nl_law;
        nl_law.fx = [](Real, Real, Real v) { return std::sin(v); };
        nl_law.fy = [](Real, Real, Real v) { return std::cos(v); };
        nl_law.alpha_x = [](Real, Real, Real, Real) { return 1.0; };
        nl_law.alpha_y = [](Real, Real, Real, Real) { return 1.0; };
        nl_law.max_speeds = [](const StructuredField2D&, Real& ax, Real& ay) { ax = 1.0; ay = 1.0; };

        auto run_nl = [&](Index n) -> StructuredField2D {
            StructuredMesh2D m(0.0, 1.0, 0.0, 1.0, n, n, 3);
            auto f = m.create_field();
            m.initialize_cell_averages(f, smooth_nl_ic, 5);
            solvers::StructuredFVSolver s(
                m, bc_per, nl_law, solvers::ReconstructionScheme::ENO,
                solvers::TVDSlopeLimiter::MC, 3);
            solvers::SolverRunOptions o;
            o.scheme = solvers::ReconstructionScheme::ENO;
            o.eno_order = 3;
            o.rk_method = time::RKMethod::SSP_RK3;
            o.cfl = 0.4;
            o.t_end = 0.04;
            s.run(f, o);
            return f;
        };

        auto avg_down = [](const StructuredField2D& fine, Index nc) {
            const Index rx = fine.nx() / nc;
            StructuredField2D c(nc, nc, 0, 0.0);
            const Real inv = 1.0 / static_cast<Real>(rx * rx);
            for (Index j = 0; j < nc; ++j) {
                for (Index i = 0; i < nc; ++i) {
                    Real s = 0.0;
                    for (Index sj = 0; sj < rx; ++sj) {
                        for (Index si = 0; si < rx; ++si) {
                            s += fine(static_cast<SignedIndex>(i * rx + si),
                                      static_cast<SignedIndex>(j * rx + sj));
                        }
                    }
                    c(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = s * inv;
                }
            }
            return c;
        };

        const auto ref = run_nl(160);
        const auto f20 = run_nl(20);
        const auto f40 = run_nl(40);
        const Real nl_e20 = compute_error_norms(f20, avg_down(ref, 20), 1.0 / 400.0).l1;
        const Real nl_e40 = compute_error_norms(f40, avg_down(ref, 40), 1.0 / 1600.0).l1;
        const Real nl_eoc = experimental_order(nl_e20, nl_e40, 1.0 / 20.0, 1.0 / 40.0);
        check(nl_eoc > 2.6, "2D nonlinear ENO3 with 2-pt face Gauss exceeds O(h^2) barrier (EOC > 2.6)");
        std::cout << "[PASS] structured_eno_and_eoc (ENO2 EOC_1=" << eoc2_l1
                  << ", ENO3 EOC_1=" << eoc3_l1 << ", Linf_EOC=" << eoc3_linf
                  << ", nonlinear_2D_EOC=" << nl_eoc << ")\n";
    }
}

void test_kpp_eno() {
    const Real u_in = 3.5 * PI;
    const Real u_out = 0.25 * PI;
    StructuredMesh2D mesh(-2.5, 2.5, -2.5, 2.5, 100, 100, 3);
    auto u = mesh.create_field();
    const Real dx = mesh.dx(), dy = mesh.dy(), area = mesh.cell_area();
    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real y0 = mesh.ymin() + static_cast<Real>(j) * dy;
        for (Index i = 0; i < mesh.nx(); ++i) {
            const Real x0 = mesh.xmin() + static_cast<Real>(i) * dx;
            const Real frac = geom::disk_intersection_area_rect(x0, x0 + dx, y0, y0 + dy, 1.0) / area;
            u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = u_out + (u_in - u_out) * frac;
        }
    }

    solvers::StructuredConservationLaw law;
    law.fx = [](Real, Real, Real v) { return std::sin(v); };
    law.fy = [](Real, Real, Real v) { return std::cos(v); };
    law.alpha_x = [](Real, Real, Real, Real) { return 1.0; };
    law.alpha_y = [](Real, Real, Real, Real) { return 1.0; };
    law.max_speeds = [](const StructuredField2D&, Real& ax, Real& ay) { ax = 1.0; ay = 1.0; };

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletExact;
    bc.left.value = [u_out](Real, Real, Real) { return u_out; };
    bc.right = bc.left;
    bc.bottom = bc.left;
    bc.top = bc.left;

    solvers::StructuredFVSolver solver(
        mesh, bc, law, solvers::ReconstructionScheme::ENO, solvers::TVDSlopeLimiter::MC, 3);
    solvers::SolverRunOptions opts;
    opts.scheme = solvers::ReconstructionScheme::ENO;
    opts.eno_order = 3;
    opts.rk_method = time::RKMethod::SSP_RK3;
    opts.cfl = 0.45;
    opts.t_end = 1.0;
    const auto sum = solver.run(u, opts);
    check(sum.max_conservation_residual < 1.0e-12, "KPP ENO3 conservation residual R_M^n ~ 0");
    std::cout << "[PASS] kpp_eno (u in [" << sum.final_stats.min_val << ", "
              << sum.final_stats.max_val << "], max_RM=" << sum.max_conservation_residual << ")\n";
}

void test_structured_weno_and_eoc() {
    // 1. Aligned stationary band stays machine-exact under WENO5 + SSP_RK3
    {
        StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, 40, 40, 3);
        auto u = mesh.create_field();
        auto u_exact = mesh.create_field();
        for (Index j = 0; j < mesh.ny(); ++j) {
            const Real y0 = static_cast<Real>(j) * mesh.dy();
            const Real y1 = y0 + mesh.dy();
            const Real frac = geom::interval_overlap_fraction(y0, y1, 0.3, 0.7);
            for (Index i = 0; i < mesh.nx(); ++i) {
                u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
                u_exact(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
            }
        }
        StructuredBoundaryConfig bc;
        bc.left.type = StructuredBCType::DirichletFaceAvg;
        bc.left.face_avg = [](Real y0, Real y1, Real) {
            return geom::interval_overlap_fraction(y0, y1, 0.3, 0.7);
        };
        bc.right.type = StructuredBCType::ZeroGradient;
        bc.bottom.type = StructuredBCType::ZeroGradient;
        bc.top.type = StructuredBCType::ZeroGradient;

        solvers::StructuredFVSolver solver(
            mesh, bc, solvers::make_linear_advection_law(1.0, 0.0),
            solvers::ReconstructionScheme::WENO, solvers::TVDSlopeLimiter::MC,
            3, solvers::WENOWeightType::WENO_Z);
        solvers::SolverRunOptions opts;
        opts.scheme = solvers::ReconstructionScheme::WENO;
        opts.weno_type = solvers::WENOWeightType::WENO_Z;
        opts.rk_method = time::RKMethod::SSP_RK3;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        const auto err = compute_error_norms(u, u_exact, mesh.cell_area());
        check(err.l1 < 1.0e-13, "WENO5 aligned control exact E1 < 1e-13");
        check(sum.max_conservation_residual < 1.0e-13, "WENO5 aligned conservation R_M^n ~ 0");
    }
    {
        StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, 40, 40, 2);
        auto u = mesh.create_field();
        auto u_exact = mesh.create_field();
        for (Index j = 0; j < mesh.ny(); ++j) {
            const Real y0 = static_cast<Real>(j) * mesh.dy();
            const Real y1 = y0 + mesh.dy();
            const Real frac = geom::interval_overlap_fraction(y0, y1, 0.3, 0.7);
            for (Index i = 0; i < mesh.nx(); ++i) {
                u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
                u_exact(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = frac;
            }
        }
        StructuredBoundaryConfig bc;
        bc.left.type = StructuredBCType::DirichletFaceAvg;
        bc.left.face_avg = [](Real y0, Real y1, Real) {
            return geom::interval_overlap_fraction(y0, y1, 0.3, 0.7);
        };
        bc.right.type = StructuredBCType::ZeroGradient;
        bc.bottom.type = StructuredBCType::ZeroGradient;
        bc.top.type = StructuredBCType::ZeroGradient;

        solvers::StructuredFVSolver solver(
            mesh, bc, solvers::make_linear_advection_law(1.0, 0.0),
            solvers::ReconstructionScheme::WENO, solvers::TVDSlopeLimiter::MC,
            3, solvers::WENOWeightType::WENO_Z, nullptr, 3);
        solvers::SolverRunOptions opts;
        opts.scheme = solvers::ReconstructionScheme::WENO;
        opts.weno_order = 3;
        opts.weno_type = solvers::WENOWeightType::WENO_Z;
        opts.rk_method = time::RKMethod::SSP_RK3;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        const auto err = compute_error_norms(u, u_exact, mesh.cell_area());
        check(err.l1 < 1.0e-13, "WENO3 aligned control exact E1 < 1e-13");
        check(sum.max_conservation_residual < 1.0e-13, "WENO3 aligned conservation R_M^n ~ 0");
    }

    // 2. Smooth periodic diagonal sine wave achieves 5th-order EOC under WENO5-Z and 3rd-order under WENO3
    auto smooth_periodic_fn = [](Real x, Real y) -> Real {
        return 0.5 + 0.5 * std::sin(2.0 * PI * (y - x));
    };
    const auto bc_per = StructuredBoundaryConfig::all_periodic();
    const auto law_diag = solvers::make_linear_advection_law(1.0, 1.0);

    auto eval_periodic = [&](Index n, int weno_order, solvers::WENOWeightType wtype) -> ErrorNorms {
        const Index nghost = (weno_order == 3) ? 2 : 3;
        StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, n, n, nghost);
        auto u = mesh.create_field();
        auto u_exact = mesh.create_field();
        mesh.initialize_cell_averages(u, smooth_periodic_fn, 5);
        u_exact = u;
        solvers::StructuredFVSolver solver(
            mesh, bc_per, law_diag, solvers::ReconstructionScheme::WENO,
            solvers::TVDSlopeLimiter::MC, 3, wtype, nullptr, weno_order);
        solvers::SolverRunOptions opts;
        opts.scheme = solvers::ReconstructionScheme::WENO;
        opts.weno_order = weno_order;
        opts.weno_type = wtype;
        opts.rk_method = time::RKMethod::SSP_RK3;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        check(sum.max_conservation_residual < 1.0e-12, "Structured WENO conservation ~ 0");
        return compute_error_norms(u, u_exact, mesh.cell_area());
    };

    const auto ez20 = eval_periodic(20, 5, solvers::WENOWeightType::WENO_Z);
    const auto ez40 = eval_periodic(40, 5, solvers::WENOWeightType::WENO_Z);
    const Real eoc_z1 = experimental_order(ez20.l1, ez40.l1, 1.0 / 20.0, 1.0 / 40.0);
    const Real eoc_zinf = experimental_order(ez20.linf, ez40.linf, 1.0 / 20.0, 1.0 / 40.0);
    check(eoc_z1 > 4.6, "WENO5-Z smooth periodic EOC_L1 > 4.6");
    check(eoc_zinf > 4.5, "WENO5-Z smooth periodic EOC_Linf > 4.5");

    const auto e3z_40 = eval_periodic(40, 3, solvers::WENOWeightType::WENO_Z);
    const auto e3z_80 = eval_periodic(80, 3, solvers::WENOWeightType::WENO_Z);
    const Real eoc_3z1 = experimental_order(e3z_40.l1, e3z_80.l1, 1.0 / 40.0, 1.0 / 80.0);
    const Real eoc_3zinf = experimental_order(e3z_40.linf, e3z_80.linf, 1.0 / 40.0, 1.0 / 80.0);
    const auto e3js_40 = eval_periodic(40, 3, solvers::WENOWeightType::WENO_JS);
    const auto e3js_80 = eval_periodic(80, 3, solvers::WENOWeightType::WENO_JS);
    const Real eoc_3js1 = experimental_order(e3js_40.l1, e3js_80.l1, 1.0 / 40.0, 1.0 / 80.0);
    check(eoc_3z1 > 2.75, "WENO3-Z smooth periodic EOC_L1 > 2.75");
    check(eoc_3zinf > 2.6, "WENO3-Z smooth periodic EOC_Linf > 2.6");
    check(eoc_3js1 > 1.85, "WENO3-JS smooth periodic EOC_L1 > 1.85");
    check(e3z_80.l1 < 0.5 * e3js_80.l1,
          "WENO3-Z significantly more accurate than WENO3-JS at smooth extrema");

    // 3. Nonlinear 2D KPP smooth short-time test (3-pt Gauss WENO5 >4.4th order; 2-pt Gauss WENO3 >2.6th order)
    auto smooth_nl_ic = [](Real x, Real y) -> Real {
        return 1.0 + 0.25 * std::sin(2.0 * PI * x) * std::sin(2.0 * PI * y);
    };
    solvers::StructuredConservationLaw nl_law;
    nl_law.fx = [](Real, Real, Real v) { return std::sin(v); };
    nl_law.fy = [](Real, Real, Real v) { return std::cos(v); };
    nl_law.alpha_x = [](Real, Real, Real, Real) { return 1.0; };
    nl_law.alpha_y = [](Real, Real, Real, Real) { return 1.0; };
    nl_law.max_speeds = [](const StructuredField2D&, Real& ax, Real& ay) { ax = 1.0; ay = 1.0; };

    auto run_nl = [&](Index n, int weno_order) -> StructuredField2D {
        const Index nghost = (weno_order == 3) ? 2 : 3;
        StructuredMesh2D m(0.0, 1.0, 0.0, 1.0, n, n, nghost);
        auto f = m.create_field();
        m.initialize_cell_averages(f, smooth_nl_ic, 5);
        solvers::StructuredFVSolver s(
            m, bc_per, nl_law, solvers::ReconstructionScheme::WENO,
            solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z, nullptr, weno_order);
        solvers::SolverRunOptions o;
        o.scheme = solvers::ReconstructionScheme::WENO;
        o.weno_order = weno_order;
        o.rk_method = time::RKMethod::RK5;
        o.cfl = 0.25;
        o.t_end = 0.04;
        s.run(f, o);
        return f;
    };
    auto avg_down = [](const StructuredField2D& fine, Index nc) {
        const Index rx = fine.nx() / nc;
        StructuredField2D c(nc, nc, 0, 0.0);
        const Real inv = 1.0 / static_cast<Real>(rx * rx);
        for (Index j = 0; j < nc; ++j) {
            for (Index i = 0; i < nc; ++i) {
                Real s = 0.0;
                for (Index sj = 0; sj < rx; ++sj) {
                    for (Index si = 0; si < rx; ++si) {
                        s += fine(static_cast<SignedIndex>(i * rx + si),
                                  static_cast<SignedIndex>(j * rx + sj));
                    }
                }
                c(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = s * inv;
            }
        }
        return c;
    };

    const auto ref_nl = run_nl(160, 5);
    const auto nl20 = run_nl(20, 5);
    const auto nl40 = run_nl(40, 5);
    const Real e_nl20 = compute_error_norms(nl20, avg_down(ref_nl, 20), 1.0 / 400.0).l1;
    const Real e_nl40 = compute_error_norms(nl40, avg_down(ref_nl, 40), 1.0 / 1600.0).l1;
    const Real eoc_nl = experimental_order(e_nl20, e_nl40, 1.0 / 20.0, 1.0 / 40.0);
    check(eoc_nl > 4.4, "2D nonlinear WENO5-Z with 3-pt face Gauss achieves >4.4th order");

    const auto nl3_20 = run_nl(20, 3);
    const auto nl3_40 = run_nl(40, 3);
    const Real e3_nl20 = compute_error_norms(nl3_20, avg_down(ref_nl, 20), 1.0 / 400.0).l1;
    const Real e3_nl40 = compute_error_norms(nl3_40, avg_down(ref_nl, 40), 1.0 / 1600.0).l1;
    const Real eoc_nl3 = experimental_order(e3_nl20, e3_nl40, 1.0 / 20.0, 1.0 / 40.0);
    check(eoc_nl3 > 2.6, "2D nonlinear WENO3-Z with 2-pt face Gauss achieves >2.6th order");

    std::cout << "[PASS] structured_weno_and_eoc (WENO3-Z EOC_1=" << eoc_3z1
              << ", WENO3-JS EOC_1=" << eoc_3js1
              << ", WENO3_nl_EOC=" << eoc_nl3
              << ", WENO5-Z EOC_1=" << eoc_z1
              << ", WENO5_nl_EOC=" << eoc_nl << ")\n";
}

void test_problem2_smooth_rotation() {
    const Index N = 40;
    const Real sigma = 0.06;
    const Real k_wave = 6.0 * PI;
    const Real inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
    auto u0_fn = [inv_2sig2, k_wave](Real x, Real y) -> Real {
        const Real dx = x - 0.5;
        const Real dy = y - 0.70;
        return std::exp(-(dx * dx + dy * dy) * inv_2sig2) * std::cos(k_wave * dx);
    };
    auto u_exact_fn = [u0_fn](Real x, Real y, Real t) -> Real {
        const Real theta = 2.0 * PI * t;
        const Real c = std::cos(theta);
        const Real s = std::sin(theta);
        const Real xr = x - 0.5;
        const Real yr = y - 0.5;
        return u0_fn(0.5 + xr * c + yr * s, 0.5 - xr * s + yr * c);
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
    law.max_speeds = [](const StructuredField2D&, Real& ax, Real& ay) { ax = PI; ay = PI; };

    auto run_rot = [&](solvers::ReconstructionScheme scheme, int eno_order, int weno_order,
                       time::RKMethod rk) -> Real {
        StructuredMesh2D mesh(0.0, 1.0, 0.0, 1.0, N, N, 3);
        auto u = mesh.create_field();
        auto u_ex = mesh.create_field();
        mesh.initialize_cell_averages(u, u0_fn, 5);
        u_ex = u;
        solvers::StructuredFVSolver solver(
            mesh, bc, law, scheme, solvers::TVDSlopeLimiter::MC, eno_order,
            solvers::WENOWeightType::WENO_Z, nullptr, weno_order);
        solvers::SolverRunOptions opts;
        opts.scheme = scheme;
        opts.eno_order = eno_order;
        opts.weno_order = weno_order;
        opts.weno_type = solvers::WENOWeightType::WENO_Z;
        opts.rk_method = rk;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        check(sum.max_conservation_residual < 1.0e-12, "Problem 2 rotation conservation residual < 1e-12");
        return compute_error_norms(u, u_ex, mesh.cell_area()).l1;
    };

    const Real e1_first = run_rot(solvers::ReconstructionScheme::FirstOrder, 3, 5, time::RKMethod::RK5);
    const Real e1_eno2  = run_rot(solvers::ReconstructionScheme::ENO, 2, 5, time::RKMethod::RK5);
    const Real e1_weno3 = run_rot(solvers::ReconstructionScheme::WENO, 3, 3, time::RKMethod::RK5);
    const Real e1_weno5 = run_rot(solvers::ReconstructionScheme::WENO, 3, 5, time::RKMethod::RK5);

    check(e1_weno5 < e1_weno3, "Problem 2 hierarchy: E1(WENO5) < E1(WENO3)");
    check(e1_weno3 < e1_eno2,  "Problem 2 hierarchy: E1(WENO3) < E1(ENO2)");
    check(e1_eno2  < e1_first, "Problem 2 hierarchy: E1(ENO2) < E1(1st)");

    std::cout << "[PASS] problem2_smooth_rotation (1st=" << e1_first
              << ", ENO2=" << e1_eno2
              << ", WENO3=" << e1_weno3
              << ", WENO5=" << e1_weno5 << ")\n";
}

void test_kpp_weno() {
    const Real u_in = 3.5 * PI;
    const Real u_out = 0.25 * PI;
    StructuredMesh2D mesh(-2.5, 2.5, -2.5, 2.5, 100, 100, 3);
    auto u = mesh.create_field();
    const Real dx = mesh.dx(), dy = mesh.dy(), area = mesh.cell_area();
    for (Index j = 0; j < mesh.ny(); ++j) {
        const Real y0 = mesh.ymin() + static_cast<Real>(j) * dy;
        for (Index i = 0; i < mesh.nx(); ++i) {
            const Real x0 = mesh.xmin() + static_cast<Real>(i) * dx;
            const Real frac = geom::disk_intersection_area_rect(x0, x0 + dx, y0, y0 + dy, 1.0) / area;
            u(static_cast<SignedIndex>(i), static_cast<SignedIndex>(j)) = u_out + (u_in - u_out) * frac;
        }
    }

    solvers::StructuredConservationLaw law;
    law.fx = [](Real, Real, Real v) { return std::sin(v); };
    law.fy = [](Real, Real, Real v) { return std::cos(v); };
    law.alpha_x = [](Real, Real, Real, Real) { return 1.0; };
    law.alpha_y = [](Real, Real, Real, Real) { return 1.0; };
    law.max_speeds = [](const StructuredField2D&, Real& ax, Real& ay) { ax = 1.0; ay = 1.0; };

    StructuredBoundaryConfig bc;
    bc.left.type = StructuredBCType::DirichletExact;
    bc.left.value = [u_out](Real, Real, Real) { return u_out; };
    bc.right = bc.left;
    bc.bottom = bc.left;
    bc.top = bc.left;

    solvers::StructuredFVSolver solver5(
        mesh, bc, law, solvers::ReconstructionScheme::WENO, solvers::TVDSlopeLimiter::MC,
        3, solvers::WENOWeightType::WENO_Z, nullptr, 5);
    solvers::SolverRunOptions opts5;
    opts5.scheme = solvers::ReconstructionScheme::WENO;
    opts5.weno_order = 5;
    opts5.weno_type = solvers::WENOWeightType::WENO_Z;
    opts5.rk_method = time::RKMethod::SSP_RK3;
    opts5.cfl = 0.45;
    opts5.t_end = 1.0;
    auto u5 = u;
    const auto sum5 = solver5.run(u5, opts5);
    check(sum5.max_conservation_residual < 1.0e-12, "KPP WENO5 conservation residual R_M^n ~ 0");

    solvers::StructuredFVSolver solver3(
        mesh, bc, law, solvers::ReconstructionScheme::WENO, solvers::TVDSlopeLimiter::MC,
        3, solvers::WENOWeightType::WENO_Z, nullptr, 3);
    solvers::SolverRunOptions opts3 = opts5;
    opts3.weno_order = 3;
    const auto sum3 = solver3.run(u, opts3);
    check(sum3.max_conservation_residual < 1.0e-12, "KPP WENO3 conservation residual R_M^n ~ 0");

    std::cout << "[PASS] kpp_weno (WENO3 max_RM=" << sum3.max_conservation_residual
              << ", WENO5 max_RM=" << sum5.max_conservation_residual << ")\n";
}

void test_mpi_parallel_equivalence(const mpi::MpiGuard& mpi_guard) {
    const bool is_root = (mpi_guard.rank() == 0);

    // 1. Structured WENO5-Z periodic (exercises wrap-around halo exchange & corners)
    {
        const Index N = 40;
        auto smooth_per = [](Real x, Real y) {
            return 0.5 + 0.5 * std::sin(2.0 * PI * (y - x));
        };
        const auto bc_per = StructuredBoundaryConfig::all_periodic();
        const auto law_diag = solvers::make_linear_advection_law(1.0, 1.0);

        StructuredField2D ref_serial;
        solvers::SolverRunSummary ref_sum;
        if (is_root) {
            StructuredMesh2D gmesh(0.0, 1.0, 0.0, 1.0, N, N, 3);
            ref_serial = gmesh.create_field();
            gmesh.initialize_cell_averages(ref_serial, smooth_per, 5);
            solvers::StructuredFVSolver s_ser(
                gmesh, bc_per, law_diag, solvers::ReconstructionScheme::WENO,
                solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z);
            solvers::SolverRunOptions o;
            o.scheme = solvers::ReconstructionScheme::WENO;
            o.weno_type = solvers::WENOWeightType::WENO_Z;
            o.rk_method = time::RKMethod::SSP_RK3;
            o.cfl = 0.45;
            o.t_end = 0.25;
            ref_sum = s_ser.run(ref_serial, o);
        }

        const auto decomp = mpi::CartDecomp2D::create(N, N, true, true);
        StructuredMesh2D lmesh = decomp.make_local_mesh(0.0, 1.0, 0.0, 1.0, 3);
        auto u_loc = lmesh.create_field();
        lmesh.initialize_cell_averages(u_loc, smooth_per, 5);
        solvers::StructuredFVSolver s_par(
            lmesh, bc_per, law_diag, solvers::ReconstructionScheme::WENO,
            solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z, &decomp);
        solvers::SolverRunOptions o;
        o.scheme = solvers::ReconstructionScheme::WENO;
        o.weno_type = solvers::WENOWeightType::WENO_Z;
        o.rk_method = time::RKMethod::SSP_RK3;
        o.cfl = 0.45;
        o.t_end = 0.25;
        const auto par_sum = s_par.run(u_loc, o);
        const auto gathered = mpi::gather_structured_field(u_loc, decomp);
        if (is_root) {
            Real max_diff = 0.0;
            for (Index j = 0; j < N; ++j) {
                for (Index i = 0; i < N; ++i) {
                    const SignedIndex is = static_cast<SignedIndex>(i);
                    const SignedIndex js = static_cast<SignedIndex>(j);
                    max_diff = std::max(max_diff, std::abs(gathered(is, js) - ref_serial(is, js)));
                }
            }
            check(max_diff < 1.0e-14, "MPI structured periodic WENO5-Z matches serial pointwise");
            check(std::abs(par_sum.final_stats.total_mass - ref_sum.final_stats.total_mass) < 1.0e-14,
                  "MPI structured periodic mass matches serial");
        }
    }

    // 2. Structured WENO5-Z non-periodic (DirichletCellAvg + Extrapolate + interior MPI corners)
    {
        const Index N = 40;
        auto smooth_band = [](Real x, Real y) {
            const Real d = (y - x) / 0.2;
            return std::exp(-d * d);
        };
        StructuredBoundaryConfig bc;
        bc.left.type = StructuredBCType::DirichletCellAvg;
        bc.left.value = [&](Real x, Real y, Real) { return smooth_band(x, y); };
        bc.bottom = bc.left;
        bc.right.type = StructuredBCType::Extrapolate;
        bc.top.type = StructuredBCType::Extrapolate;
        const auto law_diag = solvers::make_linear_advection_law(1.0, 1.0);

        StructuredField2D ref_serial;
        if (is_root) {
            StructuredMesh2D gmesh(0.0, 1.0, 0.0, 1.0, N, N, 3);
            ref_serial = gmesh.create_field();
            gmesh.initialize_cell_averages(ref_serial, smooth_band, 4);
            solvers::StructuredFVSolver s_ser(
                gmesh, bc, law_diag, solvers::ReconstructionScheme::WENO,
                solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z);
            solvers::SolverRunOptions o;
            o.scheme = solvers::ReconstructionScheme::WENO;
            o.weno_type = solvers::WENOWeightType::WENO_Z;
            o.rk_method = time::RKMethod::SSP_RK3;
            o.cfl = 0.45;
            o.t_end = 0.25;
            s_ser.run(ref_serial, o);
        }

        const auto decomp = mpi::CartDecomp2D::create(N, N, false, false);
        StructuredMesh2D lmesh = decomp.make_local_mesh(0.0, 1.0, 0.0, 1.0, 3);
        auto u_loc = lmesh.create_field();
        lmesh.initialize_cell_averages(u_loc, smooth_band, 4);
        solvers::StructuredFVSolver s_par(
            lmesh, bc, law_diag, solvers::ReconstructionScheme::WENO,
            solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z, &decomp);
        solvers::SolverRunOptions o;
        o.scheme = solvers::ReconstructionScheme::WENO;
        o.weno_type = solvers::WENOWeightType::WENO_Z;
        o.rk_method = time::RKMethod::SSP_RK3;
        o.cfl = 0.45;
        o.t_end = 0.25;
        const auto par_sum = s_par.run(u_loc, o);
        check(par_sum.max_conservation_residual < 1.0e-13, "MPI structured non-periodic conservation");
        const auto gathered = mpi::gather_structured_field(u_loc, decomp);
        if (is_root) {
            Real max_diff = 0.0;
            for (Index j = 0; j < N; ++j) {
                for (Index i = 0; i < N; ++i) {
                    const SignedIndex is = static_cast<SignedIndex>(i);
                    const SignedIndex js = static_cast<SignedIndex>(j);
                    max_diff = std::max(max_diff, std::abs(gathered(is, js) - ref_serial(is, js)));
                }
            }
            check(max_diff < 1.0e-14, "MPI structured non-periodic WENO5-Z matches serial pointwise");
        }
    }

    // 3. Structured WENO3-Z periodic (nghost=2) and non-periodic MPI vs serial pointwise equivalence
    {
        const Index N = 40;
        auto smooth_per = [](Real x, Real y) {
            return 0.5 + 0.5 * std::sin(2.0 * PI * (y - x));
        };
        const auto bc_per = StructuredBoundaryConfig::all_periodic();
        const auto law_diag = solvers::make_linear_advection_law(1.0, 1.0);

        StructuredField2D ref_serial;
        if (is_root) {
            StructuredMesh2D gmesh(0.0, 1.0, 0.0, 1.0, N, N, 2);
            ref_serial = gmesh.create_field();
            gmesh.initialize_cell_averages(ref_serial, smooth_per, 5);
            solvers::StructuredFVSolver s_ser(
                gmesh, bc_per, law_diag, solvers::ReconstructionScheme::WENO,
                solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z, nullptr, 3);
            solvers::SolverRunOptions o;
            o.scheme = solvers::ReconstructionScheme::WENO;
            o.weno_order = 3;
            o.weno_type = solvers::WENOWeightType::WENO_Z;
            o.rk_method = time::RKMethod::SSP_RK3;
            o.cfl = 0.45;
            o.t_end = 0.25;
            s_ser.run(ref_serial, o);
        }

        const auto decomp = mpi::CartDecomp2D::create(N, N, true, true);
        StructuredMesh2D lmesh = decomp.make_local_mesh(0.0, 1.0, 0.0, 1.0, 2);
        auto u_loc = lmesh.create_field();
        lmesh.initialize_cell_averages(u_loc, smooth_per, 5);
        solvers::StructuredFVSolver s_par(
            lmesh, bc_per, law_diag, solvers::ReconstructionScheme::WENO,
            solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z, &decomp, 3);
        solvers::SolverRunOptions o;
        o.scheme = solvers::ReconstructionScheme::WENO;
        o.weno_order = 3;
        o.weno_type = solvers::WENOWeightType::WENO_Z;
        o.rk_method = time::RKMethod::SSP_RK3;
        o.cfl = 0.45;
        o.t_end = 0.25;
        const auto par_sum = s_par.run(u_loc, o);
        check(par_sum.max_conservation_residual < 1.0e-12, "MPI structured periodic WENO3 conservation");
        const auto gathered = mpi::gather_structured_field(u_loc, decomp);
        if (is_root) {
            Real max_diff = 0.0;
            for (Index j = 0; j < N; ++j) {
                for (Index i = 0; i < N; ++i) {
                    const SignedIndex is = static_cast<SignedIndex>(i);
                    const SignedIndex js = static_cast<SignedIndex>(j);
                    max_diff = std::max(max_diff, std::abs(gathered(is, js) - ref_serial(is, js)));
                }
            }
            check(max_diff < 1.0e-14, "MPI structured periodic WENO3-Z matches serial pointwise");
        }
    }

    // 4. Problem 2 smooth solid-body rotation WENO5-Z + RK5 MPI vs serial equivalence
    {
        const Index N = 40;
        const Real sigma = 0.06;
        const Real k_wave = 6.0 * PI;
        const Real inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
        auto u0_fn = [inv_2sig2, k_wave](Real x, Real y) -> Real {
            const Real dx = x - 0.5;
            const Real dy = y - 0.70;
            return std::exp(-(dx * dx + dy * dy) * inv_2sig2) * std::cos(k_wave * dx);
        };
        auto u_exact_fn = [u0_fn](Real x, Real y, Real t) -> Real {
            const Real theta = 2.0 * PI * t;
            const Real c = std::cos(theta);
            const Real s = std::sin(theta);
            const Real xr = x - 0.5;
            const Real yr = y - 0.5;
            return u0_fn(0.5 + xr * c + yr * s, 0.5 - xr * s + yr * c);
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
        law.max_speeds = [](const StructuredField2D&, Real& ax, Real& ay) { ax = PI; ay = PI; };

        StructuredField2D ref_serial;
        if (is_root) {
            StructuredMesh2D gmesh(0.0, 1.0, 0.0, 1.0, N, N, 3);
            ref_serial = gmesh.create_field();
            gmesh.initialize_cell_averages(ref_serial, u0_fn, 5);
            solvers::StructuredFVSolver s_ser(
                gmesh, bc, law, solvers::ReconstructionScheme::WENO,
                solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z);
            solvers::SolverRunOptions o;
            o.scheme = solvers::ReconstructionScheme::WENO;
            o.weno_order = 5;
            o.weno_type = solvers::WENOWeightType::WENO_Z;
            o.rk_method = time::RKMethod::RK5;
            o.cfl = 0.45;
            o.t_end = 0.25;
            s_ser.run(ref_serial, o);
        }

        const auto decomp = mpi::CartDecomp2D::create(N, N, false, false);
        StructuredMesh2D lmesh = decomp.make_local_mesh(0.0, 1.0, 0.0, 1.0, 3);
        auto u_loc = lmesh.create_field();
        lmesh.initialize_cell_averages(u_loc, u0_fn, 5);
        solvers::StructuredFVSolver s_par(
            lmesh, bc, law, solvers::ReconstructionScheme::WENO,
            solvers::TVDSlopeLimiter::MC, 3, solvers::WENOWeightType::WENO_Z, &decomp);
        solvers::SolverRunOptions o;
        o.scheme = solvers::ReconstructionScheme::WENO;
        o.weno_order = 5;
        o.weno_type = solvers::WENOWeightType::WENO_Z;
        o.rk_method = time::RKMethod::RK5;
        o.cfl = 0.45;
        o.t_end = 0.25;
        const auto par_sum = s_par.run(u_loc, o);
        check(par_sum.max_conservation_residual < 1.0e-12, "MPI Problem 2 rotation conservation");
        const auto gathered = mpi::gather_structured_field(u_loc, decomp);
        if (is_root) {
            Real max_diff = 0.0;
            for (Index j = 0; j < N; ++j) {
                for (Index i = 0; i < N; ++i) {
                    const SignedIndex is = static_cast<SignedIndex>(i);
                    const SignedIndex js = static_cast<SignedIndex>(j);
                    max_diff = std::max(max_diff, std::abs(gathered(is, js) - ref_serial(is, js)));
                }
            }
            check(max_diff < 1.0e-14, "MPI Problem 2 rotation WENO5-Z matches serial pointwise");
        }
    }

    // 5. Unstructured MPI vs serial pointwise equivalence (TVD-vk, WENO3-z, WENO5-z rotation, KPP WENO5-z)
    {
        const UnstructuredMesh2D base = generate_unstructured_tri_mesh(
            0.0, 1.0, 0.0, 1.0, 10, 10, 0.35, 5, 42);
        const UnstructuredMesh2D mesh = base.refine_uniform();
        const auto u_decomp = mpi::UnstructuredDecomp::create(mesh);

        // 5a. Linear solid-body rotation for TVD-vk, WENO3-z, WENO5-z
        const auto rot_law = solvers::make_unstructured_advection_law(
            [](Real x, Real y) -> Vec2 {
                return {-2.0 * PI * (y - 0.5), 2.0 * PI * (x - 0.5)};
            });
        auto bump_fn = [](Real x, Real y) -> Real {
            const Real dx = x - 0.5;
            const Real dy = y - 0.68;
            return std::exp(-(dx * dx + dy * dy) / (2.0 * 0.08 * 0.08));
        };
        auto bc_rot = [bump_fn](Real x, Real y, Real t, int) -> Real {
            const Real c = std::cos(2.0 * PI * t);
            const Real s = std::sin(2.0 * PI * t);
            const Real xr = x - 0.5, yr = y - 0.5;
            return bump_fn(0.5 + xr * c + yr * s, 0.5 - xr * s + yr * c);
        };

        auto verify_unstruct = [&](solvers::ReconstructionScheme sch, int weno_ord,
                                   time::RKMethod rk, solvers::UnstructuredLimiter lim,
                                   const char* label) {
            std::vector<Real> ref_serial;
            if (is_root) {
                mesh.initialize_cell_averages(ref_serial, bump_fn, 6);
                solvers::UnstructuredFVSolver s_ser(
                    mesh, rot_law, bc_rot, sch, 3, lim, 3,
                    solvers::WENOWeightType::WENO_Z, nullptr, weno_ord);
                solvers::UnstructuredRunOptions opts;
                opts.scheme = sch;
                opts.weno_order = weno_ord;
                opts.rk_method = rk;
                opts.cfl = 0.45;
                opts.t_end = 0.08;
                s_ser.run(ref_serial, opts);
            }
            std::vector<Real> u_par;
            mesh.initialize_cell_averages(u_par, bump_fn, 6);
            solvers::UnstructuredFVSolver s_par(
                mesh, rot_law, bc_rot, sch, 3, lim, 3,
                solvers::WENOWeightType::WENO_Z, &u_decomp, weno_ord);
            solvers::UnstructuredRunOptions opts;
            opts.scheme = sch;
            opts.weno_order = weno_ord;
            opts.rk_method = rk;
            opts.cfl = 0.45;
            opts.t_end = 0.08;
            const auto sum_par = s_par.run(u_par, opts);
            check(sum_par.max_conservation_residual < 1.0e-12, "MPI unstructured conservation");
            if (is_root) {
                Real max_diff = 0.0;
                for (Index c = 0; c < mesh.num_cells(); ++c) {
                    max_diff = std::max(max_diff, std::abs(u_par[c] - ref_serial[c]));
                }
                check(max_diff < 1.0e-14, label);
            }
        };

        verify_unstruct(solvers::ReconstructionScheme::TVD, 3, time::RKMethod::RK5,
                        solvers::UnstructuredLimiter::Venkatakrishnan,
                        "MPI unstructured TVD-vk (RK5) matches serial pointwise");
        verify_unstruct(solvers::ReconstructionScheme::WENO, 3, time::RKMethod::RK5,
                        solvers::UnstructuredLimiter::BarthJespersen,
                        "MPI unstructured WENO3-Z (RK5) matches serial pointwise");
        verify_unstruct(solvers::ReconstructionScheme::WENO, 5, time::RKMethod::RK5,
                        solvers::UnstructuredLimiter::BarthJespersen,
                        "MPI unstructured WENO5-Z (P4 CWENO, RK5) matches serial pointwise");

        // 5b. Nonlinear KPP WENO5-Z (RK5) MPI vs serial equivalence
        const UnstructuredMesh2D kmesh = generate_unstructured_tri_mesh(
            -2.5, 2.5, -2.5, 2.5, 14, 14, 0.35, 5, 42);
        const auto kdecomp = mpi::UnstructuredDecomp::create(kmesh);
        const auto klaw = solvers::make_unstructured_kpp_law();
        const Real u_in = 3.5 * PI, u_out = 0.25 * PI;
        auto kbc = [u_out](Real, Real, Real, int) { return u_out; };
        auto init_kpp = [&](std::vector<Real>& f) {
            f.resize(kmesh.num_cells());
            for (Index c = 0; c < kmesh.num_cells(); ++c) {
                const Real frac = geom::disk_intersection_area_polygon(kmesh.cell_polygon(c), 1.0) /
                                  kmesh.cells()[c].area;
                f[c] = u_out + (u_in - u_out) * frac;
            }
        };

        std::vector<Real> k_serial;
        if (is_root) {
            init_kpp(k_serial);
            solvers::UnstructuredFVSolver s_ser(
                kmesh, klaw, kbc, solvers::ReconstructionScheme::WENO, 3,
                solvers::UnstructuredLimiter::BarthJespersen, 3,
                solvers::WENOWeightType::WENO_Z, nullptr, 5);
            solvers::UnstructuredRunOptions opts;
            opts.scheme = solvers::ReconstructionScheme::WENO;
            opts.weno_order = 5;
            opts.rk_method = time::RKMethod::RK5;
            opts.cfl = 0.45;
            opts.t_end = 0.20;
            s_ser.run(k_serial, opts);
        }
        std::vector<Real> k_par;
        init_kpp(k_par);
        solvers::UnstructuredFVSolver s_par(
            kmesh, klaw, kbc, solvers::ReconstructionScheme::WENO, 3,
            solvers::UnstructuredLimiter::BarthJespersen, 3,
            solvers::WENOWeightType::WENO_Z, &kdecomp, 5);
        solvers::UnstructuredRunOptions opts;
        opts.scheme = solvers::ReconstructionScheme::WENO;
        opts.weno_order = 5;
        opts.rk_method = time::RKMethod::RK5;
        opts.cfl = 0.45;
        opts.t_end = 0.20;
        const auto ksum = s_par.run(k_par, opts);
        check(ksum.max_conservation_residual < 1.0e-12, "MPI unstructured KPP WENO5 conservation");
        if (is_root) {
            Real max_diff = 0.0;
            for (Index c = 0; c < kmesh.num_cells(); ++c) {
                max_diff = std::max(max_diff, std::abs(k_par[c] - k_serial[c]));
            }
            check(max_diff < 1.0e-14, "MPI unstructured nonlinear KPP WENO5-Z matches serial pointwise");
        }
    }

    if (is_root) {
        std::cout << "[PASS] mpi_parallel_equivalence (ranks=" << mpi_guard.size() << ")\n";
    }
}

void test_unstructured_all_schemes_eoc_and_properties() {
    // 1. Tube transport 1st-order bounds & divergence-free exactness
    {
        const UnstructuredMesh2D mesh = generate_unstructured_tri_mesh(
            0.0, 4.0, 0.0, 1.0, 16, 5, 0.35, 5, 42);
        std::vector<Real> u(mesh.num_cells(), 0.0);
        for (Index c = 0; c < mesh.num_cells(); ++c) {
            u[c] = geom::intersection_area_box(mesh.cell_polygon(c), 0.5, 1.0, 0.25, 0.75) /
                   mesh.cells()[c].area;
        }
        const auto law = solvers::make_unstructured_advection_law(
            [](Real, Real) -> Vec2 { return {1.0, 0.0}; });
        solvers::UnstructuredFVSolver solver(
            mesh, law, [](Real, Real, Real, int) { return 0.0; },
            solvers::ReconstructionScheme::FirstOrder);
        check(solver.max_discrete_divergence() < 1.0e-12, "Unstructured discrete divergence ~ 0");
        solvers::UnstructuredRunOptions opts;
        opts.rk_method = time::RKMethod::Euler;
        opts.cfl = 0.45;
        opts.t_end = 1.0;
        const auto sum = solver.run(u, opts);
        check(sum.final_stats.min_val >= -1.0e-12 && sum.final_stats.max_val <= 1.0 + 1.0e-12,
              "Unstructured 1st-order monotone bounds [0, 1]");
        check(sum.max_conservation_residual < 1.0e-13, "Unstructured 1st-order conservation");
    }

    // 2. Freestream preservation (u == 1) and exact polynomial RHS reproduction across schemes
    {
        const UnstructuredMesh2D mesh = generate_unstructured_tri_mesh(
            0.0, 1.0, 0.0, 1.0, 12, 12, 0.35, 5, 13);
        const auto law = solvers::make_unstructured_advection_law(
            [](Real, Real) -> Vec2 { return {1.0, 0.5}; });
        const auto p2_fn = [](Real x, Real y) {
            return 1.2 - 0.7 * x + 0.4 * y + 0.9 * x * x - 0.6 * x * y + 0.5 * y * y;
        };
        const auto div_p2 = [](Real x, Real y) {
            // -(1.0 * dp/dx + 0.5 * dp/dy)
            const Real px = -0.7 + 1.8 * x - 0.6 * y;
            const Real py = 0.4 - 0.6 * x + 1.0 * y;
            return -(1.0 * px + 0.5 * py);
        };
        std::vector<Real> u_p2, exact_rhs_p2;
        mesh.initialize_cell_averages(u_p2, p2_fn, 6);
        mesh.initialize_cell_averages(exact_rhs_p2, div_p2, 6);
        auto bc_p2 = [p2_fn](Real x, Real y, Real, int) { return p2_fn(x, y); };

        for (auto [sch, eno_o, weno_o, name] : {
                 std::tuple{solvers::ReconstructionScheme::ENO, 3, 3, "ENO3"},
                 std::tuple{solvers::ReconstructionScheme::WENO, 3, 3, "WENO3-Z"},
                 std::tuple{solvers::ReconstructionScheme::WENO, 3, 5, "WENO5-Z"}}) {
            // Freestream u == 1
            std::vector<Real> u1(mesh.num_cells(), 1.0), dudt;
            solvers::UnstructuredFVSolver s1(
                mesh, law, [](Real, Real, Real, int) { return 1.0; },
                sch, 3, solvers::UnstructuredLimiter::BarthJespersen, eno_o,
                solvers::WENOWeightType::WENO_Z, nullptr, weno_o);
            s1.compute_rhs(u1, 0.0, dudt);
            Real max_fs = 0.0;
            for (Real v : dudt) max_fs = std::max(max_fs, std::abs(v));
            check(max_fs < 1.0e-12, "Unstructured freestream preservation u == 1");

            // Exact P2 spatial RHS reproduction
            solvers::UnstructuredFVSolver sp2(
                mesh, law, bc_p2, sch, 3, solvers::UnstructuredLimiter::BarthJespersen, eno_o,
                solvers::WENOWeightType::WENO_Z, nullptr, weno_o);
            sp2.compute_rhs(u_p2, 0.0, dudt);
            Real max_rhs_err = 0.0;
            for (Index c = 0; c < mesh.num_cells(); ++c) {
                max_rhs_err = std::max(max_rhs_err, std::abs(dudt[c] - exact_rhs_p2[c]));
            }
            check(max_rhs_err < 1.0e-10, "Unstructured exact spatial RHS for P2");
            (void)name;
        }
    }

    // 3. Smooth C^infty 2D wave EOC across all 6 schemes on nested unstructured Delaunay meshes
    {
        const UnstructuredMesh2D m0 = generate_unstructured_tri_mesh(
            0.0, 1.0, 0.0, 1.0, 10, 10, 0.35, 5, 42);
        const UnstructuredMesh2D m1 = m0.refine_uniform();
        const UnstructuredMesh2D m2 = m1.refine_uniform();

        // 3a. Stationary oblique wave cos(pi*(y - x)) with v=(1,1) (pure spatial order, incl. boundaries)
        const auto law_stat = solvers::make_unstructured_advection_law(
            [](Real, Real) -> Vec2 { return {1.0, 1.0}; });
        auto stat_fn = [](Real x, Real y) { return std::cos(PI * (y - x)); };
        auto bc_stat = [stat_fn](Real x, Real y, Real, int) { return stat_fn(x, y); };

        auto run_stat = [&](const UnstructuredMesh2D& m,
                            solvers::ReconstructionScheme sch,
                            int eno_o, int weno_o,
                            time::RKMethod rk) -> ErrorNorms {
            std::vector<Real> u, u_ex;
            m.initialize_cell_averages(u, stat_fn, 8);
            u_ex = u;
            solvers::UnstructuredFVSolver solver(
                m, law_stat, bc_stat, sch, 3,
                solvers::UnstructuredLimiter::Venkatakrishnan, eno_o,
                solvers::WENOWeightType::WENO_Z, nullptr, weno_o);
            solvers::UnstructuredRunOptions opts;
            opts.scheme = sch;
            opts.eno_order = eno_o;
            opts.weno_order = weno_o;
            opts.rk_method = rk;
            opts.cfl = 0.45;
            opts.t_end = 0.25;
            const auto sum = solver.run(u, opts);
            check(sum.max_conservation_residual < 1.0e-12, "Unstructured stationary smooth conservation");
            return compute_error_norms(u, u_ex, m.cell_areas());
        };

        const auto e_eno2_1 = run_stat(m1, solvers::ReconstructionScheme::ENO, 2, 3, time::RKMethod::RK5);
        const auto e_eno2_2 = run_stat(m2, solvers::ReconstructionScheme::ENO, 2, 3, time::RKMethod::RK5);
        const Real eoc_eno2 = experimental_order(e_eno2_1.l1, e_eno2_2.l1, m1.h_max_diam(), m2.h_max_diam());

        const auto e_eno3_1 = run_stat(m1, solvers::ReconstructionScheme::ENO, 3, 3, time::RKMethod::RK5);
        const auto e_eno3_2 = run_stat(m2, solvers::ReconstructionScheme::ENO, 3, 3, time::RKMethod::RK5);
        const Real eoc_eno3 = experimental_order(e_eno3_1.l1, e_eno3_2.l1, m1.h_max_diam(), m2.h_max_diam());

        const auto e_w3_1 = run_stat(m1, solvers::ReconstructionScheme::WENO, 3, 3, time::RKMethod::RK5);
        const auto e_w3_2 = run_stat(m2, solvers::ReconstructionScheme::WENO, 3, 3, time::RKMethod::RK5);
        const Real eoc_w3 = experimental_order(e_w3_1.l1, e_w3_2.l1, m1.h_max_diam(), m2.h_max_diam());

        const auto e_w5_1 = run_stat(m1, solvers::ReconstructionScheme::WENO, 3, 5, time::RKMethod::RK5);
        const auto e_w5_2 = run_stat(m2, solvers::ReconstructionScheme::WENO, 3, 5, time::RKMethod::RK5);
        const Real eoc_w5_l1 = experimental_order(e_w5_1.l1, e_w5_2.l1, m1.h_max_diam(), m2.h_max_diam());
        const Real eoc_w5_inf = experimental_order(e_w5_1.linf, e_w5_2.linf, m1.h_max_diam(), m2.h_max_diam());

        // 3b. Unsteady translating compact Gaussian (verifies TVD-vk 2nd-order & WENO5 unsteady high-order)
        const auto law_adv = solvers::make_unstructured_advection_law(
            [](Real, Real) -> Vec2 { return {1.0, 0.0}; });
        auto gauss_fn = [](Real x, Real y, Real t) {
            const Real dx = (x - t) - 0.35;
            const Real dy = y - 0.5;
            return std::exp(-(dx * dx + dy * dy) / (2.0 * 0.075 * 0.075));
        };
        auto bc_gauss = [gauss_fn](Real x, Real y, Real t, int) { return gauss_fn(x, y, t); };
        auto run_gauss = [&](const UnstructuredMesh2D& m,
                             solvers::ReconstructionScheme sch,
                             int weno_o, time::RKMethod rk) -> ErrorNorms {
            const Real T = 0.3;
            std::vector<Real> u, u_ex;
            m.initialize_cell_averages(u, [&](Real x, Real y) { return gauss_fn(x, y, 0.0); }, 8);
            m.initialize_cell_averages(u_ex, [&](Real x, Real y) { return gauss_fn(x, y, T); }, 8);
            solvers::UnstructuredFVSolver solver(
                m, law_adv, bc_gauss, sch, 3,
                solvers::UnstructuredLimiter::Venkatakrishnan, 3,
                solvers::WENOWeightType::WENO_Z, nullptr, weno_o);
            solvers::UnstructuredRunOptions opts;
            opts.scheme = sch;
            opts.weno_order = weno_o;
            opts.rk_method = rk;
            opts.cfl = 0.45;
            opts.t_end = T;
            const auto sum = solver.run(u, opts);
            check(sum.max_conservation_residual < 1.0e-12, "Unstructured Gaussian smooth conservation");
            return compute_error_norms(u, u_ex, m.cell_areas());
        };
        const auto eg_tvd1 = run_gauss(m1, solvers::ReconstructionScheme::TVD, 3, time::RKMethod::RK5);
        const auto eg_tvd2 = run_gauss(m2, solvers::ReconstructionScheme::TVD, 3, time::RKMethod::RK5);
        const Real eoc_tvd = experimental_order(eg_tvd1.l1, eg_tvd2.l1, m1.h_max_diam(), m2.h_max_diam());

        const auto eg_w5_1 = run_gauss(m1, solvers::ReconstructionScheme::WENO, 5, time::RKMethod::RK5);
        const auto eg_w5_2 = run_gauss(m2, solvers::ReconstructionScheme::WENO, 5, time::RKMethod::RK5);
        const Real eoc_w5_unsteady = experimental_order(eg_w5_1.l1, eg_w5_2.l1, m1.h_max_diam(), m2.h_max_diam());

        check(eoc_tvd > 1.85, "Unstructured TVD-vk smooth EOC_L1 > 1.85");
        check(eoc_eno2 > 1.75, "Unstructured ENO2 smooth EOC_L1 > 1.75");
        check(eoc_eno3 > 2.75, "Unstructured ENO3 smooth EOC_L1 > 2.75");
        check(eoc_w3 > 2.80, "Unstructured WENO3-Z smooth EOC_L1 > 2.80");
        check(eoc_w5_l1 > 4.75, "Unstructured WENO5-Z (P4 CWENO) smooth EOC_L1 > 4.75");
        check(eoc_w5_inf > 4.55, "Unstructured WENO5-Z (P4 CWENO) smooth EOC_Linf > 4.55");
        check(eoc_w5_unsteady > 4.30, "Unstructured WENO5-Z unsteady Gaussian EOC_L1 > 4.30");
        check(e_w5_2.l1 < 0.01 * e_w3_2.l1, "Unstructured WENO5-Z >> more accurate than WENO3-Z");

        std::cout << "[PASS] unstructured_smooth_eoc (TVD-vk=" << eoc_tvd
                  << ", ENO2=" << eoc_eno2 << ", ENO3=" << eoc_eno3
                  << ", WENO3=" << eoc_w3 << ", WENO5_L1=" << eoc_w5_l1
                  << ", WENO5_Linf=" << eoc_w5_inf
                  << ", WENO5_unsteady=" << eoc_w5_unsteady << ")\n";
    }

    // 4. Unstructured nonlinear KPP bounds and conservation
    {
        const UnstructuredMesh2D mesh = generate_unstructured_tri_mesh(
            -2.5, 2.5, -2.5, 2.5, 16, 16, 0.35, 5, 42);
        const Real u_in = 3.5 * PI, u_out = 0.25 * PI;
        const auto klaw = solvers::make_unstructured_kpp_law();
        auto kbc = [u_out](Real, Real, Real, int) { return u_out; };

        auto init_kpp = [&]() {
            std::vector<Real> f(mesh.num_cells());
            for (Index c = 0; c < mesh.num_cells(); ++c) {
                const Real frac = geom::disk_intersection_area_polygon(mesh.cell_polygon(c), 1.0) /
                                  mesh.cells()[c].area;
                f[c] = u_out + (u_in - u_out) * frac;
            }
            return f;
        };

        // 1st-Order strict bounds
        {
            auto u = init_kpp();
            solvers::UnstructuredFVSolver solver(
                mesh, klaw, kbc, solvers::ReconstructionScheme::FirstOrder, 1);
            solvers::UnstructuredRunOptions opts;
            opts.rk_method = time::RKMethod::Euler;
            opts.cfl = 0.45;
            opts.t_end = 0.5;
            const auto sum = solver.run(u, opts);
            check(sum.final_stats.min_val >= u_out - 1.0e-12 &&
                  sum.final_stats.max_val <= u_in + 1.0e-12,
                  "Unstructured KPP 1st-order monotone bounds");
            check(sum.max_conservation_residual < 1.0e-12, "Unstructured KPP 1st-order conservation");
        }
        // TVD-bj strict bounds
        {
            auto u = init_kpp();
            solvers::UnstructuredFVSolver solver(
                mesh, klaw, kbc, solvers::ReconstructionScheme::TVD, 3,
                solvers::UnstructuredLimiter::BarthJespersen);
            solvers::UnstructuredRunOptions opts;
            opts.scheme = solvers::ReconstructionScheme::TVD;
            opts.rk_method = time::RKMethod::SSP_RK2;
            opts.cfl = 0.45;
            opts.t_end = 0.5;
            const auto sum = solver.run(u, opts);
            check(sum.final_stats.min_val >= u_out - 1.0e-12 &&
                  sum.final_stats.max_val <= u_in + 1.0e-12,
                  "Unstructured KPP TVD-bj bounds");
            check(sum.max_conservation_residual < 1.0e-12, "Unstructured KPP TVD-bj conservation");
        }
        // WENO5-Z conservation & stability
        {
            auto u = init_kpp();
            solvers::UnstructuredFVSolver solver(
                mesh, klaw, kbc, solvers::ReconstructionScheme::WENO, 3,
                solvers::UnstructuredLimiter::BarthJespersen, 3,
                solvers::WENOWeightType::WENO_Z, nullptr, 5);
            solvers::UnstructuredRunOptions opts;
            opts.scheme = solvers::ReconstructionScheme::WENO;
            opts.weno_order = 5;
            opts.rk_method = time::RKMethod::SSP_RK3;
            opts.cfl = 0.45;
            opts.t_end = 0.5;
            const auto sum = solver.run(u, opts);
            check(sum.max_conservation_residual < 1.0e-12, "Unstructured KPP WENO5 conservation");
            check(std::isfinite(sum.final_stats.min_val) && std::isfinite(sum.final_stats.max_val),
                  "Unstructured KPP WENO5 finite");
        }
        std::cout << "[PASS] unstructured_kpp_bounds_and_conservation\n";
    }

    // 5. Perturbed meshes (Lloyd off vs Lloyd on):
    //    freestream preservation, exact P2 RHS, conservation, and stencil diagnostics across schemes
    {
        const UnstructuredMesh2D raw = generate_unstructured_tri_mesh(
            0.0, 1.0, 0.0, 1.0, 14, 14, 0.40, 0, 151);
        const UnstructuredMesh2D lloyd = generate_unstructured_tri_mesh(
            0.0, 1.0, 0.0, 1.0, 14, 14, 0.40, 5, 151);
        raw.verify_geometry();
        lloyd.verify_geometry();

        const auto law = solvers::make_unstructured_advection_law(
            [](Real, Real) -> Vec2 { return {1.0, 0.5}; });
        const auto p2_fn = [](Real x, Real y) {
            return 1.2 - 0.7 * x + 0.4 * y + 0.9 * x * x - 0.6 * x * y + 0.5 * y * y;
        };
        const auto div_p2 = [](Real x, Real y) {
            const Real px = -0.7 + 1.8 * x - 0.6 * y;
            const Real py = 0.4 - 0.6 * x + 1.0 * y;
            return -(1.0 * px + 0.5 * py);
        };
        auto bc_p2 = [p2_fn](Real x, Real y, Real, int) { return p2_fn(x, y); };

        for (const UnstructuredMesh2D* mp : {&raw, &lloyd}) {
            const UnstructuredMesh2D& m = *mp;
            std::vector<Real> u_p2, exact_rhs_p2;
            m.initialize_cell_averages(u_p2, p2_fn, 6);
            m.initialize_cell_averages(exact_rhs_p2, div_p2, 6);

            for (auto [sch, eno_o, weno_o] : {
                     std::tuple{solvers::ReconstructionScheme::FirstOrder, 3, 3},
                     std::tuple{solvers::ReconstructionScheme::TVD, 3, 3},
                     std::tuple{solvers::ReconstructionScheme::ENO, 2, 3},
                     std::tuple{solvers::ReconstructionScheme::ENO, 3, 3},
                     std::tuple{solvers::ReconstructionScheme::WENO, 3, 3},
                     std::tuple{solvers::ReconstructionScheme::WENO, 3, 5}}) {
                solvers::UnstructuredFVSolver solver(
                    m, law, bc_p2, sch, 3,
                    solvers::UnstructuredLimiter::Venkatakrishnan, eno_o,
                    solvers::WENOWeightType::WENO_Z, nullptr, weno_o);
                check(solver.max_discrete_divergence() < 1.0e-12,
                      "Perturbed mesh discrete divergence ~ 0");
                if (sch != solvers::ReconstructionScheme::FirstOrder) {
                    check(solver.stencil_diagnostics().max_primary_cond > 0.0 &&
                          std::isfinite(solver.stencil_diagnostics().max_primary_cond),
                          "Perturbed mesh stencil diagnostics finite");
                }

                // Exact P2 spatial RHS for P2/P4 schemes
                if ((sch == solvers::ReconstructionScheme::ENO && eno_o == 3) ||
                    sch == solvers::ReconstructionScheme::WENO) {
                    std::vector<Real> dudt;
                    solver.compute_rhs(u_p2, 0.0, dudt);
                    Real max_err = 0.0;
                    for (Index c = 0; c < m.num_cells(); ++c) {
                        max_err = std::max(max_err, std::abs(dudt[c] - exact_rhs_p2[c]));
                    }
                    check(max_err < 1.0e-9, "Perturbed mesh exact P2 RHS reproduction");
                }

                // Short time integration conservation check
                std::vector<Real> u = u_p2;
                solvers::UnstructuredRunOptions opts;
                opts.scheme = sch;
                opts.eno_order = eno_o;
                opts.weno_order = weno_o;
                opts.rk_method = time::RKMethod::RK5;
                opts.cfl = 0.45;
                opts.t_end = 0.05;
                const auto sum = solver.run(u, opts);
                check(sum.max_conservation_residual < 1.0e-12,
                      "Perturbed mesh conservation residual ~ 0");
            }
        }
        std::cout << "[PASS] unstructured_perturbed_and_lloyd (raw q_min=" << raw.min_quality()
                  << ", lloyd q_min=" << lloyd.min_quality() << ")\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    mpi::MpiGuard mpi_guard(argc, argv);
    if (mpi_guard.rank() == 0) {
        test_diagonal_band_and_aligned_control();
        test_kpp_pdf4_bounds_and_conservation();
        test_structured_tvd_and_eoc();
        test_kpp_tvd();
        test_structured_eno_and_eoc();
        test_kpp_eno();
        test_structured_weno_and_eoc();
        test_problem2_smooth_rotation();
        test_kpp_weno();
        test_unstructured_all_schemes_eoc_and_properties();
    }
    test_mpi_parallel_equivalence(mpi_guard);
    if (mpi_guard.rank() == 0) {
        std::cout << "All benchmark solver tests passed.\n";
    }
    return 0;
}
