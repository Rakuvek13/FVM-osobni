#include "fvm/core/convergence.hpp"
#include "fvm/core/field.hpp"
#include "fvm/core/mpi_context.hpp"
#include "fvm/core/types.hpp"
#include "fvm/io/vtk_writer.hpp"
#include "fvm/linalg/dense.hpp"
#include "fvm/mesh/geometry_exact.hpp"
#include "fvm/mesh/mesh_generator.hpp"
#include "fvm/mesh/structured_mesh.hpp"
#include "fvm/mesh/unstructured_mesh.hpp"
#include "fvm/numerics/flux.hpp"
#include "fvm/numerics/quadrature.hpp"
#include "fvm/numerics/time_integrator.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <vector>

namespace {

using namespace fvm;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

void test_quadrature() {
    // 1D Gauss-Legendre up to degree 9 (n=5)
    for (int n = 1; n <= 5; ++n) {
        const auto pts = quadrature::gauss_legendre_01(n);
        const int max_deg = 2 * n - 1;
        for (int p = 0; p <= max_deg; ++p) {
            Real num = 0.0;
            for (const auto& qp : pts) {
                num += qp.weight * std::pow(qp.xi, p);
            }
            const Real exact = 1.0 / static_cast<Real>(p + 1);
            check(std::abs(num - exact) < 1.0e-14, "1D Gauss-Legendre exactness");
        }
    }
    // 2D triangle quadrature rules up to degree 8 (1, 3, 7, 12, 16 points)
    auto fact = [](int k) {
        Real r = 1.0;
        for (int i = 2; i <= k; ++i) r *= static_cast<Real>(i);
        return r;
    };
    for (int deg : {1, 2, 5, 6, 8}) {
        const auto qtri = quadrature::triangle_rule(deg);
        Real wsum = 0.0;
        for (const auto& qp : qtri) {
            check(qp.weight > 0.0, "Triangle quadrature positive weight");
            check(qp.lambda1 > 0.0 && qp.lambda2 > 0.0 && qp.lambda3 > 0.0,
                  "Triangle quadrature strictly interior");
            wsum += qp.weight;
        }
        check(std::abs(wsum - 1.0) < 1.0e-13, "Triangle quadrature weights sum to 1");
        for (int p = 0; p <= deg; ++p) {
            for (int q = 0; q <= deg - p; ++q) {
                Real num = 0.0;
                for (const auto& qp : qtri) {
                    num += qp.weight * std::pow(qp.lambda1, p) * std::pow(qp.lambda2, q);
                }
                const Real exact = 2.0 * fact(p) * fact(q) / fact(p + q + 2);
                check(std::abs(num - exact) < 1.0e-13, "2D triangle quadrature exactness");
            }
        }
    }
    std::cout << "[PASS] quadrature (1D deg<=9, 2D triangle deg<=8)\n";
}

void test_dense_linalg() {
    // 1. LU solve on 3x3 system
    linalg::DenseMatrix A(3, 3);
    A(0, 0) = 2.0; A(0, 1) = 1.0;  A(0, 2) = -1.0;
    A(1, 0) = -3.0; A(1, 1) = -1.0; A(1, 2) = 2.0;
    A(2, 0) = -2.0; A(2, 1) = 1.0;  A(2, 2) = 2.0;
    const std::vector<Real> b = {8.0, -11.0, -3.0};
    const std::vector<Real> x = linalg::solve_lu(A, b);
    check(std::abs(x[0] - 2.0) < 1.0e-13 &&
          std::abs(x[1] - 3.0) < 1.0e-13 &&
          std::abs(x[2] + 1.0) < 1.0e-13, "Dense LU exact solve");

    // 2. Overdetermined least squares QR + allocation-free solve_into
    linalg::DenseMatrix B(5, 3);
    const std::vector<Real> xs = {-2.0, -1.0, 0.0, 1.0, 2.0};
    std::vector<Real> rhs(5);
    for (Index i = 0; i < 5; ++i) {
        B(i, 0) = 1.0;
        B(i, 1) = xs[i];
        B(i, 2) = xs[i] * xs[i];
        rhs[i] = 1.5 - 2.25 * xs[i] + 0.75 * xs[i] * xs[i];
    }
    const auto qr = linalg::QRDecomposition::compute(B);
    const auto c = qr.solve(rhs);
    Real c_into[3] = {0.0, 0.0, 0.0};
    std::vector<Real> rhs_copy = rhs;
    qr.solve_into(rhs_copy.data(), c_into);
    check(std::abs(c[0] - 1.5) < 1.0e-13 &&
          std::abs(c[1] + 2.25) < 1.0e-13 &&
          std::abs(c[2] - 0.75) < 1.0e-13, "Dense QR least-squares exact polynomial fit");
    for (int k = 0; k < 3; ++k) {
        check(std::abs(c[k] - c_into[k]) < 1.0e-15, "QR solve_into matches solve");
    }
    std::cout << "[PASS] dense_linalg\n";
}

void test_structured_meshes_and_geometry() {
    // Structured mesh + ghost cells + cell average initialization
    StructuredMesh2D smesh(0.0, 2.0, 0.0, 1.0, 20, 10, 3);
    auto sf = smesh.create_field();
    auto poly = [](Real x, Real y) { return x * x * y + 3.0 * x - 2.0 * y + 1.0; };
    smesh.initialize_cell_averages(sf, poly, 4);
    smesh.apply_boundary_conditions(sf, StructuredBoundaryConfig::all_periodic(), 0.0);
    check(std::abs(sf(-1, 2) - sf(19, 2)) < 1e-14, "Structured periodic ghost left");
    check(std::abs(sf(20, -2) - sf(0, 8)) < 1e-14, "Structured periodic ghost corner");

    // Total integral of polynomial on [0,2]x[0,1]:
    // int_0^2 int_0^1 (x^2 y + 3x - 2y + 1) dy dx = int_0^2 (0.5 x^2 + 3x) dx = 8/6 + 6 = 22/3
    const auto stats = sf.interior_stats(smesh.cell_area());
    check(std::abs(stats.total_mass - 22.0 / 3.0) < 1e-12, "Structured quadrature mass exactness");

    // Exact geometric intersection tests
    // 1. Diagonal band |y - x| <= 0.2 in [0,1]^2 has area 1 - (0.8)^2 = 0.36
    const std::vector<Vec2> unit_sq = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    check(std::abs(geom::intersection_area_diagonal_band(unit_sq, 0.2) - 0.36) < 1e-14,
          "Exact diagonal band area in unit square");

    // 2. Disk intersection area summed over grid == pi
    Real disk_sum = 0.0;
    const Index gn = 50;
    const Real gh = 5.0 / static_cast<Real>(gn);
    for (Index j = 0; j < gn; ++j) {
        for (Index i = 0; i < gn; ++i) {
            const Real x0 = -2.5 + static_cast<Real>(i) * gh;
            const Real y0 = -2.5 + static_cast<Real>(j) * gh;
            disk_sum += geom::disk_intersection_area_rect(x0, x0 + gh, y0, y0 + gh, 1.0);
        }
    }
    check(std::abs(disk_sum - PI) < 1e-13, "Exact disk area sum == pi");
    check(std::abs(geom::interval_overlap_fraction(0.1, 0.3, 0.0, 0.2) - 0.5) < 1e-14,
          "Exact 1D overlap fraction");

    // 3. Unstructured Delaunay mesh generation, refinement, box & disk-polygon clipping
    const UnstructuredMesh2D tri = generate_unstructured_tri_mesh(0.0, 4.0, 0.0, 1.0, 12, 4, 0.35, 5, 42);
    tri.verify_geometry();
    Real total_area = 0.0;
    Real patch_area = 0.0;
    for (Index c = 0; c < tri.num_cells(); ++c) {
        total_area += tri.cells()[c].area;
        patch_area += geom::intersection_area_box(tri.cell_polygon(c), 0.5, 1.0, 0.25, 0.75);
    }
    check(std::abs(total_area - 4.0) < 1.0e-12, "Unstructured mesh domain area exact");
    check(std::abs(patch_area - 0.25) < 1.0e-12, "Exact box-polygon clipping area sum");
    check(tri.min_quality() > 0.55, "Lloyd-smoothed Delaunay min quality > 0.55");

    const UnstructuredMesh2D tri_ref = tri.refine_uniform();
    tri_ref.verify_geometry();
    check(tri_ref.num_cells() == 4 * tri.num_cells(), "Uniform 1-to-4 refinement cell count");
    check(std::abs(tri_ref.h_max_diam() - 0.5 * tri.h_max_diam()) < 1.0e-13,
          "Uniform refinement halves h_max_diam");
    check(std::abs(tri_ref.min_quality() - tri.min_quality()) < 1.0e-12,
          "Uniform refinement preserves triangle quality");

    // 4. Exact polygon-disk overlap summed over unstructured triangulation of [-2.5, 2.5]^2 == pi
    const UnstructuredMesh2D kpp_mesh = generate_unstructured_tri_mesh(
        -2.5, 2.5, -2.5, 2.5, 16, 16, 0.35, 5, 77);
    Real poly_disk_sum = 0.0;
    for (Index c = 0; c < kpp_mesh.num_cells(); ++c) {
        poly_disk_sum += geom::disk_intersection_area_polygon(kpp_mesh.cell_polygon(c), 1.0);
    }
    check(std::abs(poly_disk_sum - PI) < 1.0e-13,
          "Exact disk_intersection_area_polygon sum over unstructured mesh == pi");

    // 5. Degree-8 unstructured cell-average integration exact on degree-6 polynomial
    auto deg6_poly = [](Real x, Real y) {
        return std::pow(x, 6) + 2.0 * std::pow(x, 3) * std::pow(y, 3) + std::pow(y, 6);
    };
    const UnstructuredMesh2D sq_tri = generate_unstructured_tri_mesh(0.0, 1.0, 0.0, 1.0, 6, 6, 0.3, 3, 9);
    std::vector<Real> avg_deg6;
    sq_tri.initialize_cell_averages(avg_deg6, deg6_poly, 8);
    Real int_deg6 = 0.0;
    for (Index c = 0; c < sq_tri.num_cells(); ++c) {
        int_deg6 += avg_deg6[c] * sq_tri.cells()[c].area;
    }
    // int_{[0,1]^2} (x^6 + 2 x^3 y^3 + y^6) = 1/7 + 2*(1/4)*(1/4) + 1/7 = 2/7 + 1/8 = 23/56
    check(std::abs(int_deg6 - 23.0 / 56.0) < 1.0e-13, "Degree-8 triangle quadrature exact on deg-6 poly");

    // 6. Perturbed quad-split meshes: Lloyd off (raw perturbed) vs Lloyd on (almost structured)
    const UnstructuredMesh2D p_raw = generate_unstructured_tri_mesh(
        0.0, 4.0, 0.0, 1.0, 20, 6, 0.45, 0, 123, true);
    const UnstructuredMesh2D p_lloyd = generate_unstructured_tri_mesh(
        0.0, 4.0, 0.0, 1.0, 20, 6, 0.45, 5, 123, false);
    p_raw.verify_geometry();
    p_lloyd.verify_geometry();
    Real p_area = 0.0, p_patch = 0.0;
    for (Index c = 0; c < p_raw.num_cells(); ++c) {
        p_area += p_raw.cells()[c].area;
        p_patch += geom::intersection_area_box(p_raw.cell_polygon(c), 0.5, 1.0, 0.25, 0.75);
    }
    check(std::abs(p_area - 4.0) < 1.0e-12, "Perturbed mesh domain area exact");
    check(std::abs(p_patch - 0.25) < 1.0e-12, "Perturbed mesh box clipping exact");
    check(std::abs(p_raw.h_eff() - std::sqrt(4.0 / static_cast<Real>(p_raw.num_cells()))) < 1.0e-14,
          "h_eff equals sqrt(area / num_cells)");
    check(p_lloyd.min_quality() > p_raw.min_quality() && p_lloyd.mean_quality() > p_raw.mean_quality(),
          "Lloyd smoothing strictly improves min and mean triangle quality");
    check(p_raw.min_quality() < 0.45 && p_raw.max_area_ratio() > 2.0,
          "Raw perturbed mesh produces genuinely skewed/non-uniform triangles");
    check(p_lloyd.min_quality() > 0.60, "Lloyd-smoothed perturbed mesh is nearly structured (q_min > 0.60)");

    // Stress-test reflex-safe splitting and Lloyd backtracking across many seeds at max jitter
    for (unsigned int s = 1; s <= 30; ++s) {
        const auto m0 = generate_unstructured_tri_mesh(0.0, 1.0, 0.0, 1.0, 8, 8, 0.46, 0, s);
        const auto m5 = generate_unstructured_tri_mesh(0.0, 1.0, 0.0, 1.0, 8, 8, 0.46, 5, s);
        m0.verify_geometry();
        m5.verify_geometry();
    }

    std::cout << "[PASS] structured_and_unstructured_meshes_and_geometry\n";
}

void test_time_integrators_and_flux() {
    // Solve du/dt = -u + cos(t) with u(0) = 1 -> exact u(t) = 0.5*(exp(-t) + sin(t) + cos(t))
    auto exact_u = [](Real t) { return 0.5 * (std::exp(-t) + std::sin(t) + std::cos(t)); };
    auto rhs = [](const std::vector<Real>& u, Real t, std::vector<Real>& dudt) {
        dudt.resize(u.size());
        dudt[0] = -u[0] + std::cos(t);
    };

    auto run_method = [&](time::RKMethod method, Index nsteps) {
        std::vector<Real> u = {1.0};
        time::RKStepper<std::vector<Real>> stepper(method);
        const Real T = 1.0;
        const Real dt = T / static_cast<Real>(nsteps);
        for (Index k = 0; k < nsteps; ++k) {
            stepper.step(u, static_cast<Real>(k) * dt, dt, rhs);
        }
        return std::abs(u[0] - exact_u(T));
    };

    const Real e2_c = run_method(time::RKMethod::SSP_RK2, 20);
    const Real e2_f = run_method(time::RKMethod::SSP_RK2, 40);
    const Real order2 = experimental_order(e2_c, e2_f, 1.0 / 20.0, 1.0 / 40.0);
    check(order2 > 1.95 && order2 < 2.1, "SSP_RK2 2nd order convergence");

    const Real e3_c = run_method(time::RKMethod::SSP_RK3, 20);
    const Real e3_f = run_method(time::RKMethod::SSP_RK3, 40);
    const Real order3 = experimental_order(e3_c, e3_f, 1.0 / 20.0, 1.0 / 40.0);
    check(order3 > 2.95 && order3 < 3.1, "SSP_RK3 3rd order convergence");

    const Real e4_c = run_method(time::RKMethod::RK4, 10);
    const Real e4_f = run_method(time::RKMethod::RK4, 20);
    const Real order4 = experimental_order(e4_c, e4_f, 1.0 / 10.0, 1.0 / 20.0);
    check(order4 > 3.95 && order4 < 4.1, "RK4 4th order convergence");

    const Real e5_c = run_method(time::RKMethod::RK5, 5);
    const Real e5_f = run_method(time::RKMethod::RK5, 10);
    const Real order5 = experimental_order(e5_c, e5_f, 1.0 / 5.0, 1.0 / 10.0);
    check(order5 > 4.95 && order5 < 5.15, "RK5 (Butcher 6-stage) 5th order convergence");

    const auto w5 = time::rk_stage_weights(time::RKMethod::RK5);
    Real w5_sum = 0.0;
    for (Real w : w5) {
        check(w >= 0.0, "RK5 stage weights nonnegative");
        w5_sum += w;
    }
    check(w5.size() == 6 && std::abs(w5_sum - 1.0) < 1.0e-15, "RK5 stage weights sum to 1");
    check(time::parse_rk_method("rk5") == time::RKMethod::RK5, "parse_rk_method rk5");

    // Nonconvex wave speed test (KPP: f(u) = sin(u), f'(u) = cos(u))
    // Between uL = pi/2 and uR = 3*pi/2, endpoints have cos = 0, but midpoint pi has |cos| = 1!
    const Real alpha = flux::interval_max_wave_speed(
        PI * 0.5, PI * 1.5, [](Real u) { return std::cos(u); }, 16);
    check(alpha > 0.99, "Nonconvex wave speed detects interior extremum");
    std::cout << "[PASS] time_integrators (RK2=" << order2
              << ", RK3=" << order3 << ", RK4=" << order4
              << ", RK5=" << order5 << ") & flux\n";
}

void test_vtk_output() {
    const std::filesystem::path tmp_dir = "build/test_vtk_out";
    std::filesystem::remove_all(tmp_dir);

    StructuredMesh2D smesh(0.0, 1.0, 0.0, 1.0, 8, 8, 1);
    auto sf = smesh.create_field();
    smesh.initialize_cell_averages(sf, [](Real x, Real y) { return std::sin(PI * x) * std::cos(PI * y); });
    io::write_vti((tmp_dir / "struct_0000.vti").string(), smesh, {{"u", &sf}});

    const UnstructuredMesh2D umesh = generate_unstructured_tri_mesh(0.0, 1.0, 0.0, 1.0, 4, 4, 0.0, 0);
    std::vector<Real> uf(umesh.num_cells(), 1.0);
    std::vector<Vec2> uv(umesh.num_cells(), {1.0, 0.0});
    io::write_vtu((tmp_dir / "unstruct_0000.vtu").string(), umesh, {{"u", &uf}}, {{"velocity", &uv}});

    io::PvdWriter pvd((tmp_dir / "series.pvd").string());
    pvd.add_step(0.0, "struct_0000.vti");
    pvd.save();

    check(std::filesystem::exists(tmp_dir / "struct_0000.vti"), "VTI file created");
    check(std::filesystem::exists(tmp_dir / "unstruct_0000.vtu"), "VTU file created");
    check(std::filesystem::exists(tmp_dir / "series.pvd"), "PVD file created");

    // Smoke test convergence table formatting
    std::vector<ConvergenceRow> rows = {
        {"1st-Order", 100, 0.1, {1.0e-1, 1.2e-1, 2.0e-1}, 0, 0, 0, 1e-15, 0.01},
        {"1st-Order", 400, 0.05, {5.0e-2, 6.0e-2, 1.0e-1}, 0, 0, 0, 1e-15, 0.04}
    };
    populate_eoc(rows);
    check(std::abs(rows[1].eoc_l1 - 1.0) < 1e-12, "EOC calculation");
    std::ostringstream oss;
    print_convergence_table(oss, rows);
    check(!oss.str().empty(), "Convergence table formatting");

    std::cout << "[PASS] vtk_output & convergence\n";
}

}  // namespace

int main(int argc, char** argv) {
    mpi::MpiGuard mpi_guard(argc, argv);
    if (mpi_guard.rank() == 0) {
        test_quadrature();
        test_dense_linalg();
        test_structured_meshes_and_geometry();
        test_time_integrators_and_flux();
        test_vtk_output();
        std::cout << "All core infrastructure tests passed.\n";
    }
    return 0;
}
