#pragma once

#include "fvm/core/field.hpp"
#include "fvm/core/mpi_context.hpp"
#include "fvm/core/types.hpp"
#include "fvm/linalg/dense.hpp"
#include "fvm/mesh/unstructured_mesh.hpp"
#include "fvm/numerics/time_integrator.hpp"
#include "fvm/solvers/structured_solver.hpp"  // ReconstructionScheme, WENOWeightType, SchemeSpec

#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fvm::solvers {

enum class UnstructuredLimiter {
    BarthJespersen,
    Venkatakrishnan
};

inline std::string to_string(UnstructuredLimiter l) {
    switch (l) {
        case UnstructuredLimiter::BarthJespersen:  return "barth-jespersen";
        case UnstructuredLimiter::Venkatakrishnan: return "venkatakrishnan";
    }
    return "unknown";
}

inline UnstructuredLimiter parse_unstructured_limiter(const std::string& s) {
    if (s == "barth-jespersen" || s == "barth_jespersen" || s == "bj") {
        return UnstructuredLimiter::BarthJespersen;
    }
    if (s == "venkatakrishnan" || s == "venkat" || s == "vk") {
        return UnstructuredLimiter::Venkatakrishnan;
    }
    throw std::invalid_argument("Unknown unstructured limiter: " + s);
}

enum class UnstructuredBCType {
    Dirichlet,  // Evaluates numerical flux with exterior state bc_value(x, y, t, tag)
    Outflow     // Zero-gradient / interior trace u_ext = u_L
};

/// Definition of a general 2D scalar conservation law on an unstructured mesh:
///   u_t + div(f(x, y, u)) = 0
struct UnstructuredConservationLaw {
    using VelocityFn = std::function<Vec2(Real x, Real y)>;

    /// Physical flux vector f(x, y, u) = (f_x, f_y).
    std::function<Vec2(Real x, Real y, Real u)> flux;

    /// Upper bound on |d(f . n)/du| over [min(uL, uR), max(uL, uR)] at (x, y) with unit normal n.
    std::function<Real(Real x, Real y, const Vec2& n, Real uL, Real uR)> alpha_n;

    /// Upper bound on |d(f . n)/du| at (x, y) across the current state (used for CFL dt).
    std::function<Real(Real x, Real y, const Vec2& n, const std::vector<Real>& u)> max_speed_n;

    /// True for linear passive scalar transport f(x, y, u) = v(x, y) u, enabling exact
    /// precomputed quadrature flux rates, exact discrete divergence, and exact positivity dt.
    bool is_linear = false;
    VelocityFn velocity;
};

/// Builds a linear passive advection law u_t + div(v(x, y) u) = 0 using exact linear upwind.
UnstructuredConservationLaw make_unstructured_advection_law(
    UnstructuredConservationLaw::VelocityFn velocity);

/// Builds the nonconvex KPP conservation law u_t + (sin u)_x + (cos u)_y = 0
/// with global monotone Rusanov dissipation alpha = 1.
UnstructuredConservationLaw make_unstructured_kpp_law();

struct UnstructuredRunOptions {
    ReconstructionScheme scheme = ReconstructionScheme::FirstOrder;
    UnstructuredLimiter limiter = UnstructuredLimiter::BarthJespersen;
    int eno_order = 3;   // 2 or 3
    int weno_order = 3;  // 3 (P2 WENO) or 5 (P4 CWENO5)
    WENOWeightType weno_type = WENOWeightType::WENO_Z;
    time::RKMethod rk_method = time::RKMethod::Euler;
    Real cfl = 0.45;
    Real t_end = 1.0;
    Real output_interval = 0.0;
    std::string vtk_dir;
    std::string pvd_name = "solution.pvd";
    std::string pvd_dir;                   // optional parent dir for .pvd (defaults to vtk_dir)
    std::string snapshot_prefix = "step";  // snapshot filename prefix (<prefix>_0000.vtu)
};

struct StencilDiagnostics {
    Real max_primary_cond = 0.0;  // max R-diag condition ratio on primary LS stencil (P1/P2/P4)
    Index min_sectors = 0;        // min directional sectors (P2/CWENO5) or valid pairs (ENO2)
    Real mean_sectors = 0.0;      // mean directional sectors / pairs across all mesh cells
    Index zero_sector_cells = 0;  // cells with 0 directional sectors/pairs (unlimited fallback)
    Index low_sector_cells = 0;   // cells with <3 sectors (P2/P4) or <2 pairs (ENO2)
};

struct UnstructuredRunSummary {
    Index steps = 0;
    Real final_time = 0.0;
    Real dt_used = 0.0;
    Real max_discrete_divergence = 0.0;
    Real max_conservation_residual = 0.0;
    Real cumulative_conservation_residual = 0.0;
    Real net_boundary_outflow = 0.0;
    Real outlet_outflow_mass = 0.0;
    Real runtime_sec = 0.0;
    FieldStats initial_stats;
    FieldStats final_stats;
};

/// 2D unstructured finite-volume solver for general scalar conservation laws:
///   u_t + div(f(x, y, u)) = 0
/// Supports all six schemes matching the structured suite:
///   - FirstOrder (P0)
///   - TVD        (P1 Barth-Jespersen / Venkatakrishnan)
///   - ENO2       (P1 adaptive central/pair selection)
///   - ENO3       (P2 adaptive central + 6 directional sectors)
///   - WENO3      (P2 3rd-order WENO-Z / WENO-JS over central + 6 directional sectors)
///   - WENO5      (P4 5th-order CWENO5-Z / CWENO5-JS: optimal P4 central + 6 directional P2 sectors)
class UnstructuredFVSolver {
public:
    using BCValueFn = std::function<Real(Real x, Real y, Real t, int boundary_tag)>;
    using BCTypeFn = std::function<UnstructuredBCType(int boundary_tag)>;

    UnstructuredFVSolver(
        const UnstructuredMesh2D& mesh,
        UnstructuredConservationLaw law,
        BCValueFn bc_value = [](Real, Real, Real, int) { return 0.0; },
        ReconstructionScheme scheme = ReconstructionScheme::FirstOrder,
        int edge_quad_pts = 3,
        UnstructuredLimiter limiter = UnstructuredLimiter::BarthJespersen,
        int eno_order = 3,
        WENOWeightType weno_type = WENOWeightType::WENO_Z,
        const mpi::UnstructuredDecomp* decomp = nullptr,
        int weno_order = 3,
        BCTypeFn bc_type = [](int) { return UnstructuredBCType::Dirichlet; });

    ReconstructionScheme scheme() const { return scheme_; }
    UnstructuredLimiter limiter() const { return limiter_; }
    int eno_order() const { return eno_order_; }
    int weno_order() const { return weno_order_; }
    WENOWeightType weno_type() const { return weno_type_; }
    const mpi::UnstructuredDecomp* mpi_decomp() const { return decomp_; }

    /// Maximum discrete divergence |sum_{e in dK} int_e v.n ds| / |K| (linear advection only).
    Real max_discrete_divergence() const { return max_discrete_div_; }

    /// Static explicit positivity step limit (for linear advection; for nonlinear laws use compute_dt).
    Real dt_cfl_limit() const { return dt_cfl_limit_; }

    /// Stencil conditioning and directional-sector coverage diagnostics (globally reduced under MPI).
    const StencilDiagnostics& stencil_diagnostics() const { return stencil_diag_; }

    /// Computes explicit CFL-stable step size for the current state.
    Real compute_dt(const std::vector<Real>& u, Real cfl) const;

    void compute_rhs(const std::vector<Real>& u, Real t, std::vector<Real>& dudt,
                     Real* boundary_flux_out = nullptr,
                     Real* outlet_flux_out = nullptr) const;

    using ExactDiagFn = std::function<void(
        Real t, const UnstructuredMesh2D&, const std::vector<Real>&,
        std::vector<Real>& exact_out, std::vector<Real>& err_out)>;

    UnstructuredRunSummary run(
        std::vector<Real>& u,
        const UnstructuredRunOptions& opts,
        ExactDiagFn exact_diag = {}) const;

private:
    static constexpr Index kP1Coeffs = 2;
    static constexpr Index kP2Coeffs = 5;
    static constexpr Index kP4Coeffs = 14;

    struct FaceQuadPoint {
        Real x = 0.0;
        Real y = 0.0;
        Real weight_len = 0.0;     // q_weight * face.length
        Real weighted_flux = 0.0;  // weight_len * (v(x, y) . normal), used when law_.is_linear
    };

    struct CellGradStencil {
        std::vector<Index> neighbors;
        std::vector<Real> inv_distances;
        linalg::QRDecomposition qr;
    };

    struct SimplexPair2 {
        Index n0 = 0;
        Index n1 = 0;
        Real inv00 = 0.0, inv01 = 0.0;
        Real inv10 = 0.0, inv11 = 0.0;
    };

    struct PolyStencil {
        std::vector<Index> neighbors;
        std::vector<Real> weights;
        std::vector<Real> col_inv_scale;  // empty for P2 (unit scale), size 14 for P4
        linalg::QRDecomposition qr;
    };

    struct CellP2Data {
        PolyStencil preferred;
        std::vector<PolyStencil> sectors;
    };

    struct CellP4Data {
        PolyStencil optimal_p4;
        std::vector<PolyStencil> sectors_p2;
        std::array<Real, kP4Coeffs * kP4Coeffs> smooth_mat{};  // symmetric exact oscillation matrix S_c
    };

    void compute_limited_gradients(const std::vector<Real>& u,
                                   std::vector<Real>& coeffs) const;
    void compute_eno2_polys(const std::vector<Real>& u,
                            std::vector<Real>& coeffs) const;
    void compute_p2_polys(const std::vector<Real>& u,
                          bool use_weno,
                          std::vector<Real>& coeffs) const;
    void compute_p4_cweno_polys(const std::vector<Real>& u,
                                std::vector<Real>& coeffs) const;

    Real eval_poly_offset(Index cell_id, const Real* a, const Vec2& dx) const;

    const UnstructuredMesh2D& mesh_;
    UnstructuredConservationLaw law_;
    BCValueFn bc_value_;
    BCTypeFn bc_type_;
    ReconstructionScheme scheme_;
    int edge_quad_pts_;
    UnstructuredLimiter limiter_;
    int eno_order_;
    WENOWeightType weno_type_;
    int weno_order_;
    Index poly_stride_ = 0;  // 0 (P0), 2 (P1), 5 (P2), 14 (P4)
    const mpi::UnstructuredDecomp* decomp_ = nullptr;

    std::vector<Index> active_cells_;
    std::vector<Index> active_faces_;
    mpi::UnstructuredCommSchedule u_sched_;
    mpi::UnstructuredCommSchedule poly_sched_;
    mutable std::vector<Real> u_work_;
    mutable std::vector<Real> poly_coeffs_;  // size = n_cells * poly_stride_

    std::vector<Real> cell_inv_h_;
    std::vector<std::array<Real, kP4Coeffs>> cell_moments_;  // scaled central moments M_{pq}

    std::vector<Real> face_flux_rate_;       // int_e (v . n) ds per face (linear advection)
    std::vector<FaceQuadPoint> face_quads_;  // size = faces.size() * edge_quad_pts_
    std::vector<Vec2> cell_velocity_;        // velocity at cell centroid (linear advection VTU)

    std::vector<CellGradStencil> stencils_;
    std::vector<std::vector<SimplexPair2>> eno2_pairs_;
    std::vector<CellP2Data> p2_data_;
    std::vector<CellP4Data> p4_data_;

    Real max_discrete_div_ = 0.0;
    Real dt_cfl_limit_ = 0.0;
    StencilDiagnostics stencil_diag_{};
};

}  // namespace fvm::solvers
