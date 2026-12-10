#include "fvm/solvers/unstructured_solver.hpp"
#include "fvm/io/vtk_writer.hpp"
#include "fvm/numerics/flux.hpp"
#include "fvm/numerics/quadrature.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace fvm::solvers {

namespace {

constexpr int kMonomialP[14] = {1, 0,  2, 1, 0,  3, 2, 1, 0,  4, 3, 2, 1, 0};
constexpr int kMonomialQ[14] = {0, 1,  0, 1, 2,  0, 1, 2, 3,  0, 1, 2, 3, 4};
constexpr int kMonomialDeg[14] = {1, 1,  2, 2, 2,  3, 3, 3, 3,  4, 4, 4, 4, 4};

constexpr Real falling_factorial(int n, int k) {
    if (k < 0 || k > n) return 0.0;
    Real r = 1.0;
    for (int i = 0; i < k; ++i) {
        r *= static_cast<Real>(n - i);
    }
    return r;
}

inline Real int_pow(Real x, int e) {
    Real r = 1.0;
    for (int i = 0; i < e; ++i) r *= x;
    return r;
}

/// Evaluates the 14 monomials (x^p * y^q) for 1 <= p + q <= 4 without std::pow.
inline void eval_monomials_p4(Real hx, Real hy, Real out[14]) {
    const Real hx2 = hx * hx;
    const Real hy2 = hy * hy;
    const Real hx3 = hx2 * hx;
    const Real hy3 = hy2 * hy;
    out[0] = hx;
    out[1] = hy;
    out[2] = hx2;
    out[3] = hx * hy;
    out[4] = hy2;
    out[5] = hx3;
    out[6] = hx2 * hy;
    out[7] = hx * hy2;
    out[8] = hy3;
    out[9] = hx2 * hx2;
    out[10] = hx3 * hy;
    out[11] = hx2 * hy2;
    out[12] = hx * hy3;
    out[13] = hy2 * hy2;
}

/// Integrates the 14 shifted monomials ((x - xc)/hc)^p ((y - yc)/hc)^q over cell `cell_id`
/// divided by |K_{cell_id}|, exact for polynomials up to degree 5 (7-pt triangle rule).
void integrate_cell_monomials(const UnstructuredMesh2D& mesh,
                              Index cell_id,
                              const Vec2& origin,
                              Real inv_h,
                              const std::vector<quadrature::QuadPointTri>& qtri,
                              Real out[14]) {
    for (int k = 0; k < 14; ++k) out[k] = 0.0;
    const auto& verts = mesh.vertices();
    const auto& cell = mesh.cells()[cell_id];
    const auto& vids = cell.vertex_ids;
    Real mon[14];

    if (vids.size() == 3) {
        const Vec2& v0 = verts[vids[0]];
        const Vec2& v1 = verts[vids[1]];
        const Vec2& v2 = verts[vids[2]];
        for (const auto& qp : qtri) {
            const Vec2 x = qp.lambda1 * v0 + qp.lambda2 * v1 + qp.lambda3 * v2;
            eval_monomials_p4((x.x - origin.x) * inv_h, (x.y - origin.y) * inv_h, mon);
            for (int k = 0; k < 14; ++k) out[k] += qp.weight * mon[k];
        }
        return;
    }

    const Vec2& xc_j = cell.centroid;
    Real total_a = 0.0;
    for (Index e = 0; e < vids.size(); ++e) {
        const Vec2& va = verts[vids[e]];
        const Vec2& vb = verts[vids[(e + 1) % vids.size()]];
        const Real sub_a = 0.5 * std::abs(orient2d(xc_j, va, vb));
        total_a += sub_a;
        for (const auto& qp : qtri) {
            const Vec2 x = qp.lambda1 * xc_j + qp.lambda2 * va + qp.lambda3 * vb;
            eval_monomials_p4((x.x - origin.x) * inv_h, (x.y - origin.y) * inv_h, mon);
            const Real w = sub_a * qp.weight;
            for (int k = 0; k < 14; ++k) out[k] += w * mon[k];
        }
    }
    if (total_a > 0.0) {
        const Real inv_a = 1.0 / total_a;
        for (int k = 0; k < 14; ++k) out[k] *= inv_a;
    }
}

/// Computes the exact rotationally invariant 14x14 oscillation matrix S_c for P4 on cell `cell_id`:
///   S_{ij} = sum_{m=1..4} sum_{r=0..m} C(m,r) (1/|K_c|) int_{K_c} D^{m-r,r}phi_i D^{m-r,r}phi_j dx
/// Exact via 12-point degree-6 Dunavant quadrature (max integrand degree = 6).
void compute_p4_smoothness_matrix(const UnstructuredMesh2D& mesh,
                                  Index cell_id,
                                  Real inv_h,
                                  const std::vector<quadrature::QuadPointTri>& qtri6,
                                  std::array<Real, 14 * 14>& S_out) {
    S_out.fill(0.0);
    const auto& verts = mesh.vertices();
    const auto& cell = mesh.cells()[cell_id];
    const Vec2& xc = cell.centroid;
    const auto& vids = cell.vertex_ids;

    static constexpr Real kBinom[5][5] = {
        {1, 0, 0, 0, 0},
        {1, 1, 0, 0, 0},
        {1, 2, 1, 0, 0},
        {1, 3, 3, 1, 0},
        {1, 4, 6, 4, 1}
    };

    auto accum_point = [&](const Vec2& x, Real w) {
        const Real hx = (x.x - xc.x) * inv_h;
        const Real hy = (x.y - xc.y) * inv_h;
        Real px[5] = {1.0, hx, hx * hx, hx * hx * hx, hx * hx * hx * hx};
        Real py[5] = {1.0, hy, hy * hy, hy * hy * hy, hy * hy * hy * hy};

        for (int m = 1; m <= 4; ++m) {
            for (int r = 0; r <= m; ++r) {
                const int dx = m - r;
                const int dy = r;
                const Real bw = w * kBinom[m][r];
                Real dval[14];
                int active_idx[14];
                int n_act = 0;
                for (int k = 0; k < 14; ++k) {
                    const int pk = kMonomialP[k];
                    const int qk = kMonomialQ[k];
                    if (pk >= dx && qk >= dy) {
                        const Real cf = falling_factorial(pk, dx) * falling_factorial(qk, dy);
                        dval[n_act] = cf * px[pk - dx] * py[qk - dy];
                        active_idx[n_act] = k;
                        ++n_act;
                    }
                }
                for (int a = 0; a < n_act; ++a) {
                    const int i = active_idx[a];
                    const Real di = bw * dval[a];
                    for (int b = a; b < n_act; ++b) {
                        const int j = active_idx[b];
                        S_out[static_cast<Index>(i * 14 + j)] += di * dval[b];
                    }
                }
            }
        }
    };

    if (vids.size() == 3) {
        const Vec2& v0 = verts[vids[0]];
        const Vec2& v1 = verts[vids[1]];
        const Vec2& v2 = verts[vids[2]];
        for (const auto& qp : qtri6) {
            const Vec2 x = qp.lambda1 * v0 + qp.lambda2 * v1 + qp.lambda3 * v2;
            accum_point(x, qp.weight);
        }
    } else {
        Real total_a = 0.0;
        for (Index e = 0; e < vids.size(); ++e) {
            const Vec2& va = verts[vids[e]];
            const Vec2& vb = verts[vids[(e + 1) % vids.size()]];
            const Real sub_a = 0.5 * std::abs(orient2d(xc, va, vb));
            total_a += sub_a;
            for (const auto& qp : qtri6) {
                const Vec2 x = qp.lambda1 * xc + qp.lambda2 * va + qp.lambda3 * vb;
                accum_point(x, sub_a * qp.weight);
            }
        }
        if (total_a > 0.0) {
            const Real inv_a = 1.0 / total_a;
            for (Real& v : S_out) v *= inv_a;
        }
    }

    // Symmetrize lower triangle
    for (int i = 0; i < 14; ++i) {
        for (int j = i + 1; j < 14; ++j) {
            S_out[static_cast<Index>(j * 14 + i)] = S_out[static_cast<Index>(i * 14 + j)];
        }
    }
}

inline Real quad_form_p4(const std::array<Real, 14 * 14>& S, const Real a[14]) {
    Real acc = 0.0;
    for (int i = 0; i < 14; ++i) {
        const Real ai = a[i];
        const Real* row = &S[static_cast<Index>(i * 14)];
        Real sum = 0.5 * row[i] * ai;
        for (int j = i + 1; j < 14; ++j) {
            sum += row[j] * a[j];
        }
        acc += 2.0 * ai * sum;
    }
    return std::max(Real(0.0), acc);
}

inline Real quad_form_p2_from_s14(const std::array<Real, 14 * 14>& S, const Real a[5]) {
    Real acc = 0.0;
    for (int i = 0; i < 5; ++i) {
        const Real ai = a[i];
        const Real* row = &S[static_cast<Index>(i * 14)];
        Real sum = 0.5 * row[i] * ai;
        for (int j = i + 1; j < 5; ++j) {
            sum += row[j] * a[j];
        }
        acc += 2.0 * ai * sum;
    }
    return std::max(Real(0.0), acc);
}

inline Real smoothness_p2_analytic(const Real a[5], Real m20_h, Real m11_h, Real m02_h) {
    const Real t_m20 = (4.0 * a[2] * a[2] + a[3] * a[3]) * m20_h;
    const Real t_m11 = 4.0 * a[3] * (a[2] + a[4]) * m11_h;
    const Real t_m02 = (a[3] * a[3] + 4.0 * a[4] * a[4]) * m02_h;
    const Real h1_sq = a[0] * a[0] + a[1] * a[1] + t_m20 + t_m11 + t_m02;
    const Real h2_sq = 4.0 * a[2] * a[2] + 2.0 * a[3] * a[3] + 4.0 * a[4] * a[4];
    return std::max(Real(0.0), h1_sq) + h2_sq;
}

}  // namespace

UnstructuredConservationLaw make_unstructured_advection_law(
    UnstructuredConservationLaw::VelocityFn velocity) {
    UnstructuredConservationLaw law;
    law.is_linear = true;
    law.velocity = std::move(velocity);
    law.flux = [v = law.velocity](Real x, Real y, Real u) -> Vec2 {
        const Vec2 vel = v(x, y);
        return {vel.x * u, vel.y * u};
    };
    law.alpha_n = [v = law.velocity](Real x, Real y, const Vec2& n, Real, Real) -> Real {
        return std::abs(dot(v(x, y), n));
    };
    law.max_speed_n = [v = law.velocity](Real x, Real y, const Vec2& n,
                                         const std::vector<Real>&) -> Real {
        return std::abs(dot(v(x, y), n));
    };
    return law;
}

UnstructuredConservationLaw make_unstructured_kpp_law() {
    UnstructuredConservationLaw law;
    law.is_linear = false;
    law.flux = [](Real, Real, Real u) -> Vec2 {
        return {std::sin(u), std::cos(u)};
    };
    // |d/du (sin(u) n_x + cos(u) n_y)| = |cos(u) n_x - sin(u) n_y| <= ||n|| = 1
    law.alpha_n = [](Real, Real, const Vec2&, Real, Real) -> Real {
        return 1.0;
    };
    law.max_speed_n = [](Real, Real, const Vec2&, const std::vector<Real>&) -> Real {
        return 1.0;
    };
    return law;
}

UnstructuredFVSolver::UnstructuredFVSolver(
    const UnstructuredMesh2D& mesh,
    UnstructuredConservationLaw law,
    BCValueFn bc_value,
    ReconstructionScheme scheme,
    int edge_quad_pts,
    UnstructuredLimiter limiter,
    int eno_order,
    WENOWeightType weno_type,
    const mpi::UnstructuredDecomp* decomp,
    int weno_order,
    BCTypeFn bc_type)
    : mesh_(mesh),
      law_(std::move(law)),
      bc_value_(std::move(bc_value)),
      bc_type_(std::move(bc_type)),
      scheme_(scheme),
      edge_quad_pts_(edge_quad_pts),
      limiter_(limiter),
      eno_order_(eno_order),
      weno_type_(weno_type),
      weno_order_(weno_order),
      decomp_(decomp) {
    if (mesh_.num_cells() == 0) {
        throw std::invalid_argument("UnstructuredFVSolver: empty mesh");
    }
    if (scheme_ != ReconstructionScheme::FirstOrder &&
        scheme_ != ReconstructionScheme::TVD &&
        scheme_ != ReconstructionScheme::ENO &&
        scheme_ != ReconstructionScheme::WENO) {
        throw std::invalid_argument("UnstructuredFVSolver: unsupported reconstruction scheme");
    }
    if (eno_order_ != 2 && eno_order_ != 3) {
        throw std::invalid_argument("UnstructuredFVSolver: eno_order must be 2 or 3");
    }
    if (weno_order_ != 3 && weno_order_ != 5) {
        throw std::invalid_argument("UnstructuredFVSolver: weno_order must be 3 or 5");
    }
    if (edge_quad_pts_ <= 0) {
        if (scheme_ == ReconstructionScheme::FirstOrder) edge_quad_pts_ = 1;
        else if (scheme_ == ReconstructionScheme::WENO && weno_order_ == 5) edge_quad_pts_ = 3;
        else edge_quad_pts_ = 2;
    }

    if (scheme_ == ReconstructionScheme::FirstOrder) {
        poly_stride_ = 0;
    } else if (scheme_ == ReconstructionScheme::TVD ||
               (scheme_ == ReconstructionScheme::ENO && eno_order_ == 2)) {
        poly_stride_ = kP1Coeffs;
    } else if ((scheme_ == ReconstructionScheme::ENO && eno_order_ == 3) ||
               (scheme_ == ReconstructionScheme::WENO && weno_order_ == 3)) {
        poly_stride_ = kP2Coeffs;
    } else {
        poly_stride_ = kP4Coeffs;
    }

    const auto q1d = quadrature::gauss_legendre_01(edge_quad_pts_);
    const auto& verts = mesh_.vertices();
    const auto& faces = mesh_.faces();
    const auto& cells = mesh_.cells();
    const Index n_cells = cells.size();
    const Index nq = static_cast<Index>(q1d.size());

    const bool use_mpi = (decomp_ != nullptr && decomp_->size > 1);
    const int my_rank = use_mpi ? decomp_->rank : 0;
    if (use_mpi) {
        active_cells_ = decomp_->owned_cells;
        for (Index f = 0; f < faces.size(); ++f) {
            const auto& fc = faces[f];
            if (decomp_->owner[fc.left_cell] == my_rank ||
                (fc.right_cell >= 0 &&
                 decomp_->owner[static_cast<Index>(fc.right_cell)] == my_rank)) {
                active_faces_.push_back(f);
            }
        }
    } else {
        active_cells_.resize(n_cells);
        std::iota(active_cells_.begin(), active_cells_.end(), 0);
        active_faces_.resize(faces.size());
        std::iota(active_faces_.begin(), active_faces_.end(), 0);
    }

    face_quads_.resize(faces.size() * nq);
    if (law_.is_linear) {
        face_flux_rate_.resize(faces.size(), 0.0);
    }
    for (Index f = 0; f < faces.size(); ++f) {
        const auto& face = faces[f];
        const Vec2& p0 = verts[face.v0];
        const Vec2& p1 = verts[face.v1];
        Real flux_sum = 0.0;
        for (Index qi = 0; qi < nq; ++qi) {
            const auto& qp = q1d[qi];
            const Vec2 x = (1.0 - qp.xi) * p0 + qp.xi * p1;
            const Real wlen = qp.weight * face.length;
            Real wflux = 0.0;
            if (law_.is_linear) {
                wflux = wlen * dot(law_.velocity(x.x, x.y), face.normal);
                flux_sum += wflux;
            }
            face_quads_[f * nq + qi] = {x.x, x.y, wlen, wflux};
        }
        if (law_.is_linear) {
            face_flux_rate_[f] = flux_sum;
        }
    }

    cell_inv_h_.resize(n_cells, 1.0);
    for (Index c = 0; c < n_cells; ++c) {
        cell_inv_h_[c] = 1.0 / std::sqrt(cells[c].area);
    }

    const bool need_p1_stencils = (poly_stride_ == kP1Coeffs);
    const bool need_p2 = (poly_stride_ == kP2Coeffs);
    const bool need_p4 = (poly_stride_ == kP4Coeffs);

    if (need_p2 || need_p4) {
        const auto qtri5 = quadrature::triangle_rule(5);
        cell_moments_.resize(n_cells);
        for (Index c = 0; c < n_cells; ++c) {
            Real mon[14];
            integrate_cell_monomials(mesh_, c, cells[c].centroid, cell_inv_h_[c], qtri5, mon);
            // Centroid guarantees M10 = M01 = 0
            mon[0] = 0.0;
            mon[1] = 0.0;
            for (int k = 0; k < 14; ++k) {
                cell_moments_[c][static_cast<Index>(k)] = mon[k];
            }
        }
    }

    if (need_p1_stencils) {
        stencils_.resize(n_cells);
        for (Index c : active_cells_) {
            const std::vector<Index> raw = mesh_.collect_stencil(c, 6, true);
            CellGradStencil& st = stencils_[c];
            st.neighbors.reserve(raw.size());
            for (Index nb : raw) {
                if (nb != c) st.neighbors.push_back(nb);
            }
            if (st.neighbors.size() < 2) {
                throw std::runtime_error(
                    "UnstructuredFVSolver: need at least 2 neighbor cells in P1 stencil");
            }
            const Index m = static_cast<Index>(st.neighbors.size());
            linalg::DenseMatrix A(m, 2);
            st.inv_distances.resize(m);
            const Vec2& xc = cells[c].centroid;
            const Real h_c = 1.0 / cell_inv_h_[c];
            for (Index r = 0; r < m; ++r) {
                const Vec2 d = cells[st.neighbors[r]].centroid - xc;
                const Real dist = std::max(d.norm(), 1.0e-14);
                const Real inv_d = 1.0 / dist;
                st.inv_distances[r] = inv_d;
                // Solve in scaled coordinates (dx / h_c, dy / h_c) so coeffs match eval_poly_offset
                A(r, 0) = (d.x / h_c) * inv_d;
                A(r, 1) = (d.y / h_c) * inv_d;
            }
            st.qr = linalg::QRDecomposition::compute(std::move(A));
        }

        if (scheme_ == ReconstructionScheme::ENO && eno_order_ == 2) {
            eno2_pairs_.resize(n_cells);
            for (Index c : active_cells_) {
                const Vec2& xc = cells[c].centroid;
                const Real inv_h = cell_inv_h_[c];
                std::vector<Index> cand = stencils_[c].neighbors;
                std::sort(cand.begin(), cand.end(), [&](Index a, Index b) {
                    return (cells[a].centroid - xc).norm2() < (cells[b].centroid - xc).norm2();
                });
                const Index cap = std::min<Index>(cand.size(), 8);
                for (Index a = 0; a < cap; ++a) {
                    const Vec2 da = (cells[cand[a]].centroid - xc) * inv_h;
                    const Real la = da.norm();
                    if (la <= 1.0e-14) continue;
                    for (Index b = a + 1; b < cap; ++b) {
                        const Vec2 db = (cells[cand[b]].centroid - xc) * inv_h;
                        const Real lb = db.norm();
                        if (lb <= 1.0e-14) continue;
                        const Real det = da.x * db.y - da.y * db.x;
                        if (std::abs(det) / (la * lb) < 0.35) continue;
                        const Real inv_det = 1.0 / det;
                        eno2_pairs_[c].push_back({
                            cand[a], cand[b],
                            db.y * inv_det, -da.y * inv_det,
                            -db.x * inv_det, da.x * inv_det
                        });
                        if (eno2_pairs_[c].size() >= 10) break;
                    }
                    if (eno2_pairs_[c].size() >= 10) break;
                }
            }
        }
    }

    // Helper: build a weighted P2 least-squares QR stencil for cell c
    auto try_build_p2 = [&](Index c, const std::vector<Index>& nbs, Real max_cond,
                            PolyStencil& out) -> bool {
        if (nbs.size() < 5) return false;
        const Index m = static_cast<Index>(nbs.size());
        const Vec2& xc = cells[c].centroid;
        const Real inv_h = cell_inv_h_[c];
        const Real h_c = 1.0 / inv_h;
        const auto& mc = cell_moments_[c];

        linalg::DenseMatrix A(m, 5);
        out.neighbors = nbs;
        out.weights.resize(m);
        out.col_inv_scale.clear();

        for (Index r = 0; r < m; ++r) {
            const Index j = nbs[r];
            const Vec2 d = cells[j].centroid - xc;
            const Real dist_hat = d.norm() * inv_h;
            const Real w = 1.0 / std::max(Real(1.0), dist_hat);
            out.weights[r] = w;
            const Real dx_h = d.x * inv_h;
            const Real dy_h = d.y * inv_h;
            const Real scale_ratio = (1.0 / cell_inv_h_[j]) / h_c;
            const Real sr2 = scale_ratio * scale_ratio;
            const auto& mj = cell_moments_[j];
            // Exact parallel-axis integral of (x_hat^p y_hat^q - M_c) over K_j
            A(r, 0) = w * dx_h;
            A(r, 1) = w * dy_h;
            A(r, 2) = w * (mj[2] * sr2 - mc[2] + dx_h * dx_h);
            A(r, 3) = w * (mj[3] * sr2 - mc[3] + dx_h * dy_h);
            A(r, 4) = w * (mj[4] * sr2 - mc[4] + dy_h * dy_h);
        }
        if (!linalg::QRDecomposition::try_compute(std::move(A), out.qr)) {
            return false;
        }
        const Real dmin = out.qr.min_abs_r_diag();
        const Real dmax = out.qr.max_abs_r_diag();
        return dmin > 1.0e-3 && (dmax / dmin) < max_cond;
    };

    // Helper: build up to 6 overlapping 60-deg directional P2 sector stencils around cell c
    auto build_p2_sectors = [&](Index c, const std::vector<Index>& cloud,
                                Real max_cond,
                                std::vector<PolyStencil>& sectors_out) {
        const Vec2& xc = cells[c].centroid;
        sectors_out.clear();
        sectors_out.reserve(6);
        for (int s = 0; s < 6; ++s) {
            const Real theta = static_cast<Real>(s) * (PI / 3.0);
            const Vec2 dir{std::cos(theta), std::sin(theta)};
            std::vector<std::pair<Real, Index>> ranked;
            ranked.reserve(cloud.size());
            for (Index nb : cloud) {
                const Vec2 d = cells[nb].centroid - xc;
                const Real len = d.norm();
                if (len <= 1.0e-14) continue;
                const Real cos_a = dot(d, dir) / len;
                if (cos_a >= -0.2) {
                    ranked.emplace_back(len * (1.6 - cos_a), nb);
                }
            }
            std::sort(ranked.begin(), ranked.end(),
                      [](const auto& p1, const auto& p2) { return p1.first < p2.first; });
            for (Index take : {Index(6), Index(7), Index(8), Index(9)}) {
                if (ranked.size() < take) continue;
                std::vector<Index> sub;
                sub.reserve(take);
                for (Index k = 0; k < take; ++k) sub.push_back(ranked[k].second);
                PolyStencil sec;
                if (try_build_p2(c, sub, max_cond, sec)) {
                    sectors_out.push_back(std::move(sec));
                    break;
                }
            }
        }
    };

    if (need_p2) {
        p2_data_.resize(n_cells);
        for (Index c : active_cells_) {
            const Vec2& xc = cells[c].centroid;
            const std::vector<Index> raw = mesh_.collect_stencil(c, 18, true);
            std::vector<Index> cloud;
            cloud.reserve(raw.size());
            for (Index nb : raw) {
                if (nb != c) cloud.push_back(nb);
            }
            std::sort(cloud.begin(), cloud.end(), [&](Index a, Index b) {
                return (cells[a].centroid - xc).norm2() < (cells[b].centroid - xc).norm2();
            });

            CellP2Data& pd = p2_data_[c];
            bool ok_pref = false;
            for (Index count : {Index(9), Index(12), Index(16), cloud.size()}) {
                const Index take = std::min(count, cloud.size());
                std::vector<Index> sub(cloud.begin(), cloud.begin() + static_cast<SignedIndex>(take));
                if (try_build_p2(c, sub, 500.0, pd.preferred)) {
                    ok_pref = true;
                    break;
                }
            }
            if (!ok_pref) {
                throw std::runtime_error("UnstructuredFVSolver P2: degenerate cell stencil");
            }
            build_p2_sectors(c, cloud, 150.0, pd.sectors);
        }
    }

    if (need_p4) {
        const auto qtri5 = quadrature::triangle_rule(5);
        const auto qtri6 = quadrature::triangle_rule(6);

        auto try_build_p4 = [&](Index c, const std::vector<Index>& nbs, Real max_cond,
                                PolyStencil& out) -> bool {
            if (nbs.size() < kP4Coeffs) return false;
            const Index m = static_cast<Index>(nbs.size());
            const Vec2& xc = cells[c].centroid;
            const Real inv_h = cell_inv_h_[c];
            const auto& mc = cell_moments_[c];

            // Compute RMS dimensionless stencil radius for column equilibration
            Real r2_sum = 0.0;
            for (Index r = 0; r < m; ++r) {
                const Vec2 d = (cells[nbs[r]].centroid - xc) * inv_h;
                r2_sum += d.norm2();
            }
            const Real s_rad = std::max(Real(1.0), std::sqrt(r2_sum / static_cast<Real>(m)));
            out.col_inv_scale.resize(kP4Coeffs);
            for (Index k = 0; k < kP4Coeffs; ++k) {
                out.col_inv_scale[k] = 1.0 / int_pow(s_rad, kMonomialDeg[k]);
            }

            linalg::DenseMatrix A(m, kP4Coeffs);
            out.neighbors = nbs;
            out.weights.resize(m);
            Real mon_j[14];
            for (Index r = 0; r < m; ++r) {
                const Index j = nbs[r];
                const Vec2 d = cells[j].centroid - xc;
                const Real dist_hat = d.norm() * inv_h;
                const Real w = 1.0 / std::max(Real(1.0), dist_hat);
                out.weights[r] = w;

                integrate_cell_monomials(mesh_, j, xc, inv_h, qtri5, mon_j);
                for (Index k = 0; k < kP4Coeffs; ++k) {
                    A(r, k) = w * (mon_j[k] - mc[k]) * out.col_inv_scale[k];
                }
            }
            if (!linalg::QRDecomposition::try_compute(std::move(A), out.qr)) {
                return false;
            }
            const Real dmin = out.qr.min_abs_r_diag();
            const Real dmax = out.qr.max_abs_r_diag();
            return dmin > 1.0e-5 && (dmax / dmin) < max_cond;
        };

        p4_data_.resize(n_cells);
        for (Index c : active_cells_) {
            const Vec2& xc = cells[c].centroid;
            const std::vector<Index> raw = mesh_.collect_stencil(c, 48, true);
            std::vector<Index> cloud;
            cloud.reserve(raw.size());
            for (Index nb : raw) {
                if (nb != c) cloud.push_back(nb);
            }
            std::sort(cloud.begin(), cloud.end(), [&](Index a, Index b) {
                return (cells[a].centroid - xc).norm2() < (cells[b].centroid - xc).norm2();
            });

            CellP4Data& pd = p4_data_[c];
            bool ok_opt = false;
            for (Real max_cond : {Real(2000.0), Real(20000.0)}) {
                for (Index count : {Index(24), Index(30), Index(36), Index(44), cloud.size()}) {
                    const Index take = std::min(count, cloud.size());
                    std::vector<Index> sub(cloud.begin(),
                                           cloud.begin() + static_cast<SignedIndex>(take));
                    if (try_build_p4(c, sub, max_cond, pd.optimal_p4)) {
                        ok_opt = true;
                        break;
                    }
                }
                if (ok_opt) break;
            }
            if (!ok_opt) {
                throw std::runtime_error("UnstructuredFVSolver P4: degenerate cell stencil");
            }

            // Use compact cloud of nearest ~24 cells for directional P2 sectors;
            // enforce tight conditioning (<= 25) so collinear boundary-wall strips never corrupt CWENO a_0.
            const Index sec_cloud_n = std::min<Index>(cloud.size(), 24);
            std::vector<Index> sec_cloud(cloud.begin(),
                                         cloud.begin() + static_cast<SignedIndex>(sec_cloud_n));
            build_p2_sectors(c, sec_cloud, 25.0, pd.sectors_p2);
            if (pd.sectors_p2.size() < 2) {
                build_p2_sectors(c, sec_cloud, 80.0, pd.sectors_p2);
            }
            compute_p4_smoothness_matrix(mesh_, c, cell_inv_h_[c], qtri6, pd.smooth_mat);
        }
    }

    // Aggregate stencil conditioning and directional-sector coverage diagnostics
    {
        Real max_cond = 0.0;
        Real min_sec = std::numeric_limits<Real>::infinity();
        Real sum_sec = 0.0;
        Real zero_sec = 0.0;
        Real low_sec = 0.0;
        const bool has_sectors =
            (scheme_ == ReconstructionScheme::ENO && eno_order_ == 2) || need_p2 || need_p4;

        auto qr_cond = [](const linalg::QRDecomposition& qr) -> Real {
            const Real dmin = qr.min_abs_r_diag();
            const Real dmax = qr.max_abs_r_diag();
            return (dmin > 1.0e-30) ? (dmax / dmin) : std::numeric_limits<Real>::infinity();
        };

        for (Index c : active_cells_) {
            if (need_p1_stencils) {
                max_cond = std::max(max_cond, qr_cond(stencils_[c].qr));
                if (scheme_ == ReconstructionScheme::ENO && eno_order_ == 2) {
                    const Index ns = eno2_pairs_[c].size();
                    min_sec = std::min(min_sec, static_cast<Real>(ns));
                    sum_sec += static_cast<Real>(ns);
                    if (ns == 0) zero_sec += 1.0;
                    if (ns < 2) low_sec += 1.0;
                }
            } else if (need_p2) {
                max_cond = std::max(max_cond, qr_cond(p2_data_[c].preferred.qr));
                const Index ns = p2_data_[c].sectors.size();
                min_sec = std::min(min_sec, static_cast<Real>(ns));
                sum_sec += static_cast<Real>(ns);
                if (ns == 0) zero_sec += 1.0;
                if (ns < 3) low_sec += 1.0;
            } else if (need_p4) {
                max_cond = std::max(max_cond, qr_cond(p4_data_[c].optimal_p4.qr));
                const Index ns = p4_data_[c].sectors_p2.size();
                min_sec = std::min(min_sec, static_cast<Real>(ns));
                sum_sec += static_cast<Real>(ns);
                if (ns == 0) zero_sec += 1.0;
                if (ns < 3) low_sec += 1.0;
            }
        }

        if (use_mpi) {
            max_cond = decomp_->allreduce_max(max_cond);
            if (has_sectors) {
                min_sec = decomp_->allreduce_min(min_sec);
                sum_sec = decomp_->allreduce_sum(sum_sec);
                zero_sec = decomp_->allreduce_sum(zero_sec);
                low_sec = decomp_->allreduce_sum(low_sec);
            }
        }

        stencil_diag_.max_primary_cond = max_cond;
        if (has_sectors && std::isfinite(min_sec)) {
            stencil_diag_.min_sectors = static_cast<Index>(std::llround(min_sec));
            stencil_diag_.mean_sectors = sum_sec / static_cast<Real>(n_cells);
            stencil_diag_.zero_sector_cells = static_cast<Index>(std::llround(zero_sec));
            stencil_diag_.low_sector_cells = static_cast<Index>(std::llround(low_sec));
        }
    }

#ifdef FVM_USE_MPI
    if (use_mpi) {
        std::vector<Index> needed_u;
        std::vector<Index> needed_poly;
        for (Index c : active_cells_) {
            for (SignedIndex nb : cells[c].neighbor_ids) {
                if (nb >= 0) {
                    const Index nu = static_cast<Index>(nb);
                    if (decomp_->owner[nu] != my_rank) {
                        needed_u.push_back(nu);
                        if (poly_stride_ > 0) {
                            needed_poly.push_back(nu);
                        }
                    }
                }
            }
            if (need_p1_stencils) {
                for (Index nb : stencils_[c].neighbors) {
                    if (decomp_->owner[nb] != my_rank) needed_u.push_back(nb);
                }
            } else if (need_p2) {
                for (Index nb : p2_data_[c].preferred.neighbors) {
                    if (decomp_->owner[nb] != my_rank) needed_u.push_back(nb);
                }
                for (const auto& sec : p2_data_[c].sectors) {
                    for (Index nb : sec.neighbors) {
                        if (decomp_->owner[nb] != my_rank) needed_u.push_back(nb);
                    }
                }
            } else if (need_p4) {
                for (Index nb : p4_data_[c].optimal_p4.neighbors) {
                    if (decomp_->owner[nb] != my_rank) needed_u.push_back(nb);
                }
                for (const auto& sec : p4_data_[c].sectors_p2) {
                    for (Index nb : sec.neighbors) {
                        if (decomp_->owner[nb] != my_rank) needed_u.push_back(nb);
                    }
                }
            }
        }
        u_sched_ = mpi::UnstructuredCommSchedule::build(
            decomp_->owner, my_rank, decomp_->size, decomp_->comm, std::move(needed_u));
        if (poly_stride_ > 0) {
            poly_sched_ = mpi::UnstructuredCommSchedule::build(
                decomp_->owner, my_rank, decomp_->size, decomp_->comm, std::move(needed_poly));
        }
    }
#endif

    max_discrete_div_ = 0.0;
    dt_cfl_limit_ = std::numeric_limits<Real>::infinity();

    if (law_.is_linear) {
        cell_velocity_.resize(n_cells);
        std::vector<Real> div_accum(n_cells, 0.0);
        std::vector<Real> out_flux_cap(n_cells, 0.0);

        for (Index f = 0; f < faces.size(); ++f) {
            const auto& face = faces[f];
            const Real q = face_flux_rate_[f];
            div_accum[face.left_cell] += q;

            Real pos_L = 0.0;
            Real pos_R = 0.0;
            const Index q_base = f * nq;
            for (Index qi = 0; qi < nq; ++qi) {
                const Real wf = face_quads_[q_base + qi].weighted_flux;
                if (wf > 0.0) pos_L += wf;
                else pos_R += -wf;
            }
            out_flux_cap[face.left_cell] += pos_L;

            if (face.right_cell >= 0) {
                const Index rc = static_cast<Index>(face.right_cell);
                div_accum[rc] -= q;
                out_flux_cap[rc] += pos_R;
            }
        }

        for (Index c = 0; c < n_cells; ++c) {
            cell_velocity_[c] = law_.velocity(cells[c].centroid.x, cells[c].centroid.y);
            const Real div_c = std::abs(div_accum[c]) / cells[c].area;
            max_discrete_div_ = std::max(max_discrete_div_, div_c);
            if (out_flux_cap[c] > 1.0e-30) {
                dt_cfl_limit_ = std::min(dt_cfl_limit_, cells[c].area / out_flux_cap[c]);
            }
        }
    }
    if (!std::isfinite(dt_cfl_limit_)) {
        dt_cfl_limit_ = 1.0e-3;
    }
}

Real UnstructuredFVSolver::compute_dt(const std::vector<Real>& u, Real cfl) const {
    if (law_.is_linear) {
        return cfl * dt_cfl_limit_;
    }

    const auto& cells = mesh_.cells();
    const auto& faces = mesh_.faces();
    Real dt_min = std::numeric_limits<Real>::infinity();
    for (Index c : active_cells_) {
        const auto& cell = cells[c];
        Real half_alpha_perim = 0.0;
        for (Index fid : cell.face_ids) {
            const auto& face = faces[fid];
            const Real a_max = law_.max_speed_n(face.midpoint.x, face.midpoint.y, face.normal, u);
            half_alpha_perim += 0.5 * face.length * a_max;
        }
        if (half_alpha_perim > 1.0e-30) {
            dt_min = std::min(dt_min, cell.area / half_alpha_perim);
        }
    }
    if (decomp_ && decomp_->size > 1) {
        dt_min = decomp_->allreduce_min(dt_min);
    }
    if (!std::isfinite(dt_min)) {
        return cfl * 1.0e-3;
    }
    return cfl * dt_min;
}

inline Real UnstructuredFVSolver::eval_poly_offset(Index cell_id,
                                                   const Real* a,
                                                   const Vec2& dx) const {
    const Real inv_h = cell_inv_h_[cell_id];
    const Real hx = dx.x * inv_h;
    const Real hy = dx.y * inv_h;
    if (poly_stride_ == kP1Coeffs) {
        return a[0] * hx + a[1] * hy;
    }
    const auto& m = cell_moments_[cell_id];
    const Real hx2 = hx * hx;
    const Real hy2 = hy * hy;
    const Real hxy = hx * hy;
    Real val = a[0] * hx + a[1] * hy
             + a[2] * (hx2 - m[2])
             + a[3] * (hxy - m[3])
             + a[4] * (hy2 - m[4]);
    if (poly_stride_ == kP2Coeffs) {
        return val;
    }
    const Real hx3 = hx2 * hx;
    const Real hy3 = hy2 * hy;
    val += a[5] * (hx3 - m[5])
         + a[6] * (hx2 * hy - m[6])
         + a[7] * (hx * hy2 - m[7])
         + a[8] * (hy3 - m[8])
         + a[9] * (hx2 * hx2 - m[9])
         + a[10] * (hx3 * hy - m[10])
         + a[11] * (hx2 * hy2 - m[11])
         + a[12] * (hx * hy3 - m[12])
         + a[13] * (hy2 * hy2 - m[13]);
    return val;
}

void UnstructuredFVSolver::compute_limited_gradients(const std::vector<Real>& u,
                                                     std::vector<Real>& coeffs) const {
    const Index n_cells = mesh_.num_cells();
    const auto& cells = mesh_.cells();
    const auto& verts = mesh_.vertices();
    coeffs.assign(n_cells * kP1Coeffs, 0.0);

    Real u_glob_min = std::numeric_limits<Real>::infinity();
    Real u_glob_max = -std::numeric_limits<Real>::infinity();
    if (limiter_ == UnstructuredLimiter::Venkatakrishnan) {
        for (Index c : active_cells_) {
            u_glob_min = std::min(u_glob_min, u[c]);
            u_glob_max = std::max(u_glob_max, u[c]);
        }
        if (decomp_ && decomp_->size > 1) {
            u_glob_min = decomp_->allreduce_min(u_glob_min);
            u_glob_max = decomp_->allreduce_max(u_glob_max);
        }
    } else {
        u_glob_min = 0.0;
        u_glob_max = 0.0;
    }
    const Real u_scale = std::max(Real(1.0), u_glob_max - u_glob_min);
    constexpr Real kVenkatConst = 2.0;

    std::vector<Real> rhs;
    Real g[2];
    for (Index c : active_cells_) {
        const CellGradStencil& st = stencils_[c];
        const Index m = static_cast<Index>(st.neighbors.size());
        rhs.resize(m);

        const Real uc = u[c];
        Real u_min = uc;
        Real u_max = uc;
        for (Index r = 0; r < m; ++r) {
            const Real un = u[st.neighbors[r]];
            u_min = std::min(u_min, un);
            u_max = std::max(u_max, un);
            rhs[r] = (un - uc) * st.inv_distances[r];
        }

        st.qr.solve_into(rhs.data(), g);

        const Real dmax = u_max - uc;
        const Real dmin = u_min - uc;
        const Real inv_h = cell_inv_h_[c];
        const Real h_c = 1.0 / inv_h;
        const Real eps_sq = (limiter_ == UnstructuredLimiter::Venkatakrishnan)
            ? (u_scale * u_scale * std::pow(kVenkatConst * h_c, 3))
            : 0.0;

        Real phi_c = 1.0;
        const Vec2& xc = cells[c].centroid;
        for (Index vid : cells[c].vertex_ids) {
            const Vec2 dv = (verts[vid] - xc) * inv_h;
            const Real du = g[0] * dv.x + g[1] * dv.y;
            if (std::abs(du) <= 1.0e-14) {
                continue;
            }
            const Real delta_plus = (du > 0.0) ? dmax : dmin;
            Real phi_k = 1.0;
            if (limiter_ == UnstructuredLimiter::BarthJespersen) {
                const Real a = std::abs(delta_plus);
                const Real b = std::abs(du);
                if (a < b) {
                    phi_k = a / b;
                }
            } else {
                const Real a = std::abs(delta_plus);
                const Real b = std::abs(du);
                const Real num = a * a + 2.0 * a * b + eps_sq;
                const Real den = a * a + 2.0 * b * b + a * b + eps_sq;
                phi_k = (den > 0.0) ? std::min(Real(1.0), num / den) : Real(1.0);
            }
            phi_c = std::min(phi_c, phi_k);
        }
        coeffs[c * kP1Coeffs + 0] = phi_c * g[0];
        coeffs[c * kP1Coeffs + 1] = phi_c * g[1];
    }
}

void UnstructuredFVSolver::compute_eno2_polys(const std::vector<Real>& u,
                                              std::vector<Real>& coeffs) const {
    const Index n_cells = mesh_.num_cells();
    coeffs.assign(n_cells * kP1Coeffs, 0.0);
    std::vector<Real> rhs;
    Real g_pref[2];

    for (Index c : active_cells_) {
        const CellGradStencil& st = stencils_[c];
        const Index m = static_cast<Index>(st.neighbors.size());
        rhs.resize(m);
        const Real uc = u[c];
        for (Index r = 0; r < m; ++r) {
            rhs[r] = (u[st.neighbors[r]] - uc) * st.inv_distances[r];
        }
        st.qr.solve_into(rhs.data(), g_pref);
        Real best_gx = g_pref[0];
        Real best_gy = g_pref[1];
        const Real beta_pref = best_gx * best_gx + best_gy * best_gy;

        Real min_sec_beta = std::numeric_limits<Real>::infinity();
        Real sec_gx = best_gx;
        Real sec_gy = best_gy;
        for (const auto& sp : eno2_pairs_[c]) {
            const Real b0 = u[sp.n0] - uc;
            const Real b1 = u[sp.n1] - uc;
            const Real gx = sp.inv00 * b0 + sp.inv01 * b1;
            const Real gy = sp.inv10 * b0 + sp.inv11 * b1;
            const Real beta = gx * gx + gy * gy;
            if (beta < min_sec_beta) {
                min_sec_beta = beta;
                sec_gx = gx;
                sec_gy = gy;
            }
        }
        if (4.0 * min_sec_beta < beta_pref) {
            best_gx = sec_gx;
            best_gy = sec_gy;
        }
        coeffs[c * kP1Coeffs + 0] = best_gx;
        coeffs[c * kP1Coeffs + 1] = best_gy;
    }
}

void UnstructuredFVSolver::compute_p2_polys(const std::vector<Real>& u,
                                            bool use_weno,
                                            std::vector<Real>& coeffs) const {
    const Index n_cells = mesh_.num_cells();
    coeffs.assign(n_cells * kP2Coeffs, 0.0);
    std::vector<Real> rhs;

    auto solve_p2 = [&](const PolyStencil& st, Real uc, Real out[5]) {
        const Index m = static_cast<Index>(st.neighbors.size());
        rhs.resize(m);
        for (Index r = 0; r < m; ++r) {
            rhs[r] = st.weights[r] * (u[st.neighbors[r]] - uc);
        }
        st.qr.solve_into(rhs.data(), out);
    };

    Real a_pref[5];
    Real a_sec[5];
    Real a_best_sec[5];
    std::array<Real, 5> sec_coeffs[6];
    Real sec_betas[6];

    for (Index c : active_cells_) {
        const CellP2Data& pd = p2_data_[c];
        const auto& mc = cell_moments_[c];
        const Real uc = u[c];
        solve_p2(pd.preferred, uc, a_pref);
        const Real beta_pref = smoothness_p2_analytic(a_pref, mc[2], mc[3], mc[4]);

        Real chosen[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (!use_weno) {
            Real min_sec_beta = std::numeric_limits<Real>::infinity();
            for (const auto& sec : pd.sectors) {
                solve_p2(sec, uc, a_sec);
                const Real beta = smoothness_p2_analytic(a_sec, mc[2], mc[3], mc[4]);
                if (beta < min_sec_beta) {
                    min_sec_beta = beta;
                    for (int k = 0; k < 5; ++k) a_best_sec[k] = a_sec[k];
                }
            }
            const Real* sel = (4.0 * min_sec_beta < beta_pref) ? a_best_sec : a_pref;
            for (int k = 0; k < 5; ++k) chosen[k] = sel[k];
        } else {
            const Index ns = pd.sectors.size();
            Real max_diff = 0.0;
            for (Index s = 0; s < ns; ++s) {
                solve_p2(pd.sectors[s], uc, sec_coeffs[s].data());
                sec_betas[s] = smoothness_p2_analytic(sec_coeffs[s].data(), mc[2], mc[3], mc[4]);
                max_diff = std::max(max_diff, std::abs(beta_pref - sec_betas[s]));
            }
            const Real h = 1.0 / cell_inv_h_[c];
            const Real eps = (weno_type_ == WENOWeightType::WENO_Z)
                ? std::max(1.0e-30, h * h * h * h)
                : 1.0e-8;
            auto raw_weight = [&](Real lambda, Real beta) -> Real {
                if (weno_type_ == WENOWeightType::WENO_Z) {
                    const Real r = max_diff / (beta + eps);
                    const Real r2 = r * r;
                    return lambda * (1.0 + r2 * r2);
                }
                const Real d = beta + eps;
                const Real d2 = d * d;
                return lambda / (d2 * d2);
            };
            constexpr Real kCentralLambda = 100.0;
            const Real w_pref = raw_weight(kCentralLambda, beta_pref);
            Real w_sum = w_pref;
            for (int k = 0; k < 5; ++k) chosen[k] = w_pref * a_pref[k];
            for (Index s = 0; s < ns; ++s) {
                const Real ws = raw_weight(1.0, sec_betas[s]);
                w_sum += ws;
                for (int k = 0; k < 5; ++k) chosen[k] += ws * sec_coeffs[s][k];
            }
            const Real inv_w = 1.0 / w_sum;
            for (int k = 0; k < 5; ++k) chosen[k] *= inv_w;
        }

        Real* dst = &coeffs[c * kP2Coeffs];
        for (int k = 0; k < 5; ++k) dst[k] = chosen[k];
    }
}

void UnstructuredFVSolver::compute_p4_cweno_polys(const std::vector<Real>& u,
                                                  std::vector<Real>& coeffs) const {
    const Index n_cells = mesh_.num_cells();
    coeffs.assign(n_cells * kP4Coeffs, 0.0);
    std::vector<Real> rhs;

    auto solve_stencil = [&](const PolyStencil& st, Real uc, Real* out) {
        const Index m = static_cast<Index>(st.neighbors.size());
        rhs.resize(m);
        for (Index r = 0; r < m; ++r) {
            rhs[r] = st.weights[r] * (u[st.neighbors[r]] - uc);
        }
        st.qr.solve_into(rhs.data(), out);
        if (!st.col_inv_scale.empty()) {
            for (Index k = 0; k < st.col_inv_scale.size(); ++k) {
                out[k] *= st.col_inv_scale[k];
            }
        }
    };

    Real a_opt[14];
    Real a_0[14];
    std::array<Real, 5> sec_coeffs[6];
    Real sec_betas[6];

    for (Index c : active_cells_) {
        const CellP4Data& pd = p4_data_[c];
        const Real uc = u[c];
        solve_stencil(pd.optimal_p4, uc, a_opt);

        const Index ns = pd.sectors_p2.size();
        Real* dst = &coeffs[c * kP4Coeffs];
        if (ns == 0) {
            for (int k = 0; k < 14; ++k) dst[k] = a_opt[k];
            continue;
        }

        constexpr Real kLambda0 = 0.85;
        const Real lambda_s = (1.0 - kLambda0) / static_cast<Real>(ns);
        const Real inv_lambda0 = 1.0 / kLambda0;

        for (Index s = 0; s < ns; ++s) {
            solve_stencil(pd.sectors_p2[s], uc, sec_coeffs[s].data());
            sec_betas[s] = quad_form_p2_from_s14(pd.smooth_mat, sec_coeffs[s].data());
        }

        // CWENO central candidate: p_0 = (1 / lambda_0) * (p_opt - sum_s lambda_s p_s)
        for (int k = 0; k < 5; ++k) {
            Real sec_sum = 0.0;
            for (Index s = 0; s < ns; ++s) sec_sum += sec_coeffs[s][k];
            a_0[k] = (a_opt[k] - lambda_s * sec_sum) * inv_lambda0;
        }
        for (int k = 5; k < 14; ++k) {
            a_0[k] = a_opt[k] * inv_lambda0;
        }

        const Real beta_0 = quad_form_p4(pd.smooth_mat, a_0);
        Real min_sec_beta = sec_betas[0];
        for (Index s = 1; s < ns; ++s) {
            min_sec_beta = std::min(min_sec_beta, sec_betas[s]);
        }
        const Real tau = std::abs(beta_0 - min_sec_beta);

        const Real h = 1.0 / cell_inv_h_[c];
        const Real eps = (weno_type_ == WENOWeightType::WENO_Z)
            ? std::max(1.0e-30, h * h * h * h)
            : 1.0e-8;

        auto raw_weight = [&](Real lambda, Real beta) -> Real {
            if (weno_type_ == WENOWeightType::WENO_Z) {
                const Real r = tau / (beta + eps);
                return lambda * (1.0 + r * r * r);
            }
            const Real d = beta + eps;
            return lambda / (d * d * d);
        };

        const Real w0 = raw_weight(kLambda0, beta_0);
        Real w_sum = w0;
        for (int k = 0; k < 14; ++k) dst[k] = w0 * a_0[k];
        for (Index s = 0; s < ns; ++s) {
            const Real ws = raw_weight(lambda_s, sec_betas[s]);
            w_sum += ws;
            for (int k = 0; k < 5; ++k) dst[k] += ws * sec_coeffs[s][k];
        }
        const Real inv_w = 1.0 / w_sum;
        for (int k = 0; k < 14; ++k) dst[k] *= inv_w;
    }
}

void UnstructuredFVSolver::compute_rhs(const std::vector<Real>& u,
                                       Real t,
                                       std::vector<Real>& dudt,
                                       Real* boundary_flux_out,
                                       Real* outlet_flux_out) const {
    const Index n_cells = mesh_.num_cells();
    if (u.size() != n_cells) {
        throw std::invalid_argument("UnstructuredFVSolver::compute_rhs state size mismatch");
    }
    dudt.assign(n_cells, 0.0);

    const bool use_mpi = (decomp_ != nullptr && decomp_->size > 1);
    const int my_rank = use_mpi ? decomp_->rank : 0;

    const std::vector<Real>* u_ptr = &u;
#ifdef FVM_USE_MPI
    if (use_mpi) {
        u_work_.resize(n_cells);
        for (Index c : active_cells_) {
            u_work_[c] = u[c];
        }
        u_sched_.exchange<Real>(
            decomp_->comm, 30,
            [&](Index c, Real* out) { out[0] = u_work_[c]; },
            [&](Index c, const Real* in) { u_work_[c] = in[0]; });
        u_ptr = &u_work_;
    }
#endif
    const std::vector<Real>& u_src = *u_ptr;

    const auto& faces = mesh_.faces();
    const auto& cells = mesh_.cells();
    const auto& areas = mesh_.cell_areas();
    const Index nq = static_cast<Index>(edge_quad_pts_);
    const bool use_poly = (poly_stride_ > 0);

    if (scheme_ == ReconstructionScheme::TVD) {
        compute_limited_gradients(u_src, poly_coeffs_);
    } else if (scheme_ == ReconstructionScheme::ENO) {
        if (eno_order_ == 2) {
            compute_eno2_polys(u_src, poly_coeffs_);
        } else {
            compute_p2_polys(u_src, false, poly_coeffs_);
        }
    } else if (scheme_ == ReconstructionScheme::WENO) {
        if (weno_order_ == 3) {
            compute_p2_polys(u_src, true, poly_coeffs_);
        } else {
            compute_p4_cweno_polys(u_src, poly_coeffs_);
        }
    }

#ifdef FVM_USE_MPI
    if (use_mpi && use_poly) {
        const Index stride = poly_stride_;
        poly_sched_.exchange_reals(
            decomp_->comm, 31, stride,
            [&](Index c, Real* out) {
                const Real* src = &poly_coeffs_[c * stride];
                for (Index k = 0; k < stride; ++k) out[k] = src[k];
            },
            [&](Index c, const Real* in) {
                Real* dst = &poly_coeffs_[c * stride];
                for (Index k = 0; k < stride; ++k) dst[k] = in[k];
            });
    }
#endif

    Real bnd_flux = 0.0;
    Real outlet_flux = 0.0;

    auto eval_nonlinear_flux = [&](Real x, Real y, const Vec2& n, Real uL, Real uR) -> Real {
        const Real fL = dot(law_.flux(x, y, uL), n);
        const Real fR = dot(law_.flux(x, y, uR), n);
        const Real alpha = law_.alpha_n(x, y, n, uL, uR);
        return flux::rusanov(fL, fR, uL, uR, alpha);
    };

    for (Index f : active_faces_) {
        const auto& face = faces[f];
        const Index lc = face.left_cell;
        const Real uL_avg = u_src[lc];
        const Index q_base = f * nq;

        if (face.right_cell >= 0) {
            const Index rc = static_cast<Index>(face.right_cell);
            const Real uR_avg = u_src[rc];
            Real flux_val = 0.0;

            if (law_.is_linear) {
                if (use_poly) {
                    const Vec2& xcL = cells[lc].centroid;
                    const Vec2& xcR = cells[rc].centroid;
                    const Real* aL = &poly_coeffs_[lc * poly_stride_];
                    const Real* aR = &poly_coeffs_[rc * poly_stride_];
                    for (Index qi = 0; qi < nq; ++qi) {
                        const FaceQuadPoint& fq = face_quads_[q_base + qi];
                        const Vec2 xq{fq.x, fq.y};
                        const Real u_upw = (fq.weighted_flux >= 0.0)
                            ? (uL_avg + eval_poly_offset(lc, aL, xq - xcL))
                            : (uR_avg + eval_poly_offset(rc, aR, xq - xcR));
                        flux_val += fq.weighted_flux * u_upw;
                    }
                } else {
                    const Real q = face_flux_rate_[f];
                    flux_val = (q >= 0.0) ? (q * uL_avg) : (q * uR_avg);
                }
            } else {
                if (use_poly) {
                    const Vec2& xcL = cells[lc].centroid;
                    const Vec2& xcR = cells[rc].centroid;
                    const Real* aL = &poly_coeffs_[lc * poly_stride_];
                    const Real* aR = &poly_coeffs_[rc * poly_stride_];
                    for (Index qi = 0; qi < nq; ++qi) {
                        const FaceQuadPoint& fq = face_quads_[q_base + qi];
                        const Vec2 xq{fq.x, fq.y};
                        const Real uL = uL_avg + eval_poly_offset(lc, aL, xq - xcL);
                        const Real uR = uR_avg + eval_poly_offset(rc, aR, xq - xcR);
                        flux_val += fq.weight_len *
                                    eval_nonlinear_flux(fq.x, fq.y, face.normal, uL, uR);
                    }
                } else {
                    flux_val = face.length * eval_nonlinear_flux(
                        face.midpoint.x, face.midpoint.y, face.normal, uL_avg, uR_avg);
                }
            }

            if (!use_mpi || decomp_->owner[lc] == my_rank) {
                dudt[lc] -= flux_val / areas[lc];
            }
            if (!use_mpi || decomp_->owner[rc] == my_rank) {
                dudt[rc] += flux_val / areas[rc];
            }
        } else {
            const UnstructuredBCType btype = bc_type_(face.boundary_tag);
            Real flux_val = 0.0;

            if (law_.is_linear) {
                const Real q = face_flux_rate_[f];
                if (use_poly) {
                    const Vec2& xcL = cells[lc].centroid;
                    const Real* aL = &poly_coeffs_[lc * poly_stride_];
                    for (Index qi = 0; qi < nq; ++qi) {
                        const FaceQuadPoint& fq = face_quads_[q_base + qi];
                        const Real uL = uL_avg + eval_poly_offset(lc, aL, Vec2{fq.x, fq.y} - xcL);
                        const Real u_upw = (fq.weighted_flux >= 0.0 || btype == UnstructuredBCType::Outflow)
                            ? uL
                            : bc_value_(fq.x, fq.y, t, face.boundary_tag);
                        flux_val += fq.weighted_flux * u_upw;
                    }
                } else if (q >= 0.0 || btype == UnstructuredBCType::Outflow) {
                    flux_val = q * uL_avg;
                } else {
                    for (Index qi = 0; qi < nq; ++qi) {
                        const FaceQuadPoint& fq = face_quads_[q_base + qi];
                        const Real ug = (fq.weighted_flux < 0.0)
                            ? bc_value_(fq.x, fq.y, t, face.boundary_tag)
                            : uL_avg;
                        flux_val += fq.weighted_flux * ug;
                    }
                }
                if (q >= 0.0 && (face.boundary_tag == 2 || q > 0.0)) {
                    outlet_flux += flux_val;
                }
            } else {
                if (use_poly) {
                    const Vec2& xcL = cells[lc].centroid;
                    const Real* aL = &poly_coeffs_[lc * poly_stride_];
                    for (Index qi = 0; qi < nq; ++qi) {
                        const FaceQuadPoint& fq = face_quads_[q_base + qi];
                        const Real uL = uL_avg + eval_poly_offset(lc, aL, Vec2{fq.x, fq.y} - xcL);
                        const Real uR = (btype == UnstructuredBCType::Outflow)
                            ? uL
                            : bc_value_(fq.x, fq.y, t, face.boundary_tag);
                        flux_val += fq.weight_len *
                                    eval_nonlinear_flux(fq.x, fq.y, face.normal, uL, uR);
                    }
                } else {
                    const Real uR = (btype == UnstructuredBCType::Outflow)
                        ? uL_avg
                        : bc_value_(face.midpoint.x, face.midpoint.y, t, face.boundary_tag);
                    flux_val = face.length * eval_nonlinear_flux(
                        face.midpoint.x, face.midpoint.y, face.normal, uL_avg, uR);
                }
                if (flux_val > 0.0) {
                    outlet_flux += flux_val;
                }
            }

            bnd_flux += flux_val;
            dudt[lc] -= flux_val / areas[lc];
        }
    }

    if (use_mpi) {
        bnd_flux = decomp_->allreduce_sum(bnd_flux);
        outlet_flux = decomp_->allreduce_sum(outlet_flux);
    }

    if (boundary_flux_out) *boundary_flux_out = bnd_flux;
    if (outlet_flux_out) *outlet_flux_out = outlet_flux;
}

UnstructuredRunSummary UnstructuredFVSolver::run(
    std::vector<Real>& u,
    const UnstructuredRunOptions& opts,
    ExactDiagFn exact_diag) const {
    const auto t_start = std::chrono::steady_clock::now();

    const bool use_mpi = (decomp_ != nullptr && decomp_->size > 1);
    const int my_rank = use_mpi ? decomp_->rank : 0;
    const auto& areas = mesh_.cell_areas();

    auto owned_stats = [&](const std::vector<Real>& field) -> FieldStats {
        if (!use_mpi) {
            return compute_field_stats(field, areas);
        }
        FieldStats st;
        st.min_val = std::numeric_limits<Real>::infinity();
        st.max_val = -std::numeric_limits<Real>::infinity();
        Real mass = 0.0;
        for (Index c : active_cells_) {
            st.min_val = std::min(st.min_val, field[c]);
            st.max_val = std::max(st.max_val, field[c]);
            mass += field[c] * areas[c];
        }
        st.min_val = decomp_->allreduce_min(st.min_val);
        st.max_val = decomp_->allreduce_max(st.max_val);
        st.total_mass = decomp_->allreduce_sum(mass);
        return st;
    };

    UnstructuredRunSummary summary;
    summary.initial_stats = owned_stats(u);
    summary.max_discrete_divergence = max_discrete_div_;

    const bool want_vtk = !opts.vtk_dir.empty();
    const std::string pvd_base_dir = opts.pvd_dir.empty() ? opts.vtk_dir : opts.pvd_dir;
    const std::string pvd_full_path = pvd_base_dir.empty()
        ? opts.pvd_name
        : (pvd_base_dir + "/" + opts.pvd_name);
    const std::string snap_prefix =
        opts.snapshot_prefix.empty() ? std::string("step") : opts.snapshot_prefix;
    io::PvdWriter pvd(pvd_full_path);
    Index snap_idx = 0;

    std::vector<Real> u_exact, u_err, u_snap;
    auto write_snapshot = [&](Real t_now) {
        if (!want_vtk) return;
        std::ostringstream fname;
        fname << snap_prefix << '_' << std::setw(4) << std::setfill('0') << snap_idx++ << ".vtu";
        const std::string full_path = opts.vtk_dir + "/" + fname.str();
        std::string rel_file = fname.str();
        if (!opts.pvd_dir.empty()) {
            rel_file = std::filesystem::path(full_path)
                           .lexically_relative(std::filesystem::path(pvd_base_dir))
                           .generic_string();
            if (rel_file.empty()) rel_file = fname.str();
        }
        const std::vector<Real>* u_out_ptr = &u;
        if (use_mpi) {
            u_snap = u;
            decomp_->allgather_owned(u_snap);
            u_out_ptr = &u_snap;
        }
        if (my_rank == 0) {
            std::vector<io::UnstructuredVectorField> vecs;
            if (!cell_velocity_.empty()) {
                vecs.push_back({"velocity", &cell_velocity_});
            }
            if (exact_diag) {
                exact_diag(t_now, mesh_, *u_out_ptr, u_exact, u_err);
                io::write_vtu(full_path, mesh_,
                              {{"u", u_out_ptr}, {"u_exact", &u_exact}, {"error", &u_err}},
                              vecs);
            } else {
                io::write_vtu(full_path, mesh_, {{"u", u_out_ptr}}, vecs);
            }
            pvd.add_step(t_now, rel_file);
        }
    };

    Real t = 0.0;
    Real next_output_t = (opts.output_interval > 0.0) ? opts.output_interval : opts.t_end + 1.0;
    write_snapshot(t);

    summary.dt_used = compute_dt(u, opts.cfl);

    const std::vector<Real> stage_weights = time::rk_stage_weights(opts.rk_method);
    Index stage_idx = 0;
    Real step_bnd_flux = 0.0;
    Real step_outlet_flux = 0.0;

    time::RKStepper<std::vector<Real>> stepper(opts.rk_method);
    auto rhs_fn = [&](const std::vector<Real>& state, Real stage_t, std::vector<Real>& dudt) {
        Real bnd_flux = 0.0;
        Real out_flux = 0.0;
        this->compute_rhs(state, stage_t, dudt, &bnd_flux, &out_flux);
        const Real w = stage_weights.at(stage_idx++);
        step_bnd_flux += w * bnd_flux;
        step_outlet_flux += w * out_flux;
    };

    auto compute_mass = [&](const std::vector<Real>& field) {
        Real m = 0.0;
        for (Index c : active_cells_) {
            m += areas[c] * field[c];
        }
        return use_mpi ? decomp_->allreduce_sum(m) : m;
    };
    Real mass_prev = summary.initial_stats.total_mass;

    while (t < opts.t_end - 1.0e-13) {
        Real dt = compute_dt(u, opts.cfl);
        if (t + dt > opts.t_end) {
            dt = opts.t_end - t;
        }
        stage_idx = 0;
        step_bnd_flux = 0.0;
        step_outlet_flux = 0.0;
        stepper.step(u, t, dt, rhs_fn);
        t += dt;
        summary.steps += 1;

        const Real mass_now = compute_mass(u);
        const Real step_res = std::abs((mass_now - mass_prev) + dt * step_bnd_flux);
        summary.max_conservation_residual = std::max(summary.max_conservation_residual, step_res);
        summary.net_boundary_outflow += dt * step_bnd_flux;
        summary.outlet_outflow_mass += dt * step_outlet_flux;
        mass_prev = mass_now;

        if (opts.output_interval > 0.0 && t >= next_output_t - 1.0e-12 && t < opts.t_end - 1.0e-12) {
            write_snapshot(t);
            while (next_output_t <= t + 1.0e-12) {
                next_output_t += opts.output_interval;
            }
        }
    }

    if (snap_idx == 1 || opts.output_interval > 0.0) {
        write_snapshot(t);
    }
    if (want_vtk && my_rank == 0) {
        pvd.save();
    }

    if (use_mpi) {
        decomp_->allgather_owned(u);
    }

    const auto t_stop = std::chrono::steady_clock::now();
    summary.final_time = t;
    summary.runtime_sec = std::chrono::duration<Real>(t_stop - t_start).count();
    summary.final_stats = owned_stats(u);
    summary.cumulative_conservation_residual = std::abs(
        (summary.final_stats.total_mass - summary.initial_stats.total_mass) +
        summary.net_boundary_outflow);
    return summary;
}

}  // namespace fvm::solvers
