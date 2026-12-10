#include "fvm/mesh/mesh_generator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace fvm {

namespace {

/// Signed triangle shape quality in (-inf, 1]: equals 4*sqrt(3)*Area / sum(l_e^2) for CCW
/// triangles, 0 for degenerate triangles, and < 0 for inverted (CW) triangles.
Real signed_tri_quality(const Vec2& p0, const Vec2& p1, const Vec2& p2) {
    const Real twice_area = orient2d(p0, p1, p2);
    const Real denom = (p1 - p0).norm2() + (p2 - p1).norm2() + (p0 - p2).norm2();
    if (denom <= 1.0e-30) {
        return -1.0;
    }
    return 2.0 * std::sqrt(3.0) * twice_area / denom;
}

/// Checks whether every quad in an (nx+1)x(ny+1) lattice admits at least one valid CCW diagonal.
bool quad_grid_is_valid(const std::vector<Vec2>& vertices, Index nx, Index ny) {
    auto vid = [nx](Index i, Index j) -> Index { return j * (nx + 1) + i; };
    for (Index j = 0; j < ny; ++j) {
        for (Index i = 0; i < nx; ++i) {
            const Vec2& p00 = vertices[vid(i, j)];
            const Vec2& p10 = vertices[vid(i + 1, j)];
            const Vec2& p11 = vertices[vid(i + 1, j + 1)];
            const Vec2& p01 = vertices[vid(i, j + 1)];
            const Real qf = std::min(signed_tri_quality(p00, p10, p11),
                                     signed_tri_quality(p00, p11, p01));
            const Real qb = std::min(signed_tri_quality(p00, p10, p01),
                                     signed_tri_quality(p10, p11, p01));
            if (std::max(qf, qb) <= 1.0e-12) {
                return false;
            }
        }
    }
    return true;
}

/// Splits an (nx+1)x(ny+1) quad vertex lattice into valid CCW triangles using reflex-safe
/// diagonal selection. When `prefer_best_quality` is false, picks a random diagonal on healthy
/// convex quads; when true, picks the higher-quality diagonal in each quad.
std::vector<std::vector<Index>> split_quad_grid_to_tris(
    const std::vector<Vec2>& vertices,
    Index nx, Index ny,
    bool prefer_best_quality,
    Real min_q_floor,
    std::mt19937& rng) {
    auto vid = [nx](Index i, Index j) -> Index { return j * (nx + 1) + i; };
    std::vector<std::vector<Index>> cells;
    cells.reserve(2 * nx * ny);

    for (Index j = 0; j < ny; ++j) {
        for (Index i = 0; i < nx; ++i) {
            const Index v00 = vid(i, j);
            const Index v10 = vid(i + 1, j);
            const Index v11 = vid(i + 1, j + 1);
            const Index v01 = vid(i, j + 1);

            const Vec2& p00 = vertices[v00];
            const Vec2& p10 = vertices[v10];
            const Vec2& p11 = vertices[v11];
            const Vec2& p01 = vertices[v01];

            const Real qf = std::min(signed_tri_quality(p00, p10, p11),
                                     signed_tri_quality(p00, p11, p01));
            const Real qb = std::min(signed_tri_quality(p00, p10, p01),
                                     signed_tri_quality(p10, p11, p01));

            if (std::max(qf, qb) <= 1.0e-12) {
                throw std::runtime_error(
                    "split_quad_grid_to_tris: folded or degenerate quadrilateral encountered");
            }

            bool use_forward = true;
            if (qf <= 0.0 || qb <= 0.0) {
                use_forward = (qf >= qb);
            } else if (qf < min_q_floor || qb < min_q_floor) {
                use_forward = (qf >= qb);
            } else if (prefer_best_quality) {
                use_forward = (qf >= qb);
            } else {
                use_forward = ((rng() & 1U) == 0U);
            }

            if (use_forward) {
                cells.push_back({v00, v10, v11});
                cells.push_back({v00, v11, v01});
            } else {
                cells.push_back({v00, v10, v01});
                cells.push_back({v10, v11, v01});
            }
        }
    }
    return cells;
}

}  // namespace

UnstructuredMesh2D generate_unstructured_tri_mesh(
    Real xmin, Real xmax, Real ymin, Real ymax,
    Index nx, Index ny,
    Real jitter,
    int smoothing_iters,
    unsigned int seed,
    bool jitter_boundary,
    Real min_quality_floor) {
    if (xmax <= xmin || ymax <= ymin || nx < 2 || ny < 2) {
        throw std::invalid_argument(
            "generate_unstructured_tri_mesh: invalid dimensions (need nx,ny >= 2)");
    }

    const Real dx = (xmax - xmin) / static_cast<Real>(nx);
    const Real dy = (ymax - ymin) / static_cast<Real>(ny);
    const Real tol = 1.0e-10 * std::min(dx, dy);
    const Real alpha = std::clamp(jitter, 0.0, 0.46);
    const Real alpha_b = std::min(alpha, 0.40);
    const Real q_floor = std::clamp(min_quality_floor, 0.0, 0.85);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);

    std::vector<Vec2> vertices;
    vertices.reserve((nx + 1) * (ny + 1));

    for (Index j = 0; j <= ny; ++j) {
        const bool on_y_bnd = (j == 0 || j == ny);
        const Real y0 = (j == ny) ? ymax : (ymin + static_cast<Real>(j) * dy);
        for (Index i = 0; i <= nx; ++i) {
            const bool on_x_bnd = (i == 0 || i == nx);
            const Real x0 = (i == nx) ? xmax : (xmin + static_cast<Real>(i) * dx);

            Real x = x0;
            Real y = y0;
            if (!on_x_bnd && !on_y_bnd) {
                x += alpha * dx * dist(rng);
                y += alpha * dy * dist(rng);
            } else if (jitter_boundary && !(on_x_bnd && on_y_bnd)) {
                if (on_y_bnd) {
                    x += alpha_b * dx * dist(rng);
                } else {
                    y += alpha_b * dy * dist(rng);
                }
            }
            vertices.push_back({x, y});
        }
    }

    const bool use_lloyd = (smoothing_iters > 0);
    auto cells = split_quad_grid_to_tris(vertices, nx, ny, use_lloyd, q_floor, rng);

    // Optional area-weighted centroid (Lloyd) relaxation of interior vertices
    auto vid = [nx](Index i, Index j) -> Index { return j * (nx + 1) + i; };
    for (int iter = 0; iter < smoothing_iters; ++iter) {
        std::vector<Vec2> accum(vertices.size(), {0.0, 0.0});
        std::vector<Real> weight_sum(vertices.size(), 0.0);

        for (const auto& t : cells) {
            const Vec2& p0 = vertices[t[0]];
            const Vec2& p1 = vertices[t[1]];
            const Vec2& p2 = vertices[t[2]];
            const Real area = 0.5 * std::abs(orient2d(p0, p1, p2));
            const Vec2 tc = (p0 + p1 + p2) / 3.0;
            for (int k = 0; k < 3; ++k) {
                accum[t[k]] += area * tc;
                weight_sum[t[k]] += area;
            }
        }

        std::vector<Vec2> candidate = vertices;
        for (Index j = 1; j < ny; ++j) {
            for (Index i = 1; i < nx; ++i) {
                const Index pid = vid(i, j);
                if (weight_sum[pid] > 0.0) {
                    candidate[pid] = accum[pid] / weight_sum[pid];
                }
            }
        }

        // Backtrack step if simultaneous relaxation would ever fold a quad
        if (!quad_grid_is_valid(candidate, nx, ny)) {
            Real omega = 0.5;
            bool accepted = false;
            for (int bt = 0; bt < 8; ++bt, omega *= 0.5) {
                std::vector<Vec2> damped = vertices;
                for (Index j = 1; j < ny; ++j) {
                    for (Index i = 1; i < nx; ++i) {
                        const Index pid = vid(i, j);
                        damped[pid] = (1.0 - omega) * vertices[pid] + omega * candidate[pid];
                    }
                }
                if (quad_grid_is_valid(damped, nx, ny)) {
                    vertices = std::move(damped);
                    accepted = true;
                    break;
                }
            }
            if (!accepted) {
                break;
            }
        } else {
            vertices = std::move(candidate);
        }

        cells = split_quad_grid_to_tris(vertices, nx, ny, true, q_floor, rng);
    }

    return UnstructuredMesh2D::build(
        std::move(vertices), std::move(cells),
        [&](const Vec2& mid) { return rectangle_boundary_tag(mid, xmin, xmax, ymin, ymax, tol); });
}

UnstructuredMesh2D load_gmsh_v2(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("load_gmsh_v2: failed to open " + path);
    }

    std::vector<Vec2> vertices;
    std::unordered_map<Index, Index> node_id_to_idx;
    std::vector<std::vector<Index>> cells;
    std::unordered_map<std::uint64_t, int> bnd_edge_tags;

    auto pack_edge = [](Index v0, Index v1) -> std::uint64_t {
        const std::uint64_t a = static_cast<std::uint64_t>(std::min(v0, v1));
        const std::uint64_t b = static_cast<std::uint64_t>(std::max(v0, v1));
        return (a << 32) | b;
    };

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line == "$Nodes") {
            Index n_nodes = 0;
            in >> n_nodes;
            vertices.reserve(n_nodes);
            for (Index i = 0; i < n_nodes; ++i) {
                Index id = 0;
                Real x = 0.0, y = 0.0, z = 0.0;
                in >> id >> x >> y >> z;
                node_id_to_idx[id] = vertices.size();
                vertices.push_back({x, y});
            }
        } else if (line == "$Elements") {
            Index n_elems = 0;
            in >> n_elems;
            for (Index i = 0; i < n_elems; ++i) {
                Index eid = 0;
                int etype = 0;
                int ntags = 0;
                in >> eid >> etype >> ntags;
                std::vector<int> tags(static_cast<Index>(ntags), 0);
                for (int t = 0; t < ntags; ++t) {
                    in >> tags[static_cast<Index>(t)];
                }
                const int phys_tag = (ntags >= 1 && tags[0] != 0) ? tags[0] : 1;

                if (etype == 1) {
                    Index n0 = 0, n1 = 0;
                    in >> n0 >> n1;
                    bnd_edge_tags[pack_edge(node_id_to_idx.at(n0), node_id_to_idx.at(n1))] = phys_tag;
                } else if (etype == 2) {
                    Index n0 = 0, n1 = 0, n2 = 0;
                    in >> n0 >> n1 >> n2;
                    cells.push_back({node_id_to_idx.at(n0), node_id_to_idx.at(n1), node_id_to_idx.at(n2)});
                } else if (etype == 3) {
                    Index n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                    in >> n0 >> n1 >> n2 >> n3;
                    cells.push_back({
                        node_id_to_idx.at(n0), node_id_to_idx.at(n1),
                        node_id_to_idx.at(n2), node_id_to_idx.at(n3)
                    });
                } else {
                    std::string rest;
                    std::getline(in, rest);
                }
            }
        }
    }

    auto edge_tag_fn = [&bnd_edge_tags, &pack_edge](Index v0, Index v1, const Vec2&) -> int {
        const auto it = bnd_edge_tags.find(pack_edge(v0, v1));
        return (it != bnd_edge_tags.end()) ? it->second : 1;
    };

    return UnstructuredMesh2D::build_with_edge_tags(
        std::move(vertices), std::move(cells), edge_tag_fn);
}

}  // namespace fvm
