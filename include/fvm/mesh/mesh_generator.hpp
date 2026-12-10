#pragma once

#include "fvm/core/types.hpp"
#include "fvm/mesh/unstructured_mesh.hpp"

#include <string>

namespace fvm {

/// Boundary tags automatically assigned on rectangular domains [xmin, xmax] x [ymin, ymax]:
///   1 = Left (x = xmin), 2 = Right (x = xmax), 3 = Bottom (y = ymin), 4 = Top (y = ymax).
inline int rectangle_boundary_tag(const Vec2& p,
                                  Real xmin, Real xmax,
                                  Real ymin, Real ymax,
                                  Real tol = 1.0e-10) {
    if (std::abs(p.x - xmin) <= tol) return 1;
    if (std::abs(p.x - xmax) <= tol) return 2;
    if (std::abs(p.y - ymin) <= tol) return 3;
    if (std::abs(p.y - ymax) <= tol) return 4;
    return 0;
}

/// Generates an unstructured triangular mesh on [xmin, xmax] x [ymin, ymax] by perturbing
/// interior vertices of an nx x ny Cartesian grid by up to +/- jitter * (dx, dy)
/// (clamped to 0.46 < 0.5 for guaranteed non-crossing quads) and splitting each quad with
/// reflex-safe diagonal selection.
/// - `smoothing_iters == 0` (Lloyd off): random valid diagonal per quad -> genuinely irregular,
///   non-periodic triangles with localized skewed/obtuse elements above `min_quality_floor`.
/// - `smoothing_iters > 0` (Lloyd on): applies area-weighted centroid (Lloyd) relaxation to
///   interior vertices and best-quality quad splitting -> smooth, nearly structured triangulation.
UnstructuredMesh2D generate_unstructured_tri_mesh(
    Real xmin, Real xmax, Real ymin, Real ymax,
    Index nx, Index ny,
    Real jitter = 0.40,
    int smoothing_iters = 0,
    unsigned int seed = 42,
    bool jitter_boundary = false,
    Real min_quality_floor = 0.18);

/// Reads a 2D ASCII Gmsh .msh (format v2.2) mesh file (triangles and/or quads).
UnstructuredMesh2D load_gmsh_v2(const std::string& path);

}  // namespace fvm
