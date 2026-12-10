# 2D Structured & Unstructured Finite Volume Method (FVM) Solver Suite

A self-contained C++20 library and benchmark suite for **2D scalar conservation laws** on both **structured Cartesian grids** and **unstructured polygonal/triangular meshes**. With zero external PDE dependencies in the serial build, it compares **six finite-volume reconstruction schemes**—**1st-Order monotone**, **2nd-Order TVD (MUSCL / Barth–Jespersen / Venkatakrishnan)**, **2nd-Order ENO (`ENO2`)**, **3rd-Order ENO (`ENO3`)**, **3rd-Order WENO (`WENO3`)**, and **5th-Order WENO (`WENO5` / $P^4$ `CWENO5`)**—with optional OpenMPI domain decomposition and native ParaView XML (`.vti` / `.vtu` / `.pvd`) output.

---

## Features

- **Six Structured Reconstruction Schemes (`StructuredFVSolver`):**
  - `1st-Order`: piecewise-constant upwind / Rusanov (`nghost = 1`)
  - `TVD`: piecewise-linear MUSCL (`minmod`, `mc`, `vanleer`, `superbee`, `nghost = 2`)
  - `ENO2`: 2nd-order adaptive slope reconstruction with 1-point face flux (`nghost = 2`)
  - `ENO3`: 3rd-order Newton divided-difference reconstruction with 2-point Gauss face quadrature (`nghost = 3`)
  - `WENO3`: 3rd-order `WENO-Z` / `WENO-JS` reconstruction (`r = 2`, critical-point scale $\varepsilon = \Delta x^2$ for `WENO-Z`) with 2-point Gauss face quadrature (`nghost = 2`)
  - `WENO5`: 5th-order `WENO-Z` / `WENO-JS` reconstruction (`r = 3`, $\varepsilon = \Delta x^4$ for `WENO-Z`) with 3-point Gauss face quadrature and Shi–Hu–Shu negative-weight splitting (`nghost = 3`)
- **Six Unstructured Reconstruction Schemes (`UnstructuredFVSolver`):**
  - General 2D scalar conservation law engine $\partial_t u + \nabla\cdot\mathbf{f}(x,y,u) = 0$ supporting both linear passive advection (exact linear upwind + divergence diagnostics) and nonlinear fluxes (Rusanov/LLF) on arbitrary triangles and polygons
  - `1st-Order` ($P^0$), `TVD` ($P^1$ weighted least-squares QR with Barth–Jespersen or Venkatakrishnan vertex limiters), `ENO2` ($P^1$ adaptive central/pair selection), `ENO3` ($P^2$ adaptive central + 6 directional $60^\circ$ sectors), `WENO3` ($P^2$ 3rd-order `WENO-Z`/`WENO-JS`), and `WENO5` (5th-order $P^4$ `CWENO5-Z`/`CWENO5-JS` combining a column-equilibrated central $P^4$ polynomial with well-conditioned directional $P^2$ sectors and exact degree-6 oscillation matrices)
- **Unified 5th-Order Time Integration (`RKStepper`):**
  - All four benchmark drivers default to **Butcher's (1964) 6-stage 5th-order `RK5`** across all six schemes (nonnegative Boole weights $b = (\frac{7}{90}, 0, \frac{32}{90}, \frac{12}{90}, \frac{32}{90}, \frac{7}{90})$, imaginary-axis stable $|y| \le 0.852$, $\mathrm{CFL}_{\max} = 1.816$ for 5th-order upwind) so no spatial scheme is temporally order-limited; `Euler`, `SSP-RK2`, `SSP-RK3`, and `RK4` remain selectable via `--rk` (and the fine KPP entropy references use strictly monotone Forward Euler + 1st-order Rusanov)
- **Self-Contained Numerics, Meshing & Geometry:**
  - Perturbed-grid triangular mesh generation with reflex-safe diagonal splitting and toggleable area-weighted centroid (Lloyd) smoothing, uniform 1-to-4 refinement, and Gmsh v2.2 `.msh` loader (`include/fvm/mesh/mesh_generator.hpp`)
  - Exact geometric cell-average initialization via polygon half-plane/box clipping, closed-form disk–rectangle overlap, and closed-form Green's-theorem disk–polygon overlap (`include/fvm/mesh/geometry_exact.hpp`)
  - 1D Gauss–Legendre quadrature ($n \in \{1,\dots,5\}$) and symmetric positive-weight 2D triangle quadrature up to degree 8 (1, 3, 7, 12, and 16-point Dunavant rules, `include/fvm/numerics/quadrature.hpp`)
  - Householder QR least-squares engine with allocation-free in-place solves (`include/fvm/linalg/dense.hpp`)
  - Butcher-weight-aware discrete conservation residual $R_M^n$ monitored per time step (`include/fvm/numerics/time_integrator.hpp`)
- **Optional OpenMPI Parallelism:** Compile-time MPI support (`USE_MPI=1` / `-DFVM_USE_MPI=ON`) with 2D Cartesian sequential X-then-Y halo exchanges (`CartDecomp2D`) and unstructured centroid-sorted strip partitions with precomputed sparse nonblocking halo schedules (`UnstructuredDecomp`, `UnstructuredCommSchedule`), matching serial solutions to roundoff precision (`< 1e-14`) across both structured and unstructured linear/nonlinear solvers.
- **ParaView & CSV Output:** Native `.vti`, `.vtu`, and `.pvd` time series alongside CSV convergence tables and 1D profile slices.

---

## Requirements & Building

### Prerequisites
- C++20 compiler (`clang++` or `g++`)
- GNU `make` or `cmake` ($\ge 3.16$)
- **Optional:** MPI (`mpicxx` and `mpiexec`, e.g. OpenMPI) for distributed execution; [ParaView](https://www.paraview.org/) for visualizing `.pvd`/`.vti` outputs

### Build with `make`

```bash
# Serial build and unit/verification tests
make all
make test

# OpenMPI build into build_mpi/ and 4-rank tests (override rank count with NP=<n>)
make USE_MPI=1 all
make USE_MPI=1 test
```

### Build with `cmake`

```bash
# Serial
cmake -B build
cmake --build build
ctest --test-dir build --output-on-failure

# With MPI enabled
cmake -B build_mpi -DFVM_USE_MPI=ON
cmake --build build_mpi
mpiexec -n 4 ./build_mpi/test_core
mpiexec -n 4 ./build_mpi/test_solvers
```

---

## Solver Overview

| Scheme | Structured Reconstruction | Unstructured Reconstruction | Face Quadrature | Default Time Int. |
|---|---|---|---|---|
| `1st-Order` | Piecewise constant (`nghost=1`) | $P^0$ piecewise constant | 1-pt midpoint | `RK5` (6-stage, $O(\Delta t^5)$) |
| `TVD` | Limited linear MUSCL (`MC`/`Minmod`/`VanLeer`/`Superbee`, `nghost=2`) | $P^1$ weighted LS + Barth–Jespersen / Venkatakrishnan | 1-pt / 3-pt Gauss | `RK5` (6-stage, $O(\Delta t^5)$) |
| `ENO2` | 2-cell adaptive linear slope (`nghost=2`) | $P^1$ adaptive central / 2-cell pairs | 1-pt / 3-pt Gauss | `RK5` (6-stage, $O(\Delta t^5)$) |
| `ENO3` | 3-cell Newton divided-difference quadratic (`nghost=3`) | $P^2$ adaptive central + 6 directional sectors | 2-pt / 3-pt Gauss | `RK5` (6-stage, $O(\Delta t^5)$) |
| `WENO3` | 3rd-order `WENO-Z`/`JS` ($r=2$, $\varepsilon_{\text{Z}}=\Delta x^2$, `nghost=2`) | $P^2$ 3rd-order `WENO-Z`/`JS` (central + 6 sectors) | 2-pt / 3-pt Gauss | `RK5` (6-stage, $O(\Delta t^5)$) |
| `WENO5` | 5th-order `WENO-Z`/`JS` ($r=3$, Shi–Hu–Shu splitting, `nghost=3`) | $P^4$ 5th-order `CWENO5-Z`/`JS` ($P^4$ central + $P^2$ sectors) | 3-pt Gauss | `RK5` (6-stage, $O(\Delta t^5)$) |

Smooth formal convergence orders (including 5th-order `RK5`, 5th-order structured `WENO5-Z`, and 5th-order unstructured $P^4$ `CWENO5-Z` at $\mathrm{EOC}_{L^1}=5.01$, $\mathrm{EOC}_{L^\infty}=5.04$) and 4-rank MPI pointwise equivalence are verified in [tests/test_solvers.cpp](tests/test_solvers.cpp).

---

## Benchmark Problems

Each of the four benchmark executables runs **all 6 structured schemes first**, followed by **all 6 unstructured schemes** (`--solver structured|unstructured|all`).

### 1. Diagonal Band Transport (`problem1`, `diag_transport`)
- **Equation & Domain:** $u_t + u_x + u_y = 0$ on $(0,1)^2$, $T = 1.0$, $\mathrm{CFL} = 0.45$, unified `RK5`.
- **Setup:** Stationary $45^\circ$ contact band $u_0(x,y) = \mathbf{1}_{\{|y-x| < 0.2\}}$ initialized via exact cell-area intersection (`intersection_area_diagonal_band`), exact inflow BCs on $x=0, y=0$, and outflow on $x=1, y=1$.
  - **Structured:** $N \in \{40, 80, 160, 320\}$, `TVD-mc`.
  - **Unstructured:** Bowyer–Watson Delaunay (`base 15x15`, `refs=0..3` $\to$ `450..28,800` triangles, aligning boundary vertices exactly with $w = 0.2$), `TVD-bj`.
- **What it tests:** Cross-wind numerical diffusion on non-grid-aligned discontinuities. At $320^2$ structured, `WENO5-z` narrows the 10–90% front width to `0.01187` (vs. `0.09073` for `1st-Order`), while compressive `TVD-mc` (`0.01701`) remains strictly within $[0, 1]$ (`max_RM <= 1.87e-14`).

<details>
<summary>Structured 4-rank MPI convergence metrics on 40² → 320² (unified RK5)</summary>

| Scheme | $L^1$ ($320^2$) | `EOC_1` | $L^2$ ($320^2$) | $d_{10\text{--}90}(x+y=1)$ | Bounds $[u_{\min}, u_{\max}]$ | Time (s) |
|---|---:|---:|---:|---:|---|---:|
| `1st-Order` | `5.78e-02` | `0.47` | `1.28e-01` | `0.09073` | `[8.6e-78, 1]` | `4.153` |
| `TVD-mc` | `8.38e-03` | `0.68` | `4.69e-02` | `0.01701` | `[0, 1]` | `4.636` |
| `ENO2` | `1.80e-02` | `0.60` | `6.62e-02` | `0.03115` | `[2.0e-133, 1]` | `3.554` |
| `ENO3` | `1.06e-02` | `0.67` | `4.91e-02` | `0.01997` | `[1.1e-170, 1]` | `8.216` |
| `WENO3-z` | `1.12e-02` | `0.72` | `5.13e-02` | `0.02074` | `[-2.27e-03, 1.0026]` | `8.215` |
| `WENO5-z` | `5.34e-03` | `0.78` | `3.27e-02` | `0.01187` | `[-1.48e-06, 1]` | `18.488` |

</details>

### 2. Tube Transport (`problem2`, `tube_transport`)
- **Equation & Domain:** $u_t + u_x = 0$ on $(0,4)\times(0,1)$, $T = 2.0$, $\mathrm{CFL} = 0.45$, unified `RK5`.
- **Setup:** Exact box–cell averages of $S_0 = [0.5, 1.0]\times[0.25, 0.75]$ translating to $[2.5, 3.0]\times[0.25, 0.75]$.
  - **Structured:** `ny ∈ {16, 32, 64, 128}` with `nx = 4*ny` (`64x16` $\to$ `512x128`), `TVD-mc` (zero cross-stream leakage control since $a_y = 0$).
  - **Unstructured:** `nested` ($q_{\min}=0.8154$) or `irregular` ($q_{\min}=0.5656$) Delaunay hierarchies (`base 22x6`, `refs=0..3` $\to$ `264..16,896` triangles), `TVD-bj`.
- **What it tests:** Streamwise dissipation vs. cross-stream leakage induced by oblique triangle edges. On unstructured triangles (`16,896` cells), `WENO5-z` delivers the lowest $L^1$ error (`2.48e-02` nested, `3.48e-02` irregular with $\mathrm{EOC}_1 = 0.81$).

<details>
<summary>Unstructured 4-rank MPI tube metrics at ref=3 (16,896 triangles, unified RK5)</summary>

| Scheme | Tube `nested` $L^1$ | Tube `irregular` $L^1$ (`EOC_1`) | Tube `irr` Bounds |
|---|---:|---:|---|
| `1st-Order` | `1.22e-01` | `1.59e-01` (`0.44`) | `[0, 0.8974]` |
| `TVD-bj` | `3.38e-02` | `4.62e-02` (`0.72`) | `[-5.8e-12, 1]` |
| `ENO2` | `3.74e-02` | `6.17e-02` (`0.69`) | `[-1.8e-08, 0.9999]` |
| `ENO3` | `3.12e-02` | `4.20e-02` (`0.75`) | `[-1.5e-08, 1.00004]` |
| `WENO3-z` | `3.02e-02` | `4.15e-02` (`0.76`) | `[-4.2e-04, 1.0006]` |
| `WENO5-z` | `2.48e-02` | `3.48e-02` (`0.81`) | `[-3.1e-05, 1.00001]` |

</details>

### 3. Kurganov–Petrova–Popov (KPP) Rotating Wave (`problem3`, `kpp`)
- **Equation & Domain:** Nonconvex scalar conservation law $u_t + (\sin u)_x + (\cos u)_y = 0$ on $(-2.5, 2.5)^2$, $T = 1.0$, $\mathrm{CFL} = 0.45$, global Rusanov flux ($\alpha = 1$), unified `RK5`.
- **Setup:** $u_0 = \frac{7\pi}{2}$ inside $\{x^2+y^2 \le 1\}$ (exact disk–cell fractions), $u_0 = \frac{\pi}{4}$ outside and on all boundaries.
  - **Structured:** $N \in \{100, 200, 400, 800\}$ vs. $1600^2$ strictly monotone 1st-order Euler reference, `TVD-minmod`.
  - **Unstructured:** `base 20x20`, `refs=1,2,3` (`3,200..51,200` triangles) vs. `ref=4` (`204,800`-triangle monotone Euler reference via exact 1-to-4 restriction), `TVD-bj`.
- **What it tests:** Nonconvex composite-wave entropy stability. Both structured (`WENO5-z` $1.262$) and unstructured (`TVD-bj` $3.556$, `ENO3` $2.887$, `WENO3-z` $2.677$, `WENO5-z` $2.862$) expose Lax-admissible yet Oleinik/Kružkov-inadmissible direct-shock locking on the upper-left arc.

<details>
<summary>4-rank MPI KPP L¹ discrepancy vs. fine monotone references (unified RK5)</summary>

| Scheme | Struct $400^2$ | Struct $800^2$ | Struct Bounds ($800^2$) | Unstruct `51,200` | Unstruct Bounds |
|---|---:|---:|---|---:|---|
| `1st-Order` | `1.16` | `0.452` | `[0.785398, 10.9956]` | `0.984` | `[0.7854, 10.9954]` |
| `TVD` (`minmod`/`bj`) | `0.245` | `0.281` | `[0.785398, 10.9956]` | `3.556` | `[0.7854, 10.9956]` |
| `ENO2` | `0.245` | `0.281` | `[0.785398, 10.9956]` | `1.391` | `[0.7279, 11.0000]` |
| `ENO3` | `0.553` | `0.534` | `[0.785398, 10.9956]` | `2.887` | `[0.5138, 11.4574]` |
| `WENO3-z` | `0.580` | `0.555` | `[0.782403, 10.9982]` | `2.677` | `[0.5405, 11.3350]` |
| `WENO5-z` | `1.30` | `1.262` | `[0.785394, 10.9956]` | `2.862` | `[0.7441, 11.1242]` |

</details>

### 4. Smooth Solid-Body Rotation of a Modulated Wave Packet (`problem4`, `smooth_rotation`)
- **Equation & Domain:** $u_t + \partial_x(-2\pi(y - 0.5)u) + \partial_y(2\pi(x - 0.5)u) = 0$ on $(0,1)^2$, $T = 1.0$ (one full $360^\circ$ revolution), $\mathrm{CFL} = 0.45$, unified `RK5`.
- **Setup:** Off-center Gaussian-modulated cosine packet $u_0(x,y) = \exp\!\bigl(-((x-0.5)^2 + (y-0.7)^2)/(2\sigma^2)\bigr)\cos(k(x-0.5))$ with $\sigma = 0.06$, $k = 6\pi$.
  - **Structured:** $N \in \{40, 80, 160, 320\}$, 5-pt Gauss cell averages, `DirichletCellAvg` BCs, `TVD-mc`.
  - **Unstructured:** `base 14x14`, `refs=0..3` (`392, 1568, 6272, 25088` triangles), degree-8 triangle cell averages, `TVD-vk`.
- **What it tests:** Genuine smooth high-order accuracy, peak-amplitude retention across multiple extrema, and equal-integrator work–precision efficiency. Both structured `WENO5-z` (`2.58e-07` at $320^2$, $\mathrm{EOC}_1 = 5.88$) and unstructured $P^4$ `WENO5-z` (`1.32e-05` at `25,088` triangles, $\mathrm{EOC}_1 = 5.09$, $\mathrm{EOC}_\infty = 4.95$) achieve full 5th-order accuracy.

<details>
<summary>4-rank MPI smooth rotation convergence metrics (unified RK5)</summary>

| Scheme | Struct $L^1$ ($320^2$) | Struct `EOC_1` | Struct $R_{\text{peak}}$ | Unstruct $L^1$ (`25,088`) | Unstruct `EOC_1` | Unstruct $R_{\text{peak}}$ |
|---|---:|---:|---:|---:|---:|---:|
| `1st-Order` | `9.82e-03` | `0.45` | `0.4456` | `1.23e-02` | `0.37` | `0.3406` |
| `TVD` (`mc`/`vk`) | `3.30e-04` | `1.76` | `0.9730` | `1.57e-03` | `1.77` | `0.8409` |
| `ENO2` | `9.33e-04` | `1.70` | `0.8730` | `1.70e-03` | `1.84` | `0.7716` |
| `ENO3` | `6.09e-05` | `2.51` | `0.9972` | `4.72e-04` | `2.49` | `0.9677` |
| `WENO3-z` | `1.31e-04` | `2.80` | `0.9584` | `4.26e-04` | `2.43` | `0.9706` |
| `WENO5-z` | `2.58e-07` | `5.88` | `0.999989` | `1.32e-05` | `5.09` | `0.9991` |

</details>

---

## CLI Usage & Outputs

There are four benchmark executables—**`problem1` (`diag_transport`)**, **`problem2` (`tube_transport`)**, **`problem3` (`kpp`)**, and **`problem4` (`smooth_rotation`)**. By default (`--solver all`, `--scheme all`), each executable runs **all 6 structured schemes first** followed by **all 6 unstructured schemes**, supporting both serial (`./build/problemX`) and MPI (`mpiexec -n 4 ./build_mpi/problemX`) execution:

```bash
./build/problem1                                    # Diagonal transport: structured then unstructured
./build/problem2                                    # Tube transport: structured then unstructured
./build/problem3                                    # KPP rotating wave: structured then unstructured
./build/problem4                                    # Smooth solid-body rotation: structured then unstructured

# Examples with MPI and solver/mesh overrides
mpiexec -n 4 ./build_mpi/problem2 --solver unstructured               # Raw perturbed triangles (Lloyd off)
mpiexec -n 4 ./build_mpi/problem2 --solver unstructured --lloyd       # Lloyd-smoothed (nearly structured)
mpiexec -n 4 ./build_mpi/problem4 --solver structured --scheme weno5
```

### Runtime Flags
- **All four drivers (`problem1`–`problem4`):**
  - `--solver structured|unstructured|all` (default `all`: runs all 6 structured schemes, then all 6 unstructured schemes)
  - `--scheme first|tvd|eno2|eno3|eno|weno3|weno5|weno|all` (default `all`)
  - `--rk euler|ssp_rk2|ssp_rk3|rk4|rk5` (default `rk5`), `--cfl <val>` (default `0.45`), `--t <t_end>`, `--out <dir>`
  - `--grids <n1,n2,...>` (structured resolutions), `--refs <r0,r1,...>` (unstructured refinement levels)
  - `--base-nx <N> --base-ny <M>`, `--tri-jitter <val>` (default `0.40`), `--lloyd [on|off]` / `--no-lloyd` (default off), `--lloyd-iters <n>` (default `0`, `5` when `--lloyd`)
  - `--struct-limiter auto|minmod|mc|vanleer|superbee`, `--unstruct-limiter auto|bj|venkat`
- **Problem-specific flags:**
  - `problem1` (`diag_transport`): `--w <half_width>` (default `0.2`), structured default `40,80,160,320`, unstructured default `15x15` `refs=0,1,2,3`
  - `problem2` (`tube_transport`): structured `--grids` sets `ny` with `nx=4*ny` (default `16,32,64,128`), unstructured default `22x6` `refs=0,1,2,3`, `T=2.0`
  - `problem3` (`kpp`): `--ref <N>` structured monotone ref (default `1600`, `0` disables)
  - `problem4` (`smooth_rotation`): `--sigma <val>` (default `0.06`), `--k <wavenumber>` (default `6*pi`), structured default `40,80,160,320`, unstructured default `14x14` `refs=0,1,2,3`

### Generated Output Files
Results are written under `output/{diag_transport,tube_transport,kpp,smooth_rotation}/` (gitignored by default), split cleanly into `structured/` and `unstructured/`:

```text
output/<problem>/
├── structured/
│   ├── convergence.csv
│   ├── profile_*.csv / slice_*.csv / cut_*.csv
│   ├── <problem>_structured_<scheme>.pvd          # Open directly in ParaView (visible in Pipeline Browser)
│   └── <problem>_structured_<scheme>/
│       └── <problem>_structured_<scheme>_0000.vti ...
└── unstructured/
    ├── convergence[_<mesh>].csv
    ├── profile_*.csv / slice_*.csv / cut_*.csv
    ├── <problem>_unstructured[_<mesh>]_<scheme>.pvd
    └── <problem>_unstructured[_<mesh>]_<scheme>/
        └── <problem>_unstructured[_<mesh>]_<scheme>_0000.vtu ...
```

Every `.pvd` collection and snapshot prefix encodes `<problem>_<structured|unstructured>_<scheme>` (plus `_<mesh>` for non-default unstructured meshes), so loading multiple runs together in ParaView displays each dataset clearly in the Pipeline Browser side panel.

---

## MPI Parallelism

Distributed execution (`USE_MPI=1` / `-DFVM_USE_MPI=ON`) is implemented in [include/fvm/core/mpi_context.hpp](include/fvm/core/mpi_context.hpp):
- **Structured grids (`CartDecomp2D`):** 2D Cartesian process grid with sequential X-then-Y halo exchanges so diagonal ghost corners required by 2D `ENO3`/`WENO3`/`WENO5` stencils are populated automatically across rank boundaries and periodic wraps. Rank 0 gathers full fields for profile extraction and `.vti` export.
- **Unstructured meshes (`UnstructuredDecomp`, `UnstructuredCommSchedule`):** Centroid-sorted balanced strip partitioning with precomputed sparse nonblocking point-to-point schedules (`MPI_Isend`/`MPI_Irecv`) exchanging both cell averages (over multi-ring reconstruction stencils) and variable-stride polynomial coefficients (`2`, `5`, or `14` `Real`s for $P^1, P^2, P^4$) across partition interfaces.

---

## Repository Structure

```text
.
├── CMakeLists.txt
├── Makefile
├── apps/
│   ├── benchmark_common.hpp            # Shared CLI, scheme config, ParaView naming & mesh helpers
│   ├── problem1_diag_transport.cpp     # Problem 1: Diagonal band transport (structured + unstructured)
│   ├── problem2_tube_transport.cpp     # Problem 2: Tube transport (structured + unstructured)
│   ├── problem3_kpp.cpp                # Problem 3: KPP nonconvex rotating wave (structured + unstructured)
│   └── problem4_smooth_rotation.cpp    # Problem 4: Smooth solid-body rotation (structured + unstructured)
├── docs/
│   ├── fvm_reference.tex / .pdf        # Technical specification & implementation reference
│   ├── fvm_report.tex / .pdf           # Extended benchmark report with real simulation figures
│   └── figures/                        # Generated .png field plots & TikZ coordinate macros
├── include/fvm/
│   ├── core/                           # Types, fields, convergence tools, structured & unstructured MPI
│   ├── io/                             # ParaView .vti / .vtu / .pvd writers
│   ├── linalg/                         # Dense matrices, LU, allocation-free Householder QR
│   ├── mesh/                           # Exact clipping geometry, structured/unstructured meshes & Delaunay
│   ├── numerics/                       # 1D Gauss & 2D Dunavant triangle quadrature, RK integrators, fluxes
│   └── solvers/                        # StructuredFVSolver & UnstructuredFVSolver (1st, TVD, ENO2/3, WENO3/5)
├── src/                                # Library implementations matching include/fvm/
└── tests/
    ├── test_core.cpp                   # Core infrastructure, quadrature, QR, Delaunay & exact geometry tests
    └── test_solvers.cpp                # Structured & unstructured EOC, conservation, KPP, and MPI tests
```
