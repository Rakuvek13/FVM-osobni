#pragma once

#include "fvm/core/field.hpp"
#include "fvm/core/types.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace fvm::time {

enum class RKMethod {
    Euler,    // 1st-order Forward Euler
    SSP_RK2,  // 2nd-order Heun / TVD-RK2
    SSP_RK3,  // 3rd-order Shu-Osher TVD-RK3
    RK4,      // Classical 4th-order Runge-Kutta
    RK5       // Butcher (1964) 6-stage 5th-order Runge-Kutta (nonnegative Boole weights, imag-axis stable)
};

inline std::string to_string(RKMethod method) {
    switch (method) {
        case RKMethod::Euler:   return "Euler";
        case RKMethod::SSP_RK2: return "SSP-RK2";
        case RKMethod::SSP_RK3: return "SSP-RK3";
        case RKMethod::RK4:     return "RK4";
        case RKMethod::RK5:     return "RK5";
    }
    return "Unknown";
}

inline RKMethod parse_rk_method(const std::string& s) {
    if (s == "euler" || s == "rk1" || s == "fe") return RKMethod::Euler;
    if (s == "ssp_rk2" || s == "ssp-rk2" || s == "rk2") return RKMethod::SSP_RK2;
    if (s == "ssp_rk3" || s == "ssp-rk3" || s == "rk3") return RKMethod::SSP_RK3;
    if (s == "rk4") return RKMethod::RK4;
    if (s == "rk5" || s == "butcher5") return RKMethod::RK5;
    throw std::invalid_argument("Unknown RK method: " + s);
}

/// Effective Butcher weights b_s for each stage call inside RKStepper::step,
/// used to evaluate exact discrete conservation balance across boundary fluxes.
inline std::vector<Real> rk_stage_weights(RKMethod method) {
    switch (method) {
        case RKMethod::Euler:   return {1.0};
        case RKMethod::SSP_RK2: return {0.5, 0.5};
        case RKMethod::SSP_RK3: return {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0};
        case RKMethod::RK4:     return {1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0};
        case RKMethod::RK5:     return {7.0 / 90.0, 0.0, 32.0 / 90.0, 12.0 / 90.0, 32.0 / 90.0, 7.0 / 90.0};
    }
    return {1.0};
}

namespace detail {

inline Real* raw_ptr(std::vector<Real>& v) { return v.data(); }
inline const Real* raw_ptr(const std::vector<Real>& v) { return v.data(); }
inline Index raw_size(const std::vector<Real>& v) { return v.size(); }

inline Real* raw_ptr(StructuredField2D& f) { return f.data(); }
inline const Real* raw_ptr(const StructuredField2D& f) { return f.data(); }
inline Index raw_size(const StructuredField2D& f) { return f.raw_size(); }

inline void match_shape(const std::vector<Real>& src, std::vector<Real>& dst) {
    dst.assign(src.size(), 0.0);
}

inline void match_shape(const StructuredField2D& src, StructuredField2D& dst) {
    if (dst.nx() != src.nx() || dst.ny() != src.ny() || dst.nghost() != src.nghost()) {
        dst = StructuredField2D(src.nx(), src.ny(), src.nghost(), 0.0);
    }
}

template <typename Field>
void copy_field(const Field& src, Field& dst) {
    match_shape(src, dst);
    const Index n = raw_size(src);
    const Real* s = raw_ptr(src);
    Real* d = raw_ptr(dst);
    for (Index i = 0; i < n; ++i) {
        d[i] = s[i];
    }
}

/// dst = a * x + b * y
template <typename Field>
void linear_comb2(Real a, const Field& x, Real b, const Field& y, Field& dst) {
    const Index n = raw_size(x);
    const Real* px = raw_ptr(x);
    const Real* py = raw_ptr(y);
    Real* pd = raw_ptr(dst);
    for (Index i = 0; i < n; ++i) {
        pd[i] = a * px[i] + b * py[i];
    }
}

/// dst = a * x + b * y + c * z
template <typename Field>
void linear_comb3(Real a, const Field& x, Real b, const Field& y,
                  Real c, const Field& z, Field& dst) {
    const Index n = raw_size(x);
    const Real* px = raw_ptr(x);
    const Real* py = raw_ptr(y);
    const Real* pz = raw_ptr(z);
    Real* pd = raw_ptr(dst);
    for (Index i = 0; i < n; ++i) {
        pd[i] = a * px[i] + b * py[i] + c * pz[i];
    }
}

}  // namespace detail

/// Allocation-reusing explicit Runge-Kutta stepper.
/// Contract for rhs(state, t_stage, dudt):
///   - rhs may enforce boundary conditions on `state` at `t_stage` (e.g. ghost cells),
///   - rhs must write d(state)/dt into `dudt` (leaving ghost cells 0 if StructuredField2D).
template <typename Field>
class RKStepper {
public:
    explicit RKStepper(RKMethod method = RKMethod::SSP_RK3) : method_(method) {}

    RKMethod method() const { return method_; }
    void set_method(RKMethod method) { method_ = method; }

    template <typename RhsFn>
    void step(Field& u, Real t, Real dt, RhsFn&& rhs) {
        ensure_workspace(u);
        switch (method_) {
            case RKMethod::Euler:
                step_euler(u, t, dt, rhs);
                break;
            case RKMethod::SSP_RK2:
                step_ssp_rk2(u, t, dt, rhs);
                break;
            case RKMethod::SSP_RK3:
                step_ssp_rk3(u, t, dt, rhs);
                break;
            case RKMethod::RK4:
                step_rk4(u, t, dt, rhs);
                break;
            case RKMethod::RK5:
                step_rk5(u, t, dt, rhs);
                break;
        }
    }

private:
    void ensure_workspace(const Field& u) {
        detail::match_shape(u, u1_);
        detail::match_shape(u, k1_);
        if (method_ == RKMethod::RK4 || method_ == RKMethod::RK5) {
            detail::match_shape(u, k2_);
            detail::match_shape(u, k3_);
            detail::match_shape(u, k4_);
        }
        if (method_ == RKMethod::RK5) {
            detail::match_shape(u, k5_);
            detail::match_shape(u, k6_);
        }
    }

    template <typename RhsFn>
    void step_euler(Field& u, Real t, Real dt, RhsFn&& rhs) {
        rhs(u, t, k1_);
        detail::linear_comb2(1.0, u, dt, k1_, u);
    }

    template <typename RhsFn>
    void step_ssp_rk2(Field& u, Real t, Real dt, RhsFn&& rhs) {
        rhs(u, t, k1_);
        detail::linear_comb2(1.0, u, dt, k1_, u1_);
        rhs(u1_, t + dt, k1_);
        detail::linear_comb3(0.5, u, 0.5, u1_, 0.5 * dt, k1_, u);
    }

    template <typename RhsFn>
    void step_ssp_rk3(Field& u, Real t, Real dt, RhsFn&& rhs) {
        rhs(u, t, k1_);
        detail::linear_comb2(1.0, u, dt, k1_, u1_);

        rhs(u1_, t + dt, k1_);
        detail::linear_comb3(0.75, u, 0.25, u1_, 0.25 * dt, k1_, u1_);

        rhs(u1_, t + 0.5 * dt, k1_);
        detail::linear_comb3(1.0 / 3.0, u, 2.0 / 3.0, u1_, (2.0 / 3.0) * dt, k1_, u);
    }

    template <typename RhsFn>
    void step_rk4(Field& u, Real t, Real dt, RhsFn&& rhs) {
        rhs(u, t, k1_);
        detail::linear_comb2(1.0, u, 0.5 * dt, k1_, u1_);

        rhs(u1_, t + 0.5 * dt, k2_);
        detail::linear_comb2(1.0, u, 0.5 * dt, k2_, u1_);

        rhs(u1_, t + 0.5 * dt, k3_);
        detail::linear_comb2(1.0, u, dt, k3_, u1_);

        rhs(u1_, t + dt, k4_);

        const Index n = detail::raw_size(u);
        Real* pu = detail::raw_ptr(u);
        const Real* pk1 = detail::raw_ptr(k1_);
        const Real* pk2 = detail::raw_ptr(k2_);
        const Real* pk3 = detail::raw_ptr(k3_);
        const Real* pk4 = detail::raw_ptr(k4_);
        const Real c = dt / 6.0;
        for (Index i = 0; i < n; ++i) {
            pu[i] += c * (pk1[i] + 2.0 * pk2[i] + 2.0 * pk3[i] + pk4[i]);
        }
    }

    /// Butcher (1964) 6-stage 5th-order explicit Runge-Kutta method:
    ///   c = (0, 1/4, 1/4, 1/2, 3/4, 1)
    ///   b = (7/90, 0, 32/90, 12/90, 32/90, 7/90)  [all b_s >= 0, Boole's rule]
    /// Stability polynomial has gamma_6 = 1/640 > 1/720, yielding imaginary-axis
    /// stability [-0.852i, 0.852i], negative-real limit [-3.386, 0], and linear
    /// 5th-order upwind CFL_max = 1.816.
    template <typename RhsFn>
    void step_rk5(Field& u, Real t, Real dt, RhsFn&& rhs) {
        const Index n = detail::raw_size(u);
        Real* pu = detail::raw_ptr(u);
        Real* pu1 = detail::raw_ptr(u1_);

        rhs(u, t, k1_);
        const Real* pk1 = detail::raw_ptr(k1_);

        const Real c14 = 0.25 * dt;
        for (Index i = 0; i < n; ++i) {
            pu1[i] = pu[i] + c14 * pk1[i];
        }
        rhs(u1_, t + 0.25 * dt, k2_);
        const Real* pk2 = detail::raw_ptr(k2_);

        const Real c18 = 0.125 * dt;
        for (Index i = 0; i < n; ++i) {
            pu1[i] = pu[i] + c18 * (pk1[i] + pk2[i]);
        }
        rhs(u1_, t + 0.25 * dt, k3_);
        const Real* pk3 = detail::raw_ptr(k3_);

        const Real c12 = 0.5 * dt;
        for (Index i = 0; i < n; ++i) {
            pu1[i] = pu[i] - c12 * pk2[i] + dt * pk3[i];
        }
        rhs(u1_, t + 0.5 * dt, k4_);
        const Real* pk4 = detail::raw_ptr(k4_);

        const Real c16 = dt / 16.0;
        for (Index i = 0; i < n; ++i) {
            pu1[i] = pu[i] + c16 * (3.0 * pk1[i] + 9.0 * pk4[i]);
        }
        rhs(u1_, t + 0.75 * dt, k5_);
        const Real* pk5 = detail::raw_ptr(k5_);

        const Real c7 = dt / 7.0;
        for (Index i = 0; i < n; ++i) {
            pu1[i] = pu[i] + c7 * (-3.0 * pk1[i] + 2.0 * pk2[i] + 12.0 * pk3[i]
                                   - 12.0 * pk4[i] + 8.0 * pk5[i]);
        }
        rhs(u1_, t + dt, k6_);
        const Real* pk6 = detail::raw_ptr(k6_);

        const Real c90 = dt / 90.0;
        for (Index i = 0; i < n; ++i) {
            pu[i] += c90 * (7.0 * pk1[i] + 32.0 * pk3[i] + 12.0 * pk4[i]
                            + 32.0 * pk5[i] + 7.0 * pk6[i]);
        }
    }

    RKMethod method_;
    Field u1_;
    Field k1_;
    Field k2_;
    Field k3_;
    Field k4_;
    Field k5_;
    Field k6_;
};

}  // namespace fvm::time
