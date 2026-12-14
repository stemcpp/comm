#include "stem/comm.h"

#include "keel/math.h"

using namespace keel;

namespace stem::comm {

namespace {

[[nodiscard]] f64 sinc_pi(f64 x) noexcept {
    if (keel::abs(x) < 1e-12) return 1.0;
    const f64 a = kPi * x;
    return keel::sin(a) / a;
}

} // namespace

Error rcos_design(f64 beta, usize span, usize sps, RcosShape shape,
                  MutArrayRef<f64> out) noexcept {
    if (!(beta >= 0.0 && beta <= 1.0) || span == 0 || sps == 0 || out.empty() ||
        (out.size() - 1u) / sps < span) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = span * sps + 1;

    const f64 dt = 1.0 / as<f64>(sps);
    const f64 half = 0.5 * as<f64>(n - 1);
    const bool rrc = (shape == RcosShape::Sqrt);

    f64 energy = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 t = (as<f64>(i) - half) * dt;
        f64 v = 0.0;
        if (!rrc) {
            const f64 term = 2.0 * beta * t;
            const f64 denom = 1.0 - term * term;
            if (keel::abs(denom) < 1e-12) {
                v = (kPi * 0.25) * sinc_pi(1.0 / (2.0 * beta));
            } else {
                v = sinc_pi(t) * keel::cos(kPi * beta * t) / denom;
            }
        } else {
            if (keel::abs(t) < 1e-12) {
                v = 1.0 + beta * (4.0 / kPi - 1.0);
            } else if (beta > 0.0 && keel::abs(keel::abs(t) - 1.0 / (4.0 * beta)) < 1e-12) {
                const f64 a = beta / kSqrt2;
                const f64 s = keel::sin(kPi / (4.0 * beta));
                const f64 c = keel::cos(kPi / (4.0 * beta));
                v = a * ((1.0 + 2.0 / kPi) * s + (1.0 - 2.0 / kPi) * c);
            } else {
                const f64 num = (4.0 * beta / kPi) * keel::cos((1.0 + beta) * kPi * t) +
                                (1.0 - beta) * sinc_pi((1.0 - beta) * t);
                const f64 term = 4.0 * beta * t;
                const f64 den = 1.0 - term * term;
                v = num / den;
            }
        }
        out[i] = v;
        energy += v * v;
    }

    if (energy > 0.0) {
        const f64 inv = 1.0 / keel::sqrt(energy);
        for (usize i = 0; i < n; ++i) {
            out[i] *= inv;
        }
    }
    return Error::ok();
}

Error gauss_design(f64 bt, usize span, usize sps, MutArrayRef<f64> out) noexcept {
    if (!(bt > 0.0) || !keel::is_finite(bt) || span == 0 || sps == 0 || out.empty() ||
        (out.size() - 1u) / sps < span) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = span * sps + 1;

    const f64 centre = 0.5 * as<f64>(1 + n);
    const f64 inv_sigma = kPi * bt / keel::sqrt(kLn2 * 0.5);
    const f64 sps_f = as<f64>(sps);

    f64 sum = 0.0;
    for (usize k = 1; k <= n; ++k) {
        const f64 t = (as<f64>(k) - centre) / sps_f;
        const f64 arg = t * inv_sigma;
        const f64 v = keel::exp(-(arg * arg));
        out[k - 1] = v;
        sum += v;
    }
    if (sum > 0.0) {
        const f64 inv = 1.0 / sum;
        for (usize i = 0; i < n; ++i) {
            out[i] *= inv;
        }
    }
    return Error::ok();
}

Error compand(ArrayRef<f64> in, f64 param, f64 peak_v, CompandMode mode,
              MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(param) || !keel::is_finite(peak_v) || !(param > 0.0) || !(peak_v > 0.0) ||
        out.size() < in.size()) {
        return ErrorCode::InvalidArgument;
    }
    if ((mode == CompandMode::ACompress || mode == CompandMode::AExpand) && param < 1.0) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = in.size();
    switch (mode) {
    case CompandMode::MuCompress: {
        const f64 log_mu = keel::log1p(param);
        for (usize i = 0; i < n; ++i) {
            const f64 xi = in[i];
            const f64 mag = peak_v * keel::log1p(param * keel::abs(xi) / peak_v) / log_mu;
            out[i] = (xi >= 0.0) ? mag : -mag;
        }
        break;
    }
    case CompandMode::MuExpand: {
        const f64 log_mu = keel::log1p(param);
        for (usize i = 0; i < n; ++i) {
            const f64 yi = in[i];
            const f64 mag = (peak_v / param) * keel::expm1(keel::abs(yi) / peak_v * log_mu);
            out[i] = (yi >= 0.0) ? mag : -mag;
        }
        break;
    }
    case CompandMode::ACompress: {
        const f64 one_log_a = 1.0 + keel::log(param);
        const f64 thr = 1.0 / param;
        for (usize i = 0; i < n; ++i) {
            const f64 xi = in[i];
            const f64 absx = keel::abs(xi);
            const f64 ratio = absx / peak_v;
            const f64 mag = (ratio <= thr) ? ((param * absx) / one_log_a)
                                           : (peak_v * (1.0 + keel::log(param * ratio)) / one_log_a);
            out[i] = (xi >= 0.0) ? mag : -mag;
        }
        break;
    }
    case CompandMode::AExpand: {
        const f64 one_log_a = 1.0 + keel::log(param);
        const f64 thr = 1.0 / one_log_a;
        for (usize i = 0; i < n; ++i) {
            const f64 yi = in[i];
            const f64 absy = keel::abs(yi);
            const f64 ratio = absy / peak_v;
            const f64 mag = (ratio <= thr) ? (absy * one_log_a / param)
                                           : (peak_v * keel::exp(one_log_a * ratio - 1.0) / param);
            out[i] = (yi >= 0.0) ? mag : -mag;
        }
        break;
    }
    }
    return Error::ok();
}

Error rectpulse_2d(MatRef<f64> x, usize n, MutMatRef<f64> out) noexcept {
    if (n == 0u) return ErrorCode::InvalidArgument;
    const usize h = x.rows();
    const usize w = x.cols();
    const usize nh = h * n;
    if (out.rows() != nh || out.cols() != w) return ErrorCode::InvalidArgument;
    const f64* src = x.data();
    f64* dst = out.data();
    for (usize c = 0u; c < w; ++c) {
        for (usize r = 0u; r < h; ++r) {
            const f64 v = src[c * h + r];
            const usize base = c * nh + r * n;
            for (usize k = 0u; k < n; ++k) {
                dst[base + k] = v;
            }
        }
    }
    return Error::ok();
}

Error intdump_2d(MatRef<f64> x, usize n, MutMatRef<f64> out) noexcept {
    const usize h = x.rows();
    const usize w = x.cols();
    if (n == 0u || (h % n) != 0u) return ErrorCode::InvalidArgument;
    const usize ho = h / n;
    if (out.rows() != ho || out.cols() != w) return ErrorCode::InvalidArgument;
    const f64* src = x.data();
    f64* dst = out.data();
    const f64 inv_n = 1.0 / as<f64>(n);
    for (usize c = 0u; c < w; ++c) {
        for (usize r = 0u; r < ho; ++r) {
            f64 s = 0.0;
            const usize base = c * h + r * n;
            for (usize k = 0u; k < n; ++k) {
                s += src[base + k];
            }
            dst[c * ho + r] = s * inv_n;
        }
    }
    return Error::ok();
}

Error rectpulse_2d_complex(MatRef<c64> x, usize n, MutMatRef<c64> out) noexcept {
    if (n == 0u) return ErrorCode::InvalidArgument;
    const usize h = x.rows();
    const usize w = x.cols();
    const usize nh = h * n;
    if (out.rows() != nh || out.cols() != w) return ErrorCode::InvalidArgument;
    const c64* src = x.data();
    c64* dst = out.data();
    for (usize c = 0u; c < w; ++c) {
        for (usize r = 0u; r < h; ++r) {
            const c64 v = src[c * h + r];
            const usize base = c * nh + r * n;
            for (usize k = 0u; k < n; ++k) {
                dst[base + k] = v;
            }
        }
    }
    return Error::ok();
}

Error intdump_2d_complex(MatRef<c64> x, usize n, MutMatRef<c64> out) noexcept {
    const usize h = x.rows();
    const usize w = x.cols();
    if (n == 0u || (h % n) != 0u) return ErrorCode::InvalidArgument;
    const usize ho = h / n;
    if (out.rows() != ho || out.cols() != w) return ErrorCode::InvalidArgument;
    const c64* src = x.data();
    c64* dst = out.data();
    const f64 inv_n = 1.0 / as<f64>(n);
    for (usize c = 0u; c < w; ++c) {
        for (usize r = 0u; r < ho; ++r) {
            c64 s(0.0, 0.0);
            const usize base = c * h + r * n;
            for (usize k = 0u; k < n; ++k) {
                s += src[base + k];
            }
            dst[c * ho + r] = s * inv_n;
        }
    }
    return Error::ok();
}

} // namespace stem::comm
