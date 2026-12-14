// stemcpp/comm/src/mil188_channel.cpp
// Pure zero-STL MIL-STD-188-110B/C QAM constellations/mod/demod and
// channel metrics (qfunc, ber_awgn, noise_bw).

#include "stem/comm.h"

#include "keel/bits.h"
#include "keel/math.h"

using namespace keel;

namespace stem::comm {

namespace {

constexpr c64 kMil16[16] = {
    c64(0.866025, 0.5),        c64(0.5, 0.866025),        c64(1.0, 0.0),
    c64(0.258819, 0.258819),   c64(-0.5, 0.866025),       c64(0.0, 1.0),
    c64(-0.866025, 0.5),       c64(-0.258819, 0.258819),  c64(0.5, -0.866025),
    c64(0.0, -1.0),            c64(0.866025, -0.5),       c64(0.258819, -0.258819),
    c64(-0.866025, -0.5),      c64(-0.5, -0.866025),      c64(-1.0, 0.0),
    c64(-0.258819, -0.258819),
};

constexpr c64 kMil32[32] = {
    c64(0.86638, 0.499386),   c64(0.984849, 0.173415),  c64(0.499386, 0.86638),
    c64(0.173415, 0.984849),  c64(0.520246, 0.520246),  c64(0.520246, 0.173415),
    c64(0.173415, 0.520246),  c64(0.173415, 0.173415),  c64(-0.86638, 0.499386),
    c64(-0.984849, 0.173415), c64(-0.499386, 0.86638),  c64(-0.173415, 0.984849),
    c64(-0.520246, 0.520246), c64(-0.520246, 0.173415), c64(-0.173415, 0.520246),
    c64(-0.173415, 0.173415), c64(0.86638, -0.499386),  c64(0.984849, -0.173415),
    c64(0.499386, -0.86638),  c64(0.173415, -0.984849), c64(0.520246, -0.520246),
    c64(0.520246, -0.173415), c64(0.173415, -0.520246), c64(0.173415, -0.173415),
    c64(-0.86638, -0.499386), c64(-0.984849, -0.173415),c64(-0.499386, -0.86638),
    c64(-0.173415, -0.984849),c64(-0.520246, -0.520246),c64(-0.520246, -0.173415),
    c64(-0.173415, -0.520246),c64(-0.173415, -0.173415),
};

constexpr c64 kMil64[64] = {
    c64(1.0, 0.0),            c64(0.822878, 0.568218),  c64(0.821137, 0.152996),
    c64(0.932897, 0.360142),  c64(0.0, -1.0),           c64(0.822878, -0.568218),
    c64(0.821137, -0.152996), c64(0.932897, -0.360142), c64(0.568218, 0.822878),
    c64(0.588429, 0.588429),  c64(0.588429, 0.117686),  c64(0.588429, 0.353057),
    c64(0.568218, -0.822878), c64(0.588429, -0.588429), c64(0.588429, -0.117686),
    c64(0.588429, -0.353057), c64(0.152996, 0.821137),  c64(0.117686, 0.588429),
    c64(0.117686, 0.117686),  c64(0.117686, 0.353057),  c64(0.152996, -0.821137),
    c64(0.117686, -0.588429), c64(0.117686, -0.117686), c64(0.117686, -0.353057),
    c64(0.360142, 0.932897),  c64(0.353057, 0.588429),  c64(0.353057, 0.117686),
    c64(0.353057, 0.353057),  c64(0.360142, -0.932897), c64(0.353057, -0.588429),
    c64(0.353057, -0.117686), c64(0.353057, -0.353057), c64(0.0, 1.0),
    c64(-0.822878, 0.568218), c64(-0.821137, 0.152996), c64(-0.932897, 0.360142),
    c64(-1.0, 0.0),           c64(-0.822878, -0.568218),c64(-0.821137, -0.152996),
    c64(-0.932897, -0.360142),c64(-0.568218, 0.822878), c64(-0.588429, 0.588429),
    c64(-0.588429, 0.117686), c64(-0.588429, 0.353057), c64(-0.568218, -0.822878),
    c64(-0.588429, -0.588429),c64(-0.588429, -0.117686),c64(-0.588429, -0.353057),
    c64(-0.152996, 0.821137), c64(-0.117686, 0.588429), c64(-0.117686, 0.117686),
    c64(-0.117686, 0.353057), c64(-0.152996, -0.821137),c64(-0.117686, -0.588429),
    c64(-0.117686, -0.117686),c64(-0.117686, -0.353057),c64(-0.360142, 0.932897),
    c64(-0.353057, 0.588429), c64(-0.353057, 0.117686), c64(-0.353057, 0.353057),
    c64(-0.360142, -0.932897),c64(-0.353057, -0.588429),c64(-0.353057, -0.117686),
    c64(-0.353057, -0.353057),
};

constexpr c64 kMil256[256] = {
    c64(0.959366, 0.056433),   c64(0.959366, 0.1693),     c64(0.846499, 0.507899),
    c64(0.959366, 0.282166),   c64(0.846499, 0.056433),   c64(0.846499, 0.1693),
    c64(0.846499, 0.395033),   c64(0.846499, 0.282166),   c64(0.959366, -0.056433),
    c64(0.959366, -0.1693),    c64(0.846499, -0.507899),  c64(0.959366, -0.282166),
    c64(0.846499, -0.056433),  c64(0.846499, -0.1693),    c64(0.846499, -0.395033),
    c64(0.846499, -0.282166),  c64(0.1693, 0.959366),     c64(0.056433, 0.998304),
    c64(0.733632, 0.507899),   c64(0.733632, 0.620766),   c64(0.733632, 0.056433),
    c64(0.733632, 0.1693),     c64(0.733632, 0.395033),   c64(0.733632, 0.282166),
    c64(0.1693, -0.959366),    c64(0.056433, -0.998304),  c64(0.733632, -0.507899),
    c64(0.733632, -0.620766),  c64(0.733632, -0.056433),  c64(0.733632, -0.1693),
    c64(0.733632, -0.395033),  c64(0.733632, -0.282166),  c64(0.507899, 0.846499),
    c64(0.507899, 0.733632),   c64(0.507899, 0.507899),   c64(0.507899, 0.620766),
    c64(0.507899, 0.056433),   c64(0.507899, 0.1693),     c64(0.507899, 0.395033),
    c64(0.507899, 0.282166),   c64(0.507899, -0.846499),  c64(0.507899, -0.733632),
    c64(0.507899, -0.507899),  c64(0.507899, -0.620766),  c64(0.507899, -0.056433),
    c64(0.507899, -0.1693),    c64(0.507899, -0.395033),  c64(0.507899, -0.282166),
    c64(0.282166, 0.959366),   c64(0.620766, 0.733632),   c64(0.620766, 0.507899),
    c64(0.620766, 0.620766),   c64(0.620766, 0.056433),   c64(0.620766, 0.1693),
    c64(0.620766, 0.395033),   c64(0.620766, 0.282166),   c64(0.282166, -0.959366),
    c64(0.620766, -0.733632),  c64(0.620766, -0.507899),  c64(0.620766, -0.620766),
    c64(0.620766, -0.056433),  c64(0.620766, -0.1693),    c64(0.620766, -0.395033),
    c64(0.620766, -0.282166),  c64(0.056433, 0.846499),   c64(0.056433, 0.733632),
    c64(0.056433, 0.507899),   c64(0.056433, 0.620766),   c64(0.056433, 0.056433),
    c64(0.056433, 0.1693),     c64(0.056433, 0.395033),   c64(0.056433, 0.282166),
    c64(0.056433, -0.846499),  c64(0.056433, -0.733632),  c64(0.056433, -0.507899),
    c64(0.056433, -0.620766),  c64(0.056433, -0.056433),  c64(0.056433, -0.1693),
    c64(0.056433, -0.395033),  c64(0.056433, -0.282166),  c64(0.1693, 0.846499),
    c64(0.1693, 0.733632),     c64(0.1693, 0.507899),     c64(0.1693, 0.620766),
    c64(0.1693, 0.056433),     c64(0.1693, 0.1693),       c64(0.1693, 0.395033),
    c64(0.1693, 0.282166),     c64(0.1693, -0.846499),    c64(0.1693, -0.733632),
    c64(0.1693, -0.507899),    c64(0.1693, -0.620766),    c64(0.1693, -0.056433),
    c64(0.1693, -0.1693),      c64(0.1693, -0.395033),    c64(0.1693, -0.282166),
    c64(0.395033, 0.846499),   c64(0.395033, 0.733632),   c64(0.395033, 0.507899),
    c64(0.395033, 0.620766),   c64(0.395033, 0.056433),   c64(0.395033, 0.1693),
    c64(0.395033, 0.395033),   c64(0.395033, 0.282166),   c64(0.395033, -0.846499),
    c64(0.395033, -0.733632),  c64(0.395033, -0.507899),  c64(0.395033, -0.620766),
    c64(0.395033, -0.056433),  c64(0.395033, -0.1693),    c64(0.395033, -0.395033),
    c64(0.395033, -0.282166),  c64(0.282166, 0.846499),   c64(0.282166, 0.733632),
    c64(0.282166, 0.507899),   c64(0.282166, 0.620766),   c64(0.282166, 0.056433),
    c64(0.282166, 0.1693),     c64(0.282166, 0.395033),   c64(0.282166, 0.282166),
    c64(0.282166, -0.846499),  c64(0.282166, -0.733632),  c64(0.282166, -0.507899),
    c64(0.282166, -0.620766),  c64(0.282166, -0.056433),  c64(0.282166, -0.1693),
    c64(0.282166, -0.395033),  c64(0.282166, -0.282166),  c64(-0.959366, 0.056433),
    c64(-0.959366, 0.1693),    c64(-0.846499, 0.507899),  c64(-0.959366, 0.282166),
    c64(-0.846499, 0.056433),  c64(-0.846499, 0.1693),    c64(-0.846499, 0.395033),
    c64(-0.846499, 0.282166),  c64(-0.959366, -0.056433), c64(-0.959366, -0.1693),
    c64(-0.846499, -0.507899), c64(-0.959366, -0.282166), c64(-0.846499, -0.056433),
    c64(-0.846499, -0.1693),   c64(-0.846499, -0.395033), c64(-0.846499, -0.282166),
    c64(-0.1693, 0.959366),    c64(-0.056433, 0.998304),  c64(-0.733632, 0.507899),
    c64(-0.733632, 0.620766),  c64(-0.733632, 0.056433),  c64(-0.733632, 0.1693),
    c64(-0.733632, 0.395033),  c64(-0.733632, 0.282166),  c64(-0.1693, -0.959366),
    c64(-0.056433, -0.998304), c64(-0.733632, -0.507899), c64(-0.733632, -0.620766),
    c64(-0.733632, -0.056433), c64(-0.733632, -0.1693),   c64(-0.733632, -0.395033),
    c64(-0.733632, -0.282166), c64(-0.507899, 0.846499),  c64(-0.507899, 0.733632),
    c64(-0.507899, 0.507899),  c64(-0.507899, 0.620766),  c64(-0.507899, 0.056433),
    c64(-0.507899, 0.1693),    c64(-0.507899, 0.395033),  c64(-0.507899, 0.282166),
    c64(-0.507899, -0.846499), c64(-0.507899, -0.733632), c64(-0.507899, -0.507899),
    c64(-0.507899, -0.620766), c64(-0.507899, -0.056433), c64(-0.507899, -0.1693),
    c64(-0.507899, -0.395033), c64(-0.507899, -0.282166), c64(-0.282166, 0.959366),
    c64(-0.620766, 0.733632),  c64(-0.620766, 0.507899),  c64(-0.620766, 0.620766),
    c64(-0.620766, 0.056433),  c64(-0.620766, 0.1693),    c64(-0.620766, 0.395033),
    c64(-0.620766, 0.282166),  c64(-0.282166, -0.959366), c64(-0.620766, -0.733632),
    c64(-0.620766, -0.507899), c64(-0.620766, -0.620766), c64(-0.620766, -0.056433),
    c64(-0.620766, -0.1693),   c64(-0.620766, -0.395033), c64(-0.620766, -0.282166),
    c64(-0.056433, 0.846499),  c64(-0.056433, 0.733632),  c64(-0.056433, 0.507899),
    c64(-0.056433, 0.620766),  c64(-0.056433, 0.056433),  c64(-0.056433, 0.1693),
    c64(-0.056433, 0.395033),  c64(-0.056433, 0.282166),  c64(-0.056433, -0.846499),
    c64(-0.056433, -0.733632), c64(-0.056433, -0.507899), c64(-0.056433, -0.620766),
    c64(-0.056433, -0.056433), c64(-0.056433, -0.1693),   c64(-0.056433, -0.395033),
    c64(-0.056433, -0.282166), c64(-0.1693, 0.846499),    c64(-0.1693, 0.733632),
    c64(-0.1693, 0.507899),    c64(-0.1693, 0.620766),    c64(-0.1693, 0.056433),
    c64(-0.1693, 0.1693),      c64(-0.1693, 0.395033),    c64(-0.1693, 0.282166),
    c64(-0.1693, -0.846499),   c64(-0.1693, -0.733632),   c64(-0.1693, -0.507899),
    c64(-0.1693, -0.620766),   c64(-0.1693, -0.056433),   c64(-0.1693, -0.1693),
    c64(-0.1693, -0.395033),   c64(-0.1693, -0.282166),   c64(-0.395033, 0.846499),
    c64(-0.395033, 0.733632),  c64(-0.395033, 0.507899),  c64(-0.395033, 0.620766),
    c64(-0.395033, 0.056433),  c64(-0.395033, 0.1693),    c64(-0.395033, 0.395033),
    c64(-0.395033, 0.282166),  c64(-0.395033, -0.846499), c64(-0.395033, -0.733632),
    c64(-0.395033, -0.507899), c64(-0.395033, -0.620766), c64(-0.395033, -0.056433),
    c64(-0.395033, -0.1693),   c64(-0.395033, -0.395033), c64(-0.395033, -0.282166),
    c64(-0.282166, 0.846499),  c64(-0.282166, 0.733632),  c64(-0.282166, 0.507899),
    c64(-0.282166, 0.620766),  c64(-0.282166, 0.056433),  c64(-0.282166, 0.1693),
    c64(-0.282166, 0.395033),  c64(-0.282166, 0.282166),  c64(-0.282166, -0.846499),
    c64(-0.282166, -0.733632), c64(-0.282166, -0.507899), c64(-0.282166, -0.620766),
    c64(-0.282166, -0.056433), c64(-0.282166, -0.1693),   c64(-0.282166, -0.395033),
    c64(-0.282166, -0.282166),
};

} // namespace

ArrayRef<c64> mil188_constellation(i32 order) noexcept {
    switch (order) {
    case 16:
        return ArrayRef<c64>(kMil16, 16);
    case 32:
        return ArrayRef<c64>(kMil32, 32);
    case 64:
        return ArrayRef<c64>(kMil64, 64);
    case 256:
        return ArrayRef<c64>(kMil256, 256);
    default:
        return {};
    }
}

Error mil188_qam_mod(ArrayRef<i32> symbols, i32 order, MutArrayRef<c64> out) noexcept {
    const ArrayRef<c64> table = mil188_constellation(order);
    if (table.empty() || out.size() < symbols.size()) {
        return ErrorCode::InvalidArgument;
    }
    return genqam_mod(symbols, table, out);
}

Error mil188_qam_demod(ArrayRef<c64> samples, i32 order, MutArrayRef<i32> out) noexcept {
    const ArrayRef<c64> table = mil188_constellation(order);
    if (table.empty() || out.size() < samples.size()) {
        return ErrorCode::InvalidArgument;
    }
    return genqam_demod(samples, table, out);
}

f64 qfunc(f64 x) noexcept { return 0.5 * keel::erfc(x * kInvSqrt2); }

Result<f64> ber_awgn(f64 ebno_db, AwgnMod mod, i32 order) noexcept {
    AwgnModEx mx = AwgnModEx::Psk;
    switch (mod) {
    case AwgnMod::Psk:  mx = AwgnModEx::Psk; break;
    case AwgnMod::Qam:  mx = AwgnModEx::Qam; break;
    case AwgnMod::Pam:  mx = AwgnModEx::Pam; break;
    case AwgnMod::Fsk:  mx = AwgnModEx::Fsk; break;
    case AwgnMod::Dpsk: mx = AwgnModEx::Dpsk; break;
    }
    const Result<BerSerResult> r = ber_awgn_ex(ebno_db, mx, order, false);
    if (!r.is_ok()) return r.error();
    return r->ber;
}

namespace {

f64 pawula_f(f64 psi, f64 es) noexcept {
    constexpr i32 kSteps = 256;
    const f64 a = -kPi * 0.5;
    const f64 b = kPi * 0.5;
    const f64 h = (b - a) / as<f64>(kSteps);
    const f64 cp = keel::cos(psi);
    const f64 sp = keel::sin(psi);
    f64 sum = 0.0;
    for (i32 i = 0; i <= kSteps; ++i) {
        const f64 t = a + as<f64>(i) * h;
        const f64 w = (i == 0 || i == kSteps) ? 0.5 : 1.0;
        const f64 denom = 1.0 - cp * keel::cos(t);
        sum += w * keel::exp(-es * denom) / denom;
    }
    return -(sp / (4.0 * kPi)) * sum * h;
}

f64 craig_psk_ser(i32 order, f64 es) noexcept {
    constexpr i32 kSteps = 256;
    const f64 upper = (as<f64>(order - 1) * kPi) / as<f64>(order);
    const f64 h = upper / as<f64>(kSteps);
    const f64 sp2 = keel::sin(kPi / as<f64>(order));
    const f64 k_num = es * sp2 * sp2;
    f64 sum = 0.0;
    for (i32 i = 0; i < kSteps; ++i) {
        const f64 theta = (as<f64>(i) + 0.5) * h;
        const f64 st = keel::sin(theta);
        sum += keel::exp(-k_num / (st * st));
    }
    return (sum * h) / kPi;
}

f64 cho_yoon_pam_gray_ber(i32 m_levels, i32 bits, f64 scale) noexcept {
    const f64 mf = as<f64>(m_levels);
    f64 pb = 0.0;
    for (i32 j = 1; j <= bits; ++j) {
        const f64 p2 = as<f64>(1LL << as<u32>(j - 1));
        const i32 lim = as<i32>(keel::floor((1.0 - 1.0 / (p2 * 2.0)) * mf));
        f64 pj = 0.0;
        for (i32 i = 0; i < lim; ++i) {
            const f64 r = as<f64>(i) * p2 / mf;
            const i32 fl1 = as<i32>(keel::floor(r));
            const f64 sign = ((fl1 & 1) != 0) ? -1.0 : 1.0;
            const f64 weight = p2 - keel::floor(r + 0.5);
            pj += sign * weight * keel::erfc(as<f64>(2 * i + 1) * scale);
        }
        pb += pj / mf;
    }
    return pb / as<f64>(bits);
}

} // namespace

Result<BerSerResult> ber_awgn_ex(f64 ebno_db, AwgnModEx mod, i32 order, bool diff_or_noncoh,
                                 f64 mod_index, i32 k_min) noexcept {
    if (is_nan(ebno_db)) return ErrorCode::InvalidArgument;
    if (order < 2 || !keel::is_power_of_two(as<u64>(order))) return ErrorCode::InvalidArgument;
    const f64 g = keel::pow(10.0, ebno_db / 10.0);
    const i32 k_int = as<i32>(keel::round_i64(keel::log2(as<f64>(order))));
    const f64 k = as<f64>(k_int);

    switch (mod) {
    case AwgnModEx::Psk: {
        if (order == 2) {
            const f64 p = qfunc(keel::sqrt(2.0 * g));
            const f64 b = diff_or_noncoh ? (2.0 * p * (1.0 - p)) : p;
            return BerSerResult{b, b};
        }
        if (order == 4) {
            const f64 p = qfunc(keel::sqrt(2.0 * g));
            if (!diff_or_noncoh) return BerSerResult{p, 2.0 * p - p * p};
            const f64 pc = 1.0 - 2.0 * p * (1.0 - p);
            return BerSerResult{2.0 * p * (1.0 - p), 1.0 - pc * pc};
        }
        const f64 ser = craig_psk_ser(order, k * g);
        const f64 ber = (diff_or_noncoh ? 2.0 : 1.0) * (ser / k);
        return BerSerResult{ber, ser};
    }
    case AwgnModEx::Oqpsk: {
        if (order != 4) return ErrorCode::InvalidArgument;
        const f64 p = qfunc(keel::sqrt(2.0 * g));
        if (!diff_or_noncoh) return BerSerResult{p, 2.0 * p - p * p};
        const f64 pc = 1.0 - 2.0 * p * (1.0 - p);
        return BerSerResult{2.0 * p * (1.0 - p), 1.0 - pc * pc};
    }
    case AwgnModEx::Msk: {
        const f64 p = qfunc(keel::sqrt(2.0 * g));
        const f64 b = diff_or_noncoh ? (2.0 * p * (1.0 - p)) : p;
        return BerSerResult{b, b};
    }
    case AwgnModEx::Qam: {
        if (order < 4) return ErrorCode::InvalidArgument;
        const f64 md = as<f64>(order);
        if ((k_int % 2) == 0) {
            const i32 kb = k_int / 2;
            const i32 rt = 1 << as<u32>(kb);
            const f64 psqrt = 2.0 * (1.0 - 1.0 / as<f64>(rt)) *
                              qfunc(keel::sqrt(3.0 * k * g / (md - 1.0)));
            const f64 ser = 1.0 - (1.0 - psqrt) * (1.0 - psqrt);
            const f64 scale = keel::sqrt(3.0 * k * g / (2.0 * (md - 1.0)));
            const f64 ber = cho_yoon_pam_gray_ber(rt, kb, scale);
            return BerSerResult{ber, ser};
        }
        const i32 ki = (k_int + 1) / 2;
        const i32 kq = (k_int - 1) / 2;
        const f64 mi = as<f64>(1LL << as<u32>(ki));
        const f64 mq = as<f64>(1LL << as<u32>(kq));
        const f64 s = qfunc(keel::sqrt(6.0 * k * g / (mi * mi + mq * mq - 2.0)));
        const f64 pi = 2.0 * (1.0 - 1.0 / mi) * s;
        const f64 pq = 2.0 * (1.0 - 1.0 / mq) * s;
        const f64 ser = 1.0 - (1.0 - pi) * (1.0 - pq);
        return BerSerResult{ser / k, ser};
    }
    case AwgnModEx::Pam: {
        const f64 md = as<f64>(order);
        const f64 ser = 2.0 * (1.0 - 1.0 / md) * qfunc(keel::sqrt(6.0 * k * g / (md * md - 1.0)));
        const f64 scale = keel::sqrt(3.0 * k * g / (md * md - 1.0));
        const f64 ber = cho_yoon_pam_gray_ber(order, k_int, scale);
        return BerSerResult{ber, ser};
    }
    case AwgnModEx::Dpsk: {
        if (order == 2) {
            const f64 b = 0.5 * keel::exp(-g);
            return BerSerResult{b, b};
        }
        if (order == 4) {
            const f64 es = 2.0 * g;
            const f64 ber = pawula_f(1.25 * kPi, es) - pawula_f(0.25 * kPi, es);
            const f64 ser = -2.0 * pawula_f(0.25 * kPi, es);
            return BerSerResult{ber, ser};
        }
        const f64 ser = -2.0 * pawula_f(kPi / as<f64>(order), k * g);
        return BerSerResult{ser / k, ser};
    }
    case AwgnModEx::Fsk: {
        const f64 mf = as<f64>(order);
        if (diff_or_noncoh) {
            f64 ser = 0.0;
            f64 comb = 1.0;
            for (i32 n = 1; n < order; ++n) {
                comb = comb * as<f64>(order - n) / as<f64>(n);
                const f64 sign = ((n & 1) != 0) ? 1.0 : -1.0;
                const f64 nf = as<f64>(n);
                ser += sign * (comb / (nf + 1.0)) * keel::exp(-(nf * k * g) / (nf + 1.0));
            }
            return BerSerResult{(mf / (2.0 * (mf - 1.0))) * ser, ser};
        }
        if (order == 2) {
            const f64 b = qfunc(keel::sqrt(g));
            return BerSerResult{b, b};
        }
        constexpr i32 kSteps = 512;
        const f64 mu = keel::sqrt(2.0 * k * g);
        const f64 a = -12.0;
        const f64 h = 24.0 / as<f64>(kSteps);
        f64 sum = 0.0;
        for (i32 i = 0; i <= kSteps; ++i) {
            const f64 t = a + as<f64>(i) * h;
            const f64 w = (i == 0 || i == kSteps) ? 0.5 : 1.0;
            const f64 qy = qfunc(mu + t);
            const f64 p = 1.0 - keel::pow(1.0 - qy, order - 1);
            sum += w * p * keel::exp(-0.5 * t * t);
        }
        const f64 ser = (sum * h) * kInvSqrt2Pi;
        return BerSerResult{(mf / (2.0 * (mf - 1.0))) * ser, ser};
    }
    case AwgnModEx::Cpfsk: {
        if (!is_finite(mod_index) || !(mod_index > 0.0) || k_min < 1) {
            return ErrorCode::InvalidArgument;
        }
        f64 d2_min = 1e30;
        for (i32 d = 1; d < order; ++d) {
            const f64 ang = kTau * as<f64>(d) * mod_index;
            const f64 d2 = 1.0 - keel::sin(ang) / ang;
            if (d2 < d2_min) d2_min = d2;
        }
        const f64 ser = keel::min(1.0, as<f64>(k_min) * qfunc(keel::sqrt(2.0 * k * d2_min * g)));
        return BerSerResult{ser / k, ser};
    }
    }
    return ErrorCode::InvalidArgument;
}

Error ber_awgn_ex_array(ArrayRef<f64> ebno_db, AwgnModEx mod, i32 order, bool diff_or_noncoh,
                        f64 mod_index, i32 k_min, MutArrayRef<f64> out_ber,
                        MutArrayRef<f64> out_ser) noexcept {
    if (out_ber.size() < ebno_db.size()) return ErrorCode::InvalidArgument;
    if (!out_ser.empty() && out_ser.size() < ebno_db.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < ebno_db.size(); ++i) {
        const Result<BerSerResult> r = ber_awgn_ex(ebno_db[i], mod, order, diff_or_noncoh, mod_index, k_min);
        if (!r.is_ok()) return r.error();
        out_ber[i] = r->ber;
        if (!out_ser.empty()) out_ser[i] = r->ser;
    }
    return Error::ok();
}

Error convert_snr_ex_array(ArrayRef<f64> snr_in, SnrModeEx in_mode, SnrModeEx out_mode,
                           f64 bits_per_symbol, f64 coding_rate, f64 sps, f64 n_fft,
                           f64 n_act, bool is_real_sig, MutArrayRef<f64> out) noexcept {
    if (out.size() < snr_in.size()) return ErrorCode::InvalidArgument;
    if (!is_finite(bits_per_symbol) || !(bits_per_symbol > 0.0) ||
        !is_finite(coding_rate) || !(coding_rate > 0.0) || coding_rate > 1.0 ||
        !is_finite(sps) || !(sps > 0.0) || !is_finite(n_fft) || n_fft < 1.0 ||
        !is_finite(n_act) || n_act < 1.0 || n_act > n_fft) {
        return ErrorCode::InvalidArgument;
    }
    auto mode_offset = [&](SnrModeEx m) noexcept -> f64 {
        switch (m) {
        case SnrModeEx::EbNo:  return 10.0 * keel::log10(bits_per_symbol * coding_rate);
        case SnrModeEx::EsNo:  return 0.0;
        case SnrModeEx::Snr:   return 10.0 * keel::log10(is_real_sig ? (0.5 * sps) : sps);
        case SnrModeEx::SnrSc: return 10.0 * keel::log10(n_act / n_fft);
        }
        return 0.0;
    };
    const f64 shift = mode_offset(in_mode) - mode_offset(out_mode);
    for (usize i = 0u; i < snr_in.size(); ++i) out[i] = snr_in[i] + shift;
    return Error::ok();
}

Result<f64> wgn_noise_sigma_ex(f64 p_val, f64 imp, bool is_dbm, bool is_linear,
                               bool is_complex) noexcept {
    if (!is_finite(p_val) || !is_finite(imp) || !(imp > 0.0)) return ErrorCode::InvalidArgument;
    if (is_linear && p_val < 0.0) return ErrorCode::OutOfRange;
    const f64 power_lin = is_linear ? p_val : db_to_linear_power(p_val, is_dbm);
    return keel::sqrt(power_lin * imp * (is_complex ? 0.5 : 1.0));
}

Error apply_bsc_ex(ArrayRef<f64> x, ArrayRef<f64> uniforms, f64 p, MutArrayRef<f64> out_data,
                   MutArrayRef<f64> out_err) noexcept {
    if (!is_finite(p) || p < 0.0 || p > 1.0 || uniforms.size() < x.size() ||
        out_data.size() < x.size() || (!out_err.empty() && out_err.size() < x.size())) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < x.size(); ++i) {
        if (x[i] != 0.0 && x[i] != 1.0) return ErrorCode::InvalidArgument;
        const bool flip = (p >= 1.0) ? true : ((p <= 0.0) ? false : (uniforms[i] < p));
        out_data[i] = flip ? (1.0 - x[i]) : x[i];
        if (!out_err.empty()) out_err[i] = flip ? 1.0 : 0.0;
    }
    return Error::ok();
}

Result<f64> noise_bw(ArrayRef<f64> b, ArrayRef<f64> a, i32 n_samp, f64 fs) noexcept {
    if (b.empty() || a.empty() || n_samp <= 0 || !is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < b.size(); ++i) {
        if (!is_finite(b[i])) return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < a.size(); ++i) {
        if (!is_finite(a[i])) return ErrorCode::InvalidArgument;
    }
    f64 h0_2 = 0.0;
    f64 h_max2 = 0.0;
    f64 sum_h2 = 0.0;
    const f64 nd = as<f64>(n_samp);
    for (i32 k = 0; k < n_samp; ++k) {
        const f64 w = kTau * as<f64>(k) / nd;
        const c64 z = polar(1.0, -w);
        c64 np(0.0, 0.0);
        c64 dp(0.0, 0.0);
        c64 zk(1.0, 0.0);
        for (usize i = 0; i < b.size(); ++i) {
            np += b[i] * zk;
            zk *= z;
        }
        zk = c64(1.0, 0.0);
        for (usize i = 0; i < a.size(); ++i) {
            dp += a[i] * zk;
            zk *= z;
        }
        const f64 h2 = (abs(dp) > 0.0) ? norm(np / dp) : 0.0;
        if (k == 0) {
            h0_2 = h2;
        }
        if (h2 > h_max2) {
            h_max2 = h2;
        }
        sum_h2 += h2;
    }
    const f64 ref_h2 = (h0_2 > 0.0) ? h0_2 : h_max2;
    return (ref_h2 > 0.0) ? (fs * sum_h2 / ref_h2 / nd) : 0.0;
}

f64 db_to_linear_power(f64 val_db, bool is_dbm) noexcept {
    const f64 dbw = is_dbm ? (val_db - 30.0) : val_db;
    return keel::pow(10.0, dbw / 10.0);
}

f64 awgn_noise_sigma(f64 snr_db, f64 sig_pow_db, bool is_complex) noexcept {
    const f64 sig_pow = db_to_linear_power(sig_pow_db, false);
    const f64 snr_lin = db_to_linear_power(snr_db, false);
    const f64 noise_pow = sig_pow / snr_lin;
    return keel::sqrt(is_complex ? (noise_pow * 0.5) : noise_pow);
}

f64 wgn_noise_sigma(f64 p_val, bool is_dbm, bool is_linear, bool is_complex) noexcept {
    f64 power_lin = is_linear ? p_val : db_to_linear_power(p_val, is_dbm);
    if (power_lin < 0.0) {
        power_lin = 0.0;
    }
    return keel::sqrt(is_complex ? (power_lin * 0.5) : power_lin);
}

f64 avg_power_real(ArrayRef<f64> x) noexcept {
    if (x.empty()) return 0.0;
    f64 s = 0.0;
    for (usize i = 0u; i < x.size(); ++i) s += x[i] * x[i];
    return s / as<f64>(x.size());
}

f64 avg_power_complex(ArrayRef<c64> x) noexcept {
    if (x.empty()) return 0.0;
    f64 s = 0.0;
    for (usize i = 0u; i < x.size(); ++i) s += keel::norm(x[i]);
    return s / as<f64>(x.size());
}

Error apply_bsc(ArrayRef<f64> x, ArrayRef<f64> uniforms, f64 p, MutArrayRef<f64> out) noexcept {
    if (p < 0.0 || p > 1.0 || uniforms.size() < x.size() || out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < x.size(); ++i) {
        const i32 b = as<i32>(x[i]) & 1;
        out[i] = as<f64>((uniforms[i] < p) ? (b ^ 1) : b);
    }
    return Error::ok();
}

Error apply_rician_fade(ArrayRef<c64> x, ArrayRef<c64> cn01, f64 k_factor,
                        MutArrayRef<c64> out) noexcept {
    if (k_factor < 0.0 || cn01.size() < x.size() || out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    const f64 los_amp = (k_factor == 0.0) ? 0.0 : keel::sqrt(k_factor / (k_factor + 1.0));
    const f64 sct_amp = (k_factor == 0.0) ? 1.0 : keel::sqrt(1.0 / (k_factor + 1.0));
    for (usize i = 0u; i < x.size(); ++i) {
        const c64 h = c64(los_amp, 0.0) + sct_amp * cn01[i];
        out[i] = h * x[i];
    }
    return Error::ok();
}

Error qfunc_array(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    if (out.size() < x.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < x.size(); ++i) out[i] = qfunc(x[i]);
    return Error::ok();
}

Error ber_awgn_array(ArrayRef<f64> ebno_db, AwgnMod mod, i32 order,
                     MutArrayRef<f64> out) noexcept {
    if (out.size() < ebno_db.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < ebno_db.size(); ++i) {
        const Result<f64> r = ber_awgn(ebno_db[i], mod, order);
        out[i] = r.is_ok() ? *r : Limits<f64>::quiet_nan();
    }
    return Error::ok();
}

Error convert_snr_array(ArrayRef<f64> snr_in, SnrMode in_mode, SnrMode out_mode,
                        i32 bits_per_symbol, MutArrayRef<f64> out) noexcept {
    if (out.size() < snr_in.size()) return ErrorCode::InvalidArgument;
    if (in_mode == out_mode) {
        for (usize i = 0u; i < snr_in.size(); ++i) out[i] = snr_in[i];
        return Error::ok();
    }
    const f64 offset_in = (in_mode == SnrMode::EbNo) ? (10.0 * keel::log10(as<f64>(bits_per_symbol))) : 0.0;
    const f64 offset_out = (out_mode == SnrMode::EbNo) ? (10.0 * keel::log10(as<f64>(bits_per_symbol))) : 0.0;
    const f64 shift = offset_in - offset_out;
    for (usize i = 0u; i < snr_in.size(); ++i) out[i] = snr_in[i] + shift;
    return Error::ok();
}

Error iq_imbalance(ArrayRef<c64> x, f64 amp_db, f64 ph_deg, MutArrayRef<c64> out) noexcept {
    if (out.size() < x.size()) return ErrorCode::InvalidArgument;
    const f64 g = keel::pow(10.0, amp_db / 40.0);
    const f64 inv_g = 1.0 / g;
    const f64 half_phi = (ph_deg * kPi / 180.0) * 0.5;
    const f64 cp = keel::cos(half_phi);
    const f64 sp = keel::sin(half_phi);
    for (usize i = 0u; i < x.size(); ++i) {
        const f64 re = x[i].real();
        const f64 im = x[i].imag();
        out[i] = c64(g * re * cp - inv_g * im * sp, -g * re * sp + inv_g * im * cp);
    }
    return Error::ok();
}

Error eyediagram_traces(ArrayRef<c64> x, usize n, f64 period, usize offset, MutArrayRef<f64> t_out,
                        MutMatRef<f64> y_out) noexcept {
    if (n == 0u || x.size() <= offset) return ErrorCode::InvalidArgument;
    const usize n_traces = (x.size() - offset) / n;
    if (t_out.size() < n || y_out.rows() != n || y_out.cols() != n_traces) {
        return ErrorCode::InvalidArgument;
    }
    const f64 dt = period / as<f64>(n);
    for (usize k = 0u; k < n; ++k) t_out[k] = -0.5 * period + as<f64>(k) * dt;
    f64* yd = y_out.data();
    for (usize tr = 0u; tr < n_traces; ++tr) {
        for (usize k = 0u; k < n; ++k) {
            yd[k + tr * n] = x[offset + tr * n + k].real();
        }
    }
    return Error::ok();
}

Error scatterplot_decimate(ArrayRef<c64> x, usize n, usize offset, MutArrayRef<f64> re_out,
                           MutArrayRef<f64> im_out) noexcept {
    if (n == 0u) return ErrorCode::InvalidArgument;
    const usize count = (x.size() > offset) ? ((x.size() - offset + n - 1u) / n) : 0u;
    if (re_out.size() < count || im_out.size() < count) return ErrorCode::InvalidArgument;
    for (usize k = 0u; k < count; ++k) {
        const usize src = offset + k * n;
        re_out[k] = x[src].real();
        im_out[k] = x[src].imag();
    }
    return Error::ok();
}

} // namespace stem::comm
