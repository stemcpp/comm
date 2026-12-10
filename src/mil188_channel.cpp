// stemcpp/comm/src/mil188_channel.cpp
// Pure zero-STL MIL-STD-188-110B/C QAM constellations/mod/demod and
// channel metrics (qfunc, ber_awgn, noise_bw).

#include "stem/comm.h"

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
    if (is_nan(ebno_db) || order < 2) {
        return ErrorCode::InvalidArgument;
    }
    const f64 ebno = keel::pow(10.0, ebno_db / 10.0);
    const f64 md = as<f64>(order);
    switch (mod) {
    case AwgnMod::Psk: {
        if (order == 2 || order == 4) {
            return 0.5 * keel::erfc(keel::sqrt(ebno));
        }
        const f64 k = keel::log2(md);
        const f64 arg = keel::sqrt(2.0 * k * ebno) * keel::sin(kPi / md);
        return (2.0 / k) * 0.5 * keel::erfc(arg * kInvSqrt2);
    }
    case AwgnMod::Qam: {
        if (order < 4) {
            return ErrorCode::InvalidArgument;
        }
        const f64 k = keel::log2(md);
        const f64 rt = keel::sqrt(md);
        const f64 base = keel::erfc(keel::sqrt(3.0 * k * ebno / (2.0 * (md - 1.0))));
        return 2.0 * (1.0 - 1.0 / rt) * base / k;
    }
    case AwgnMod::Pam: {
        const f64 k = keel::log2(md);
        const f64 base = keel::erfc(keel::sqrt(3.0 * k * ebno / (md * md - 1.0)));
        return (md - 1.0) / (md * k) * base;
    }
    case AwgnMod::Fsk:
        return 0.5 * keel::erfc(keel::sqrt(0.5 * ebno));
    case AwgnMod::Dpsk:
        return 0.5 * keel::exp(-ebno);
    }
    return ErrorCode::InvalidArgument;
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
