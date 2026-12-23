#include "stem/comm.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/bits.h"
#include "keel/math.h"

using namespace keel;

namespace stem::comm {

namespace {

[[nodiscard]] i32 symbol_to_idx(i32 s, i32 order, SymbolOrder mapping) noexcept {
    if (mapping == SymbolOrder::Binary) {
        return s;
    }
    return as<i32>(from_gray(as<u32>(s))) % order;
}

[[nodiscard]] i32 idx_to_symbol(i32 k, i32 order, SymbolOrder mapping) noexcept {
    if (mapping == SymbolOrder::Binary) {
        return k;
    }
    return as<i32>(to_gray(as<u32>(k))) % order;
}

[[nodiscard]] f64 pam_amp(i32 s, i32 order, SymbolOrder mapping) noexcept {
    const i32 k = (mapping == SymbolOrder::Binary) ? s : as<i32>(from_gray(as<u32>(s)));
    return 2.0 * as<f64>(k) - as<f64>(order - 1);
}

[[nodiscard]] i32 clamp_rounded_i32(f64 v, i32 hi) noexcept {
    if (keel::is_nan(v)) return 0;
    const f64 r = keel::round(v);
    if (r <= 0.0) return 0;
    const f64 hi_f = as<f64>(hi);
    if (r >= hi_f) return hi;
    return as<i32>(r);
}

[[nodiscard]] i32 wrap_angle_to_idx(f64 angle, f64 dphi, i32 order) noexcept {
    if (!keel::is_finite(angle)) return 0;
    const f64 w = keel::fmod(angle, kTau);
    i32 k = as<i32>(keel::round(w / dphi));
    k = ((k % order) + order) % order;
    return k;
}

[[nodiscard]] i32 pam_amp_to_symbol(f64 amp, i32 order, SymbolOrder mapping) noexcept {
    const i32 k = clamp_rounded_i32(0.5 * (amp + as<f64>(order - 1)), order - 1);
    if (mapping == SymbolOrder::Binary) {
        return k;
    }
    return as<i32>(to_gray(as<u32>(k)));
}

struct QamGrid {
    i32 ki = 1;
    i32 kq = 1;
};

[[nodiscard]] QamGrid factor_qam_grid(i32 order) noexcept {
    i32 k = as<i32>(keel::round(keel::sqrt(as<f64>(order))));
    while (k > 1 && (order % k) != 0) {
        --k;
    }
    return QamGrid{order / k, k};
}

[[nodiscard]] c64 qam_point_rect_or_cross(i32 s, i32 k, bool gray) noexcept {
    const i32 n_q = k / 2;
    const i32 n_i = k - n_q;
    const i32 ki = 1 << n_i;
    const i32 kq = 1 << n_q;
    const i32 col = s >> n_q;
    const i32 row = s & (kq - 1);
    const i32 gcol = gray ? as<i32>(from_gray(as<u32>(col))) : col;
    const i32 grow = gray ? as<i32>(from_gray(as<u32>(row))) : row;
    i32 iv = 2 * gcol - (ki - 1);
    i32 qv = (kq - 1) - 2 * grow;
    if ((k & 1) != 0 && k >= 5) {
        const i32 mq = 1 << (n_q - 1);
        const i32 ai = (iv < 0) ? -iv : iv;
        const i32 aq = (qv < 0) ? -qv : qv;
        if (ai > 3 * mq) {
            const i32 si = (iv >= 0) ? 1 : -1;
            const i32 sq = (qv >= 0) ? 1 : -1;
            if (aq > mq) {
                iv = si * (ai - 2 * mq);
                qv = sq * (4 * mq - aq);
            } else {
                iv = si * (4 * mq - ai);
                qv = sq * (2 * mq + aq);
            }
        }
    }
    return c64(as<f64>(iv), as<f64>(qv));
}

} // namespace

Error psk_mod(ArrayRef<i32> symbols, i32 order, f64 init_phase, SymbolOrder mapping,
              MutArrayRef<c64> out) noexcept {
    if (order < 2 || !keel::is_finite(init_phase) || out.size() < symbols.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = symbols.size();
    for (usize i = 0; i < n; ++i) {
        if (symbols[i] < 0 || symbols[i] >= order) {
            return ErrorCode::InvalidArgument;
        }
    }
    const f64 dphi = kTau / as<f64>(order);
    for (usize i = 0; i < n; ++i) {
        const i32 k = symbol_to_idx(symbols[i], order, mapping);
        const f64 theta = dphi * as<f64>(k) + init_phase;
        out[i] = c64(keel::cos(theta), keel::sin(theta));
    }
    return Error::ok();
}

Error psk_demod(ArrayRef<c64> samples, i32 order, f64 init_phase, SymbolOrder mapping,
                MutArrayRef<i32> out) noexcept {
    if (order < 2 || !keel::is_finite(init_phase) || out.size() < samples.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = samples.size();
    const f64 dphi = kTau / as<f64>(order);
    for (usize i = 0; i < n; ++i) {
        const f64 angle = keel::arg(samples[i]) - init_phase;
        const i32 k = wrap_angle_to_idx(angle, dphi, order);
        out[i] = idx_to_symbol(k, order, mapping);
    }
    return Error::ok();
}

Error dpsk_mod(ArrayRef<i32> symbols, i32 order, f64 phase_rot, SymbolOrder mapping,
               MutArrayRef<c64> out) noexcept {
    if (order < 2 || !keel::is_finite(phase_rot) || out.size() < symbols.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = symbols.size();
    for (usize i = 0; i < n; ++i) {
        if (symbols[i] < 0 || symbols[i] >= order) {
            return ErrorCode::InvalidArgument;
        }
    }
    const f64 dphi = kTau / as<f64>(order);
    f64 phase = 0.0;
    for (usize i = 0; i < n; ++i) {
        const i32 k = symbol_to_idx(symbols[i], order, mapping);
        phase = keel::fmod(phase + phase_rot + dphi * as<f64>(k), kTau);
        out[i] = c64(keel::cos(phase), keel::sin(phase));
    }
    return Error::ok();
}

Error dpsk_demod(ArrayRef<c64> samples, i32 order, f64 phase_rot, SymbolOrder mapping,
                 MutArrayRef<i32> out) noexcept {
    if (order < 2 || !keel::is_finite(phase_rot) || out.size() < samples.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = samples.size();
    const f64 dphi = kTau / as<f64>(order);
    f64 prev_phase = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 cur = keel::arg(samples[i]);
        const i32 k = wrap_angle_to_idx(cur - prev_phase - phase_rot, dphi, order);
        out[i] = idx_to_symbol(k, order, mapping);
        prev_phase = cur;
    }
    return Error::ok();
}

Error pam_mod(ArrayRef<i32> symbols, i32 order, f64 init_phase, SymbolOrder mapping,
              MutArrayRef<c64> out) noexcept {
    if (order < 2 || !keel::is_finite(init_phase) || out.size() < symbols.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = symbols.size();
    for (usize i = 0; i < n; ++i) {
        if (symbols[i] < 0 || symbols[i] >= order) {
            return ErrorCode::InvalidArgument;
        }
    }
    const c64 phase =
        (init_phase == 0.0) ? c64(1.0, 0.0) : c64(keel::cos(init_phase), keel::sin(init_phase));
    for (usize i = 0; i < n; ++i) {
        const f64 amp = pam_amp(symbols[i], order, mapping);
        out[i] = c64(amp, 0.0) * phase;
    }
    return Error::ok();
}

Error pam_demod(ArrayRef<c64> samples, i32 order, f64 init_phase, SymbolOrder mapping,
                MutArrayRef<i32> out) noexcept {
    if (order < 2 || !keel::is_finite(init_phase) || out.size() < samples.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = samples.size();
    const c64 inv = keel::polar(1.0, -init_phase);
    for (usize i = 0; i < n; ++i) {
        const c64 c = samples[i] * inv;
        out[i] = pam_amp_to_symbol(c.real(), order, mapping);
    }
    return Error::ok();
}

Error qam_mod(ArrayRef<i32> symbols, i32 order, SymbolOrder mapping, bool unit_power,
              MutArrayRef<c64> out) noexcept {
    if (order < 4 || out.size() < symbols.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = symbols.size();
    for (usize i = 0; i < n; ++i) {
        if (symbols[i] < 0 || symbols[i] >= order) {
            return ErrorCode::InvalidArgument;
        }
    }
    const u32 ord_u = as<u32>(order);
    if (keel::is_power_of_two(ord_u)) {
        const i32 k = as<i32>(keel::countr_zero(ord_u));
        const bool is_gray = (mapping == SymbolOrder::Gray);
        f64 scale = 1.0;
        if (unit_power) {
            f64 sum_p = 0.0;
            for (i32 s = 0; s < order; ++s) {
                sum_p += keel::norm(qam_point_rect_or_cross(s, k, is_gray));
            }
            const f64 avg_p = sum_p / as<f64>(order);
            scale = (avg_p > 0.0) ? (1.0 / keel::sqrt(avg_p)) : 1.0;
        }
        for (usize i = 0; i < n; ++i) {
            out[i] = qam_point_rect_or_cross(symbols[i], k, is_gray) * scale;
        }
        return Error::ok();
    }
    const QamGrid g = factor_qam_grid(order);
    f64 scale = 1.0;
    if (unit_power) {
        const f64 ki_f = as<f64>(g.ki);
        const f64 kq_f = as<f64>(g.kq);
        const f64 pavg = ((ki_f * ki_f - 1.0) + (kq_f * kq_f - 1.0)) / 3.0;
        scale = (pavg > 0.0) ? (1.0 / keel::sqrt(pavg)) : 1.0;
    }
    for (usize i = 0; i < n; ++i) {
        const i32 s = symbols[i];
        const i32 col = s / g.kq;
        const i32 row = s % g.kq;
        const i32 gcol = (mapping == SymbolOrder::Binary) ? col : as<i32>(from_gray(as<u32>(col)));
        const i32 grow = (mapping == SymbolOrder::Binary) ? row : as<i32>(from_gray(as<u32>(row)));
        const f64 in_phase = (2.0 * as<f64>(gcol) - as<f64>(g.ki - 1)) * scale;
        const f64 quad = (as<f64>(g.kq - 1) - 2.0 * as<f64>(grow)) * scale;
        out[i] = c64(in_phase, quad);
    }
    return Error::ok();
}

Error qam_demod(ArrayRef<c64> samples, i32 order, SymbolOrder mapping, bool unit_power,
                MutArrayRef<i32> out) noexcept {
    if (order < 4 || out.size() < samples.size()) {
        return ErrorCode::InvalidArgument;
    }
    const u32 ord_u = as<u32>(order);
    const usize n = samples.size();
    if (keel::is_power_of_two(ord_u)) {
        const i32 k = as<i32>(keel::countr_zero(ord_u));
        if ((k & 1) != 0 && k >= 5) {
            const bool is_gray = (mapping == SymbolOrder::Gray);
            f64 scale = 1.0;
            if (unit_power) {
                f64 sum_p = 0.0;
                for (i32 s = 0; s < order; ++s) {
                    sum_p += keel::norm(qam_point_rect_or_cross(s, k, is_gray));
                }
                const f64 avg_p = sum_p / as<f64>(order);
                scale = (avg_p > 0.0) ? (1.0 / keel::sqrt(avg_p)) : 1.0;
            }
            for (usize i = 0; i < n; ++i) {
                const c64 yi = samples[i];
                i32 best_s = 0;
                f64 best_d2 = Limits<f64>::infinity();
                for (i32 s = 0; s < order; ++s) {
                    const c64 pt = qam_point_rect_or_cross(s, k, is_gray) * scale;
                    const f64 dr = yi.real() - pt.real();
                    const f64 di = yi.imag() - pt.imag();
                    const f64 d2 = dr * dr + di * di;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_s = s;
                    }
                }
                out[i] = best_s;
            }
            return Error::ok();
        }
    }
    const QamGrid g = factor_qam_grid(order);
    f64 scale = 1.0;
    if (unit_power) {
        const f64 ki_f = as<f64>(g.ki);
        const f64 kq_f = as<f64>(g.kq);
        const f64 pavg = ((ki_f * ki_f - 1.0) + (kq_f * kq_f - 1.0)) / 3.0;
        scale = (pavg > 0.0) ? (1.0 / keel::sqrt(pavg)) : 1.0;
    }
    for (usize i = 0; i < n; ++i) {
        const f64 in_phase = samples[i].real() / scale;
        const f64 quad = samples[i].imag() / scale;
        const i32 gcol = clamp_rounded_i32(0.5 * (in_phase + as<f64>(g.ki - 1)), g.ki - 1);
        const i32 grow = clamp_rounded_i32(0.5 * (as<f64>(g.kq - 1) - quad), g.kq - 1);
        const i32 col = (mapping == SymbolOrder::Binary) ? gcol : as<i32>(to_gray(as<u32>(gcol)));
        const i32 row = (mapping == SymbolOrder::Binary) ? grow : as<i32>(to_gray(as<u32>(grow)));
        out[i] = col * g.kq + row;
    }
    return Error::ok();
}

Result<f64> modnorm(ArrayRef<c64> ref_constellation, NormMode mode, f64 target_power) noexcept {
    if (!keel::is_finite(target_power) || target_power < 0.0 ||
        (mode != NormMode::AveragePower && mode != NormMode::PeakPower)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = ref_constellation.size();
    if (n == 0) return ErrorCode::InvalidArgument;

    f64 scale = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 ar = keel::abs(ref_constellation[i].real());
        const f64 ai = keel::abs(ref_constellation[i].imag());
        if (!keel::is_finite(ar) || !keel::is_finite(ai)) {
            return ErrorCode::InvalidArgument;
        }
        const f64 m = keel::max(ar, ai);
        if (m > scale) scale = m;
    }
    if (scale == 0.0) return ErrorCode::InvalidArgument;
    const f64 inv_scale = 1.0 / scale;

    if (mode == NormMode::AveragePower) {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 re = ref_constellation[i].real() * inv_scale;
            const f64 im = ref_constellation[i].imag() * inv_scale;
            s += re * re + im * im;
        }
        s /= as<f64>(n);
        return (s > 0.0) ? (keel::sqrt(target_power / s) * inv_scale) : 1.0;
    }
    f64 pk = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 re = ref_constellation[i].real() * inv_scale;
        const f64 im = ref_constellation[i].imag() * inv_scale;
        const f64 p = re * re + im * im;
        if (p > pk) pk = p;
    }
    return (pk > 0.0) ? (keel::sqrt(target_power / pk) * inv_scale) : 1.0;
}

Error check_and_convert_symbols(ArrayRef<f64> x, i32 max_exclusive, MutArrayRef<i32> out) noexcept {
    if (max_exclusive <= 0 || out.size() < x.size()) return ErrorCode::InvalidArgument;
    const f64 hi = as<f64>(max_exclusive);
    for (usize i = 0u; i < x.size(); ++i) {
        const f64 xi = x[i];
        if (!keel::is_finite(xi) || !keel::is_integer(xi) || xi < 0.0 || xi >= hi) {
            return ErrorCode::OutOfRange;
        }
        out[i] = as<i32>(xi);
    }
    return Error::ok();
}

Error genqam_mod_real(ArrayRef<i32> symbols, ArrayRef<f64> constellation,
                      MutArrayRef<f64> out) noexcept {
    if (constellation.empty() || out.size() < symbols.size()) return ErrorCode::InvalidArgument;
    const i32 m = as<i32>(constellation.size());
    for (usize i = 0u; i < symbols.size(); ++i) {
        if (symbols[i] < 0 || symbols[i] >= m) return ErrorCode::OutOfRange;
        out[i] = constellation[as<usize>(symbols[i])];
    }
    return Error::ok();
}

Error scale_unit_power_real(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept {
    const usize m = in.size();
    if (out.size() < m) return ErrorCode::InvalidArgument;
    if (m == 0u) return Error::ok();
    f64 sum_p = 0.0;
    for (usize k = 0u; k < m; ++k) sum_p += in[k] * in[k];
    const f64 avg_p = sum_p / as<f64>(m);
    const f64 scale = (avg_p > 0.0) ? (1.0 / keel::sqrt(avg_p)) : 1.0;
    for (usize k = 0u; k < m; ++k) out[k] = in[k] * scale;
    return Error::ok();
}

Error scale_unit_power_complex(ArrayRef<c64> in, MutArrayRef<c64> out) noexcept {
    const usize m = in.size();
    if (out.size() < m) return ErrorCode::InvalidArgument;
    if (m == 0u) return Error::ok();
    f64 sum_p = 0.0;
    for (usize k = 0u; k < m; ++k) sum_p += keel::norm(in[k]);
    const f64 avg_p = sum_p / as<f64>(m);
    const f64 scale = (avg_p > 0.0) ? (1.0 / keel::sqrt(avg_p)) : 1.0;
    for (usize k = 0u; k < m; ++k) out[k] = in[k] * scale;
    return Error::ok();
}

Error pack_bits_to_symbols_2d(MatRef<f64> bits, usize bps, MutMatRef<f64> syms) noexcept {
    if (bps == 0u || (bits.rows() % bps) != 0u) return ErrorCode::InvalidArgument;
    const usize h = bits.rows();
    const usize w = bits.cols();
    const usize n_syms = h / bps;
    if (syms.rows() != n_syms || syms.cols() != w) return ErrorCode::InvalidArgument;
    const f64* src = bits.data();
    f64* dst = syms.data();
    for (usize c = 0u; c < w; ++c) {
        for (usize s = 0u; s < n_syms; ++s) {
            usize val = 0u;
            for (usize b = 0u; b < bps; ++b) {
                const f64 bit = src[c * h + s * bps + b];
                if (bit != 0.0 && bit != 1.0) return ErrorCode::InvalidArgument;
                val = (val << 1u) | (bit != 0.0 ? 1u : 0u);
            }
            dst[c * n_syms + s] = as<f64>(val);
        }
    }
    return Error::ok();
}

Error unpack_symbols_to_bits_2d(MatRef<f64> syms, usize bps, MutMatRef<f64> bits) noexcept {
    if (bps == 0u || bits.rows() != syms.rows() * bps || bits.cols() != syms.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_syms = syms.rows();
    const usize w = syms.cols();
    const usize h = n_syms * bps;
    const f64* src = syms.data();
    f64* dst = bits.data();
    for (usize c = 0u; c < w; ++c) {
        for (usize s = 0u; s < n_syms; ++s) {
            const f64 sv = src[c * n_syms + s];
            const usize val = (keel::is_finite(sv) && sv >= 0.0) ? as<usize>(sv) : 0u;
            for (usize b = 0u; b < bps; ++b) {
                const usize bit = (val >> (bps - 1u - b)) & 1u;
                dst[c * h + s * bps + b] = as<f64>(bit);
            }
        }
    }
    return Error::ok();
}

bool all_finite_integers_in_range(ArrayRef<f64> v, f64 lo, f64 hi) noexcept {
    for (usize i = 0u; i < v.size(); ++i) {
        const f64 x = v[i];
        if (!keel::is_finite(x) || !keel::is_integer(x) || x < lo || x > hi) {
            return false;
        }
    }
    return true;
}

bool validate_permutation_0_to_m(ArrayRef<f64> v, usize m, MutArrayRef<i32> out,
                                 Allocator* alloc) {
    if (m == 0u || v.size() != m || out.size() < m) return false;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> seen(m, 0u, scratch.allocator());
    const f64 hi = as<f64>(m);
    for (usize i = 0u; i < m; ++i) {
        const f64 x = v[i];
        if (!keel::is_finite(x) || !keel::is_integer(x) || x < 0.0 || x >= hi) {
            return false;
        }
        const usize u = as<usize>(x);
        if (seen[u] != 0u) return false;
        seen[u] = 1u;
        out[i] = as<i32>(u);
    }
    return true;
}

bool validate_msk_init_phases(ArrayRef<f64> phases) noexcept {
    for (usize i = 0u; i < phases.size(); ++i) {
        const f64 p = phases[i];
        if (!keel::is_finite(p)) return false;
        const f64 q = p / keel::kHalfPi;
        if (keel::abs(q - keel::round(q)) > 1e-12) return false;
    }
    return true;
}

Error psk_constellation(i32 order, f64 phase_offset, SymbolOrder mapping,
                        MutArrayRef<c64> out) noexcept {
    if (order < 2 || !keel::is_finite(phase_offset) || out.size() < as<usize>(order)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 dphi = kTau / as<f64>(order);
    const usize m = as<usize>(order);
    for (usize s = 0u; s < m; ++s) {
        const i32 k = symbol_to_idx(as<i32>(s), order, mapping);
        const f64 theta = dphi * as<f64>(k) + phase_offset;
        out[s] = c64(keel::cos(theta), keel::sin(theta));
    }
    return Error::ok();
}

Error qam_constellation(i32 order, SymbolOrder mapping, ArrayRef<i32> custom_map,
                        bool unit_power, MutArrayRef<c64> out) noexcept {
    if (order < 4 || !keel::is_power_of_two(as<u32>(order))) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = as<usize>(order);
    if (out.size() < m) return ErrorCode::InvalidArgument;
    const i32 k = as<i32>(keel::countr_zero(as<u32>(order)));
    if (!custom_map.empty()) {
        if (custom_map.size() != m) return ErrorCode::InvalidArgument;
        for (usize pos = 0u; pos < m; ++pos) {
            const i32 sym = custom_map[pos];
            if (sym < 0 || as<usize>(sym) >= m) return ErrorCode::InvalidArgument;
            out[as<usize>(sym)] = qam_point_rect_or_cross(as<i32>(pos), k, false);
        }
    } else {
        const bool is_gray = (mapping == SymbolOrder::Gray);
        for (usize s = 0u; s < m; ++s) {
            out[s] = qam_point_rect_or_cross(as<i32>(s), k, is_gray);
        }
    }
    if (unit_power) {
        KEEL_TRY(scale_unit_power_complex(ArrayRef<c64>(out.data(), m), out));
    }
    return Error::ok();
}

Error mil188_constellation_scaled(i32 order, bool unit_power, MutArrayRef<c64> out) noexcept {
    const ArrayRef<c64> raw = mil188_constellation(order);
    if (raw.empty() || out.size() < raw.size()) return ErrorCode::InvalidArgument;
    if (unit_power) {
        return scale_unit_power_complex(raw, out);
    }
    for (usize i = 0u; i < raw.size(); ++i) {
        out[i] = raw[i];
    }
    return Error::ok();
}

Error constellation_llr(ArrayRef<c64> samples, ArrayRef<c64> constellation, f64 noise_var,
                        SoftDemodMode mode, MutArrayRef<f64> out_llr) noexcept {
    const usize m = constellation.size();
    if (m < 2u || !keel::is_power_of_two(m) || !keel::is_finite(noise_var) || !(noise_var > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize k = as<usize>(keel::countr_zero(as<u64>(m)));
    const usize n = samples.size();
    if (out_llr.size() < n * k) return ErrorCode::InvalidArgument;
    const f64 inv_n0 = -1.0 / noise_var;
    const bool approx = (mode == SoftDemodMode::ApproxLlr);

    for (usize idx = 0u; idx < n; ++idx) {
        const c64 y = samples[idx];
        for (usize j = 0u; j < k; ++j) {
            const usize mask = usize(1) << (k - 1u - j);
            f64 m0 = -Limits<f64>::infinity();
            f64 m1 = -Limits<f64>::infinity();
            for (usize s = 0u; s < m; ++s) {
                const f64 dr = y.real() - constellation[s].real();
                const f64 di = y.imag() - constellation[s].imag();
                const f64 metric = (dr * dr + di * di) * inv_n0;
                if ((s & mask) == 0u) {
                    if (metric > m0) m0 = metric;
                } else {
                    if (metric > m1) m1 = metric;
                }
            }
            if (approx) {
                out_llr[idx * k + j] = m0 - m1;
            } else {
                f64 s0 = 0.0;
                f64 s1 = 0.0;
                for (usize s = 0u; s < m; ++s) {
                    const f64 dr = y.real() - constellation[s].real();
                    const f64 di = y.imag() - constellation[s].imag();
                    const f64 metric = (dr * dr + di * di) * inv_n0;
                    if ((s & mask) == 0u) {
                        s0 += keel::exp(metric - m0);
                    } else {
                        s1 += keel::exp(metric - m1);
                    }
                }
                out_llr[idx * k + j] = (m0 + keel::log(s0)) - (m1 + keel::log(s1));
            }
        }
    }
    return Error::ok();
}

Error dpsk_mod_2d(MatRef<i32> syms, i32 order, f64 phase_rot, SymbolOrder mapping,
                  MutMatRef<c64> out) noexcept {
    const usize rows = syms.rows();
    const usize cols = syms.cols();
    if (order < 2 || !keel::is_finite(phase_rot) || out.rows() != rows || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const i32* src = syms.data();
    c64* dst = out.data();
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY(dpsk_mod(ArrayRef<i32>(src + c * rows, rows), order, phase_rot, mapping,
                          MutArrayRef<c64>(dst + c * rows, rows)));
    }
    return Error::ok();
}

Error dpsk_demod_2d(MatRef<c64> samples, i32 order, f64 phase_rot, SymbolOrder mapping,
                    MutMatRef<i32> out) noexcept {
    const usize rows = samples.rows();
    const usize cols = samples.cols();
    if (order < 2 || !keel::is_finite(phase_rot) || out.rows() != rows || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const c64* src = samples.data();
    i32* dst = out.data();
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY(dpsk_demod(ArrayRef<c64>(src + c * rows, rows), order, phase_rot, mapping,
                            MutArrayRef<i32>(dst + c * rows, rows)));
    }
    return Error::ok();
}

} // namespace stem::comm
