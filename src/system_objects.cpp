#include "stem/comm.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"
#include "keel/number.h"
#include "keel/utf8.h"

using namespace keel;

namespace stem::comm {

namespace {

inline i32 round_to_i32(f64 v) noexcept {
    return as<i32>(keel::round_i64(v));
}

Array<u8> compute_crc_bits(ByteRef msg, ByteRef poly, Allocator* alloc) {
    const usize deg = (poly.size() > 1u) ? (poly.size() - 1u) : 0u;
    Array<u8> reg(deg, 0u, alloc);
    if (deg == 0u) return reg;
    const usize total = msg.size() + deg;
    for (usize t = 0u; t < total; ++t) {
        const u8 in_bit = (t < msg.size()) ? as<u8>(msg[t] & 1u) : 0u;
        const u8 top = reg[0];
        for (usize j = 0u; j + 1u < deg; ++j) reg[j] = reg[j + 1u];
        reg[deg - 1u] = in_bit;
        if (top != 0u) {
            for (usize j = 0u; j < deg; ++j) reg[j] ^= poly[j + 1u];
        }
    }
    return reg;
}

} // namespace

ArrayRef<i32> barker_seq(i32 len) noexcept {
    static constexpr i32 kB1[] = {-1};
    static constexpr i32 kB2[] = {-1, 1};
    static constexpr i32 kB3[] = {-1, -1, 1};
    static constexpr i32 kB4[] = {-1, -1, 1, -1};
    static constexpr i32 kB5[] = {-1, -1, -1, 1, -1};
    static constexpr i32 kB7[] = {-1, -1, -1, 1, 1, -1, 1};
    static constexpr i32 kB11[] = {-1, -1, -1, 1, 1, 1, -1, 1, 1, -1, 1};
    static constexpr i32 kB13[] = {-1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1};
    switch (len) {
    case 1: return ArrayRef<i32>(kB1, 1u);
    case 2: return ArrayRef<i32>(kB2, 2u);
    case 3: return ArrayRef<i32>(kB3, 3u);
    case 4: return ArrayRef<i32>(kB4, 4u);
    case 5: return ArrayRef<i32>(kB5, 5u);
    case 7: return ArrayRef<i32>(kB7, 7u);
    case 11: return ArrayRef<i32>(kB11, 11u);
    case 13: return ArrayRef<i32>(kB13, 13u);
    default: return {};
    }
}

Error barker_step(i32 len, usize& cursor, MutArrayRef<f64> out) noexcept {
    const ArrayRef<i32> seq = barker_seq(len);
    if (seq.empty()) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < out.size(); ++i) {
        out[i] = as<f64>(seq[cursor % seq.size()]);
        cursor = (cursor + 1u) % seq.size();
    }
    return Error::ok();
}

Error dbpsk_mod_step(MatRef<f64> x, f64 phase_rot, f64& prev_phase, MutMatRef<c64> out) noexcept {
    const usize nr = x.rows();
    const usize nc = x.cols();
    if (out.rows() != nr || out.cols() != nc) return ErrorCode::InvalidArgument;
    const f64* src = x.data();
    c64* dst = out.data();
    for (usize c = 0u; c < nc; ++c) {
        f64 ph = (c == 0u) ? prev_phase : 0.0;
        for (usize r = 0u; r < nr; ++r) {
            const usize idx = r + c * nr;
            const i32 b = round_to_i32(src[idx]) & 1;
            ph += phase_rot + as<f64>(b) * kPi;
            dst[idx] = c64(keel::cos(ph), keel::sin(ph));
        }
        if (c == 0u) prev_phase = ph;
    }
    return Error::ok();
}

Error dbpsk_demod_step(MatRef<c64> x, f64 phase_rot, c64& prev_sym, MutMatRef<f64> out) noexcept {
    const usize nr = x.rows();
    const usize nc = x.cols();
    if (out.rows() != nr || out.cols() != nc) return ErrorCode::InvalidArgument;
    const c64* src = x.data();
    f64* dst = out.data();
    for (usize c = 0u; c < nc; ++c) {
        c64 prev = (c == 0u) ? prev_sym : c64(1.0, 0.0);
        for (usize r = 0u; r < nr; ++r) {
            const usize idx = r + c * nr;
            const c64 cur = src[idx];
            const c64 prod(prev.real() * cur.real() + prev.imag() * cur.imag(),
                           prev.real() * cur.imag() - prev.imag() * cur.real());
            const f64 ang = keel::atan2(prod.imag(), prod.real()) - phase_rot;
            dst[idx] = (keel::cos(ang) >= 0.0) ? 0.0 : 1.0;
            prev = cur;
        }
        if (c == 0u) prev_sym = prev;
    }
    return Error::ok();
}

Error qpsk_mod_step(MatRef<f64> x, f64 phase_offset, bool bit_input, bool gray,
                    MutMatRef<c64> out) noexcept {
    static constexpr i32 kGrayToIdx[4] = {0, 1, 3, 2};
    const usize nr = x.rows();
    const usize nc = x.cols();
    const f64* src = x.data();
    c64* dst = out.data();
    if (bit_input) {
        if ((nr % 2u) != 0u) return ErrorCode::InvalidArgument;
        const usize out_rows = nr / 2u;
        if (out.rows() != out_rows || out.cols() != nc) return ErrorCode::InvalidArgument;
        for (usize c = 0u; c < nc; ++c) {
            for (usize r = 0u; r < out_rows; ++r) {
                const i32 b0 = round_to_i32(src[2u * r + c * nr]) & 1;
                const i32 b1 = round_to_i32(src[2u * r + 1u + c * nr]) & 1;
                const i32 sym = (b0 << 1) | b1;
                const i32 idx = gray ? kGrayToIdx[sym] : sym;
                const f64 ang = phase_offset + as<f64>(idx) * (kPi * 0.5);
                dst[r + c * out_rows] = c64(keel::cos(ang), keel::sin(ang));
            }
        }
    } else {
        if (out.rows() != nr || out.cols() != nc) return ErrorCode::InvalidArgument;
        for (usize i = 0u; i < nr * nc; ++i) {
            const i32 sym = round_to_i32(src[i]) & 3;
            const i32 idx = gray ? kGrayToIdx[sym] : sym;
            const f64 ang = phase_offset + as<f64>(idx) * (kPi * 0.5);
            dst[i] = c64(keel::cos(ang), keel::sin(ang));
        }
    }
    return Error::ok();
}

Error qpsk_demod_step(MatRef<c64> x, f64 phase_offset, bool bit_output, bool gray,
                      MutMatRef<f64> out) noexcept {
    static constexpr i32 kIdxToGray[4] = {0, 1, 3, 2};
    auto decode_sym = [&](c64 z) -> i32 {
        f64 ang = keel::atan2(z.imag(), z.real()) - phase_offset;
        while (ang < 0.0) ang += kTau;
        const i32 q = round_to_i32(ang / (kPi * 0.5)) & 3;
        return gray ? kIdxToGray[q] : q;
    };
    const usize nr = x.rows();
    const usize nc = x.cols();
    const c64* src = x.data();
    f64* dst = out.data();
    if (bit_output) {
        const usize out_rows = nr * 2u;
        if (out.rows() != out_rows || out.cols() != nc) return ErrorCode::InvalidArgument;
        for (usize c = 0u; c < nc; ++c) {
            for (usize r = 0u; r < nr; ++r) {
                const i32 sym = decode_sym(src[r + c * nr]);
                dst[2u * r + c * out_rows] = as<f64>((sym >> 1) & 1);
                dst[2u * r + 1u + c * out_rows] = as<f64>(sym & 1);
            }
        }
    } else {
        if (out.rows() != nr || out.cols() != nc) return ErrorCode::InvalidArgument;
        for (usize i = 0u; i < nr * nc; ++i) {
            dst[i] = as<f64>(decode_sym(src[i]));
        }
    }
    return Error::ok();
}

Result<Array<f64>> rcos_filter_taps(f64 rolloff, i32 span, i32 sps, bool sqrt_shape, f64 gain,
                                    Allocator* alloc) {
    const usize sp = as<usize>(keel::max(1, span));
    const usize os = as<usize>(keel::max(1, sps));
    const usize n = sp * os + 1u;
    Array<f64> taps(n, 0.0, alloc);
    KEEL_TRY(rcos_design(rolloff, sp, os, sqrt_shape ? RcosShape::Sqrt : RcosShape::Normal,
                         taps.as_mut_ref()));
    for (usize k = 0u; k < n; ++k) taps[k] *= gain;
    return taps;
}

Error rcos_tx_step(MatRef<c64> x, ArrayRef<f64> taps, usize sps, MutMatRef<c64> delay_state,
                   MutMatRef<c64> out) noexcept {
    const usize nr = x.rows();
    const usize nc = x.cols();
    const usize l = keel::max(usize{1}, sps);
    const usize out_rows = nr * l;
    const usize hist_len = (taps.size() > 0u) ? (taps.size() - 1u) : 0u;
    if (taps.empty() || delay_state.rows() != hist_len || delay_state.cols() != nc ||
        out.rows() != out_rows || out.cols() != nc) {
        return ErrorCode::InvalidArgument;
    }
    const c64* src = x.data();
    c64* del = delay_state.data();
    c64* dst = out.data();
    for (usize ch = 0u; ch < nc; ++ch) {
        c64* buf = del + ch * hist_len;
        for (usize r = 0u; r < nr; ++r) {
            const c64 xin = src[r + ch * nr];
            for (usize sub = 0u; sub < l; ++sub) {
                const c64 s = (sub == 0u) ? xin : c64(0.0, 0.0);
                c64 acc(taps[0] * s.real(), taps[0] * s.imag());
                for (usize k = 0u; k < hist_len; ++k) {
                    acc += c64(taps[k + 1u] * buf[k].real(), taps[k + 1u] * buf[k].imag());
                }
                for (usize k = hist_len; k > 1u; --k) buf[k - 1u] = buf[k - 2u];
                if (hist_len > 0u) buf[0] = s;
                dst[(r * l + sub) + ch * out_rows] = acc;
            }
        }
    }
    return Error::ok();
}

Error rcos_rx_step(MatRef<c64> x, ArrayRef<f64> taps, usize decimation, usize decimation_offset,
                   MutMatRef<c64> delay_state, MutMatRef<c64> out) noexcept {
    const usize nr = x.rows();
    const usize nc = x.cols();
    const usize d = keel::max(usize{1}, decimation);
    const usize off = decimation_offset % d;
    const usize out_rows = nr / d;
    const usize hist_len = (taps.size() > 0u) ? (taps.size() - 1u) : 0u;
    if (taps.empty() || delay_state.rows() != hist_len || delay_state.cols() != nc ||
        out.rows() != out_rows || out.cols() != nc) {
        return ErrorCode::InvalidArgument;
    }
    const c64* src = x.data();
    c64* del = delay_state.data();
    c64* dst = out.data();
    for (usize ch = 0u; ch < nc; ++ch) {
        c64* buf = del + ch * hist_len;
        usize out_r = 0u;
        for (usize r = 0u; r < nr; ++r) {
            const c64 s = src[r + ch * nr];
            c64 acc(taps[0] * s.real(), taps[0] * s.imag());
            for (usize k = 0u; k < hist_len; ++k) {
                acc += c64(taps[k + 1u] * buf[k].real(), taps[k + 1u] * buf[k].imag());
            }
            for (usize k = hist_len; k > 1u; --k) buf[k - 1u] = buf[k - 2u];
            if (hist_len > 0u) buf[0] = s;
            if ((r % d) == off && out_r < out_rows) {
                dst[out_r + ch * out_rows] = acc;
                ++out_r;
            }
        }
    }
    return Error::ok();
}

Result<Array<u8>> crc_parse_poly_text(StringRef text, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<i32> exps(scratch.allocator());
    i32 max_exp = 0;
    usize i = 0u;
    while (i < text.size()) {
        while (i < text.size() && (keel::is_ascii_space(text[i]) || text[i] == '+')) ++i;
        if (i >= text.size()) break;
        if (text[i] == 'z' || text[i] == 'Z' || text[i] == 'x' || text[i] == 'X') {
            ++i;
            while (i < text.size() && keel::is_ascii_space(text[i])) ++i;
            i32 e = 1;
            if (i < text.size() && text[i] == '^') {
                ++i;
                while (i < text.size() && keel::is_ascii_space(text[i])) ++i;
                const usize start = i;
                while (i < text.size() && keel::is_ascii_digit(text[i])) ++i;
                if (const auto parsed = keel::parse_i64(text.substr(start, i - start)); parsed.is_ok()) {
                    e = as<i32>(parsed.value());
                }
            }
            exps.push_back(e);
            if (e > max_exp) max_exp = e;
        } else if (keel::is_ascii_digit(text[i])) {
            const usize start = i;
            while (i < text.size() && keel::is_ascii_digit(text[i])) ++i;
            if (const auto parsed = keel::parse_i64(text.substr(start, i - start));
                parsed.is_ok() && parsed.value() != 0) {
                exps.push_back(0);
            }
        } else {
            ++i;
        }
    }
    Array<u8> poly(as<usize>(max_exp + 1), 0u, alloc);
    for (usize k = 0u; k < exps.size(); ++k) {
        const usize idx = as<usize>(max_exp - exps[k]);
        poly[idx] ^= 1u;
    }
    return poly;
}

Result<Array<u8>> crc_parse_poly_numeric(ArrayRef<f64> vals, Allocator* alloc) {
    bool all_binary = true;
    for (usize k = 0u; k < vals.size(); ++k) {
        if (vals[k] != 0.0 && vals[k] != 1.0) {
            all_binary = false;
            break;
        }
    }
    if (all_binary && vals.size() >= 2u && vals[0] == 1.0) {
        Array<u8> poly(alloc);
        poly.reserve(vals.size());
        for (usize k = 0u; k < vals.size(); ++k) {
            poly.push_back(as<u8>(round_to_i32(vals[k]) & 1));
        }
        return poly;
    }
    i32 max_exp = 0;
    for (usize k = 0u; k < vals.size(); ++k) {
        const i32 e = round_to_i32(vals[k]);
        if (e > max_exp) max_exp = e;
    }
    Array<u8> poly(as<usize>(max_exp + 1), 0u, alloc);
    for (usize k = 0u; k < vals.size(); ++k) {
        const i32 e = round_to_i32(vals[k]);
        if (e >= 0) poly[as<usize>(max_exp - e)] ^= 1u;
    }
    return poly;
}

Error crc_generate(ByteRef msg_bits, ByteRef poly, MutByteRef out_bits, Allocator* alloc) {
    const usize deg = (poly.size() > 1u) ? (poly.size() - 1u) : 0u;
    if (out_bits.size() < msg_bits.size() + deg) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = get_scratch(alloc);
    const Array<u8> crc = compute_crc_bits(msg_bits, poly, scratch.allocator());
    for (usize i = 0u; i < msg_bits.size(); ++i) out_bits[i] = as<u8>(msg_bits[i] & 1u);
    for (usize i = 0u; i < deg; ++i) out_bits[msg_bits.size() + i] = crc[i];
    return Error::ok();
}

Error crc_detect(ByteRef in_bits, ByteRef poly, MutByteRef out_msg, bool& err_flag,
                 Allocator* alloc) {
    const usize deg = (poly.size() > 1u) ? (poly.size() - 1u) : 0u;
    if (in_bits.size() < deg) return ErrorCode::InvalidArgument;
    const usize msg_len = in_bits.size() - deg;
    if (out_msg.size() < msg_len) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = get_scratch(alloc);
    const Array<u8> expected =
        compute_crc_bits(ByteRef(in_bits.data(), msg_len), poly, scratch.allocator());
    err_flag = false;
    for (usize i = 0u; i < deg; ++i) {
        if (expected[i] != (in_bits[msg_len + i] & 1u)) {
            err_flag = true;
            break;
        }
    }
    for (usize i = 0u; i < msg_len; ++i) out_msg[i] = as<u8>(in_bits[i] & 1u);
    return Error::ok();
}

void symbol_sync_reset(SymbolSyncState& st) noexcept {
    for (usize i = 0u; i < 3u; ++i) st.interp_buf[i] = c64(0.0, 0.0);
    for (usize i = 0u; i < 4u; ++i) st.ted_buf[i] = c64(0.0, 0.0);
    st.loop_filt_state = 0.0;
    st.loop_prev_in = 0.0;
    st.nco_counter = 0.0;
    st.mu = 0.0;
    st.prev_strobe = false;
    st.strobe_history = 0;
}

Error symbol_sync_step(ArrayRef<c64> x, i32 sps, f64 damping, f64 norm_loop_bw, f64 detector_gain,
                       bool is_gardner, SymbolSyncState& st, Array<c64>& out_syms,
                       Array<f64>* out_terr) {
    const usize n = x.size();
    const f64 sps_f = as<f64>(keel::max(2, sps));
    const f64 zeta = (damping > 0.0) ? damping : 1.0;
    const f64 bn = (norm_loop_bw > 0.0) ? norm_loop_bw : 0.01;
    const f64 kp = (detector_gain != 0.0) ? detector_gain : 2.7;
    const f64 theta = bn / (sps_f * (zeta + 0.25 / zeta));
    const f64 d = (1.0 + 2.0 * zeta * theta + theta * theta) * kp;
    const f64 k1 = (4.0 * zeta * theta) / d;
    const f64 k2 = (4.0 * theta * theta) / d;

    out_syms.clear();
    out_syms.reserve(n / as<usize>(keel::max(1, sps)) + 4u);
    if (out_terr) {
        out_terr->clear();
        out_terr->reserve(n);
    }

    auto sgn = [](f64 v) noexcept -> f64 { return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0); };
    for (usize i = 0u; i < n; ++i) {
        const c64 xin = x[i];
        const c64 x0 = xin;
        const c64 x1 = st.interp_buf[0];
        const c64 x2 = st.interp_buf[1];
        const c64 x3 = st.interp_buf[2];
        const c64 v2(0.5 * (x0.real() - x1.real() - x2.real() + x3.real()),
                     0.5 * (x0.imag() - x1.imag() - x2.imag() + x3.imag()));
        const c64 v1(-0.5 * x0.real() + 1.5 * x1.real() - 0.5 * x2.real() - 0.5 * x3.real(),
                     -0.5 * x0.imag() + 1.5 * x1.imag() - 0.5 * x2.imag() - 0.5 * x3.imag());
        const c64 v0 = x2;
        const c64 int_out((v2.real() * st.mu + v1.real()) * st.mu + v0.real(),
                          (v2.imag() * st.mu + v1.imag()) * st.mu + v0.imag());

        st.interp_buf[2] = st.interp_buf[1];
        st.interp_buf[1] = st.interp_buf[0];
        st.interp_buf[0] = xin;

        f64 e = 0.0;
        if (st.prev_strobe) {
            out_syms.push_back(int_out);
            const c64 y_prev = st.ted_buf[1];
            const c64 y_mid = st.ted_buf[0];
            if (is_gardner) {
                e = y_mid.real() * (y_prev.real() - int_out.real()) +
                    y_mid.imag() * (y_prev.imag() - int_out.imag());
            } else {
                e = y_mid.real() * (sgn(y_prev.real()) - sgn(int_out.real())) +
                    y_mid.imag() * (sgn(y_prev.imag()) - sgn(int_out.imag()));
            }
        }
        if (out_terr) out_terr->push_back(st.mu);

        st.ted_buf[1] = st.ted_buf[0];
        st.ted_buf[0] = int_out;

        const f64 loop_out = st.loop_filt_state + k1 * e;
        st.loop_filt_state += k2 * e;

        const f64 w = (1.0 / sps_f) + loop_out;
        const f64 next_counter = st.nco_counter - w;
        if (next_counter < 0.0) {
            st.prev_strobe = true;
            st.mu = (w > 1e-12) ? (st.nco_counter / w) : 0.0;
            st.mu = keel::clamp(st.mu, 0.0, 1.0);
            st.nco_counter = next_counter + 1.0;
        } else {
            st.prev_strobe = false;
            st.nco_counter = next_counter;
        }
    }
    return Error::ok();
}

} // namespace stem::comm
