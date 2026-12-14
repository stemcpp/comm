#include "stem/comm.h"

#include "keel/math.h"

using namespace keel;

namespace stem::comm {

namespace {

[[nodiscard]] u64 popcount64(u64 x) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return as<u64>(__builtin_popcountll(x));
#else
    u64 c = 0;
    while (x != 0) {
        c += (x & 1ULL);
        x >>= 1u;
    }
    return c;
#endif
}

} // namespace

Error scramble(ByteRef in_bits, ByteRef poly, MutByteRef state, MutByteRef out_bits) noexcept {
    if (poly.size() < 2 || poly[0] == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize deg = poly.size() - 1;
    if (state.size() != deg || out_bits.size() < in_bits.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0; k < in_bits.size(); ++k) {
        u8 fb = 0;
        for (usize i = 1; i <= deg; ++i) {
            if (poly[i] != 0) {
                fb ^= (state[i - 1] & 1u);
            }
        }
        const u8 yk = as<u8>((in_bits[k] & 1u) ^ fb);
        out_bits[k] = yk;
        for (usize i = deg; i-- > 1;) {
            state[i] = state[i - 1];
        }
        state[0] = yk;
    }
    return Error::ok();
}

Error descramble(ByteRef in_bits, ByteRef poly, MutByteRef state, MutByteRef out_bits) noexcept {
    if (poly.size() < 2 || poly[0] == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize deg = poly.size() - 1;
    if (state.size() != deg || out_bits.size() < in_bits.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0; k < in_bits.size(); ++k) {
        const u8 yk = as<u8>(in_bits[k] & 1u);
        u8 fb = 0;
        for (usize i = 1; i <= deg; ++i) {
            if (poly[i] != 0) {
                fb ^= (state[i - 1] & 1u);
            }
        }
        out_bits[k] = as<u8>(yk ^ fb);
        for (usize i = deg; i-- > 1;) {
            state[i] = state[i - 1];
        }
        state[0] = yk;
    }
    return Error::ok();
}

Result<ErrorStats> bit_error_rate(ArrayRef<u64> a, ArrayRef<u64> b,
                                  i32 bits_per_symbol) noexcept {
    if (a.size() != b.size() || bits_per_symbol > 64) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.size();
    if (n == 0) {
        return ErrorStats{0, 0.0};
    }
    i32 k_bits = bits_per_symbol;
    if (k_bits < 1) {
        u64 mx = 0;
        for (usize i = 0; i < n; ++i) {
            mx = keel::max(mx, keel::max(a[i], b[i]));
        }
        k_bits = 1;
        while (k_bits < 64 && (u64{1} << as<u32>(k_bits)) <= mx) {
            ++k_bits;
        }
    }
    u64 total = 0;
    for (usize i = 0; i < n; ++i) {
        total += popcount64(a[i] ^ b[i]);
    }
    const f64 total_bits = as<f64>(n) * as<f64>(k_bits);
    const f64 ratio = (total_bits > 0.0) ? (as<f64>(total) / total_bits) : 0.0;
    return ErrorStats{total, ratio};
}

Result<ErrorStats> sym_error_rate(ArrayRef<f64> a, ArrayRef<f64> b) noexcept {
    if (a.size() != b.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.size();
    if (n == 0) {
        return ErrorStats{0, 0.0};
    }
    u64 count = 0;
    for (usize i = 0; i < n; ++i) {
        if (keel::is_nan(a[i]) || keel::is_nan(b[i])) {
            return ErrorCode::InvalidArgument;
        }
        if (a[i] != b[i]) {
            ++count;
        }
    }
    return ErrorStats{count, as<f64>(count) / as<f64>(n)};
}

Error bit_to_int(ArrayRef<f64> bits, i32 n_bits, bool msb_first, MutArrayRef<f64> out) noexcept {
    if (n_bits <= 0 || n_bits > 64) return ErrorCode::InvalidArgument;
    const usize un = as<usize>(n_bits);
    if ((bits.size() % un) != 0u) return ErrorCode::InvalidArgument;
    const usize m = bits.size() / un;
    if (out.size() < m) return ErrorCode::InvalidArgument;
    for (usize k = 0u; k < m; ++k) {
        u64 v = 0u;
        for (usize j = 0u; j < un; ++j) {
            const usize bit_idx = k * un + (msb_first ? j : (un - 1u - j));
            const u64 b = as<u64>(as<i64>(bits[bit_idx])) & 1u;
            v = (v << 1u) | b;
        }
        out[k] = as<f64>(v);
    }
    return Error::ok();
}

Error int_to_bit(ArrayRef<f64> ints, i32 n_bits, bool msb_first, MutMatRef<f64> out) noexcept {
    if (n_bits <= 0 || n_bits > 64) return ErrorCode::InvalidArgument;
    const usize un = as<usize>(n_bits);
    const usize m = ints.size();
    if (out.rows() != un || out.cols() != m) return ErrorCode::InvalidArgument;
    f64* dst = out.data();
    for (usize k = 0u; k < m; ++k) {
        const u64 v = as<u64>(as<i64>(ints[k]));
        for (usize j = 0u; j < un; ++j) {
            const u32 bit_pos = as<u32>(msb_first ? (un - 1u - j) : j);
            dst[k * un + j] = as<f64>((v >> bit_pos) & 1u);
        }
    }
    return Error::ok();
}

Error bi2de_2d(MatRef<f64> digits, i32 base, bool msb_first, MutArrayRef<f64> out) noexcept {
    if (base < 2) return ErrorCode::InvalidArgument;
    const usize rows = digits.rows();
    const usize cols = digits.cols();
    if (out.size() < rows) return ErrorCode::InvalidArgument;
    const f64* src = digits.data();
    const f64 base_f = as<f64>(base);
    for (usize i = 0u; i < rows * cols; ++i) {
        const f64 d = src[i];
        if (!keel::is_finite(d) || !keel::is_integer(d) || d < 0.0 || d >= base_f) {
            return ErrorCode::OutOfRange;
        }
    }
    const u64 base_u = as<u64>(base);
    for (usize r = 0u; r < rows; ++r) {
        u64 v_u = 0u;
        u64 pwr_u = 1u;
        f64 v_f = 0.0;
        f64 pwr_f = 1.0;
        bool overflow_u64 = false;
        for (usize c = 0u; c < cols; ++c) {
            const usize idx = msb_first ? (cols - 1u - c) : c;
            const i64 d_i = as<i64>(src[r + idx * rows]);
            if (!overflow_u64 && d_i >= 0) {
                const u64 d_u = as<u64>(d_i);
                if (d_u == 0u || pwr_u <= (Limits<u64>::kMax - v_u) / d_u) {
                    v_u += d_u * pwr_u;
                    if (c + 1u < cols) {
                        if (pwr_u <= Limits<u64>::kMax / base_u) {
                            pwr_u *= base_u;
                        } else {
                            overflow_u64 = true;
                            v_f = as<f64>(v_u);
                            pwr_f = as<f64>(pwr_u) * base_f;
                        }
                    }
                    continue;
                }
                overflow_u64 = true;
                v_f = as<f64>(v_u);
                pwr_f = as<f64>(pwr_u);
            } else if (!overflow_u64) {
                overflow_u64 = true;
                v_f = as<f64>(v_u);
                pwr_f = as<f64>(pwr_u);
            }
            v_f += as<f64>(d_i) * pwr_f;
            pwr_f *= base_f;
        }
        out[r] = overflow_u64 ? v_f : as<f64>(v_u);
    }
    return Error::ok();
}

usize de2bi_auto_width(ArrayRef<f64> vals, i32 base) noexcept {
    if (base < 2) return 1u;
    const u64 ub = as<u64>(base);
    u64 mx = 0u;
    for (usize i = 0u; i < vals.size(); ++i) {
        const u64 v = as<u64>(as<i64>(vals[i]));
        if (v > mx) mx = v;
    }
    usize width = 0u;
    while (mx > 0u) {
        ++width;
        mx /= ub;
    }
    return (width == 0u) ? 1u : width;
}

Error de2bi_2d(ArrayRef<f64> vals, usize width, i32 base, bool msb_first,
               MutMatRef<f64> out) noexcept {
    if (base < 2 || width == 0u) return ErrorCode::InvalidArgument;
    const usize rows = vals.size();
    if (out.rows() != rows || out.cols() != width) return ErrorCode::InvalidArgument;
    f64* dst = out.data();
    const u64 ub = as<u64>(base);
    for (usize r = 0u; r < rows; ++r) {
        u64 v = as<u64>(as<i64>(vals[r]));
        for (usize j = 0u; j < width; ++j) {
            const usize col = msb_first ? (width - 1u - j) : j;
            dst[r + col * rows] = as<f64>(v % ub);
            v /= ub;
        }
    }
    return Error::ok();
}

Error vec2mat_rowmajor(ArrayRef<f64> v, usize cols, f64 pad_val, MutMatRef<f64> out) noexcept {
    if (cols == 0u) return ErrorCode::InvalidArgument;
    const usize len = v.size();
    const usize rows = (len + cols - 1u) / cols;
    if (out.rows() != rows || out.cols() != cols) return ErrorCode::InvalidArgument;
    f64* dst = out.data();
    for (usize r = 0u; r < rows; ++r) {
        for (usize c = 0u; c < cols; ++c) {
            const usize lin = r * cols + c;
            dst[r + c * rows] = (lin < len) ? v[lin] : pad_val;
        }
    }
    return Error::ok();
}

Error int_to_bit_2d(MatRef<f64> ints, i32 n_bits, bool msb_first, MutMatRef<f64> out) noexcept {
    if (n_bits <= 0 || n_bits > 64) return ErrorCode::InvalidArgument;
    const usize un = as<usize>(n_bits);
    const usize h = ints.rows();
    const usize w = ints.cols();
    if (out.rows() != h * un || out.cols() != w) return ErrorCode::InvalidArgument;
    const f64* src = ints.data();
    f64* dst = out.data();
    const usize oh = h * un;
    for (usize c = 0u; c < w; ++c) {
        for (usize r = 0u; r < h; ++r) {
            const f64 fv = src[c * h + r];
            const u64 v = (fv < 0.0) ? as<u64>(as<i64>(keel::round(fv)))
                                     : as<u64>(keel::round(fv));
            for (usize b = 0u; b < un; ++b) {
                const u32 bit_pos = as<u32>(msb_first ? (un - 1u - b) : b);
                dst[c * oh + r * un + b] = as<f64>((v >> bit_pos) & 1ULL);
            }
        }
    }
    return Error::ok();
}

Error bit_to_int_2d(MatRef<f64> bits, i32 n_bits, bool msb_first, bool is_signed,
                    MutMatRef<f64> out) noexcept {
    if (n_bits <= 0 || n_bits > 64) return ErrorCode::InvalidArgument;
    const usize un = as<usize>(n_bits);
    const usize h = bits.rows();
    const usize w = bits.cols();
    if ((h % un) != 0u) return ErrorCode::InvalidArgument;
    const usize oh = h / un;
    if (out.rows() != oh || out.cols() != w) return ErrorCode::InvalidArgument;
    const f64* src = bits.data();
    f64* dst = out.data();
    const u64 sign_bit = (n_bits < 64) ? (1ULL << as<u32>(n_bits - 1)) : (1ULL << 63);
    const u64 sign_ext = (n_bits < 64) ? (~0ULL << as<u32>(n_bits)) : 0ULL;
    for (usize c = 0u; c < w; ++c) {
        for (usize r = 0u; r < oh; ++r) {
            u64 v = 0ULL;
            for (usize b = 0u; b < un; ++b) {
                const usize src_row = r * un + (msb_first ? b : (un - 1u - b));
                const f64 bit = src[c * h + src_row];
                if (bit != 0.0 && bit != 1.0) return ErrorCode::InvalidArgument;
                v = (v << 1u) | (bit != 0.0 ? 1ULL : 0ULL);
            }
            if (is_signed && ((v & sign_bit) != 0ULL)) {
                v |= sign_ext;
                dst[c * oh + r] = as<f64>(as<i64>(v));
            } else {
                dst[c * oh + r] = as<f64>(v);
            }
        }
    }
    return Error::ok();
}

bool validate_nonneg_integers(ArrayRef<f64> v) noexcept {
    for (usize i = 0u; i < v.size(); ++i) {
        const f64 x = v[i];
        if (!keel::is_finite(x) || !keel::is_integer(x) || x < 0.0) return false;
    }
    return true;
}

Error vec2mat_rowmajor_complex(ArrayRef<c64> v, usize cols, c64 pad_val, MutMatRef<c64> out) noexcept {
    if (cols == 0u) return ErrorCode::InvalidArgument;
    const usize len = v.size();
    const usize rows = (len + cols - 1u) / cols;
    if (out.rows() != rows || out.cols() != cols) return ErrorCode::InvalidArgument;
    c64* dst = out.data();
    for (usize r = 0u; r < rows; ++r) {
        for (usize c = 0u; c < cols; ++c) {
            const usize lin = r * cols + c;
            dst[r + c * rows] = (lin < len) ? v[lin] : pad_val;
        }
    }
    return Error::ok();
}

Result<ErrorStats> bit_error_rate_f64(ArrayRef<f64> a, ArrayRef<f64> b,
                                      i32 bits_per_symbol) noexcept {
    if (a.size() != b.size() || bits_per_symbol > 64) return ErrorCode::InvalidArgument;
    const usize n = a.size();
    for (usize i = 0u; i < n; ++i) {
        if (a[i] < 0.0 || b[i] < 0.0 || !keel::is_finite(a[i]) || !keel::is_finite(b[i])) {
            return ErrorCode::OutOfRange;
        }
    }
    if (n == 0u) return ErrorStats{0u, 0.0};
    i32 k_bits = bits_per_symbol;
    if (k_bits < 1) {
        u64 mx = 0u;
        for (usize i = 0u; i < n; ++i) {
            const u64 av = as<u64>(a[i]);
            const u64 bv = as<u64>(b[i]);
            mx = keel::max(mx, keel::max(av, bv));
        }
        k_bits = 1;
        while (k_bits < 64 && (u64{1} << as<u32>(k_bits)) <= mx) ++k_bits;
    }
    u64 total = 0u;
    for (usize i = 0u; i < n; ++i) {
        total += popcount64(as<u64>(a[i]) ^ as<u64>(b[i]));
    }
    const f64 total_bits = as<f64>(n) * as<f64>(k_bits);
    return ErrorStats{total, (total_bits > 0.0) ? (as<f64>(total) / total_bits) : 0.0};
}

Error sym_error_rate_cols(MatRef<f64> a, MatRef<f64> b, MutArrayRef<f64> counts,
                          MutArrayRef<f64> ratios) noexcept {
    const usize r = a.rows();
    const usize c = a.cols();
    if (b.rows() != r || b.cols() != c || counts.size() < c || ratios.size() < c) {
        return ErrorCode::InvalidArgument;
    }
    const f64* ap = a.data();
    const f64* bp = b.data();
    for (usize j = 0u; j < c; ++j) {
        const Result<ErrorStats> res = sym_error_rate({ap + j * r, r}, {bp + j * r, r});
        if (!res.is_ok()) return res.error();
        counts[j] = as<f64>(res->count);
        ratios[j] = res->ratio;
    }
    return Error::ok();
}

Error sym_error_rate_rows(MatRef<f64> a, MatRef<f64> b, MutArrayRef<f64> counts,
                          MutArrayRef<f64> ratios) noexcept {
    const usize r = a.rows();
    const usize c = a.cols();
    if (b.rows() != r || b.cols() != c || counts.size() < r || ratios.size() < r) {
        return ErrorCode::InvalidArgument;
    }
    const f64* ap = a.data();
    const f64* bp = b.data();
    for (usize i = 0u; i < r; ++i) {
        u64 cnt = 0u;
        for (usize j = 0u; j < c; ++j) {
            if (ap[j * r + i] != bp[j * r + i]) ++cnt;
        }
        counts[i] = as<f64>(cnt);
        ratios[i] = (c > 0u) ? (as<f64>(cnt) / as<f64>(c)) : 0.0;
    }
    return Error::ok();
}

namespace {

bool checkErrBroadcastDims(usize ar, usize ac, usize br, usize bc, usize& out_r, usize& out_c) noexcept {
    if (ar == br && ac == bc) {
        out_r = ar;
        out_c = ac;
        return true;
    }
    if ((ar == 1u && ac == bc && br > 1u) || (br == 1u && bc == ac && ar > 1u) ||
        (ac == 1u && ar == br && bc > 1u) || (bc == 1u && br == ar && ac > 1u)) {
        out_r = keel::max(ar, br);
        out_c = keel::max(ac, bc);
        return true;
    }
    return false;
}

f64 readBroadcast(MatRef<f64> m, usize r, usize c) noexcept {
    const usize mr = (m.rows() == 1u) ? 0u : r;
    const usize mc = (m.cols() == 1u) ? 0u : c;
    return m.data()[mc * m.rows() + mr];
}

void writeErrSummary(ErrCmpMode mode, usize out_r, usize out_c, f64 denom_scale,
                     MatRef<f64> diff_mat, MutArrayRef<f64> counts,
                     MutArrayRef<f64> ratios) noexcept {
    const f64* d = diff_mat.data();
    if (mode == ErrCmpMode::Overall) {
        f64 sum = 0.0;
        for (usize i = 0u; i < out_r * out_c; ++i) sum += d[i];
        const f64 denom = as<f64>(out_r * out_c) * denom_scale;
        counts[0] = sum;
        ratios[0] = (denom > 0.0) ? (sum / denom) : 0.0;
        return;
    }
    if (mode == ErrCmpMode::RowWise) {
        const f64 denom = as<f64>(out_c) * denom_scale;
        for (usize r = 0u; r < out_r; ++r) {
            f64 sum = 0.0;
            for (usize c = 0u; c < out_c; ++c) sum += d[c * out_r + r];
            counts[r] = sum;
            ratios[r] = (denom > 0.0) ? (sum / denom) : 0.0;
        }
        return;
    }
    const f64 denom = as<f64>(out_r) * denom_scale;
    for (usize c = 0u; c < out_c; ++c) {
        f64 sum = 0.0;
        for (usize r = 0u; r < out_r; ++r) sum += d[c * out_r + r];
        counts[c] = sum;
        ratios[c] = (denom > 0.0) ? (sum / denom) : 0.0;
    }
}

} // namespace

Error bit_error_rate_2d(MatRef<f64> a, MatRef<f64> b, i32 bits_per_symbol, ErrCmpMode mode,
                        MutArrayRef<f64> counts, MutArrayRef<f64> ratios, MutMatRef<f64> loc) noexcept {
    if (bits_per_symbol > 64) return ErrorCode::InvalidArgument;
    usize out_r = 0u, out_c = 0u;
    if (!checkErrBroadcastDims(a.rows(), a.cols(), b.rows(), b.cols(), out_r, out_c)) {
        return ErrorCode::InvalidArgument;
    }
    const usize out_n = (mode == ErrCmpMode::Overall) ? 1u : (mode == ErrCmpMode::RowWise ? out_r : out_c);
    if (counts.size() < out_n || ratios.size() < out_n) return ErrorCode::InvalidArgument;
    if (!loc.empty() && (loc.rows() != out_r || loc.cols() != out_c)) return ErrorCode::InvalidArgument;

    u64 mx = 0u;
    for (usize i = 0u; i < a.size(); ++i) {
        const f64 v = a.data()[i];
        if (!keel::is_finite(v) || !keel::is_integer(v) || v < 0.0) return ErrorCode::OutOfRange;
        mx = keel::max(mx, as<u64>(v));
    }
    for (usize i = 0u; i < b.size(); ++i) {
        const f64 v = b.data()[i];
        if (!keel::is_finite(v) || !keel::is_integer(v) || v < 0.0) return ErrorCode::OutOfRange;
        mx = keel::max(mx, as<u64>(v));
    }
    i32 min_k = 1;
    while (min_k < 64 && (u64{1} << as<u32>(min_k)) <= mx) ++min_k;
    if (bits_per_symbol > 0 && bits_per_symbol < min_k) return ErrorCode::OutOfRange;
    const i32 k_bits = (bits_per_symbol > 0) ? bits_per_symbol : min_k;

    const bool has_loc = !loc.empty();
    if (out_r == 0u || out_c == 0u) {
        for (usize i = 0u; i < out_n; ++i) { counts[i] = 0.0; ratios[i] = 0.0; }
        return Error::ok();
    }

    if (has_loc) {
        for (usize c = 0u; c < out_c; ++c) {
            for (usize r = 0u; r < out_r; ++r) {
                const u64 av = as<u64>(readBroadcast(a, r, c));
                const u64 bv = as<u64>(readBroadcast(b, r, c));
                loc.data()[c * out_r + r] = as<f64>(popcount64(av ^ bv));
            }
        }
        writeErrSummary(mode, out_r, out_c, as<f64>(k_bits), loc.as_ref(), counts, ratios);
        return Error::ok();
    }

    if (mode == ErrCmpMode::Overall) {
        u64 total = 0u;
        for (usize c = 0u; c < out_c; ++c) {
            for (usize r = 0u; r < out_r; ++r) {
                const u64 av = as<u64>(readBroadcast(a, r, c));
                const u64 bv = as<u64>(readBroadcast(b, r, c));
                total += popcount64(av ^ bv);
            }
        }
        const f64 denom = as<f64>(out_r * out_c) * as<f64>(k_bits);
        counts[0] = as<f64>(total);
        ratios[0] = (denom > 0.0) ? (as<f64>(total) / denom) : 0.0;
    } else if (mode == ErrCmpMode::RowWise) {
        const f64 denom = as<f64>(out_c) * as<f64>(k_bits);
        for (usize r = 0u; r < out_r; ++r) {
            u64 total = 0u;
            for (usize c = 0u; c < out_c; ++c) {
                const u64 av = as<u64>(readBroadcast(a, r, c));
                const u64 bv = as<u64>(readBroadcast(b, r, c));
                total += popcount64(av ^ bv);
            }
            counts[r] = as<f64>(total);
            ratios[r] = (denom > 0.0) ? (as<f64>(total) / denom) : 0.0;
        }
    } else {
        const f64 denom = as<f64>(out_r) * as<f64>(k_bits);
        for (usize c = 0u; c < out_c; ++c) {
            u64 total = 0u;
            for (usize r = 0u; r < out_r; ++r) {
                const u64 av = as<u64>(readBroadcast(a, r, c));
                const u64 bv = as<u64>(readBroadcast(b, r, c));
                total += popcount64(av ^ bv);
            }
            counts[c] = as<f64>(total);
            ratios[c] = (denom > 0.0) ? (as<f64>(total) / denom) : 0.0;
        }
    }
    return Error::ok();
}

Error sym_error_rate_2d(MatRef<f64> a, MatRef<f64> b, ErrCmpMode mode,
                        MutArrayRef<f64> counts, MutArrayRef<f64> ratios, MutMatRef<f64> loc) noexcept {
    usize out_r = 0u, out_c = 0u;
    if (!checkErrBroadcastDims(a.rows(), a.cols(), b.rows(), b.cols(), out_r, out_c)) {
        return ErrorCode::InvalidArgument;
    }
    const usize out_n = (mode == ErrCmpMode::Overall) ? 1u : (mode == ErrCmpMode::RowWise ? out_r : out_c);
    if (counts.size() < out_n || ratios.size() < out_n) return ErrorCode::InvalidArgument;
    if (!loc.empty() && (loc.rows() != out_r || loc.cols() != out_c)) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < a.size(); ++i) if (keel::is_nan(a.data()[i])) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < b.size(); ++i) if (keel::is_nan(b.data()[i])) return ErrorCode::InvalidArgument;

    if (out_r == 0u || out_c == 0u) {
        for (usize i = 0u; i < out_n; ++i) { counts[i] = 0.0; ratios[i] = 0.0; }
        return Error::ok();
    }

    if (!loc.empty()) {
        for (usize c = 0u; c < out_c; ++c) {
            for (usize r = 0u; r < out_r; ++r) {
                loc.data()[c * out_r + r] = (readBroadcast(a, r, c) != readBroadcast(b, r, c)) ? 1.0 : 0.0;
            }
        }
        writeErrSummary(mode, out_r, out_c, 1.0, loc.as_ref(), counts, ratios);
        return Error::ok();
    }

    if (mode == ErrCmpMode::Overall) {
        u64 total = 0u;
        for (usize c = 0u; c < out_c; ++c) {
            for (usize r = 0u; r < out_r; ++r) {
                if (readBroadcast(a, r, c) != readBroadcast(b, r, c)) ++total;
            }
        }
        const f64 denom = as<f64>(out_r * out_c);
        counts[0] = as<f64>(total);
        ratios[0] = (denom > 0.0) ? (as<f64>(total) / denom) : 0.0;
    } else if (mode == ErrCmpMode::RowWise) {
        const f64 denom = as<f64>(out_c);
        for (usize r = 0u; r < out_r; ++r) {
            u64 total = 0u;
            for (usize c = 0u; c < out_c; ++c) {
                if (readBroadcast(a, r, c) != readBroadcast(b, r, c)) ++total;
            }
            counts[r] = as<f64>(total);
            ratios[r] = (denom > 0.0) ? (as<f64>(total) / denom) : 0.0;
        }
    } else {
        const f64 denom = as<f64>(out_r);
        for (usize c = 0u; c < out_c; ++c) {
            u64 total = 0u;
            for (usize r = 0u; r < out_r; ++r) {
                if (readBroadcast(a, r, c) != readBroadcast(b, r, c)) ++total;
            }
            counts[c] = as<f64>(total);
            ratios[c] = (denom > 0.0) ? (as<f64>(total) / denom) : 0.0;
        }
    }
    return Error::ok();
}

} // namespace stem::comm
