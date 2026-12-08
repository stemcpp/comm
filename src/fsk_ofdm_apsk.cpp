#include "stem/comm.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"
#include "stem/signal.h"

using namespace keel;

namespace stem::comm {

namespace {

inline i32 fsk_sym_to_idx(i32 s, SymbolOrder mapping) noexcept {
    return (mapping == SymbolOrder::Binary) ? s : as<i32>(from_gray(as<u32>(s)));
}

inline i32 fsk_idx_to_sym(i32 k, SymbolOrder mapping) noexcept {
    return (mapping == SymbolOrder::Binary) ? k : as<i32>(to_gray(as<u32>(k)));
}

} // namespace

// ============================================================================
// M-FSK Modulation & Demodulation
// ============================================================================

Error fsk_mod(ArrayRef<i32> symbols, i32 order, f64 freq_sep, i32 nsamp, f64 fs,
              bool continuous_phase, SymbolOrder mapping, MutArrayRef<c64> out) noexcept {
    if (order < 2 || !keel::is_finite(freq_sep) || !(freq_sep > 0.0) || nsamp <= 0 ||
        !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize ns = as<usize>(nsamp);
    if (out.size() / ns < symbols.size()) return ErrorCode::InvalidArgument;
    for (usize s = 0; s < symbols.size(); ++s) {
        if (symbols[s] < 0 || symbols[s] >= order) return ErrorCode::InvalidArgument;
    }
    const usize nout = symbols.size() * ns;
    if (nout == 0) return Error::ok();

    f64 phase = 0.0;
    for (usize s = 0; s < symbols.size(); ++s) {
        const i32 k = fsk_sym_to_idx(symbols[s], mapping);
        const f64 f = (as<f64>(k) - 0.5 * as<f64>(order - 1)) * freq_sep;
        const f64 dphi = kTau * f / fs;
        for (usize n = 0; n < ns; ++n) {
            if (continuous_phase) {
                out[s * ns + n] = c64(keel::cos(phase), keel::sin(phase));
                phase = keel::fmod(phase + dphi, kTau);
            } else {
                const f64 th = dphi * as<f64>(s * ns + n);
                out[s * ns + n] = c64(keel::cos(th), keel::sin(th));
            }
        }
    }
    return Error::ok();
}

Error fsk_demod(ArrayRef<c64> samples, i32 order, f64 freq_sep, i32 nsamp, f64 fs,
                SymbolOrder mapping, MutArrayRef<i32> out, Allocator* alloc) {
    if (order < 2 || !keel::is_finite(freq_sep) || !(freq_sep > 0.0) || nsamp <= 0 ||
        !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize ns = as<usize>(nsamp);
    if (as<usize>(order) > Limits<usize>::kMax / ns) return ErrorCode::Overflow;
    const usize nsym = samples.size() / ns;
    if (out.size() < nsym) return ErrorCode::InvalidArgument;
    if (nsym == 0) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<c64> ref(as<usize>(order) * ns, c64(0.0, 0.0), scratch.allocator());
    for (i32 k = 0; k < order; ++k) {
        const f64 f = (as<f64>(k) - 0.5 * as<f64>(order - 1)) * freq_sep;
        const f64 dphi = kTau * f / fs;
        for (usize n = 0; n < ns; ++n) {
            const f64 th = dphi * as<f64>(n);
            ref[as<usize>(k) * ns + n] = c64(keel::cos(th), keel::sin(th));
        }
    }

    for (usize s = 0; s < nsym; ++s) {
        i32 best_k = 0;
        f64 best_e = -1.0;
        for (i32 k = 0; k < order; ++k) {
            c64 acc(0.0, 0.0);
            for (usize n = 0; n < ns; ++n) {
                acc += samples[s * ns + n] * keel::conj(ref[as<usize>(k) * ns + n]);
            }
            const f64 e = keel::norm(acc);
            if (e > best_e) {
                best_e = e;
                best_k = k;
            }
        }
        out[s] = fsk_idx_to_sym(best_k, mapping);
    }
    return Error::ok();
}

// ============================================================================
// OFDM Modulation & Demodulation
// ============================================================================

Error ofdm_mod(MatRef<c64> in, usize cplen, MutArrayRef<c64> out, Allocator* alloc) {
    if (in.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize nfft = in.rows();
    const usize nsym = in.cols();
    if (nfft == 0 || cplen > nfft || nfft > Limits<usize>::kMax - cplen) {
        return ErrorCode::InvalidArgument;
    }
    const usize out_per_sym = nfft + cplen;
    if (out.size() / out_per_sym < nsym) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<c64> in_copy(scratch.allocator());
    const c64* src = in.data();
    if (out.data() == src) {
        in_copy = Array<c64>::from(ArrayRef<c64>(src, nfft * nsym), scratch.allocator());
        src = in_copy.data();
    }
    Array<c64> buf(nfft, c64(0.0, 0.0), scratch.allocator());

    for (usize s = 0; s < nsym; ++s) {
        for (usize i = 0; i < nfft; ++i) buf[i] = src[s * nfft + i];
        KEEL_TRY(keel::fft::ifft_1d_inplace(
            buf.as_mut_ref(), keel::fft::FftNormalization::Backward, scratch.allocator()));

        const usize dst_off = s * out_per_sym;
        for (usize i = 0; i < cplen; ++i) {
            out[dst_off + i] = buf[nfft - cplen + i];
        }
        for (usize i = 0; i < nfft; ++i) {
            out[dst_off + cplen + i] = buf[i];
        }
    }
    return Error::ok();
}

Error ofdm_demod(ArrayRef<c64> in, usize cplen, usize sym_offset, MutMatRef<c64> out,
                 Allocator* alloc) {
    if (out.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize nfft = out.rows();
    const usize nsym = out.cols();
    if (nfft == 0 || sym_offset > cplen || nfft > Limits<usize>::kMax - cplen) {
        return ErrorCode::InvalidArgument;
    }
    const usize out_per_sym = nfft + cplen;
    if (in.size() / out_per_sym < nsym) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<c64> in_copy(scratch.allocator());
    const c64* src = in.data();
    c64* out_ptr = out.data();
    if (out_ptr == src) {
        in_copy = Array<c64>::from(ArrayRef<c64>(src, out_per_sym * nsym), scratch.allocator());
        src = in_copy.data();
    }
    Array<c64> buf(nfft, c64(0.0, 0.0), scratch.allocator());

    for (usize s = 0; s < nsym; ++s) {
        const usize src_off = s * out_per_sym + sym_offset;
        for (usize i = 0; i < nfft; ++i) buf[i] = src[src_off + i];
        KEEL_TRY(keel::fft::fft_1d_inplace(
            buf.as_mut_ref(), keel::fft::FftNormalization::Backward, scratch.allocator()));
        for (usize i = 0; i < nfft; ++i) out_ptr[s * nfft + i] = buf[i];
    }
    return Error::ok();
}

// ============================================================================
// Multi-Ring APSK & Generic Constellation Mod/Demod
// ============================================================================

Result<Array<c64>> apsk_constellation(ArrayRef<usize> ring_sizes, ArrayRef<f64> radii,
                                      ArrayRef<f64> phase_offsets, Allocator* alloc) {
    const usize r_cnt = ring_sizes.size();
    if (r_cnt == 0 || radii.size() != r_cnt) return ErrorCode::InvalidArgument;
    if (!phase_offsets.empty() && phase_offsets.size() != 1u && phase_offsets.size() != r_cnt) {
        return ErrorCode::InvalidArgument;
    }

    usize total = 0u;
    for (usize r = 0; r < r_cnt; ++r) {
        if (ring_sizes[r] == 0u || !keel::is_finite(radii[r]) || radii[r] < 0.0) {
            return ErrorCode::InvalidArgument;
        }
        if (ring_sizes[r] > Limits<usize>::kMax - total) {
            return ErrorCode::Overflow;
        }
        total += ring_sizes[r];
    }
    for (usize i = 0; i < phase_offsets.size(); ++i) {
        if (!keel::is_finite(phase_offsets[i])) return ErrorCode::InvalidArgument;
    }

    Array<c64> out(alloc);
    out.reserve(total);
    for (usize r = 0; r < r_cnt; ++r) {
        const usize mr = ring_sizes[r];
        const f64 rad = radii[r];
        f64 pho = kPi / as<f64>(mr);
        if (phase_offsets.size() == 1u) {
            pho = phase_offsets[0];
        } else if (phase_offsets.size() == r_cnt) {
            pho = phase_offsets[r];
        }
        for (usize k = 0; k < mr; ++k) {
            const f64 theta = pho + kTau * as<f64>(k) / as<f64>(mr);
            out.push_back(c64(rad * keel::cos(theta), rad * keel::sin(theta)));
        }
    }
    return out;
}

Error genqam_mod(ArrayRef<i32> symbols, ArrayRef<c64> constellation,
                 MutArrayRef<c64> out) noexcept {
    if (constellation.empty() || out.size() < symbols.size()) {
        return ErrorCode::InvalidArgument;
    }
    const i32 m = as<i32>(constellation.size());
    for (usize i = 0; i < symbols.size(); ++i) {
        if (symbols[i] < 0 || symbols[i] >= m) return ErrorCode::InvalidArgument;
        out[i] = constellation[as<usize>(symbols[i])];
    }
    return Error::ok();
}

Error genqam_demod(ArrayRef<c64> samples, ArrayRef<c64> constellation,
                   MutArrayRef<i32> out) noexcept {
    if (constellation.empty() || out.size() < samples.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = constellation.size();
    for (usize i = 0; i < samples.size(); ++i) {
        const c64 yi = samples[i];
        usize best_k = 0u;
        f64 best_d2 = Limits<f64>::infinity();
        for (usize k = 0; k < m; ++k) {
            const f64 dr = yi.real() - constellation[k].real();
            const f64 di = yi.imag() - constellation[k].imag();
            const f64 d2 = dr * dr + di * di;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = k;
            }
        }
        out[i] = as<i32>(best_k);
    }
    return Error::ok();
}

Error apsk_mod(ArrayRef<i32> symbols, ArrayRef<usize> ring_sizes, ArrayRef<f64> radii,
               ArrayRef<f64> phase_offsets, ArrayRef<i32> symbol_mapping, MutArrayRef<c64> out,
               Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    KEEL_TRY_ASSIGN(const Array<c64> c,
                    apsk_constellation(ring_sizes, radii, phase_offsets, scratch.allocator()));
    const usize n_tot = c.size();
    if (!symbol_mapping.empty()) {
        if (symbol_mapping.size() != n_tot) return ErrorCode::InvalidArgument;
        Array<c64> mapped_c(n_tot, c64(0.0, 0.0), scratch.allocator());
        for (usize i = 0u; i < n_tot; ++i) {
            const i32 m = symbol_mapping[i];
            if (m < 0 || as<usize>(m) >= n_tot) return ErrorCode::InvalidArgument;
            mapped_c[as<usize>(m)] = c[i];
        }
        return genqam_mod(symbols, mapped_c.as_ref(), out);
    }
    return genqam_mod(symbols, c.as_ref(), out);
}

Error apsk_demod(ArrayRef<c64> samples, ArrayRef<usize> ring_sizes, ArrayRef<f64> radii,
                 ArrayRef<f64> phase_offsets, ArrayRef<i32> symbol_mapping, MutArrayRef<i32> out,
                 Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    KEEL_TRY_ASSIGN(const Array<c64> c,
                    apsk_constellation(ring_sizes, radii, phase_offsets, scratch.allocator()));
    const usize n_tot = c.size();
    if (!symbol_mapping.empty()) {
        if (symbol_mapping.size() != n_tot) return ErrorCode::InvalidArgument;
        for (usize i = 0u; i < n_tot; ++i) {
            if (symbol_mapping[i] < 0 || as<usize>(symbol_mapping[i]) >= n_tot) {
                return ErrorCode::InvalidArgument;
            }
        }
    }
    const usize ny = samples.size();
    if (out.size() < ny) return ErrorCode::InvalidArgument;
    Array<i32> idx(ny, 0, scratch.allocator());
    KEEL_TRY(genqam_demod(samples, c.as_ref(), idx.as_mut_ref()));
    if (!symbol_mapping.empty()) {
        for (usize i = 0u; i < ny; ++i) {
            out[i] = symbol_mapping[as<usize>(idx[i])];
        }
    } else {
        for (usize i = 0u; i < ny; ++i) {
            out[i] = idx[i];
        }
    }
    return Error::ok();
}

// ============================================================================
// Analog & MSK Modulation / Demodulation
// ============================================================================

Error pm_mod(ArrayRef<f64> x, f64 fc, f64 fs, f64 phase_dev, f64 init_phase,
             MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(fs) || !keel::is_finite(fc) || !keel::is_finite(phase_dev) ||
        !keel::is_finite(init_phase) || !(fs > 0.0) || !(fc > 0.0) || fs < 2.0 * fc ||
        !(phase_dev > 0.0) || out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    const f64 two_pi_fc = kTau * fc;
    const f64 inv_fs = 1.0 / fs;
    for (usize r = 0; r < x.size(); ++r) {
        const f64 t = as<f64>(r) * inv_fs;
        out[r] = keel::cos(two_pi_fc * t + phase_dev * x[r] + init_phase);
    }
    return Error::ok();
}

Error pm_demod(ArrayRef<f64> y, f64 fc, f64 fs, f64 phase_dev, f64 init_phase,
               MutArrayRef<f64> out, Allocator* alloc) {
    if (!keel::is_finite(fs) || !keel::is_finite(fc) || !keel::is_finite(phase_dev) ||
        !keel::is_finite(init_phase) || !(fs > 0.0) || !(fc > 0.0) || fs < 2.0 * fc ||
        !(phase_dev > 0.0) || out.size() < y.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (y.empty()) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<c64> analytic(y.size(), c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(stem::signal::hilbert(y, analytic.as_mut_ref(), scratch.allocator()));

    const f64 two_pi_fc = kTau * fc;
    const f64 inv_fs = 1.0 / fs;
    for (usize r = 0; r < y.size(); ++r) {
        const f64 ang = two_pi_fc * (as<f64>(r) * inv_fs) + init_phase;
        const f64 ca = keel::cos(ang);
        const f64 sa = keel::sin(ang);
        const f64 re = analytic[r].real();
        const f64 im = analytic[r].imag();
        out[r] = keel::atan2(im * ca - re * sa, re * ca + im * sa) / phase_dev;
    }
    return Error::ok();
}

Error am_mod(ArrayRef<f64> x, f64 fc, f64 fs, f64 init_phase, f64 carrier_amp,
             MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(fs) || !keel::is_finite(fc) || !keel::is_finite(init_phase) ||
        !keel::is_finite(carrier_amp) || !(fs > 0.0) || !(fc > 0.0) || fs < 2.0 * fc ||
        out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    const f64 two_pi_fc = kTau * fc;
    const f64 inv_fs = 1.0 / fs;
    for (usize r = 0; r < x.size(); ++r) {
        const f64 t = as<f64>(r) * inv_fs;
        out[r] = (x[r] + carrier_amp) * keel::cos(two_pi_fc * t + init_phase);
    }
    return Error::ok();
}

Error fm_mod(ArrayRef<f64> x, f64 fc, f64 fs, f64 freq_dev, f64 init_phase,
             MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(fs) || !keel::is_finite(fc) || !keel::is_finite(freq_dev) ||
        !keel::is_finite(init_phase) || !(fs > 0.0) || fc < 0.0 || fs < 2.0 * fc ||
        !(freq_dev > 0.0) || out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    const f64 two_pi_fc = kTau * fc;
    const f64 two_pi_fd = kTau * freq_dev;
    const f64 inv_fs = 1.0 / fs;
    f64 acc = 0.0;
    for (usize r = 0; r < x.size(); ++r) {
        acc += x[r] * inv_fs;
        const f64 t = as<f64>(r) * inv_fs;
        out[r] = keel::cos(two_pi_fc * t + two_pi_fd * acc + init_phase);
    }
    return Error::ok();
}

Error fm_demod(ArrayRef<f64> y, f64 fc, f64 fs, f64 freq_dev, f64 init_phase,
               MutArrayRef<f64> out, Allocator* alloc) {
    if (!keel::is_finite(fs) || !keel::is_finite(fc) || !keel::is_finite(freq_dev) ||
        !keel::is_finite(init_phase) || !(fs > 0.0) || !(fc > 0.0) || fs < 2.0 * fc ||
        !(freq_dev > 0.0) || out.size() < y.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (y.empty()) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<c64> analytic(y.size(), c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(stem::signal::hilbert(y, analytic.as_mut_ref(), scratch.allocator()));

    const f64 two_pi_fc = kTau * fc;
    const f64 inv_fs = 1.0 / fs;
    const f64 scale = fs / (kTau * freq_dev);
    Array<f64> ph(y.size(), 0.0, scratch.allocator());
    for (usize r = 0; r < y.size(); ++r) {
        const f64 ang = two_pi_fc * (as<f64>(r) * inv_fs) + init_phase;
        const f64 ca = keel::cos(ang);
        const f64 sa = keel::sin(ang);
        const f64 re = analytic[r].real();
        const f64 im = analytic[r].imag();
        ph[r] = keel::atan2(im * ca - re * sa, re * ca + im * sa);
    }
    out[0] = 0.0;
    for (usize r = 1; r < y.size(); ++r) {
        f64 dlt = ph[r] - ph[r - 1u];
        dlt -= kTau * keel::round(dlt / kTau);
        out[r] = dlt * scale;
    }
    return Error::ok();
}

Error ssb_mod(ArrayRef<f64> x, f64 fc, f64 fs, f64 init_phase, bool upper, MutArrayRef<f64> out,
              Allocator* alloc) {
    if (!keel::is_finite(fs) || !keel::is_finite(fc) || !keel::is_finite(init_phase) ||
        !(fs > 0.0) || !(fc > 0.0) || fs <= 2.0 * fc || out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<c64> analytic(x.size(), c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(stem::signal::hilbert(x, analytic.as_mut_ref(), scratch.allocator()));

    const f64 two_pi_fc = kTau * fc;
    const f64 inv_fs = 1.0 / fs;
    const f64 sign = upper ? -1.0 : 1.0;
    for (usize r = 0; r < x.size(); ++r) {
        const f64 ang = two_pi_fc * (as<f64>(r) * inv_fs) + init_phase;
        out[r] = x[r] * keel::cos(ang) + sign * analytic[r].imag() * keel::sin(ang);
    }
    return Error::ok();
}

Error msk_mod_diff(ByteRef bits, i32 nsamp, f64 init_phase, MutArrayRef<c64> out,
                   Allocator* alloc) {
    if (nsamp <= 0 || !keel::is_finite(init_phase)) return ErrorCode::InvalidArgument;
    const usize ns = as<usize>(nsamp);
    if (out.size() / ns < bits.size()) return ErrorCode::InvalidArgument;
    const usize nout = bits.size() * ns;
    if (nout == 0) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> x_cum(bits.size() + 1u, 0.0, scratch.allocator());
    for (usize i = 0; i < bits.size(); ++i) {
        if (bits[i] != 0u && bits[i] != 1u) return ErrorCode::InvalidArgument;
        x_cum[i + 1u] = x_cum[i] + (2.0 * as<f64>(bits[i]) - 1.0);
    }

    const f64 inv_ns = 1.0 / as<f64>(nsamp);
    for (usize j = 0; j < nout; ++j) {
        const usize base = j / ns;
        const f64 frac = as<f64>(j % ns) * inv_ns;
        const f64 interp = x_cum[base] + frac * (x_cum[base + 1u] - x_cum[base]);
        const f64 phase = 0.5 * kPi * interp + init_phase;
        out[j] = c64(keel::cos(phase), keel::sin(phase));
    }
    return Error::ok();
}

Result<f64> msk_demod_diff(ArrayRef<c64> samples, i32 nsamp, f64 init_phase,
                           MutByteRef out_bits) noexcept {
    if (nsamp < 2 || !keel::is_finite(init_phase) || samples.empty() ||
        (samples.size() % as<usize>(nsamp)) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize ns = as<usize>(nsamp);
    const usize nsym = samples.size() / ns;
    if (out_bits.size() < nsym) return ErrorCode::InvalidArgument;

    i64 cum_sum = 0;
    for (usize k = 0; k < nsym; ++k) {
        const usize start = k * ns;
        f64 acc = 0.0;
        for (usize n = start + 1u; n < start + ns; ++n) {
            const c64 p = samples[n] * keel::conj(samples[n - 1u]);
            acc += keel::atan2(p.imag(), p.real());
        }
        const u8 bit = (acc > 0.0) ? 1u : 0u;
        out_bits[k] = bit;
        cum_sum += (bit != 0u) ? 1 : -1;
    }

    f64 ph = keel::fmod(init_phase + 0.5 * kPi * as<f64>(cum_sum), kTau);
    if (ph < 0.0) ph += kTau;
    return ph;
}

Error coherent_demod_2d(MatRef<f64> y, f64 fc, f64 fs, f64 ini_phase, f64 dc_offset,
                        MutMatRef<f64> out, Allocator* alloc) {
    if (!keel::is_finite(fs) || !keel::is_finite(fc) || !keel::is_finite(ini_phase) ||
        !keel::is_finite(dc_offset) || !(fs > 0.0) || !(fc > 0.0) || fs < 2.0 * fc ||
        out.rows() != y.rows() || out.cols() != y.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = y.rows();
    const usize cols = y.cols();
    if (rows == 0u || cols == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    const f64 wn_val = fc * 2.0 / fs;
    const ArrayRef<f64> wn(&wn_val, 1u);
    KEEL_TRY_ASSIGN(const stem::signal::TfResult tf,
                    stem::signal::butter(5, wn, stem::signal::FilterType::Lowpass, false,
                                         scratch.allocator()));

    const f64 two_pi_fc = kTau * fc;
    const f64 inv_fs = 1.0 / fs;
    const f64* y_ptr = y.data();
    f64* o_ptr = out.data();
    Array<f64> yc_col(rows, 0.0, scratch.allocator());
    Array<f64> z_col(rows, 0.0, scratch.allocator());
    for (usize c = 0u; c < cols; ++c) {
        const f64* col_in = y_ptr + c * rows;
        f64* col_out = o_ptr + c * rows;
        for (usize r = 0u; r < rows; ++r) {
            yc_col[r] = col_in[r] * keel::cos(two_pi_fc * (as<f64>(r) * inv_fs) + ini_phase);
        }
        KEEL_TRY(stem::signal::filtfilt(tf.b.as_ref(), tf.a.as_ref(), yc_col.as_ref(),
                                        z_col.as_mut_ref(), scratch.allocator()));
        for (usize r = 0u; r < rows; ++r) {
            col_out[r] = 2.0 * z_col[r] - dc_offset;
        }
    }
    return Error::ok();
}

Error msk_nondiff_encode_2d(MatRef<u8> in_bits, MutMatRef<u8> out_bits) noexcept {
    const usize rows = in_bits.rows();
    const usize cols = in_bits.cols();
    if (out_bits.rows() != rows || out_bits.cols() != cols) return ErrorCode::InvalidArgument;
    const u8* src = in_bits.data();
    u8* dst = out_bits.data();
    for (usize c = 0u; c < cols; ++c) {
        i32 prev_a = 1;
        for (usize r = 0u; r < rows; ++r) {
            const u8 b = src[c * rows + r];
            if (b > 1u) return ErrorCode::InvalidArgument;
            const i32 ak = (b != 0u) ? 1 : -1;
            const i32 dk = ((r % 2u) == 0u) ? (prev_a * ak) : (-prev_a * ak);
            dst[c * rows + r] = (dk > 0) ? 1u : 0u;
            prev_a = ak;
        }
    }
    return Error::ok();
}

Error msk_nondiff_decode_2d(MatRef<u8> diff_bits, MutMatRef<u8> out_bits) noexcept {
    const usize rows = diff_bits.rows();
    const usize cols = diff_bits.cols();
    if (out_bits.rows() != rows || out_bits.cols() != cols) return ErrorCode::InvalidArgument;
    const u8* src = diff_bits.data();
    u8* dst = out_bits.data();
    for (usize c = 0u; c < cols; ++c) {
        i32 prev_a = 1;
        for (usize r = 0u; r < rows; ++r) {
            const i32 dk = (src[c * rows + r] != 0u) ? 1 : -1;
            const i32 ak = ((r % 2u) == 0u) ? (prev_a * dk) : (-prev_a * dk);
            dst[c * rows + r] = (ak > 0) ? 1u : 0u;
            prev_a = ak;
        }
    }
    return Error::ok();
}

Error msk_mod_2d(MatRef<u8> bits, i32 nsamp, f64 init_phase, MutMatRef<c64> out, Allocator* alloc) {
    if (nsamp <= 0) return ErrorCode::InvalidArgument;
    const usize rows = bits.rows();
    const usize cols = bits.cols();
    const usize out_rows = rows * as<usize>(nsamp);
    if (out.rows() != out_rows || out.cols() != cols) return ErrorCode::InvalidArgument;
    if (out_rows == 0u || cols == 0u) return Error::ok();
    const u8* src = bits.data();
    c64* dst = out.data();
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY(msk_mod_diff(ByteRef(src + c * rows, rows), nsamp, init_phase,
                              MutArrayRef<c64>(dst + c * out_rows, out_rows), alloc));
    }
    return Error::ok();
}

Result<f64> msk_demod_2d(MatRef<c64> samples, i32 nsamp, f64 init_phase,
                         MutMatRef<u8> out_bits) noexcept {
    if (nsamp < 2 || samples.rows() == 0u || (samples.rows() % as<usize>(nsamp)) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = samples.rows();
    const usize cols = samples.cols();
    const usize out_rows = rows / as<usize>(nsamp);
    if (out_bits.rows() != out_rows || out_bits.cols() != cols) return ErrorCode::InvalidArgument;
    const c64* src = samples.data();
    u8* dst = out_bits.data();
    f64 last_phase = init_phase;
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY_ASSIGN(const f64 ph,
                        msk_demod_diff(ArrayRef<c64>(src + c * rows, rows), nsamp, init_phase,
                                       MutByteRef(dst + c * out_rows, out_rows)));
        last_phase = ph;
    }
    return last_phase;
}

Result<usize> apsk_validate_ring_sizes(ArrayRef<f64> raw_m, MutArrayRef<usize> out) noexcept {
    if (out.size() < raw_m.size()) return ErrorCode::InvalidArgument;
    usize n_tot = 0u;
    for (usize i = 0u; i < raw_m.size(); ++i) {
        const f64 m = raw_m[i];
        if (!keel::is_finite(m) || !keel::is_integer(m) || m < 1.0 || m > 1048576.0) {
            return ErrorCode::InvalidArgument;
        }
        const usize mu = as<usize>(m);
        out[i] = mu;
        if (mu > Limits<usize>::kMax - n_tot) return ErrorCode::Overflow;
        n_tot += mu;
    }
    return n_tot;
}

bool all_finite(ArrayRef<f64> v) noexcept {
    for (usize i = 0u; i < v.size(); ++i) {
        if (!keel::is_finite(v[i])) return false;
    }
    return true;
}

Error apsk_gray_mapping(ArrayRef<usize> ring_sizes, MutArrayRef<i32> out) noexcept {
    const usize r_cnt = ring_sizes.size();
    usize n_tot = 0u;
    bool same_ring_size = (r_cnt > 0u);
    for (usize r = 0u; r < r_cnt; ++r) {
        n_tot += ring_sizes[r];
        if (ring_sizes[r] != ring_sizes[0]) same_ring_size = false;
    }
    if (out.size() < n_tot) return ErrorCode::InvalidArgument;
    const bool pow2_rings = (r_cnt >= 2u) && ((r_cnt & (r_cnt - 1u)) == 0u) && same_ring_size &&
                            ((ring_sizes[0] & (ring_sizes[0] - 1u)) == 0u);
    usize cum = 0u;
    for (usize r = 0u; r < r_cnt; ++r) {
        const usize mr = ring_sizes[r];
        const usize ring_gray = pow2_rings ? (r ^ (r >> 1u)) : r;
        const usize ring_base = pow2_rings ? (ring_gray * mr) : cum;
        usize p2 = 1u;
        while (p2 < mr) p2 <<= 1u;
        usize written = 0u;
        for (usize k = 0u; k < p2 && written < mr; ++k) {
            const usize g = k ^ (k >> 1u);
            if (g < mr) {
                out[cum + written] = as<i32>(ring_base + g);
                ++written;
            }
        }
        cum += mr;
    }
    return Error::ok();
}

} // namespace stem::comm
