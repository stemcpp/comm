#include "stem/comm.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/bits.h"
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
        !keel::is_finite(fs) || !(fs > 0.0) ||
        as<f64>(order - 1) * freq_sep > fs + 1e-12 * fs) {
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
        !keel::is_finite(fs) || !(fs > 0.0) ||
        as<f64>(order - 1) * freq_sep > fs + 1e-12 * fs) {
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

Error fsk_mod_2d(MatRef<i32> syms, i32 order, f64 freq_sep, i32 nsamp, f64 fs,
                 bool continuous_phase, SymbolOrder mapping, MutMatRef<c64> out) noexcept {
    if (nsamp <= 0) return ErrorCode::InvalidArgument;
    const usize rows = syms.rows();
    const usize cols = syms.cols();
    const usize ns = as<usize>(nsamp);
    const usize out_rows = rows * ns;
    if (out.rows() != out_rows || out.cols() != cols) return ErrorCode::InvalidArgument;
    const i32* src = syms.data();
    c64* dst = out.data();
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY(fsk_mod(ArrayRef<i32>(src + c * rows, rows), order, freq_sep, nsamp, fs,
                         continuous_phase, mapping, MutArrayRef<c64>(dst + c * out_rows, out_rows)));
    }
    return Error::ok();
}

Error fsk_demod_2d(MatRef<c64> samples, i32 order, f64 freq_sep, i32 nsamp, f64 fs,
                   SymbolOrder mapping, MutMatRef<i32> out, Allocator* alloc) {
    if (nsamp <= 0) return ErrorCode::InvalidArgument;
    const usize rows = samples.rows();
    const usize cols = samples.cols();
    const usize ns = as<usize>(nsamp);
    if ((rows % ns) != 0u) return ErrorCode::InvalidArgument;
    const usize out_rows = rows / ns;
    if (out.rows() != out_rows || out.cols() != cols) return ErrorCode::InvalidArgument;
    const c64* src = samples.data();
    i32* dst = out.data();
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY(fsk_demod(ArrayRef<c64>(src + c * rows, rows), order, freq_sep, nsamp, fs, mapping,
                           MutArrayRef<i32>(dst + c * out_rows, out_rows), alloc));
    }
    return Error::ok();
}

Error msk_mod_2d_channels(MatRef<u8> bits, i32 nsamp, bool nondiff, ArrayRef<f64> init_phases,
                          MutMatRef<c64> out, MutArrayRef<f64> phase_out, Allocator* alloc) {
    if (nsamp <= 0) return ErrorCode::InvalidArgument;
    const usize rows = bits.rows();
    const usize cols = bits.cols();
    const usize ns = as<usize>(nsamp);
    const usize out_rows = rows * ns;
    if (init_phases.size() != cols || out.rows() != out_rows || out.cols() != cols ||
        (!phase_out.empty() && phase_out.size() < cols)) {
        return ErrorCode::InvalidArgument;
    }
    if (!validate_msk_init_phases(init_phases)) return ErrorCode::InvalidArgument;

    const u8* src = bits.data();
    c64* dst = out.data();
    for (usize c = 0u; c < cols; ++c) {
        const f64 ini = init_phases[c];
        const ByteRef col_bits(src + c * rows, rows);
        const MutArrayRef<c64> col_out(dst + c * out_rows, out_rows);
        if (nondiff) {
            for (usize i = 0u; i < rows; ++i) {
                if (col_bits[i] > 1u) return ErrorCode::InvalidArgument;
            }
            const c64 rot(keel::cos(ini), keel::sin(ini));
            const f64 inv_ns = 1.0 / as<f64>(ns);
            for (usize j = 0u; j < out_rows; ++j) {
                const usize s = j / ns;
                const f64 t_over_t = as<f64>(j) * inv_ns;
                const usize i_idx = ((s + 1u) / 2u) * 2u;
                const usize q_idx = (s / 2u) * 2u + 1u;
                const f64 ai = (i_idx < rows) ? (2.0 * as<f64>(col_bits[i_idx]) - 1.0) : 1.0;
                const f64 aq = (q_idx < rows) ? (2.0 * as<f64>(col_bits[q_idx]) - 1.0) : 1.0;
                const f64 ang = 0.5 * kPi * t_over_t;
                const c64 base(-ai * keel::cos(ang), aq * keel::sin(ang));
                col_out[j] = base * rot;
            }
            if (!phase_out.empty()) {
                f64 ph = keel::fmod(ini, kTau);
                if (ph < 0.0) ph += kTau;
                phase_out[c] = ph;
            }
        } else {
            KEEL_TRY(msk_mod_diff(col_bits, nsamp, ini, col_out, alloc));
            if (!phase_out.empty()) {
                f64 ph = ini;
                for (usize i = 0u; i < rows; ++i) {
                    ph += (col_bits[i] != 0u ? 1.0 : -1.0) * (0.5 * kPi);
                }
                ph = keel::fmod(ph, kTau);
                if (ph < 0.0) ph += kTau;
                phase_out[c] = ph;
            }
        }
    }
    return Error::ok();
}

Error msk_demod_2d_channels(MatRef<c64> samples, i32 nsamp, bool nondiff, ArrayRef<f64> init_phases,
                            MutMatRef<u8> out_bits, MutArrayRef<f64> phase_out,
                            MutMatRef<c64> state_out) noexcept {
    if (nsamp < 2) return ErrorCode::InvalidArgument;
    const usize rows = samples.rows();
    const usize cols = samples.cols();
    const usize ns = as<usize>(nsamp);
    if (rows == 0u || (rows % ns) != 0u) return ErrorCode::InvalidArgument;
    const usize nsym = rows / ns;
    if (init_phases.size() != cols || out_bits.rows() != nsym || out_bits.cols() != cols ||
        (!phase_out.empty() && phase_out.size() < cols) ||
        (!state_out.empty() && (state_out.rows() != ns || state_out.cols() != cols))) {
        return ErrorCode::InvalidArgument;
    }
    if (!validate_msk_init_phases(init_phases)) return ErrorCode::InvalidArgument;

    const c64* src = samples.data();
    u8* dst = out_bits.data();
    c64* st_dst = state_out.data();
    const f64 inv_ns = 1.0 / as<f64>(ns);

    for (usize c = 0u; c < cols; ++c) {
        const f64 ini = init_phases[c];
        const ArrayRef<c64> col_in(src + c * rows, rows);
        const MutByteRef col_out(dst + c * nsym, nsym);
        if (nondiff) {
            const c64 inv_rot(keel::cos(-ini), keel::sin(-ini));
            for (usize k = 0u; k < nsym; ++k) {
                f64 corr = 0.0;
                if ((k % 2u) == 0u) {
                    const usize j0 = (k > 0u) ? ((k - 1u) * ns) : 0u;
                    const usize j1 = keel::min(rows, (k + 1u) * ns);
                    for (usize j = j0; j < j1; ++j) {
                        const c64 y0 = col_in[j] * inv_rot;
                        corr += y0.real() * (-keel::cos(0.5 * kPi * as<f64>(j) * inv_ns));
                    }
                } else {
                    const usize j0 = (k - 1u) * ns;
                    const usize j1 = keel::min(rows, (k + 1u) * ns);
                    for (usize j = j0; j < j1; ++j) {
                        const c64 y0 = col_in[j] * inv_rot;
                        corr += y0.imag() * keel::sin(0.5 * kPi * as<f64>(j) * inv_ns);
                    }
                }
                col_out[k] = (corr > 0.0) ? 1u : 0u;
            }
            if (!phase_out.empty()) {
                f64 ph = keel::fmod(ini, kTau);
                if (ph < 0.0) ph += kTau;
                phase_out[c] = ph;
            }
        } else {
            KEEL_TRY_ASSIGN(const f64 ph, msk_demod_diff(col_in, nsamp, ini, col_out));
            if (!phase_out.empty()) phase_out[c] = ph;
        }
        if (!state_out.empty()) {
            const usize off = rows - ns;
            for (usize j = 0u; j < ns; ++j) {
                st_dst[c * ns + j] = col_in[off + j];
            }
        }
    }
    return Error::ok();
}

Error apsk_contourwise_gray_mapping(ArrayRef<usize> ring_sizes, MutArrayRef<i32> out) noexcept {
    const usize r_cnt = ring_sizes.size();
    if (r_cnt < 2u) return ErrorCode::InvalidArgument;
    usize n_tot = 0u;
    for (usize r = 0u; r < r_cnt; ++r) {
        const usize mr = ring_sizes[r];
        if (mr < 4u || (mr % 4u) != 0u || mr > Limits<usize>::kMax - n_tot) {
            return ErrorCode::InvalidArgument;
        }
        n_tot += mr;
    }
    if (!keel::is_power_of_two(n_tot) || out.size() < n_tot) return ErrorCode::InvalidArgument;

    usize offset = 0u;
    usize g = 0u;
    for (usize r = 0u; r < r_cnt; ++r) {
        const usize mr = ring_sizes[r];
        const usize q_cnt = mr / 4u;
        for (usize idx = 0u; idx < q_cnt; ++idx) {
            const i32 base = as<i32>(to_gray(as<u32>(g)) * 4u);
            ++g;
            const usize ks[4] = {idx, mr / 2u - 1u - idx, mr - 1u - idx, mr / 2u + idx};
            for (usize q = 0u; q < 4u; ++q) {
                out[offset + ks[q]] = base + as<i32>(q);
            }
        }
        offset += mr;
    }
    return Error::ok();
}

Error apsk_gray_mapping_strict(ArrayRef<usize> ring_sizes, MutArrayRef<i32> out) noexcept {
    const usize r_cnt = ring_sizes.size();
    if (r_cnt < 2u || !keel::is_power_of_two(r_cnt)) return ErrorCode::InvalidArgument;
    const usize mr0 = ring_sizes[0];
    if (mr0 < 2u || !keel::is_power_of_two(mr0)) return ErrorCode::InvalidArgument;
    for (usize r = 1u; r < r_cnt; ++r) {
        if (ring_sizes[r] != mr0) return ErrorCode::InvalidArgument;
    }
    return apsk_gray_mapping(ring_sizes, out);
}

Result<Array<c64>> apsk_constellation_mapped(ArrayRef<usize> ring_sizes, ArrayRef<f64> radii,
                                             ArrayRef<f64> phase_offsets,
                                             ArrayRef<i32> symbol_mapping, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    KEEL_TRY_ASSIGN(const Array<c64> raw,
                    apsk_constellation(ring_sizes, radii, phase_offsets, scratch.allocator()));
    const usize n_tot = raw.size();
    Array<c64> out(n_tot, c64(0.0, 0.0), alloc);
    if (symbol_mapping.empty()) {
        for (usize i = 0u; i < n_tot; ++i) out[i] = raw[i];
        return out;
    }
    if (symbol_mapping.size() != n_tot) return ErrorCode::InvalidArgument;
    Array<u8> seen(n_tot, 0u, scratch.allocator());
    for (usize i = 0u; i < n_tot; ++i) {
        const i32 sym = symbol_mapping[i];
        if (sym < 0 || as<usize>(sym) >= n_tot) return ErrorCode::InvalidArgument;
        const usize su = as<usize>(sym);
        if (seen[su] != 0u) return ErrorCode::InvalidArgument;
        seen[su] = 1u;
        out[su] = raw[i];
    }
    return out;
}

namespace {

Error build_ofdm_subcarrier_map(usize nfft, ArrayRef<usize> null_idx0, ArrayRef<usize> pilot_idx0,
                                MutArrayRef<i32> bin_kind, MutArrayRef<usize> data_bins,
                                Allocator* alloc) {
    // bin_kind: 0 = data, -1 = null, >= 1 = (pilot_slot + 1)
    keel::unused(alloc);
    for (usize k = 0u; k < nfft; ++k) bin_kind[k] = 0;
    for (usize i = 0u; i < null_idx0.size(); ++i) {
        const usize idx = null_idx0[i];
        if (idx >= nfft || bin_kind[idx] != 0) return ErrorCode::InvalidArgument;
        bin_kind[idx] = -1;
    }
    const usize dc_bin = nfft / 2u;
    for (usize i = 0u; i < pilot_idx0.size(); ++i) {
        const usize idx = pilot_idx0[i];
        if (idx >= nfft || idx == dc_bin || bin_kind[idx] != 0) return ErrorCode::InvalidArgument;
        bin_kind[idx] = as<i32>(i + 1u);
    }
    usize d_pos = 0u;
    for (usize k = 0u; k < nfft; ++k) {
        if (bin_kind[k] == 0) {
            data_bins[d_pos++] = k;
        }
    }
    return Error::ok();
}

} // namespace

Error ofdm_mod_ex(ArrayRef<c64> data_3d, usize n_data, usize n_sym, usize n_tx, usize nfft,
                  ArrayRef<usize> cp_lens, ArrayRef<usize> null_idx0, ArrayRef<usize> pilot_idx0,
                  ArrayRef<c64> pilots_3d, f64 os_factor, MutMatRef<c64> out_2d, Allocator* alloc) {
    if (nfft < 2u || !keel::is_finite(os_factor) || os_factor < 1.0 || cp_lens.size() != n_sym) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_pilots = pilot_idx0.size();
    if (n_data + null_idx0.size() + n_pilots != nfft) return ErrorCode::InvalidArgument;
    if (data_3d.size() != n_data * n_sym * n_tx) return ErrorCode::InvalidArgument;
    if (n_pilots > 0u && pilots_3d.size() != n_pilots * n_sym * n_tx) return ErrorCode::InvalidArgument;

    const usize nfft_os = as<usize>(keel::round(as<f64>(nfft) * os_factor));
    if (nfft_os < nfft) return ErrorCode::InvalidArgument;
    const usize pad_left = (nfft_os - nfft) / 2u;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<i32> bin_kind(nfft, 0, sa);
    Array<usize> data_bins(n_data, 0u, sa);
    KEEL_TRY(build_ofdm_subcarrier_map(nfft, null_idx0, pilot_idx0, bin_kind.as_mut_ref(),
                                       data_bins.as_mut_ref(), sa));

    Array<usize> cp_os(n_sym, 0u, sa);
    usize total_samples = 0u;
    for (usize s = 0u; s < n_sym; ++s) {
        if (cp_lens[s] > nfft) return ErrorCode::InvalidArgument;
        cp_os[s] = as<usize>(keel::round(as<f64>(cp_lens[s]) * os_factor));
        if (cp_os[s] > nfft_os) return ErrorCode::InvalidArgument;
        total_samples += nfft_os + cp_os[s];
    }
    if (out_2d.rows() != total_samples || out_2d.cols() != n_tx) return ErrorCode::InvalidArgument;
    if (n_sym == 0u || n_tx == 0u) return Error::ok();

    Array<c64> spec(nfft_os, c64(0.0, 0.0), sa);
    Array<c64> buf(nfft_os, c64(0.0, 0.0), sa);
    c64* out_ptr = out_2d.data();
    const usize half_os = nfft_os / 2u;

    for (usize tx = 0u; tx < n_tx; ++tx) {
        usize dst_row = 0u;
        for (usize s = 0u; s < n_sym; ++s) {
            for (usize k = 0u; k < nfft_os; ++k) spec[k] = c64(0.0, 0.0);
            for (usize d = 0u; d < n_data; ++d) {
                const usize bin = data_bins[d];
                spec[pad_left + bin] = data_3d[(tx * n_sym + s) * n_data + d];
            }
            for (usize p = 0u; p < n_pilots; ++p) {
                const usize bin = pilot_idx0[p];
                spec[pad_left + bin] = pilots_3d[(tx * n_sym + s) * n_pilots + p];
            }
            for (usize k = 0u; k < nfft_os; ++k) {
                buf[k] = spec[(k + half_os) % nfft_os];
            }
            KEEL_TRY(keel::fft::ifft_1d_inplace(
                buf.as_mut_ref(), keel::fft::FftNormalization::Backward, sa));
            for (usize k = 0u; k < nfft_os; ++k) buf[k] *= os_factor;

            const usize cp = cp_os[s];
            c64* col_out = out_ptr + tx * total_samples;
            for (usize k = 0u; k < cp; ++k) {
                col_out[dst_row + k] = buf[nfft_os - cp + k];
            }
            for (usize k = 0u; k < nfft_os; ++k) {
                col_out[dst_row + cp + k] = buf[k];
            }
            dst_row += cp + nfft_os;
        }
    }
    return Error::ok();
}

Error ofdm_demod_ex(MatRef<c64> y_2d, usize nfft, ArrayRef<usize> cp_lens, usize sym_offset,
                    ArrayRef<usize> null_idx0, ArrayRef<usize> pilot_idx0, f64 os_factor,
                    MutArrayRef<c64> data_out_3d, MutArrayRef<c64> pilots_out_3d,
                    Allocator* alloc) {
    const usize n_sym = cp_lens.size();
    const usize n_rx = y_2d.cols();
    const usize n_pilots = pilot_idx0.size();
    if (nfft < 2u || n_sym == 0u || !keel::is_finite(os_factor) || os_factor < 1.0) {
        return ErrorCode::InvalidArgument;
    }
    if (null_idx0.size() + n_pilots > nfft) return ErrorCode::InvalidArgument;
    const usize n_data = nfft - null_idx0.size() - n_pilots;
    if (data_out_3d.size() != n_data * n_sym * n_rx) return ErrorCode::InvalidArgument;
    if (!pilots_out_3d.empty() && pilots_out_3d.size() != n_pilots * n_sym * n_rx) {
        return ErrorCode::InvalidArgument;
    }

    const usize nfft_os = as<usize>(keel::round(as<f64>(nfft) * os_factor));
    if (nfft_os < nfft) return ErrorCode::InvalidArgument;
    const usize pad_left = (nfft_os - nfft) / 2u;
    const bool use_default_off = (sym_offset == Limits<usize>::kMax);
    const usize symoff_os_fixed =
        use_default_off ? 0u : as<usize>(keel::round(as<f64>(sym_offset) * os_factor));

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<i32> bin_kind(nfft, 0, sa);
    Array<usize> data_bins(n_data, 0u, sa);
    KEEL_TRY(build_ofdm_subcarrier_map(nfft, null_idx0, pilot_idx0, bin_kind.as_mut_ref(),
                                       data_bins.as_mut_ref(), sa));

    Array<usize> cp_os(n_sym, 0u, sa);
    usize total_samples = 0u;
    for (usize s = 0u; s < n_sym; ++s) {
        if (cp_lens[s] > nfft || (!use_default_off && sym_offset > cp_lens[s])) {
            return ErrorCode::InvalidArgument;
        }
        cp_os[s] = as<usize>(keel::round(as<f64>(cp_lens[s]) * os_factor));
        if ((!use_default_off && symoff_os_fixed > cp_os[s]) || cp_os[s] > nfft_os) {
            return ErrorCode::InvalidArgument;
        }
        total_samples += nfft_os + cp_os[s];
    }
    if (y_2d.rows() != total_samples) return ErrorCode::InvalidArgument;
    if (n_rx == 0u) return Error::ok();

    Array<c64> buf(nfft_os, c64(0.0, 0.0), sa);
    Array<c64> spec(nfft_os, c64(0.0, 0.0), sa);
    const c64* y_ptr = y_2d.data();
    const usize half_os = nfft_os / 2u;
    const f64 inv_os = 1.0 / os_factor;

    for (usize rx = 0u; rx < n_rx; ++rx) {
        const c64* col_in = y_ptr + rx * total_samples;
        usize src_row = 0u;
        for (usize s = 0u; s < n_sym; ++s) {
            const usize cp = cp_os[s];
            const usize symoff_os = use_default_off ? cp : symoff_os_fixed;
            const usize shift = cp - symoff_os;
            const usize win_start = src_row + symoff_os;
            for (usize k = 0u; k < nfft_os; ++k) {
                buf[k] = col_in[win_start + ((k + shift) % nfft_os)];
            }
            KEEL_TRY(keel::fft::fft_1d_inplace(
                buf.as_mut_ref(), keel::fft::FftNormalization::Backward, sa));
            for (usize k = 0u; k < nfft_os; ++k) {
                spec[(k + half_os) % nfft_os] = buf[k] * inv_os;
            }
            for (usize d = 0u; d < n_data; ++d) {
                data_out_3d[(rx * n_sym + s) * n_data + d] = spec[pad_left + data_bins[d]];
            }
            if (!pilots_out_3d.empty()) {
                for (usize p = 0u; p < n_pilots; ++p) {
                    pilots_out_3d[(rx * n_sym + s) * n_pilots + p] = spec[pad_left + pilot_idx0[p]];
                }
            }
            src_row += cp + nfft_os;
        }
    }
    return Error::ok();
}

Error coherent_demod_2d_lpf(MatRef<f64> y, f64 fc, f64 fs, f64 ini_phase, f64 dc_offset,
                            ArrayRef<f64> b, ArrayRef<f64> a, MutMatRef<f64> out,
                            Allocator* alloc) {
    if (!keel::is_finite(fs) || !keel::is_finite(fc) || !keel::is_finite(ini_phase) ||
        !keel::is_finite(dc_offset) || !(fs > 0.0) || !(fc > 0.0) || fs < 2.0 * fc ||
        b.empty() || a.empty() || a[0] == 0.0 ||
        out.rows() != y.rows() || out.cols() != y.cols()) {
        return ErrorCode::InvalidArgument;
    }
    usize a_len = a.size();
    while (a_len > 1u && a[a_len - 1u] == 0.0) {
        --a_len;
    }
    const ArrayRef<f64> a_trim = a.slice(0u, a_len);

    const usize rows = y.rows();
    const usize cols = y.cols();
    if (rows == 0u || cols == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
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
        KEEL_TRY(stem::signal::filtfilt(b, a_trim, yc_col.as_ref(), z_col.as_mut_ref(),
                                        scratch.allocator()));
        for (usize r = 0u; r < rows; ++r) {
            col_out[r] = 2.0 * z_col[r] - dc_offset;
        }
    }
    return Error::ok();
}

Error convert_ofdm_indices_1to0(ArrayRef<f64> raw, usize nfft, MutArrayRef<usize> out) noexcept {
    if (out.size() < raw.size()) return ErrorCode::InvalidArgument;
    const f64 hi = as<f64>(nfft);
    for (usize i = 0u; i < raw.size(); ++i) {
        const f64 v = raw[i];
        if (!keel::is_finite(v) || !keel::is_integer(v) || v < 1.0 || v > hi) {
            return ErrorCode::InvalidArgument;
        }
        out[i] = as<usize>(v) - 1u;
    }
    return Error::ok();
}

Error parse_ofdm_cplens(ArrayRef<f64> raw, usize n_sym, usize nfft, MutArrayRef<usize> out) noexcept {
    if (out.size() < n_sym || (raw.size() != 1u && raw.size() != n_sym)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 hi = as<f64>(nfft);
    for (usize i = 0u; i < raw.size(); ++i) {
        const f64 v = raw[i];
        if (!keel::is_finite(v) || !keel::is_integer(v) || v < 0.0 || v > hi) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (raw.size() == 1u) {
        const usize cp = as<usize>(raw[0]);
        for (usize s = 0u; s < n_sym; ++s) out[s] = cp;
    } else {
        for (usize s = 0u; s < n_sym; ++s) out[s] = as<usize>(raw[s]);
    }
    return Error::ok();
}

usize ofdm_total_samples(ArrayRef<usize> cp_lens, usize nfft, f64 os_factor) noexcept {
    const usize nfft_os = as<usize>(keel::round(as<f64>(nfft) * os_factor));
    usize total = 0u;
    for (usize s = 0u; s < cp_lens.size(); ++s) {
        const usize cp_os = as<usize>(keel::round(as<f64>(cp_lens[s]) * os_factor));
        total += nfft_os + cp_os;
    }
    return total;
}

} // namespace stem::comm
