#include "stem/comm.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::comm {

namespace {

inline bool octal_to_decimal(u64 oct, u64& out) noexcept {
    u64 result = 0ULL;
    u64 mult = 1ULL;
    while (oct > 0ULL) {
        const u64 digit = oct % 10ULL;
        if (digit > 7ULL) return false;
        if (digit > Limits<u64>::kMax / mult) return false;
        const u64 term = digit * mult;
        if (result > Limits<u64>::kMax - term) return false;
        result += term;
        oct /= 10ULL;
        if (oct > 0ULL) {
            if (mult > Limits<u64>::kMax / 8ULL) return false;
            mult *= 8ULL;
        }
    }
    out = result;
    return true;
}

inline u32 bit_parity(u64 x) noexcept {
    u32 p = 0u;
    while (x != 0ULL) {
        p ^= 1u;
        x &= (x - 1ULL);
    }
    return p;
}

inline u32 popcount_u32(u32 x) noexcept {
    u32 c = 0u;
    while (x != 0u) {
        ++c;
        x &= (x - 1u);
    }
    return c;
}

[[nodiscard]] i32 trellis_out_bits_per_sym(usize num_output_symbols) noexcept {
    if (num_output_symbols < 2u || (num_output_symbols & (num_output_symbols - 1u)) != 0u) {
        return -1;
    }
    i32 n = 0;
    usize v = num_output_symbols;
    while (v > 1u) {
        v >>= 1u;
        ++n;
    }
    return n;
}

} // namespace

Result<Trellis> poly2trellis(i32 constraint_len, ArrayRef<u64> octal_generators, Allocator* alloc) {
    if (constraint_len < 1 || octal_generators.empty()) {
        return ErrorCode::InvalidArgument;
    }
    return poly2trellis(ArrayRef<i32>(&constraint_len, 1u),
                        MatRef<u64>(octal_generators, 1u, octal_generators.size()),
                        ArrayRef<u64>{}, alloc);
}

Result<Trellis> poly2trellis(ArrayRef<i32> constraint_lens, MatRef<u64> octal_generators,
                             ArrayRef<u64> feedback_octal, Allocator* alloc) {
    const usize k = constraint_lens.size();
    const usize n = octal_generators.cols();
    if (k == 0u || k > 20u || octal_generators.rows() != k || n == 0u || n > 30u) {
        return ErrorCode::InvalidArgument;
    }
    if (!feedback_octal.empty() && feedback_octal.size() != k) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<usize> shifts(k, 0u, sa);
    Array<usize> m_bits(k, 0u, sa);
    usize total_mem = 0u;
    for (usize i = 0u; i < k; ++i) {
        const i32 ki = constraint_lens[i];
        if (ki < 1 || ki > 25) return ErrorCode::InvalidArgument;
        shifts[i] = total_mem;
        const usize mi = as<usize>(ki - 1);
        m_bits[i] = mi;
        total_mem += mi;
        if (total_mem > 24u) return ErrorCode::InvalidArgument;
    }

    Array<u64> g(k * n, 0ULL, sa);
    Array<u64> fb(k, 0ULL, sa);
    for (usize i = 0u; i < k; ++i) {
        const u64 max_gen = 1ULL << as<u32>(constraint_lens[i]);
        for (usize j = 0u; j < n; ++j) {
            u64 dec = 0ULL;
            if (!octal_to_decimal(octal_generators(i, j), dec) || dec >= max_gen) {
                return ErrorCode::InvalidArgument;
            }
            g[i * n + j] = dec;
        }
        if (!feedback_octal.empty() && feedback_octal[i] != 0ULL) {
            u64 fdec = 0ULL;
            if (!octal_to_decimal(feedback_octal[i], fdec) || fdec >= max_gen) {
                return ErrorCode::InvalidArgument;
            }
            fb[i] = fdec;
        }
    }

    const usize num_input = usize{1} << k;
    const usize num_output = usize{1} << n;
    const usize num_states = usize{1} << total_mem;
    Trellis out{num_input, num_output, num_states, Array<u32>(num_states * num_input, 0u, alloc),
                Array<u32>(num_states * num_input, 0u, alloc)};

    for (usize s = 0u; s < num_states; ++s) {
        for (usize u = 0u; u < num_input; ++u) {
            u32 next_state = 0u;
            u32 word_xor[30]{};
            for (usize i = 0u; i < k; ++i) {
                const usize ui = (u >> (k - 1u - i)) & 1u;
                const usize mi = m_bits[i];
                const u64 state_mask = (mi > 0u) ? ((1ULL << mi) - 1ULL) : 0ULL;
                const u64 si = (as<u64>(s) >> shifts[i]) & state_mask;
                u64 reg = 0ULL;
                if (fb[i] != 0ULL) {
                    const u32 fbit = as<u32>(ui) ^ bit_parity(si & (fb[i] & state_mask));
                    reg = (as<u64>(fbit) << mi) | si;
                } else {
                    reg = (as<u64>(ui) << mi) | si;
                }
                const u32 nsi = as<u32>((mi > 0u) ? ((reg >> 1) & state_mask) : 0ULL);
                next_state |= (nsi << shifts[i]);
                for (usize j = 0u; j < n; ++j) {
                    word_xor[j] ^= bit_parity(reg & g[i * n + j]);
                }
            }
            u32 word = 0u;
            for (usize j = 0u; j < n; ++j) {
                word = (word << 1) | (word_xor[j] & 1u);
            }
            out.next_states[u * num_states + s] = next_state;
            out.outputs[u * num_states + s] = word;
        }
    }
    return out;
}

Error convenc(ByteRef msg_bits, const Trellis& trellis, MutByteRef out_bits) noexcept {
    if (trellis.num_input_symbols != 2u || trellis.num_states == 0u) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n = trellis_out_bits_per_sym(trellis.num_output_symbols);
    if (n <= 0) {
        return ErrorCode::InvalidArgument;
    }
    return convenc(msg_bits, trellis.next_states_view(), trellis.outputs_view(), n, out_bits);
}

Error convenc(ByteRef msg_bits, MatRef<u32> next_states, MatRef<u32> outputs, i32 out_bits_per_sym,
              MutByteRef out_bits) noexcept {
    if (next_states.empty() || outputs.empty() || next_states.cols() != 2u ||
        outputs.rows() != next_states.rows() || outputs.cols() != 2u || out_bits_per_sym <= 0 ||
        out_bits_per_sym > 31) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_states = next_states.rows();
    const usize n = as<usize>(out_bits_per_sym);
    const usize l = msg_bits.size();
    if (out_bits.size() / n < l) {
        return ErrorCode::InvalidArgument;
    }

    const u32* ns_ptr = next_states.data();
    const u32* out_ptr = outputs.data();

    usize state = 0u;
    usize oi = 0u;
    for (usize i = 0; i < l; ++i) {
        const usize bit = (msg_bits[i] != 0u) ? 1u : 0u;
        const usize idx = bit * num_states + state;
        const u32 out_word = out_ptr[idx];
        for (i32 j = out_bits_per_sym - 1; j >= 0; --j) {
            out_bits[oi++] = as<u8>((out_word >> as<u32>(j)) & 1u);
        }
        state = as<usize>(ns_ptr[idx]);
        if (state >= num_states) return ErrorCode::InvalidArgument;
    }
    return Error::ok();
}

Error vitdec_hard(ByteRef code_bits, const Trellis& trellis, bool terminated, MutByteRef out_bits,
                  Allocator* alloc) {
    if (trellis.num_input_symbols != 2u || trellis.num_states == 0u) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n = trellis_out_bits_per_sym(trellis.num_output_symbols);
    if (n <= 0) {
        return ErrorCode::InvalidArgument;
    }
    return vitdec_hard(code_bits, trellis.next_states_view(), trellis.outputs_view(), n, terminated,
                       out_bits, alloc);
}

Error vitdec_hard(ByteRef code_bits, MatRef<u32> next_states, MatRef<u32> outputs,
                  i32 out_bits_per_sym, bool terminated, MutByteRef out_bits, Allocator* alloc) {
    if (next_states.empty() || outputs.empty() || next_states.cols() != 2u ||
        outputs.rows() != next_states.rows() || outputs.cols() != 2u || out_bits_per_sym <= 0 ||
        out_bits_per_sym > 31) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_states = next_states.rows();
    const usize n = as<usize>(out_bits_per_sym);
    if ((code_bits.size() % n) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize l = code_bits.size() / n;
    if (out_bits.size() < l) {
        return ErrorCode::InvalidArgument;
    }
    if (l > 0u && l > Limits<usize>::kMax / num_states) {
        return ErrorCode::Overflow;
    }
    if (l == 0) return Error::ok();

    const u32* ns_ptr = next_states.data();
    const u32* out_ptr = outputs.data();

    ArenaTemp scratch = get_scratch(alloc);
    Array<u32> rsym(l, 0u, scratch.allocator());
    for (usize t = 0; t < l; ++t) {
        u32 w = 0u;
        for (usize j = 0; j < n; ++j) {
            w = (w << 1) | ((code_bits[t * n + j] != 0u) ? 1u : 0u);
        }
        rsym[t] = w;
    }

    const u32 k_inf = Limits<u32>::kMax;
    Array<u32> metric(num_states, k_inf, scratch.allocator());
    Array<u32> new_metric(num_states, k_inf, scratch.allocator());
    metric[0] = 0u;
    Array<i32> prev_state(l * num_states, -1, scratch.allocator());
    Array<u8> dec_bit(l * num_states, 0u, scratch.allocator());

    for (usize t = 0; t < l; ++t) {
        for (usize s = 0; s < num_states; ++s) new_metric[s] = k_inf;
        for (usize s = 0; s < num_states; ++s) {
            if (metric[s] == k_inf) continue;
            for (usize u = 0; u < 2u; ++u) {
                const usize idx = u * num_states + s;
                const usize ns = as<usize>(ns_ptr[idx]);
                if (ns >= num_states) return ErrorCode::InvalidArgument;
                const u32 ow = out_ptr[idx];
                const u32 dist = popcount_u32(rsym[t] ^ ow);
                const u32 cand =
                    (metric[s] > k_inf - 1u - dist) ? (k_inf - 1u) : (metric[s] + dist);
                if (cand < new_metric[ns]) {
                    new_metric[ns] = cand;
                    prev_state[t * num_states + ns] = as<i32>(s);
                    dec_bit[t * num_states + ns] = as<u8>(u);
                }
            }
        }
        keel::swap(metric, new_metric);
    }

    usize end_state = 0u;
    if (!terminated) {
        u32 best = metric[0];
        for (usize s = 1; s < num_states; ++s) {
            if (metric[s] < best) {
                best = metric[s];
                end_state = s;
            }
        }
    }

    usize st = end_state;
    for (usize ti = l; ti-- > 0;) {
        out_bits[ti] = dec_bit[ti * num_states + st];
        const i32 p = prev_state[ti * num_states + st];
        st = (p >= 0) ? as<usize>(p) : 0u;
    }
    return Error::ok();
}

bool validate_trellis_tables(ArrayRef<f64> next_states, ArrayRef<f64> outputs,
                             usize num_states, usize num_output_symbols) noexcept {
    const usize n = next_states.size();
    if (outputs.size() != n) return false;
    const f64 ns_f = as<f64>(num_states);
    const f64 no_f = as<f64>(num_output_symbols);
    for (usize i = 0u; i < n; ++i) {
        const f64 v = next_states[i];
        const f64 w = outputs[i];
        if (!keel::is_finite(v) || v < 0.0 || v >= ns_f || !keel::is_integer(v)) return false;
        if (!keel::is_finite(w) || w < 0.0 || w >= no_f || !keel::is_integer(w)) return false;
    }
    return true;
}

Error read_trellis_tables(ArrayRef<f64> next_states, ArrayRef<f64> outputs,
                          MutArrayRef<u32> out_ns, MutArrayRef<u32> out_out) noexcept {
    const usize n = next_states.size();
    if (outputs.size() != n || out_ns.size() < n || out_out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < n; ++i) {
        out_ns[i] = as<u32>(next_states[i]);
        out_out[i] = as<u32>(outputs[i]);
    }
    return Error::ok();
}

usize convenc_output_len(usize msg_bit_len, i32 in_bits_per_sym, i32 out_bits_per_sym,
                           ByteRef punc_pat) noexcept {
    if (in_bits_per_sym <= 0 || out_bits_per_sym <= 0 ||
        (msg_bit_len % as<usize>(in_bits_per_sym)) != 0u) {
        return 0u;
    }
    const usize l = msg_bit_len / as<usize>(in_bits_per_sym);
    const usize n = as<usize>(out_bits_per_sym);
    if (punc_pat.empty()) return l * n;
    const usize plen = punc_pat.size();
    usize kept = 0u;
    const usize total_raw = l * n;
    for (usize idx = 0u; idx < total_raw; ++idx) {
        if (punc_pat[idx % plen] != 0u) ++kept;
    }
    return kept;
}

Error convenc_ex(ByteRef msg_bits, MatRef<u32> next_states, MatRef<u32> outputs, i32 in_bits_per_sym,
                 i32 out_bits_per_sym, usize init_state, ByteRef punc_pat, MutByteRef out_bits,
                 usize* final_state_out) noexcept {
    if (in_bits_per_sym <= 0 || in_bits_per_sym > 20 || out_bits_per_sym <= 0 ||
        out_bits_per_sym > 31 || next_states.empty() || outputs.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize k = as<usize>(in_bits_per_sym);
    const usize num_in = usize{1} << k;
    const usize num_states = next_states.rows();
    if (next_states.cols() != num_in || outputs.rows() != num_states || outputs.cols() != num_in ||
        init_state >= num_states || (msg_bits.size() % k) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    if (!punc_pat.empty()) {
        usize ones = 0u;
        for (usize i = 0u; i < punc_pat.size(); ++i) {
            if (punc_pat[i] > 1u) return ErrorCode::InvalidArgument;
            if (punc_pat[i] != 0u) ++ones;
        }
        if (ones == 0u) return ErrorCode::InvalidArgument;
    }
    const usize l = msg_bits.size() / k;
    const usize need_len = convenc_output_len(msg_bits.size(), in_bits_per_sym, out_bits_per_sym, punc_pat);
    if (out_bits.size() < need_len) return ErrorCode::InvalidArgument;

    const u32* ns_ptr = next_states.data();
    const u32* out_ptr = outputs.data();
    const usize plen = punc_pat.size();
    usize state = init_state;
    usize raw_idx = 0u;
    usize oi = 0u;

    for (usize t = 0u; t < l; ++t) {
        usize u = 0u;
        for (usize b = 0u; b < k; ++b) {
            if (msg_bits[t * k + b] > 1u) return ErrorCode::InvalidArgument;
            u = (u << 1u) | as<usize>(msg_bits[t * k + b] & 1u);
        }
        const usize idx = u * num_states + state;
        const u32 out_word = out_ptr[idx];
        for (i32 j = out_bits_per_sym - 1; j >= 0; --j) {
            const u8 bit = as<u8>((out_word >> as<u32>(j)) & 1u);
            if (punc_pat.empty() || punc_pat[raw_idx % plen] != 0u) {
                out_bits[oi++] = bit;
            }
            ++raw_idx;
        }
        state = as<usize>(ns_ptr[idx]);
        if (state >= num_states) return ErrorCode::InvalidArgument;
    }
    if (final_state_out != nullptr) *final_state_out = state;
    return Error::ok();
}

Result<usize> vitdec_num_steps(usize rx_len, i32 out_bits_per_sym, ByteRef punc_pat) noexcept {
    if (out_bits_per_sym <= 0 || out_bits_per_sym > 31) return ErrorCode::InvalidArgument;
    const usize n = as<usize>(out_bits_per_sym);
    if (punc_pat.empty()) {
        if ((rx_len % n) != 0u) return ErrorCode::InvalidArgument;
        return rx_len / n;
    }
    const usize plen = punc_pat.size();
    usize ones = 0u;
    for (usize i = 0u; i < plen; ++i) {
        if (punc_pat[i] > 1u) return ErrorCode::InvalidArgument;
        if (punc_pat[i] != 0u) ++ones;
    }
    if (ones == 0u) return ErrorCode::InvalidArgument;
    usize steps = 0u;
    usize kept = 0u;
    usize raw_idx = 0u;
    while (kept < rx_len) {
        for (usize j = 0u; j < n; ++j) {
            if (punc_pat[raw_idx % plen] != 0u) ++kept;
            ++raw_idx;
        }
        ++steps;
    }
    if (kept != rx_len) return ErrorCode::InvalidArgument;
    return steps;
}

Error vitdec_ex(ArrayRef<f64> rx_vals, MatRef<u32> next_states, MatRef<u32> outputs,
                i32 in_bits_per_sym, i32 out_bits_per_sym, usize tblen, VitDecOpMode op_mode,
                VitDecType dec_type, i32 nsdec, ByteRef punc_pat, ArrayRef<f64> init_metric,
                MatRef<u32> init_states, MatRef<u32> init_inputs, MutByteRef out_bits,
                MutArrayRef<f64> final_metric, MutMatRef<u32> final_states,
                MutMatRef<u32> final_inputs, Allocator* alloc) {
    if (in_bits_per_sym <= 0 || in_bits_per_sym > 20 || out_bits_per_sym <= 0 ||
        out_bits_per_sym > 31 || tblen == 0u || next_states.empty() || outputs.empty()) {
        return ErrorCode::InvalidArgument;
    }
    if (dec_type == VitDecType::Soft && (nsdec < 1 || nsdec > 16)) {
        return ErrorCode::InvalidArgument;
    }
    const usize k = as<usize>(in_bits_per_sym);
    const usize n = as<usize>(out_bits_per_sym);
    const usize num_in = usize{1} << k;
    const usize num_states = next_states.rows();
    if (next_states.cols() != num_in || outputs.rows() != num_states || outputs.cols() != num_in) {
        return ErrorCode::InvalidArgument;
    }

    KEEL_TRY_ASSIGN(const usize l, vitdec_num_steps(rx_vals.size(), out_bits_per_sym, punc_pat));
    if (out_bits.size() < l * k) return ErrorCode::InvalidArgument;
    if (op_mode == VitDecOpMode::Cont) {
        if (!init_metric.empty() && init_metric.size() != num_states) return ErrorCode::InvalidArgument;
        if (!init_states.empty() && (init_states.rows() != num_states || init_states.cols() != tblen)) {
            return ErrorCode::InvalidArgument;
        }
        if (!init_inputs.empty() && (init_inputs.rows() != num_states || init_inputs.cols() != tblen)) {
            return ErrorCode::InvalidArgument;
        }
        if (!final_metric.empty() && final_metric.size() < num_states) return ErrorCode::InvalidArgument;
        if (!final_states.empty() &&
            (final_states.rows() != num_states || final_states.cols() != tblen)) {
            return ErrorCode::InvalidArgument;
        }
        if (!final_inputs.empty() &&
            (final_inputs.rows() != num_states || final_inputs.cols() != tblen)) {
            return ErrorCode::InvalidArgument;
        }
    }

    const u32* ns_ptr = next_states.data();
    const u32* out_ptr = outputs.data();
    const usize plen = punc_pat.size();
    const f64 max_s = (dec_type == VitDecType::Soft) ? as<f64>((1ULL << as<u32>(nsdec)) - 1ULL) : 0.0;
    const f64 k_inf = Limits<f64>::infinity();

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> metric(num_states, k_inf, sa);
    Array<f64> new_metric(num_states, k_inf, sa);
    if (!init_metric.empty() && op_mode == VitDecOpMode::Cont) {
        for (usize s = 0u; s < num_states; ++s) metric[s] = init_metric[s];
    } else {
        metric[0] = 0.0;
    }

    auto emit_sym = [&](usize step, u32 inp) {
        for (usize b = 0u; b < k; ++b) {
            out_bits[step * k + b] = as<u8>((inp >> as<u32>(k - 1u - b)) & 1u);
        }
    };

    auto run_step = [&](usize t, usize& rx_pos, MutArrayRef<u32> p_st, MutArrayRef<u32> p_in) -> Error {
        for (usize s = 0u; s < num_states; ++s) {
            new_metric[s] = k_inf;
            p_st[s] = 0u;
            p_in[s] = 0u;
        }
        f64 rx_sym[32]{};
        bool keep_sym[32]{};
        for (usize j = 0u; j < n; ++j) {
            const usize raw_idx = t * n + j;
            const bool kept = punc_pat.empty() || (punc_pat[raw_idx % plen] != 0u);
            keep_sym[j] = kept;
            if (kept) {
                const f64 r = rx_vals[rx_pos++];
                if (!keel::is_finite(r)) return ErrorCode::InvalidArgument;
                if (dec_type == VitDecType::Hard && r != 0.0 && r != 1.0) {
                    return ErrorCode::InvalidArgument;
                }
                rx_sym[j] = r;
            }
        }
        for (usize s = 0u; s < num_states; ++s) {
            if (!keel::is_finite(metric[s])) continue;
            for (usize u = 0u; u < num_in; ++u) {
                const usize idx = u * num_states + s;
                const usize ns = as<usize>(ns_ptr[idx]);
                if (ns >= num_states) return ErrorCode::InvalidArgument;
                const u32 ow = out_ptr[idx];
                f64 bm = 0.0;
                for (usize j = 0u; j < n; ++j) {
                    if (!keep_sym[j]) continue;
                    const u32 exp_bit = (ow >> as<u32>(n - 1u - j)) & 1u;
                    const f64 r = rx_sym[j];
                    if (dec_type == VitDecType::Hard) {
                        const u32 rbit = (r != 0.0) ? 1u : 0u;
                        if (rbit != exp_bit) bm += 1.0;
                    } else if (dec_type == VitDecType::Unquant) {
                        bm += (exp_bit == 0u) ? (-r) : r;
                    } else {
                        bm += (exp_bit == 0u) ? r : (max_s - r);
                    }
                }
                const f64 cand = metric[s] + bm;
                if (cand < new_metric[ns]) {
                    new_metric[ns] = cand;
                    p_st[ns] = as<u32>(s);
                    p_in[ns] = as<u32>(u);
                }
            }
        }
        keel::swap(metric, new_metric);
        return Error::ok();
    };

    auto find_best_state = [&]() noexcept -> usize {
        usize best_st = 0u;
        f64 best = metric[0];
        for (usize s = 1u; s < num_states; ++s) {
            if (metric[s] <= best) {
                best = metric[s];
                best_st = s;
            }
        }
        return best_st;
    };

    if (l == 0u) {
        if (op_mode == VitDecOpMode::Cont) {
            if (!final_metric.empty()) {
                for (usize s = 0u; s < num_states; ++s) final_metric[s] = metric[s];
            }
            if (!final_states.empty()) {
                for (usize c = 0u; c < tblen; ++c) {
                    for (usize s = 0u; s < num_states; ++s) {
                        final_states(s, c) = init_states.empty() ? 0u : init_states(s, c);
                    }
                }
            }
            if (!final_inputs.empty()) {
                for (usize c = 0u; c < tblen; ++c) {
                    for (usize s = 0u; s < num_states; ++s) {
                        final_inputs(s, c) = init_inputs.empty() ? 0u : init_inputs(s, c);
                    }
                }
            }
        }
        return Error::ok();
    }

    usize rx_pos = 0u;
    if (op_mode == VitDecOpMode::Cont) {
        Array<u32> tb_states(num_states * tblen, 0u, sa);
        Array<u32> tb_inputs(num_states * tblen, 0u, sa);
        if (!init_states.empty()) {
            for (usize i = 0u; i < num_states * tblen; ++i) tb_states[i] = init_states.data()[i];
        }
        if (!init_inputs.empty()) {
            for (usize i = 0u; i < num_states * tblen; ++i) tb_inputs[i] = init_inputs.data()[i];
        }
        Array<u32> p_st(num_states, 0u, sa);
        Array<u32> p_in(num_states, 0u, sa);

        for (usize t = 0u; t < l; ++t) {
            KEEL_TRY(run_step(t, rx_pos, p_st.as_mut_ref(), p_in.as_mut_ref()));
            f64 min_m = k_inf;
            for (usize s = 0u; s < num_states; ++s) {
                if (metric[s] < min_m) min_m = metric[s];
            }
            if (keel::is_finite(min_m)) {
                for (usize s = 0u; s < num_states; ++s) {
                    if (keel::is_finite(metric[s])) metric[s] -= min_m;
                }
            }
            usize st = find_best_state();
            st = as<usize>(p_st[st]);
            for (usize c = tblen; c-- > 1u;) {
                st = as<usize>(tb_states[c * num_states + st]);
            }
            emit_sym(t, tb_inputs[st]);
            for (usize c = 0u; c + 1u < tblen; ++c) {
                for (usize s = 0u; s < num_states; ++s) {
                    tb_states[c * num_states + s] = tb_states[(c + 1u) * num_states + s];
                    tb_inputs[c * num_states + s] = tb_inputs[(c + 1u) * num_states + s];
                }
            }
            for (usize s = 0u; s < num_states; ++s) {
                tb_states[(tblen - 1u) * num_states + s] = p_st[s];
                tb_inputs[(tblen - 1u) * num_states + s] = p_in[s];
            }
        }
        if (!final_metric.empty()) {
            for (usize s = 0u; s < num_states; ++s) final_metric[s] = metric[s];
        }
        if (!final_states.empty()) {
            for (usize i = 0u; i < num_states * tblen; ++i) final_states.data()[i] = tb_states[i];
        }
        if (!final_inputs.empty()) {
            for (usize i = 0u; i < num_states * tblen; ++i) final_inputs.data()[i] = tb_inputs[i];
        }
        return Error::ok();
    }

    // Term or Trunc mode
    if (l > Limits<usize>::kMax / num_states) return ErrorCode::Overflow;
    Array<u32> prev_state(l * num_states, 0u, sa);
    Array<u32> prev_input(l * num_states, 0u, sa);
    for (usize t = 0u; t < l; ++t) {
        KEEL_TRY(run_step(t, rx_pos,
                          MutArrayRef<u32>(prev_state.data() + t * num_states, num_states),
                          MutArrayRef<u32>(prev_input.data() + t * num_states, num_states)));
        if (op_mode == VitDecOpMode::Trunc && t >= tblen) {
            usize st = find_best_state();
            for (usize ti = t; ti > t - tblen; --ti) {
                st = as<usize>(prev_state[ti * num_states + st]);
            }
            emit_sym(t - tblen, prev_input[(t - tblen) * num_states + st]);
        }
    }

    usize end_st = (op_mode == VitDecOpMode::Term) ? 0u : find_best_state();
    const usize flush_start = (op_mode == VitDecOpMode::Term || l <= tblen) ? 0u : (l - tblen);
    usize st = end_st;
    for (usize ti = l; ti-- > flush_start;) {
        emit_sym(ti, prev_input[ti * num_states + st]);
        st = as<usize>(prev_state[ti * num_states + st]);
    }
    return Error::ok();
}

} // namespace stem::comm
