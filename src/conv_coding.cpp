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
    if (constraint_len < 1 || constraint_len > 25 || octal_generators.empty() ||
        octal_generators.size() > 30) {
        return ErrorCode::InvalidArgument;
    }

    const usize n = octal_generators.size();
    ArenaTemp scratch = get_scratch(alloc);
    Array<u64> g(n, 0ULL, scratch.allocator());
    const u64 max_gen = 1ULL << as<u32>(constraint_len);
    for (usize i = 0; i < n; ++i) {
        if (!octal_to_decimal(octal_generators[i], g[i]) || g[i] >= max_gen) {
            return ErrorCode::InvalidArgument;
        }
    }

    const usize num_states = usize{1} << as<usize>(constraint_len - 1);
    const usize num_input = 2u;
    const usize num_output = usize{1} << n;

    Trellis out{num_input, num_output, num_states, Array<u32>(num_states * num_input, 0u, alloc),
                Array<u32>(num_states * num_input, 0u, alloc)};

    const u64 state_mask = as<u64>(num_states - 1u);
    for (usize s = 0; s < num_states; ++s) {
        for (usize u = 0; u < num_input; ++u) {
            const u64 reg = (as<u64>(u) << as<usize>(constraint_len - 1)) | as<u64>(s);
            const u32 next_state = as<u32>((reg >> 1) & state_mask);
            u32 word = 0u;
            for (usize i = 0; i < n; ++i) {
                word = (word << 1) | bit_parity(reg & g[i]);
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

} // namespace stem::comm
