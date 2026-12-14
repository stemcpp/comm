#include "stem/comm.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::comm {

namespace {

inline u8 col_bit(const u8* mat, usize rows, usize r, usize c) noexcept {
    return (mat[c * rows + r] != 0u) ? 1u : 0u;
}

inline i32 poly_deg(ByteRef a) noexcept {
    for (i32 i = as<i32>(a.size()) - 1; i >= 0; --i) {
        if ((a[as<usize>(i)] & 1u) != 0u) return i;
    }
    return -1;
}

Array<u8> poly_mod(ByteRef a_in, ByteRef b, Allocator* alloc) {
    Array<u8> a = Array<u8>::from(a_in, alloc);
    const i32 db = poly_deg(b);
    for (usize i = 0; i < a.size(); ++i) a[i] &= 1u;
    for (i32 da = poly_deg(a.as_ref()); da >= db && da >= 0; da = poly_deg(a.as_ref())) {
        for (i32 j = 0; j <= db; ++j) {
            a[as<usize>(j + da - db)] ^= (b[as<usize>(j)] & 1u);
        }
    }
    a.resize(db > 0 ? as<usize>(db) : 0u);
    return a;
}

struct PolyQr {
    Array<u8> q;
    Array<u8> r;
};

PolyQr poly_div_mod(ByteRef a_in, ByteRef b, Allocator* alloc) {
    Array<u8> a = Array<u8>::from(a_in, alloc);
    const i32 db = poly_deg(b);
    for (usize i = 0; i < a.size(); ++i) a[i] &= 1u;
    const i32 da0 = poly_deg(a.as_ref());
    Array<u8> q(da0 >= db ? as<usize>(da0 - db + 1) : 1u, 0u, alloc);
    for (i32 da = da0; da >= db && da >= 0; da = poly_deg(a.as_ref())) {
        q[as<usize>(da - db)] ^= 1u;
        for (i32 j = 0; j <= db; ++j) {
            a[as<usize>(j + da - db)] ^= (b[as<usize>(j)] & 1u);
        }
    }
    a.resize(db > 0 ? as<usize>(db) : 1u);
    return {keel::move(q), keel::move(a)};
}

Array<u8> shift_matrix_col_major(ByteRef row_in, usize rows, usize n, Allocator* alloc) {
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> row = Array<u8>::from(row_in, scratch.allocator());
    Array<u8> out(rows * n, 0u, alloc);
    for (usize r = 0; r < rows; ++r) {
        for (usize c = 0; c < n; ++c) {
            out[c * rows + r] = row[c] & 1u;
        }
        const u8 last = row[n - 1];
        for (usize c = n - 1; c > 0; --c) row[c] = row[c - 1];
        row[0] = last;
    }
    return out;
}

bool next_combination(MutArrayRef<usize> c, usize n) noexcept {
    const usize w = c.size();
    if (w == 0) return false;
    usize i = w - 1;
    while (true) {
        if (c[i] < n - w + i) {
            ++c[i];
            for (usize j = i + 1; j < w; ++j) c[j] = c[j - 1] + 1;
            return true;
        }
        if (i == 0) return false;
        --i;
    }
}

} // namespace

u64 default_prim_poly(i32 m) noexcept {
    switch (m) {
    case 2: return 0x7ULL;
    case 3: return 0xBULL;
    case 4: return 0x13ULL;
    case 5: return 0x25ULL;
    case 6: return 0x43ULL;
    case 7: return 0x89ULL;
    case 8: return 0x11DULL;
    case 9: return 0x211ULL;
    case 10: return 0x409ULL;
    case 11: return 0x805ULL;
    case 12: return 0x1053ULL;
    case 13: return 0x201BULL;
    case 14: return 0x4443ULL;
    case 15: return 0x8003ULL;
    case 16: return 0x1100BULL;
    default: return 0ULL;
    }
}

Error gen2par(MatRef<u8> mat, MutMatRef<u8> out) noexcept {
    if (mat.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = mat.rows();
    const usize cols = mat.cols();
    if (rows == 0 || cols == 0 || rows >= cols) {
        return ErrorCode::InvalidArgument;
    }
    const usize pcols = cols - rows;
    if (out.rows() != pcols || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }

    const u8* m_ptr = mat.data();
    u8* out_ptr = out.data();

    bool last_is_i = true;
    for (usize i = 0; i < rows && last_is_i; ++i) {
        for (usize t = 0; t < rows; ++t) {
            if (col_bit(m_ptr, rows, i, pcols + t) != (i == t ? 1u : 0u)) {
                last_is_i = false;
                break;
            }
        }
    }

    bool first_is_i = true;
    for (usize i = 0; i < rows && first_is_i; ++i) {
        for (usize t = 0; t < rows; ++t) {
            if (col_bit(m_ptr, rows, i, t) != (i == t ? 1u : 0u)) {
                first_is_i = false;
                break;
            }
        }
    }

    if (!last_is_i && !first_is_i) {
        return ErrorCode::InvalidArgument;
    }

    for (usize i = 0; i < pcols * cols; ++i) out_ptr[i] = 0u;

    if (last_is_i) {
        for (usize i = 0; i < pcols; ++i) {
            for (usize j = 0; j < pcols; ++j) {
                out_ptr[j * pcols + i] = (i == j) ? 1u : 0u;
            }
            for (usize t = 0; t < rows; ++t) {
                out_ptr[(pcols + t) * pcols + i] = col_bit(m_ptr, rows, t, i);
            }
        }
    } else {
        for (usize i = 0; i < pcols; ++i) {
            for (usize t = 0; t < rows; ++t) {
                out_ptr[t * pcols + i] = col_bit(m_ptr, rows, t, rows + i);
            }
            for (usize j = 0; j < pcols; ++j) {
                out_ptr[(rows + j) * pcols + i] = (i == j) ? 1u : 0u;
            }
        }
    }
    return Error::ok();
}

Result<BlockCodeMatrices> hammgen(i32 m, u64 prim_mask, Allocator* alloc) {
    if (m < 2 || m > 24) {
        return ErrorCode::InvalidArgument;
    }
    const u64 pmask = (prim_mask == 0ULL) ? default_prim_poly(m) : prim_mask;
    if (pmask == 0ULL || (pmask & 1ULL) == 0ULL || (pmask & (1ULL << as<u32>(m))) == 0ULL ||
        (pmask >> as<u32>(m + 1)) != 0ULL) {
        return ErrorCode::InvalidArgument;
    }

    const usize mu = as<usize>(m);
    const usize n = (usize{1} << mu) - 1u;
    const usize k = n - mu;

    BlockCodeMatrices out{Array<u8>(mu * n, 0u, alloc), Array<u8>(k * n, 0u, alloc), n, k};
    const u64 top_bit = 1ULL << m;
    u64 r = 1ULL;
    for (usize i = 0; i < n; ++i) {
        if (r == 0ULL || (i > 0u && r == 1ULL)) {
            return ErrorCode::InvalidArgument;
        }
        for (usize j = 0; j < mu; ++j) {
            out.h[i * mu + j] = as<u8>((r >> j) & 1ULL);
        }
        r <<= 1;
        if ((r & top_bit) != 0ULL) r ^= pmask;
    }
    if (r != 1ULL) {
        return ErrorCode::InvalidArgument;
    }

    KEEL_TRY(gen2par(MatRef<u8>(out.h.as_ref(), mu, n), MutMatRef<u8>(out.g.as_mut_ref(), k, n)));
    return out;
}

Result<CyclPolyResult> cyclpoly(i32 n, i32 k, CyclPolyMode mode, Allocator* alloc) {
    if (n < 1 || k < 1 || k > n) {
        return ErrorCode::InvalidArgument;
    }
    const i32 m = n - k;
    if (m > 25) {
        return ErrorCode::InvalidArgument;
    }
    CyclPolyResult out{Array<u8>(alloc), 0, as<usize>(m) + 1u};

    if (m == 0) {
        out.polys.push_back(1u);
        out.num_polys = 1;
        return out;
    }
    if (m == 1) {
        out.polys.push_back(1u);
        out.polys.push_back(1u);
        out.num_polys = 1;
        return out;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> pp(as<usize>(n) + 1u, 0u, scratch.allocator());
    pp[0] = 1u;
    pp[as<usize>(n)] = 1u;

    const u64 nn = (1ULL << (m - 1)) - 1ULL;
    const usize plen = as<usize>(m) + 1u;
    Array<u8> cand(plen, 0u, scratch.allocator());

    auto fill_cand = [&](u64 idx, bool msb_first) {
        cand[0] = 1u;
        cand[as<usize>(m)] = 1u;
        for (i32 p = 0; p < m - 1; ++p) {
            const i32 shift = msb_first ? (m - 2 - p) : p;
            cand[as<usize>(1 + p)] = as<u8>((idx >> shift) & 1ULL);
        }
    };
    auto divides = [&]() {
        const Array<u8> rem = poly_mod(pp.as_ref(), cand.as_ref(), scratch.allocator());
        return poly_deg(rem.as_ref()) < 0;
    };
    auto count_terms = [](ByteRef t) -> i32 {
        i32 s = 0;
        for (usize i = 0; i < t.size(); ++i) s += as<i32>(t[i] & 1u);
        return s;
    };

    if (mode == CyclPolyMode::First) {
        for (u64 i = 0; i <= nn; ++i) {
            fill_cand(i, true);
            if (divides()) {
                out.polys = Array<u8>::from(cand.as_ref(), alloc);
                out.num_polys = 1;
                return out;
            }
        }
        return out;
    }

    if (mode == CyclPolyMode::Min) {
        for (i32 j = 2; j <= m + 1; ++j) {
            for (u64 i = 0; i <= nn; ++i) {
                fill_cand(i, true);
                if (count_terms(cand.as_ref()) == j && divides()) {
                    out.polys = Array<u8>::from(cand.as_ref(), alloc);
                    out.num_polys = 1;
                    return out;
                }
            }
        }
        return out;
    }

    if (mode == CyclPolyMode::Max) {
        for (i32 j = m + 1; j >= 2; --j) {
            for (u64 i = 0; i <= nn; ++i) {
                fill_cand(i, false);
                if (count_terms(cand.as_ref()) == j && divides()) {
                    out.polys = Array<u8>::from(cand.as_ref(), alloc);
                    out.num_polys = 1;
                    return out;
                }
            }
        }
        return out;
    }

    // All: collect all divisors, stably sorted by Hamming weight ascending.
    struct PolyEntry {
        usize row_idx;
        i32 weight;
    };
    Array<u8> flat_rows(scratch.allocator());
    Array<PolyEntry> entries(scratch.allocator());
    for (u64 i = 0; i <= nn; ++i) {
        fill_cand(i, true);
        if (divides()) {
            const usize ridx = entries.size();
            entries.push_back({ridx, count_terms(cand.as_ref())});
            for (usize c = 0; c < plen; ++c) flat_rows.push_back(cand[c]);
        }
    }
    const usize num_found = entries.size();
    if (num_found == 0) return out;

    keel::sort(entries.as_mut_ref(), [](const PolyEntry& a, const PolyEntry& b) {
        if (a.weight != b.weight) return a.weight < b.weight;
        return a.row_idx < b.row_idx;
    });

    out.polys = Array<u8>(num_found * plen, 0u, alloc);
    for (usize r = 0; r < num_found; ++r) {
        const usize src_off = entries[r].row_idx * plen;
        for (usize c = 0; c < plen; ++c) {
            out.polys[c * num_found + r] = flat_rows[src_off + c];
        }
    }
    out.num_polys = num_found;
    return out;
}

Result<CyclPolyResult> cyclpoly_weight(i32 n, i32 k, i32 target_weight, Allocator* alloc) {
    if (n < 1 || k < 1 || k > n || target_weight < 1) {
        return ErrorCode::InvalidArgument;
    }
    const i32 m = n - k;
    if (m > 25) {
        return ErrorCode::InvalidArgument;
    }
    const usize plen = as<usize>(m) + 1u;
    CyclPolyResult out{Array<u8>(alloc), 0u, plen};
    if (m == 0) {
        if (target_weight == 1) {
            out.polys.push_back(1u);
            out.num_polys = 1u;
        }
        return out;
    }
    if (m == 1) {
        if (target_weight == 2) {
            out.polys.push_back(1u);
            out.polys.push_back(1u);
            out.num_polys = 1u;
        }
        return out;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> pp(as<usize>(n) + 1u, 0u, scratch.allocator());
    pp[0] = 1u;
    pp[as<usize>(n)] = 1u;
    const u64 nn = (1ULL << (m - 1)) - 1ULL;
    Array<u8> cand(plen, 0u, scratch.allocator());
    Array<u8> flat_rows(scratch.allocator());
    usize num_found = 0u;

    for (u64 i = 0ULL; i <= nn; ++i) {
        cand[0] = 1u;
        cand[as<usize>(m)] = 1u;
        i32 w = 2;
        for (i32 p = 0; p < m - 1; ++p) {
            const u8 bit = as<u8>((i >> (m - 2 - p)) & 1ULL);
            cand[as<usize>(1 + p)] = bit;
            w += as<i32>(bit);
        }
        if (w == target_weight) {
            const Array<u8> rem = poly_mod(pp.as_ref(), cand.as_ref(), scratch.allocator());
            if (poly_deg(rem.as_ref()) < 0) {
                for (usize c = 0u; c < plen; ++c) flat_rows.push_back(cand[c]);
                ++num_found;
            }
        }
    }
    if (num_found == 0u) return out;
    out.polys = Array<u8>(num_found * plen, 0u, alloc);
    for (usize r = 0u; r < num_found; ++r) {
        for (usize c = 0u; c < plen; ++c) {
            out.polys[c * num_found + r] = flat_rows[r * plen + c];
        }
    }
    out.num_polys = num_found;
    return out;
}

Result<BlockCodeMatrices> cyclgen(i32 n, ByteRef gen_poly, bool systematic, Allocator* alloc) {
    const i32 m = poly_deg(gen_poly);
    if (m < 1 || n <= m) {
        return ErrorCode::InvalidArgument;
    }
    const i32 k = n - m;

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> pp(as<usize>(n) + 1u, 0u, scratch.allocator());
    pp[0] = 1u;
    pp[as<usize>(n)] = 1u;
    if (poly_deg(poly_mod(pp.as_ref(), gen_poly, scratch.allocator()).as_ref()) >= 0) {
        return ErrorCode::InvalidArgument;
    }

    const usize nu = as<usize>(n);
    const usize ku = as<usize>(k);
    const usize mu = as<usize>(m);

    BlockCodeMatrices out{Array<u8>(alloc), Array<u8>(alloc), nu, ku};
    if (!systematic) {
        Array<u8> pc = poly_div_mod(pp.as_ref(), gen_poly, scratch.allocator()).q;
        pc.resize(ku + 1u, 0u);
        Array<u8> hrow(nu, 0u, scratch.allocator());
        for (usize j = 0; j <= ku; ++j) hrow[j] = pc[ku - j] & 1u;
        out.h = shift_matrix_col_major(hrow.as_ref(), mu, nu, alloc);

        Array<u8> grow(nu, 0u, scratch.allocator());
        for (usize j = 0; j < gen_poly.size() && j < nu; ++j) grow[j] = gen_poly[j] & 1u;
        out.g = shift_matrix_col_major(grow.as_ref(), ku, nu, alloc);
    } else {
        Array<u8> b_flat(ku * mu, 0u, scratch.allocator());
        for (usize i = 0; i < ku; ++i) {
            Array<u8> xpow(mu + i + 1u, 0u, scratch.allocator());
            xpow[mu + i] = 1u;
            Array<u8> rem = poly_mod(xpow.as_ref(), gen_poly, scratch.allocator());
            for (usize c = 0; c < rem.size() && c < mu; ++c) {
                b_flat[i * mu + c] = rem[c] & 1u;
            }
        }
        out.h = Array<u8>(mu * nu, 0u, alloc);
        for (usize r = 0; r < mu; ++r) {
            for (usize c = 0; c < mu; ++c) {
                out.h[c * mu + r] = (r == c) ? 1u : 0u;
            }
            for (usize t = 0; t < ku; ++t) {
                out.h[(mu + t) * mu + r] = b_flat[t * mu + r];
            }
        }
        out.g = Array<u8>(ku * nu, 0u, alloc);
        for (usize r = 0; r < ku; ++r) {
            for (usize c = 0; c < mu; ++c) {
                out.g[c * ku + r] = b_flat[r * mu + c];
            }
            for (usize t = 0; t < ku; ++t) {
                out.g[(mu + t) * ku + r] = (r == t) ? 1u : 0u;
            }
        }
    }
    return out;
}

Error syndtable(MatRef<u8> h, MutMatRef<u8> out, Allocator* alloc) {
    if (h.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize nk = h.rows();
    const usize n = h.cols();
    if (nk == 0 || n == 0 || nk > 24) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_synd = usize{1} << nk;
    if (out.rows() != num_synd || out.cols() != n) {
        return ErrorCode::InvalidArgument;
    }

    const u8* h_ptr = h.data();
    u8* out_ptr = out.data();

    ArenaTemp scratch = get_scratch(alloc);
    Array<u32> col_synd(n, 0u, scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        u32 s = 0u;
        for (usize i = 0; i < nk; ++i) {
            if (col_bit(h_ptr, nk, i, j) != 0u) {
                s |= (u32{1} << (nk - 1u - i));
            }
        }
        col_synd[j] = s;
    }

    for (usize i = 0; i < num_synd * n; ++i) out_ptr[i] = 0u;

    Array<u8> filled(num_synd, 0u, scratch.allocator());
    filled[0] = 1u;
    usize cnt = 1u;

    Array<usize> comb(scratch.allocator());
    for (usize w = 1; w <= n && cnt < num_synd; ++w) {
        comb.resize(w);
        for (usize i = 0; i < w; ++i) comb[i] = i;
        do {
            u32 s = 0u;
            for (usize i = 0; i < w; ++i) s ^= col_synd[comb[i]];
            if (filled[s] == 0u) {
                filled[s] = 1u;
                for (usize i = 0; i < w; ++i) {
                    out_ptr[comb[i] * num_synd + as<usize>(s)] = 1u;
                }
                if (++cnt == num_synd) break;
            }
        } while (next_combination(comb.as_mut_ref(), n));
    }
    return Error::ok();
}

Error block_encode(MatRef<u8> msg_words, MatRef<u8> g, MutMatRef<u8> code_words) noexcept {
    if (g.empty() || msg_words.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize k = g.rows();
    const usize n = g.cols();
    const usize num_words = msg_words.rows();
    if (k == 0 || n <= k || msg_words.cols() != k || code_words.rows() != num_words ||
        code_words.cols() != n) {
        return ErrorCode::InvalidArgument;
    }

    const u8* m_ptr = msg_words.data();
    const u8* g_ptr = g.data();
    u8* c_ptr = code_words.data();

    for (usize c = 0; c < n; ++c) {
        u8* dst_col = c_ptr + c * num_words;
        for (usize w = 0; w < num_words; ++w) {
            dst_col[w] = 0u;
        }
        for (usize p = 0; p < k; ++p) {
            if (col_bit(g_ptr, k, p, c) != 0u) {
                const u8* src_col = m_ptr + p * num_words;
                for (usize w = 0; w < num_words; ++w) {
                    dst_col[w] ^= (src_col[w] & 1u);
                }
            }
        }
    }
    return Error::ok();
}

Error block_decode(MatRef<u8> code_words, MatRef<u8> g, MatRef<u8> h, MutMatRef<u8> msg_words,
                   MutArrayRef<i32> err_counts, Allocator* alloc) {
    return block_decode_ex(code_words, g, h, msg_words, err_counts, MutMatRef<u8>{}, alloc);
}

Error block_decode_ex(MatRef<u8> code_words, MatRef<u8> g, MatRef<u8> h, MutMatRef<u8> msg_words,
                      MutArrayRef<i32> err_counts, MutMatRef<u8> corrected_code,
                      Allocator* alloc) {
    if (g.empty() || h.empty() || code_words.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize k = g.rows();
    const usize n = g.cols();
    const usize num_words = code_words.rows();
    if (k == 0 || n <= k || h.rows() != (n - k) || h.cols() != n || code_words.cols() != n ||
        msg_words.rows() != num_words || msg_words.cols() != k) {
        return ErrorCode::InvalidArgument;
    }
    if (!err_counts.empty() && err_counts.size() < num_words) {
        return ErrorCode::InvalidArgument;
    }
    if (!corrected_code.empty() &&
        (corrected_code.rows() != num_words || corrected_code.cols() != n)) {
        return ErrorCode::InvalidArgument;
    }
    const usize nk = n - k;
    if (nk > 24) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_synd = usize{1} << nk;
    if (num_synd > Limits<usize>::kMax / n) {
        return ErrorCode::Overflow;
    }

    const u8* g_ptr = g.data();
    const u8* h_ptr = h.data();
    const u8* c_ptr = code_words.data();
    u8* m_ptr = msg_words.data();
    u8* cc_ptr = corrected_code.data();

    bool first_k = true;
    bool last_k = true;
    for (usize i = 0; i < k && (first_k || last_k); ++i) {
        for (usize j = 0; j < k; ++j) {
            const u8 want = (i == j) ? 1u : 0u;
            if (col_bit(g_ptr, k, i, j) != want) first_k = false;
            if (col_bit(g_ptr, k, i, nk + j) != want) last_k = false;
        }
    }
    if (!first_k && !last_k) {
        return ErrorCode::InvalidArgument;
    }
    const usize msg_off = first_k ? 0u : nk;

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> table(num_synd * n, 0u, scratch.allocator());
    KEEL_TRY(syndtable(h, MutMatRef<u8>(table.as_mut_ref(), num_synd, n), scratch.allocator()));

    for (usize w = 0; w < num_words; ++w) {
        usize synd = 0u;
        for (usize j = 0; j < nk; ++j) {
            u8 b = 0u;
            for (usize i = 0; i < n; ++i) {
                b ^= (col_bit(h_ptr, nk, j, i) & (c_ptr[i * num_words + w] & 1u));
            }
            synd = (synd << 1) | as<usize>(b & 1u);
        }
        for (usize p = 0; p < k; ++p) {
            const u8 leader_bit = table[(msg_off + p) * num_synd + synd];
            m_ptr[p * num_words + w] =
                (c_ptr[(msg_off + p) * num_words + w] & 1u) ^ leader_bit;
        }
        if (!corrected_code.empty()) {
            for (usize p = 0; p < n; ++p) {
                cc_ptr[p * num_words + w] =
                    (c_ptr[p * num_words + w] & 1u) ^ table[p * num_synd + synd];
            }
        }
        if (!err_counts.empty()) {
            i32 cnt = 0;
            for (usize p = 0; p < n; ++p) {
                cnt += as<i32>(table[p * num_synd + synd]);
            }
            err_counts[w] = cnt;
        }
    }
    return Error::ok();
}

Result<u64> pack_prim_poly_mask(ArrayRef<f64> bits, i32 m) noexcept {
    if (m < 2 || m > 62 || bits.size() != as<usize>(m) + 1u) return ErrorCode::InvalidArgument;
    u64 pmask = 0ULL;
    for (usize j = 0u; j < bits.size(); ++j) {
        if (bits[j] != 0.0) pmask |= (1ULL << j);
    }
    if ((pmask & 1ULL) == 0ULL || (pmask & (1ULL << as<u32>(m))) == 0ULL) {
        return ErrorCode::InvalidArgument;
    }
    return pmask;
}

Result<i32> parse_cyclgen_poly(ArrayRef<f64> raw, MutArrayRef<u8> out_bits) noexcept {
    if (out_bits.size() < raw.size()) return ErrorCode::InvalidArgument;
    i32 deg = -1;
    for (usize i = 0u; i < raw.size(); ++i) {
        if (raw[i] != 0.0) {
            out_bits[i] = 1u;
            deg = as<i32>(i);
        } else {
            out_bits[i] = 0u;
        }
    }
    return deg;
}

bool validate_binary_01(ArrayRef<f64> v) noexcept {
    for (usize i = 0u; i < v.size(); ++i) {
        if (v[i] != 0.0 && v[i] != 1.0) return false;
    }
    return true;
}

Error pack_block_words_decimal(ArrayRef<f64> vals, usize bits_per_word,
                               MutMatRef<u8> out_words) noexcept {
    const usize nw = vals.size();
    if (bits_per_word == 0u || bits_per_word > 62u ||
        out_words.rows() != nw || out_words.cols() != bits_per_word) {
        return ErrorCode::InvalidArgument;
    }
    const f64 maxv = as<f64>((1ULL << as<u32>(bits_per_word)) - 1ULL);
    u8* dst = out_words.data();
    for (usize w = 0u; w < nw; ++w) {
        const f64 x = vals[w];
        if (!keel::is_finite(x) || x < 0.0 || x > maxv || !keel::is_integer(x)) {
            return ErrorCode::InvalidArgument;
        }
        const u64 xi = as<u64>(x);
        for (usize p = 0u; p < bits_per_word; ++p) {
            dst[p * nw + w] = as<u8>((xi >> p) & 1ULL);
        }
    }
    return Error::ok();
}

Error unpack_block_words_decimal(MatRef<u8> words, MutArrayRef<f64> out_vals) noexcept {
    const usize nw = words.rows();
    const usize nbits = words.cols();
    if (out_vals.size() < nw) return ErrorCode::InvalidArgument;
    const u8* src = words.data();
    for (usize w = 0u; w < nw; ++w) {
        f64 v = 0.0;
        for (usize p = 0u; p < nbits; ++p) {
            if (src[p * nw + w] != 0u) v += keel::pow(2.0, as<f64>(p));
        }
        out_vals[w] = v;
    }
    return Error::ok();
}

Error pack_block_words_binary_vec(ArrayRef<f64> bits, usize word_len,
                                  MutMatRef<u8> out_words) noexcept {
    if (word_len == 0u) return ErrorCode::InvalidArgument;
    const usize nw = out_words.rows();
    if (out_words.cols() != word_len || nw * word_len < bits.size()) {
        return ErrorCode::InvalidArgument;
    }
    u8* dst = out_words.data();
    keel::zero_n(dst, nw * word_len);
    for (usize i = 0u; i < bits.size(); ++i) {
        const usize w = i / word_len;
        const usize p = i % word_len;
        dst[p * nw + w] = (bits[i] != 0.0) ? 1u : 0u;
    }
    return Error::ok();
}

Error unpack_block_words_binary_vec(MatRef<u8> words, MutArrayRef<f64> out_bits) noexcept {
    const usize nw = words.rows();
    const usize word_len = words.cols();
    if (out_bits.size() < nw * word_len) return ErrorCode::InvalidArgument;
    const u8* src = words.data();
    for (usize w = 0u; w < nw; ++w) {
        for (usize c = 0u; c < word_len; ++c) {
            out_bits[w * word_len + c] = as<f64>(src[c * nw + w]);
        }
    }
    return Error::ok();
}

Error pack_block_words_transpose(MatRef<u8> words, MutMatRef<f64> out_mat) noexcept {
    const usize nw = words.rows();
    const usize nbits = words.cols();
    if (out_mat.rows() != nw || out_mat.cols() != nbits) return ErrorCode::InvalidArgument;
    const u8* src = words.data();
    f64* dst = out_mat.data();
    for (usize i = 0u; i < nw * nbits; ++i) dst[i] = as<f64>(src[i]);
    return Error::ok();
}

} // namespace stem::comm
