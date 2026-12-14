#include "stem/comm.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::comm {

namespace {

// ============================================================================
// Huffman Helpers (binary min-heap without STL)
// ============================================================================

struct HuffHeapNode {
    f64 prob;
    i32 id;
    i32 order;
};

inline bool huff_less(const HuffHeapNode& a, const HuffHeapNode& b) noexcept {
    if (a.prob != b.prob) return a.prob < b.prob;
    return a.order < b.order;
}

void heap_push(Array<HuffHeapNode>& heap, HuffHeapNode node) {
    heap.push_back(node);
    usize idx = heap.size() - 1u;
    while (idx > 0u) {
        const usize parent = (idx - 1u) / 2u;
        if (!huff_less(heap[idx], heap[parent])) break;
        keel::swap(heap[idx], heap[parent]);
        idx = parent;
    }
}

HuffHeapNode heap_pop(Array<HuffHeapNode>& heap) noexcept {
    const HuffHeapNode top = heap[0];
    heap[0] = heap[heap.size() - 1u];
    heap.pop_back();
    const usize n = heap.size();
    usize idx = 0u;
    while (true) {
        const usize left = 2u * idx + 1u;
        const usize right = left + 1u;
        usize smallest = idx;
        if (left < n && huff_less(heap[left], heap[smallest])) smallest = left;
        if (right < n && huff_less(heap[right], heap[smallest])) smallest = right;
        if (smallest == idx) break;
        keel::swap(heap[idx], heap[smallest]);
        idx = smallest;
    }
    return top;
}

struct HuffTreeNode {
    i32 parent = -1;
    u8 bit = 0u;
};

struct DecodeTrieNode {
    i32 first_child = -1;
    i32 next_sibling = -1;
    u8 digit = 0u;
    i32 sym = -1;
};

// ============================================================================
// Arithmetic Coding Bit Helpers
// ============================================================================

inline i32 ceil_log2_u64(u64 v) noexcept {
    if (v <= 1ULL) return 0;
    u64 x = v - 1ULL;
    i32 bits = 0;
    while (x > 0ULL) {
        x >>= 1;
        ++bits;
    }
    return bits;
}

inline u64 bitget(u64 x, i32 p) noexcept {
    return (x >> as<u32>(p - 1)) & 1ULL;
}

inline u64 mask_n(u64 x, i32 n) noexcept {
    return x & ((n == 64) ? ~0ULL : ((1ULL << as<u32>(n)) - 1ULL));
}

// ============================================================================
// DPCM-opt Autocorrelation & Levinson-Durbin
// ============================================================================

void dpcm_autocorr(ArrayRef<f64> x, i32 ord, MutArrayRef<f64> r) noexcept {
    const usize n = x.size();
    for (i32 k = 0; k <= ord; ++k) {
        f64 acc = 0.0;
        const usize last = n - as<usize>(k);
        for (usize i = 0; i < last; ++i) {
            acc += x[i] * x[i + as<usize>(k)];
        }
        r[as<usize>(k)] = acc / as<f64>(n - 1u - as<usize>(k));
    }
}

void dpcm_levinson_durbin(ArrayRef<f64> r, i32 ord, MutArrayRef<f64> a,
                          MutArrayRef<f64> prev) noexcept {
    for (i32 i = 0; i <= ord; ++i) a[as<usize>(i)] = 0.0;
    a[0] = 1.0;
    f64 d = r[0];
    for (i32 m = 0; m < ord; ++m) {
        f64 beta = 0.0;
        for (i32 j = 0; j <= m; ++j) {
            beta += a[as<usize>(j)] * r[as<usize>(m + 1 - j)];
        }
        const f64 k_ref = (d != 0.0) ? (-beta / d) : 0.0;
        for (i32 i = 0; i <= m; ++i) prev[as<usize>(i)] = a[as<usize>(i)];
        for (i32 i = 1; i <= m + 1; ++i) {
            a[as<usize>(i)] += k_ref * prev[as<usize>(m + 1 - i)];
        }
        d = (1.0 - k_ref * k_ref) * d;
    }
}

Result<LloydsResult> lloyds_impl(ArrayRef<f64> training, ArrayRef<f64> init_codebook, usize init_k,
                                 f64 tol, Allocator* alloc) {
    if (training.empty() || !keel::is_finite(tol)) return ErrorCode::InvalidArgument;

    if (!keel::is_finite(training[0])) return ErrorCode::InvalidArgument;
    f64 min_train = training[0];
    f64 max_train = training[0];
    for (usize i = 1; i < training.size(); ++i) {
        if (!keel::is_finite(training[i])) return ErrorCode::InvalidArgument;
        if (training[i] < min_train) min_train = training[i];
        if (training[i] > max_train) max_train = training[i];
    }
    if (max_train <= min_train) return ErrorCode::InvalidArgument;

    Array<f64> codebook(alloc);
    if (!init_codebook.empty()) {
        for (usize i = 0; i < init_codebook.size(); ++i) {
            if (!keel::is_finite(init_codebook[i])) return ErrorCode::InvalidArgument;
        }
        codebook = Array<f64>::from(init_codebook, alloc);
        keel::sort(codebook.as_mut_ref());
    } else if (init_k > 0u) {
        codebook.resize(init_k);
        const f64 step = (max_train - min_train) / as<f64>(init_k);
        for (usize i = 0; i < init_k; ++i) {
            codebook[i] = min_train + step * 0.5 + step * as<f64>(i);
        }
    } else {
        return ErrorCode::InvalidArgument;
    }

    const usize k = codebook.size();
    if (tol <= 0.0) tol = 1e-7;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> partition(k > 0u ? k - 1u : 0u, 0.0, alloc);
    Array<usize> bins(training.size(), 0u, scratch.allocator());

    auto update_partition = [&]() {
        for (usize i = 0; i + 1u < k; ++i) {
            partition[i] = 0.5 * (codebook[i] + codebook[i + 1u]);
        }
        keel::sort(partition.as_mut_ref());
    };
    auto classify = [&]() {
        KEEL_ASSERT(quantiz_index(training, partition.as_ref(), bins.as_mut_ref()).is_ok());
    };
    auto calc_distor = [&]() -> f64 {
        f64 sse = 0.0;
        for (usize i = 0; i < training.size(); ++i) {
            const f64 d = training[i] - codebook[bins[i]];
            sse += d * d;
        }
        return sse / as<f64>(training.size());
    };

    update_partition();
    classify();
    f64 distor = calc_distor();
    f64 last_distor = 0.0;
    const f64 ter_cond2 = Limits<f64>::kEpsilon * keel::abs(max_train);
    f64 rel_distor = (distor > ter_cond2) ? (keel::abs(distor - last_distor) / distor) : distor;

    constexpr usize kMaxIter = 10000u;
    usize iter = 0u;
    while (rel_distor > tol && rel_distor > ter_cond2 && iter < kMaxIter) {
        ++iter;
        for (usize i = 0; i < k; ++i) {
            f64 sum = 0.0;
            usize cnt = 0u;
            for (usize j = 0; j < training.size(); ++j) {
                if (bins[j] == i) {
                    sum += training[j];
                    ++cnt;
                }
            }
            if (cnt > 0u) {
                codebook[i] = sum / as<f64>(cnt);
            } else if (i == 0u) {
                if (partition.empty()) {
                    codebook[i] = 0.5 * (max_train + min_train);
                } else {
                    f64 s = 0.0;
                    usize c = 0u;
                    for (usize j = 0; j < training.size(); ++j) {
                        if (training[j] <= partition[0]) {
                            s += training[j];
                            ++c;
                        }
                    }
                    codebook[i] = (c > 0u) ? (s / as<f64>(c)) : (0.5 * (partition[0] + min_train));
                }
            } else if (i == k - 1u) {
                f64 s = 0.0;
                usize c = 0u;
                for (usize j = 0; j < training.size(); ++j) {
                    if (training[j] >= partition[i - 1u]) {
                        s += training[j];
                        ++c;
                    }
                }
                codebook[i] =
                    (c > 0u) ? (s / as<f64>(c)) : (0.5 * (max_train + partition[i - 1u]));
            } else {
                f64 s = 0.0;
                usize c = 0u;
                for (usize j = 0; j < training.size(); ++j) {
                    if (training[j] >= partition[i - 1u] && training[j] <= partition[i]) {
                        s += training[j];
                        ++c;
                    }
                }
                codebook[i] =
                    (c > 0u) ? (s / as<f64>(c)) : (0.5 * (partition[i] + partition[i - 1u]));
            }
        }
        update_partition();
        classify();
        last_distor = distor;
        distor = calc_distor();
        rel_distor = (distor > ter_cond2) ? (keel::abs(distor - last_distor) / distor) : distor;
    }

    LloydsResult out{keel::move(partition), keel::move(codebook), distor, rel_distor};
    return out;
}

Result<DpcmOptResult> dpcm_opt_impl(ArrayRef<f64> training, i32 order, ArrayRef<f64> init_codebook,
                                    usize init_k, Allocator* alloc) {
    if (order < 1 || training.size() < as<usize>(order) + 3u) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < training.size(); ++i) {
        if (!keel::is_finite(training[i])) return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = get_scratch(alloc);
    const usize ord_u = as<usize>(order);
    Array<f64> r(ord_u + 1u, 0.0, scratch.allocator());
    Array<f64> a(ord_u + 1u, 0.0, scratch.allocator());
    Array<f64> prev(ord_u + 1u, 0.0, scratch.allocator());

    dpcm_autocorr(training, order, r.as_mut_ref());
    dpcm_levinson_durbin(r.as_ref(), order, a.as_mut_ref(), prev.as_mut_ref());

    DpcmOptResult out{Array<f64>(ord_u + 1u, 0.0, alloc), Array<f64>(alloc), Array<f64>(alloc)};
    out.predictor[0] = 0.0;
    for (usize k = 1u; k <= ord_u; ++k) out.predictor[k] = -a[k];

    if (init_codebook.empty() && init_k == 0u) {
        return out;
    }

    const usize res_len = training.size() - ord_u;
    Array<f64> residual(res_len, 0.0, scratch.allocator());
    for (usize i = ord_u; i < training.size(); ++i) {
        f64 pred = 0.0;
        for (usize k = 1u; k <= ord_u; ++k) {
            pred += out.predictor[k] * training[i - k];
        }
        residual[i - ord_u] = training[i] - pred;
    }

    KEEL_TRY_ASSIGN(LloydsResult ll,
                    lloyds_impl(residual.as_ref(), init_codebook, init_k, 1e-7, alloc));
    out.partition = keel::move(ll.partition);
    out.codebook = keel::move(ll.codebook);
    return out;
}

} // namespace

// ============================================================================
// Huffman Coding
// ============================================================================

Result<HuffmanDict> huffman_dict(ArrayRef<f64> probs, Allocator* alloc) {
    return huffman_dict_ex(probs, 2u, false, alloc);
}

Result<HuffmanDict> huffman_dict_ex(ArrayRef<f64> probs, usize n_ary, bool min_var, Allocator* alloc) {
    const usize k = probs.size();
    if (k == 0u || n_ary < 2u) return ErrorCode::InvalidArgument;
    KEEL_TRY(huffman_validate_probs(probs));

    HuffmanDict out{Array<u32>(k + 1u, 0u, alloc), Array<u8>(alloc), 0.0};
    if (k == 1u) {
        out.offsets[0] = 0u;
        out.offsets[1] = 1u;
        out.bits.push_back(0u);
        out.avg_len = 1.0;
        return out;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<usize> order(k, 0u, sa);
    keel::iota(order, usize{0});
    keel::sort(order, [&](usize a, usize b) {
        if (probs[a] != probs[b]) return probs[a] < probs[b];
        return a < b;
    });

    struct NodeItem {
        f64 prob = 0.0;
        usize head = Limits<usize>::kMax;
        usize tail = Limits<usize>::kMax;
    };
    Array<usize> next_sym(k, Limits<usize>::kMax, sa);
    Array<Array<u8>> sym_codes(sa);
    sym_codes.reserve(k);
    for (usize i = 0u; i < k; ++i) sym_codes.push_back(Array<u8>(sa));

    Array<NodeItem> nodes(sa);
    if (n_ary > 2u) {
        const usize rem = (k - 1u) % (n_ary - 1u);
        if (rem != 0u) {
            const usize dummies = (n_ary - 1u) - rem;
            for (usize d = 0u; d < dummies; ++d) {
                nodes.push_back(NodeItem{0.0, Limits<usize>::kMax, Limits<usize>::kMax});
            }
        }
    }
    for (usize i = 0u; i < k; ++i) {
        const usize s = order[i];
        nodes.push_back(NodeItem{probs[s], s, s});
    }

    while (nodes.size() > 1u) {
        const usize take = keel::min(n_ary, nodes.size());
        f64 sum_p = 0.0;
        usize merged_head = Limits<usize>::kMax;
        usize merged_tail = Limits<usize>::kMax;
        for (usize g = 0u; g < take; ++g) {
            sum_p += nodes[g].prob;
            const u8 digit = as<u8>(take - 1u - g);
            usize cur = nodes[g].head;
            while (cur != Limits<usize>::kMax) {
                sym_codes[cur].push_back(digit);
                cur = next_sym[cur];
            }
            if (nodes[g].head != Limits<usize>::kMax) {
                if (merged_head == Limits<usize>::kMax) {
                    merged_head = nodes[g].head;
                } else {
                    next_sym[merged_tail] = nodes[g].head;
                }
                merged_tail = nodes[g].tail;
            }
        }
        const usize rem_cnt = nodes.size() - take;
        for (usize j = 0u; j < rem_cnt; ++j) nodes[j] = nodes[j + take];
        nodes.resize(rem_cnt);

        usize pos = 0u;
        while (pos < nodes.size()) {
            const bool stop = min_var ? (nodes[pos].prob > sum_p + 1e-15)
                                      : (nodes[pos].prob >= sum_p - 1e-15);
            if (stop) break;
            ++pos;
        }
        nodes.push_back(NodeItem{});
        for (usize j = nodes.size() - 1u; j > pos; --j) nodes[j] = nodes[j - 1u];
        nodes[pos] = NodeItem{sum_p, merged_head, merged_tail};
    }

    f64 avglen = 0.0;
    for (usize i = 0u; i < k; ++i) {
        out.offsets[i] = as<u32>(out.bits.size());
        for (usize j = sym_codes[i].size(); j-- > 0u;) {
            out.bits.push_back(sym_codes[i][j]);
        }
        avglen += probs[i] * as<f64>(sym_codes[i].size());
    }
    out.offsets[k] = as<u32>(out.bits.size());
    out.avg_len = avglen;
    return out;
}

Result<Array<u8>> huffman_encode(ArrayRef<usize> sym_indices, const HuffmanDict& dict,
                                 Allocator* alloc) {
    return huffman_encode(sym_indices, dict.offsets.as_ref(), dict.bits.as_ref(), alloc);
}

Result<Array<u8>> huffman_encode(ArrayRef<usize> sym_indices, ArrayRef<u32> offsets,
                                 ByteRef dict_bits, Allocator* alloc) {
    if (offsets.size() < 2u) return ErrorCode::InvalidArgument;
    const usize k = offsets.size() - 1u;
    if (offsets[k] > dict_bits.size()) return ErrorCode::InvalidArgument;

    usize total_bits = 0u;
    for (usize i = 0; i < sym_indices.size(); ++i) {
        const usize s = sym_indices[i];
        if (s >= k || offsets[s + 1u] < offsets[s] || offsets[s + 1u] > dict_bits.size()) {
            return ErrorCode::InvalidArgument;
        }
        const usize len = as<usize>(offsets[s + 1u] - offsets[s]);
        if (len > Limits<usize>::kMax - total_bits) return ErrorCode::Overflow;
        total_bits += len;
    }

    Array<u8> out_bits(alloc);
    out_bits.reserve(total_bits);
    for (usize i = 0; i < sym_indices.size(); ++i) {
        const usize s = sym_indices[i];
        for (u32 pos = offsets[s]; pos < offsets[s + 1u]; ++pos) {
            out_bits.push_back(dict_bits[as<usize>(pos)]);
        }
    }
    return out_bits;
}

Result<Array<usize>> huffman_decode(ByteRef bits, const HuffmanDict& dict, Allocator* alloc) {
    return huffman_decode(bits, dict.offsets.as_ref(), dict.bits.as_ref(), alloc);
}

Result<Array<usize>> huffman_decode(ByteRef bits, ArrayRef<u32> offsets, ByteRef dict_bits,
                                    Allocator* alloc) {
    if (offsets.size() < 2u) return ErrorCode::InvalidArgument;
    const usize k = offsets.size() - 1u;
    if (offsets[k] > dict_bits.size()) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(alloc);
    Array<DecodeTrieNode> nodes(scratch.allocator());
    nodes.push_back(DecodeTrieNode{});

    auto find_child = [&](i32 cur, u8 d) noexcept -> i32 {
        i32 ch = nodes[as<usize>(cur)].first_child;
        while (ch >= 0) {
            if (nodes[as<usize>(ch)].digit == d) return ch;
            ch = nodes[as<usize>(ch)].next_sibling;
        }
        return -1;
    };

    for (usize s = 0; s < k; ++s) {
        if (offsets[s + 1u] <= offsets[s] || offsets[s + 1u] > dict_bits.size()) {
            return ErrorCode::InvalidArgument;
        }
        i32 cur = 0;
        for (u32 pos = offsets[s]; pos < offsets[s + 1u]; ++pos) {
            const u8 digit = dict_bits[as<usize>(pos)];
            i32 child = find_child(cur, digit);
            if (child < 0) {
                DecodeTrieNode nn;
                nn.digit = digit;
                nn.next_sibling = nodes[as<usize>(cur)].first_child;
                nodes.push_back(nn);
                child = as<i32>(nodes.size() - 1u);
                nodes[as<usize>(cur)].first_child = child;
            }
            cur = child;
        }
        nodes[as<usize>(cur)].sym = as<i32>(s);
    }

    Array<usize> out_sym_indices(alloc);
    i32 cur = 0;
    for (usize i = 0; i < bits.size(); ++i) {
        const u8 b = bits[i];
        const i32 next = find_child(cur, b);
        if (next < 0) return ErrorCode::InvalidData;
        cur = next;
        if (nodes[as<usize>(cur)].sym >= 0) {
            out_sym_indices.push_back(as<usize>(nodes[as<usize>(cur)].sym));
            cur = 0;
        }
    }
    if (cur != 0) return ErrorCode::InvalidData;
    return out_sym_indices;
}

// ============================================================================
// Arithmetic Coding (0-based symbol indices `seq[i] in [0, counts.size() - 1]`)
// ============================================================================

Result<Array<u8>> arith_encode(ArrayRef<usize> seq, ArrayRef<u64> counts, Allocator* alloc) {
    const usize k = counts.size();
    if (k == 0) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(alloc);
    Array<u64> cum(k + 1u, 0ULL, scratch.allocator());
    for (usize i = 0; i < k; ++i) {
        if (counts[i] == 0ULL || counts[i] > Limits<u64>::kMax - cum[i]) {
            return ErrorCode::InvalidArgument;
        }
        cum[i + 1u] = cum[i] + counts[i];
    }
    const u64 total = cum[k];
    const i32 n = ceil_log2_u64(total) + 2;
    if (n <= 2 || n > 32) return ErrorCode::InvalidArgument;

    const u64 top_mask = 1ULL << as<u32>(n - 1);
    u64 dec_low = 0ULL;
    u64 dec_up = (1ULL << as<u32>(n)) - 1ULL;
    u64 e3_count = 0ULL;

    Array<u8> out_bits(alloc);
    out_bits.reserve(seq.size() * (as<usize>(keel::ceil(keel::log2(as<f64>(k))) + 2.0)) +
                     as<usize>(n));

    for (usize idx = 0; idx < seq.size(); ++idx) {
        const usize s = seq[idx];
        if (s >= k) return ErrorCode::InvalidArgument;

        const u64 span = dec_up - dec_low + 1ULL;
        const u64 low_new = dec_low + (span * cum[s]) / total;
        dec_up = dec_low + (span * cum[s + 1u]) / total - 1ULL;
        dec_low = low_new;

        for (;;) {
            if (bitget(dec_low, n) == bitget(dec_up, n)) {
                const u64 b = bitget(dec_low, n);
                out_bits.push_back(as<u8>(b));
                dec_low = (dec_low << 1);
                dec_up = (dec_up << 1) + 1ULL;
                if (e3_count > 0ULL) {
                    for (u64 i = 0; i < e3_count; ++i) {
                        out_bits.push_back(as<u8>(b ^ 1ULL));
                    }
                    e3_count = 0ULL;
                }
                dec_low = mask_n(dec_low, n);
                dec_up = mask_n(dec_up, n);
            } else if (bitget(dec_low, n - 1) == 1ULL && bitget(dec_up, n - 1) == 0ULL) {
                dec_low = mask_n(dec_low << 1, n) ^ top_mask;
                dec_up = mask_n((dec_up << 1) + 1ULL, n) ^ top_mask;
                ++e3_count;
            } else {
                break;
            }
        }
    }

    Array<u8> bin_low(as<usize>(n), 0u, scratch.allocator());
    for (i32 i = 0; i < n; ++i) {
        bin_low[as<usize>(i)] = as<u8>((dec_low >> as<u32>(n - 1 - i)) & 1ULL);
    }
    if (e3_count == 0ULL) {
        for (i32 i = 0; i < n; ++i) out_bits.push_back(bin_low[as<usize>(i)]);
    } else {
        const u8 b = bin_low[0];
        out_bits.push_back(b);
        for (u64 i = 0; i < e3_count; ++i) out_bits.push_back(as<u8>(b ^ 1u));
        for (i32 i = 1; i < n; ++i) out_bits.push_back(bin_low[as<usize>(i)]);
    }
    return out_bits;
}

Error arith_decode(ByteRef code_bits, ArrayRef<u64> counts, usize len, MutArrayRef<usize> out_seq,
                   Allocator* alloc) {
    const usize k = counts.size();
    if (k == 0 || out_seq.size() < len) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(alloc);
    Array<u64> cum(k + 1u, 0ULL, scratch.allocator());
    for (usize i = 0; i < k; ++i) {
        if (counts[i] == 0ULL || counts[i] > Limits<u64>::kMax - cum[i]) {
            return ErrorCode::InvalidArgument;
        }
        cum[i + 1u] = cum[i] + counts[i];
    }
    const u64 total = cum[k];
    const i32 n = ceil_log2_u64(total) + 2;
    if (n <= 2 || n > 32) return ErrorCode::InvalidArgument;
    if (len == 0u) return Error::ok();
    if (code_bits.size() < as<usize>(n)) {
        return ErrorCode::InvalidArgument;
    }

    const u64 top_mask = 1ULL << as<u32>(n - 1);
    u64 dec_low = 0ULL;
    u64 dec_up = (1ULL << as<u32>(n)) - 1ULL;
    u64 dec_tag = 0ULL;
    for (i32 i = 0; i < n; ++i) {
        const u8 b = code_bits[as<usize>(i)];
        if (b != 0u && b != 1u) return ErrorCode::InvalidArgument;
        dec_tag = (dec_tag << 1) | as<u64>(b);
    }

    auto pick = [&](u64 value) -> usize {
        if (value >= cum[k]) return k - 1u;
        for (usize i = k; i >= 1u; --i) {
            const usize s = i - 1u;
            if (cum[s] <= value && value < cum[s + 1u]) return s;
        }
        return 0u;
    };

    usize bit_pos = as<usize>(n);
    for (usize i = 0; i < len; ++i) {
        const u64 span = dec_up - dec_low + 1ULL;
        const u64 dec_tag_new = ((dec_tag - dec_low + 1ULL) * total - 1ULL) / span;
        const usize s = pick(dec_tag_new);
        out_seq[i] = s;

        const u64 low_new = dec_low + (span * cum[s]) / total;
        dec_up = dec_low + (span * cum[s + 1u]) / total - 1ULL;
        dec_low = low_new;

        for (;;) {
            const bool e1e2 = (bitget(dec_low, n) == bitget(dec_up, n));
            const bool e3 = (bitget(dec_low, n - 1) == 1ULL && bitget(dec_up, n - 1) == 0ULL);
            if (!e1e2 && !e3) break;
            if (bit_pos >= code_bits.size()) break;
            const u8 cb = code_bits[bit_pos++];
            if (cb != 0u && cb != 1u) return ErrorCode::InvalidArgument;
            dec_low = mask_n(dec_low << 1, n);
            dec_up = mask_n((dec_up << 1) + 1ULL, n);
            dec_tag = mask_n((dec_tag << 1) + as<u64>(cb), n);
            if (!e1e2) {
                dec_low ^= top_mask;
                dec_up ^= top_mask;
                dec_tag ^= top_mask;
            }
        }
    }
    return Error::ok();
}

// ============================================================================
// Scalar Quantization, Lloyd-Max & DPCM
// ============================================================================

Error quantiz_index(ArrayRef<f64> sig, ArrayRef<f64> partition, MutArrayRef<usize> out_idx) noexcept {
    if (out_idx.size() < sig.size()) return ErrorCode::InvalidArgument;
    const usize m = partition.size();
    for (usize i = 0; i < sig.size(); ++i) {
        const f64 xi = sig[i];
        usize cnt = 0u;
        while (cnt < m && partition[cnt] < xi) ++cnt;
        out_idx[i] = cnt;
    }
    return Error::ok();
}

Result<f64> quantiz(ArrayRef<f64> sig, ArrayRef<f64> partition, ArrayRef<f64> codebook,
                    MutArrayRef<usize> out_idx, MutArrayRef<f64> out_quant) noexcept {
    if (codebook.size() != partition.size() + 1u || out_idx.size() < sig.size() ||
        out_quant.size() < sig.size()) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY(quantiz_index(sig, partition, out_idx));
    f64 sse = 0.0;
    for (usize i = 0; i < sig.size(); ++i) {
        const f64 cv = codebook[out_idx[i]];
        out_quant[i] = cv;
        const f64 d = sig[i] - cv;
        sse += d * d;
    }
    return sig.empty() ? 0.0 : (sse / as<f64>(sig.size()));
}

Result<LloydsResult> lloyds(ArrayRef<f64> training, ArrayRef<f64> init_codebook, f64 tol,
                            Allocator* alloc) {
    if (init_codebook.empty()) return ErrorCode::InvalidArgument;
    return lloyds_impl(training, init_codebook, 0, tol, alloc);
}

Result<LloydsResult> lloyds(ArrayRef<f64> training, usize init_k, f64 tol, Allocator* alloc) {
    if (init_k == 0u) return ErrorCode::InvalidArgument;
    return lloyds_impl(training, ArrayRef<f64>{}, init_k, tol, alloc);
}

Error dpcm_encode(ArrayRef<f64> sig, ArrayRef<f64> codebook, ArrayRef<f64> partition,
                  ArrayRef<f64> predictor, MutArrayRef<usize> out_idx, MutArrayRef<f64> out_qerr,
                  Allocator* alloc) {
    if (codebook.size() != partition.size() + 1u || predictor.size() < 2u ||
        out_idx.size() < sig.size() || out_qerr.size() < sig.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = predictor.size() - 1u;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> state(m, 0.0, scratch.allocator());

    for (usize i = 0; i < sig.size(); ++i) {
        f64 pred = 0.0;
        for (usize k = 0; k < m; ++k) pred += predictor[k + 1u] * state[k];
        const f64 err = sig[i] - pred;
        usize bin = 0u;
        while (bin < partition.size() && partition[bin] < err) ++bin;
        const f64 q = codebook[bin];
        out_idx[i] = bin;
        out_qerr[i] = q;
        const f64 recon = q + pred;
        for (usize k = m; k-- > 1u;) state[k] = state[k - 1u];
        if (m > 0u) state[0] = recon;
    }
    return Error::ok();
}

Error dpcm_decode(ArrayRef<usize> idx, ArrayRef<f64> codebook, ArrayRef<f64> predictor,
                  MutArrayRef<f64> out_sig, MutArrayRef<f64> out_qerr, Allocator* alloc) {
    if (predictor.size() < 2u || out_sig.size() < idx.size() || out_qerr.size() < idx.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize k_len = codebook.size();
    for (usize i = 0; i < idx.size(); ++i) {
        if (idx[i] >= k_len) return ErrorCode::InvalidArgument;
        out_qerr[i] = codebook[idx[i]];
    }
    const usize m = predictor.size() - 1u;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> state(m, 0.0, scratch.allocator());

    for (usize i = 0; i < idx.size(); ++i) {
        f64 pred = 0.0;
        for (usize k = 0; k < m; ++k) pred += predictor[k + 1u] * state[k];
        const f64 s = out_qerr[i] + pred;
        out_sig[i] = s;
        for (usize k = m; k-- > 1u;) state[k] = state[k - 1u];
        if (m > 0u) state[0] = s;
    }
    return Error::ok();
}

Result<DpcmOptResult> dpcm_opt(ArrayRef<f64> training, i32 order, Allocator* alloc) {
    return dpcm_opt_impl(training, order, ArrayRef<f64>{}, 0, alloc);
}

Result<DpcmOptResult> dpcm_opt(ArrayRef<f64> training, i32 order, usize init_k, Allocator* alloc) {
    if (init_k == 0u) return ErrorCode::InvalidArgument;
    return dpcm_opt_impl(training, order, ArrayRef<f64>{}, init_k, alloc);
}

Result<DpcmOptResult> dpcm_opt(ArrayRef<f64> training, i32 order, ArrayRef<f64> init_codebook,
                               Allocator* alloc) {
    if (init_codebook.empty()) return ErrorCode::InvalidArgument;
    return dpcm_opt_impl(training, order, init_codebook, 0, alloc);
}

usize arith_min_word_len(ArrayRef<u64> counts) noexcept {
    u64 total = 0ULL;
    for (usize i = 0u; i < counts.size(); ++i) total += counts[i];
    return as<usize>(ceil_log2_u64(total) + 2);
}

Error huffman_validate_probs(ArrayRef<f64> probs) noexcept {
    f64 sum = 0.0;
    for (usize i = 0u; i < probs.size(); ++i) {
        const f64 p = probs[i];
        if (!(p >= 0.0 && p <= 1.0)) return ErrorCode::InvalidArgument;
        sum += p;
    }
    if (keel::abs(sum - 1.0) > keel::sqrt(Limits<f64>::kEpsilon)) return ErrorCode::OutOfRange;
    return Error::ok();
}

Error huffman_map_symbols(ArrayRef<f64> sig, ArrayRef<f64> dict_syms,
                          MutArrayRef<usize> out_idx) noexcept {
    if (out_idx.size() < sig.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < sig.size(); ++i) {
        const f64 s = sig[i];
        bool found = false;
        for (usize k = 0u; k < dict_syms.size(); ++k) {
            if (dict_syms[k] == s) {
                out_idx[i] = k;
                found = true;
                break;
            }
        }
        if (!found) return ErrorCode::InvalidData;
    }
    return Error::ok();
}

Error huffman_unmap_symbols(ArrayRef<usize> sym_idx, ArrayRef<f64> dict_syms,
                            MutArrayRef<f64> out_sig) noexcept {
    if (out_sig.size() < sym_idx.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < sym_idx.size(); ++i) {
        if (sym_idx[i] >= dict_syms.size()) return ErrorCode::OutOfRange;
        out_sig[i] = dict_syms[sym_idx[i]];
    }
    return Error::ok();
}

Error dpcm_validate_indices(ArrayRef<f64> indx, usize codebook_size,
                            MutArrayRef<usize> out_idx) noexcept {
    if (out_idx.size() < indx.size()) return ErrorCode::InvalidArgument;
    const f64 k_f = as<f64>(codebook_size);
    for (usize i = 0u; i < indx.size(); ++i) {
        const f64 v = indx[i];
        if (!keel::is_finite(v) || !(v >= 0.0) || v >= k_f) return ErrorCode::OutOfRange;
        out_idx[i] = as<usize>(v);
    }
    return Error::ok();
}

bool has_positive_range(ArrayRef<f64> v) noexcept {
    if (v.empty()) return false;
    f64 min_v = v[0];
    f64 max_v = v[0];
    for (usize i = 1u; i < v.size(); ++i) {
        if (v[i] < min_v) min_v = v[i];
        if (v[i] > max_v) max_v = v[i];
    }
    return max_v > min_v;
}

Error parse_randsrc_alphabet(MatRef<c64> raw, bool raw_complex, Array<c64>& out_alpha,
                             Array<f64>& out_cdf, bool& out_complex) {
    const usize r = raw.rows();
    const usize c = raw.cols();
    if ((r != 1u && r != 2u) || c == 0u) return ErrorCode::InvalidArgument;
    out_alpha.resize(c);
    out_cdf.resize(c);
    const c64* ptr = raw.data();
    bool any_imag = false;
    if (r == 1u) {
        for (usize k = 0u; k < c; ++k) {
            out_alpha[k] = ptr[k];
            if (ptr[k].imag() != 0.0) any_imag = true;
            out_cdf[k] = as<f64>(k + 1u) / as<f64>(c);
        }
        out_complex = raw_complex && any_imag;
        return Error::ok();
    }
    f64 sum = 0.0;
    for (usize k = 0u; k < c; ++k) {
        const c64 sym = ptr[k * r + 0u];
        const c64 pkc = ptr[k * r + 1u];
        const f64 pk = pkc.real();
        if (pkc.imag() != 0.0 || !(pk >= 0.0 && pk <= 1.0)) return ErrorCode::InvalidData;
        out_alpha[k] = sym;
        if (sym.imag() != 0.0) any_imag = true;
        sum += pk;
        out_cdf[k] = sum;
    }
    if (keel::abs(sum - 1.0) > keel::sqrt(Limits<f64>::kEpsilon)) return ErrorCode::OutOfRange;
    out_complex = raw_complex && any_imag;
    return Error::ok();
}

Error sample_cdf_real(ArrayRef<c64> alpha, ArrayRef<f64> cdf, ArrayRef<f64> uniforms,
                      MutArrayRef<f64> out) noexcept {
    if (alpha.empty() || alpha.size() != cdf.size() || uniforms.size() < out.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize k_cnt = alpha.size();
    for (usize i = 0u; i < out.size(); ++i) {
        const f64 r = uniforms[i];
        usize idx = 0u;
        while (idx + 1u < k_cnt && r >= cdf[idx]) ++idx;
        out[i] = alpha[idx].real();
    }
    return Error::ok();
}

Error sample_cdf_complex(ArrayRef<c64> alpha, ArrayRef<f64> cdf, ArrayRef<f64> uniforms,
                         MutArrayRef<c64> out) noexcept {
    if (alpha.empty() || alpha.size() != cdf.size() || uniforms.size() < out.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize k_cnt = alpha.size();
    for (usize i = 0u; i < out.size(); ++i) {
        const f64 r = uniforms[i];
        usize idx = 0u;
        while (idx + 1u < k_cnt && r >= cdf[idx]) ++idx;
        out[i] = alpha[idx];
    }
    return Error::ok();
}

Error parse_randerr_spec(MatRef<f64> raw, usize n, Array<i32>& out_counts, Array<f64>& out_cdf) {
    const usize r = raw.rows();
    const usize c = raw.cols();
    if ((r != 1u && r != 2u) || c == 0u) return ErrorCode::InvalidArgument;
    out_counts.clear();
    out_cdf.clear();
    out_counts.reserve(c);
    out_cdf.reserve(c);
    const f64* ptr = raw.data();
    if (r == 1u) {
        for (usize k = 0u; k < c; ++k) {
            const f64 v = ptr[k];
            if (!(v >= 0.0) || !keel::is_integer(v)) return ErrorCode::InvalidData;
            if (as<usize>(v) > n) return ErrorCode::OutOfRange;
            out_counts.push_back(as<i32>(v));
            out_cdf.push_back(as<f64>(k + 1u) / as<f64>(c));
        }
        return Error::ok();
    }
    f64 sum = 0.0;
    for (usize k = 0u; k < c; ++k) {
        const f64 v = ptr[k * r + 0u];
        const f64 p = ptr[k * r + 1u];
        if (!(v >= 0.0) || !keel::is_integer(v)) return ErrorCode::InvalidData;
        if (as<usize>(v) > n) return ErrorCode::OutOfRange;
        if (!(p >= 0.0 && p <= 1.0)) return ErrorCode::InvalidArgument;
        out_counts.push_back(as<i32>(v));
        sum += p;
        out_cdf.push_back(sum);
    }
    if (keel::abs(sum - 1.0) > keel::sqrt(Limits<f64>::kEpsilon)) return ErrorCode::OutOfRange;
    return Error::ok();
}

Error fill_randerr_from_uniforms(ArrayRef<i32> counts, ArrayRef<f64> cdf, ArrayRef<f64> uniforms,
                                 MutMatRef<f64> out_col_major, Allocator* alloc) {
    const usize m = out_col_major.rows();
    const usize n = out_col_major.cols();
    const usize k_cnt = counts.size();
    if (k_cnt == 0u || cdf.size() != k_cnt || uniforms.size() < m * (n + 1u)) {
        return ErrorCode::InvalidArgument;
    }
    f64* dst = out_col_major.data();
    keel::zero_n(dst, m * n);
    if (m == 0u || n == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<usize> p(n, 0u, scratch.allocator());
    for (usize i = 0u; i < m; ++i) {
        const f64* row_u = uniforms.data() + i * (n + 1u);
        const f64 u = row_u[0];
        usize k = 0u;
        while (k + 1u < k_cnt && u >= cdf[k]) ++k;
        const usize num = as<usize>(counts[k]);
        const f64* rs = row_u + 1u;
        keel::iota(p, usize{0});
        keel::sort(p, [&](usize a, usize b) { return rs[a] < rs[b]; });
        for (usize j = 0u; j < n; ++j) {
            dst[i + j * m] = (p[j] < num) ? 1.0 : 0.0;
        }
    }
    return Error::ok();
}

Error copy_huffman_digits(ArrayRef<f64> in, MutArrayRef<u8> out) noexcept {
    if (out.size() < in.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < in.size(); ++i) {
        const f64 v = in[i];
        if (!keel::is_finite(v) || !keel::is_integer(v) || v < 0.0 || v > 255.0) {
            return ErrorCode::InvalidArgument;
        }
        out[i] = as<u8>(v);
    }
    return Error::ok();
}

bool is_strictly_increasing(ArrayRef<f64> v) noexcept {
    for (usize i = 0u; i < v.size(); ++i) {
        if (!keel::is_finite(v[i])) return false;
        if (i > 0u && !(v[i] > v[i - 1u])) return false;
    }
    return true;
}

} // namespace stem::comm
