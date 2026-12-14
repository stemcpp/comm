#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::comm {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::ByteRef;
using keel::c64;
using keel::Error;
using keel::f64;
using keel::i32;
using keel::i64;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutByteRef;
using keel::MutMatRef;
using keel::Result;
using keel::StringRef;
using keel::u32;
using keel::u64;
using keel::u8;
using keel::usize;

enum class SymbolOrder : u8 {
    Gray = 0,
    Binary = 1,
};

enum class SoftDemodMode : u8 {
    ExactLlr = 0,
    ApproxLlr = 1,
};

enum class NormMode : u8 {
    AveragePower = 0,
    PeakPower = 1,
};

enum class RcosShape : u8 {
    Normal = 0,
    Sqrt = 1,
};

enum class CompandMode : u8 {
    MuCompress = 0,
    MuExpand = 1,
    ACompress = 2,
    AExpand = 3,
};

enum class CyclPolyMode : u8 {
    First = 0,
    Min,
    Max,
    All,
};

struct ErrorStats {
    u64 count = 0;
    f64 ratio = 0.0;
};

// ============================================================================
// Gray Code Utilities
// ============================================================================

[[nodiscard]] constexpr u32 to_gray(u32 b) noexcept {
    return b ^ (b >> 1u);
}

[[nodiscard]] constexpr u32 from_gray(u32 g) noexcept {
    u32 b = g;
    while ((g >>= 1u) != 0u) {
        b ^= g;
    }
    return b;
}

// ============================================================================
// Digital Modulation & Demodulation
// ============================================================================

[[nodiscard]] Error psk_mod(ArrayRef<i32> symbols, i32 order, f64 init_phase, SymbolOrder mapping,
                            MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error psk_demod(ArrayRef<c64> samples, i32 order, f64 init_phase, SymbolOrder mapping,
                              MutArrayRef<i32> out) noexcept;

[[nodiscard]] Error dpsk_mod(ArrayRef<i32> symbols, i32 order, f64 phase_rot, SymbolOrder mapping,
                             MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error dpsk_demod(ArrayRef<c64> samples, i32 order, f64 phase_rot, SymbolOrder mapping,
                               MutArrayRef<i32> out) noexcept;

[[nodiscard]] Error pam_mod(ArrayRef<i32> symbols, i32 order, f64 init_phase, SymbolOrder mapping,
                            MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error pam_demod(ArrayRef<c64> samples, i32 order, f64 init_phase, SymbolOrder mapping,
                              MutArrayRef<i32> out) noexcept;

[[nodiscard]] Error qam_mod(ArrayRef<i32> symbols, i32 order, SymbolOrder mapping, bool unit_power,
                            MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error qam_demod(ArrayRef<c64> samples, i32 order, SymbolOrder mapping,
                              bool unit_power, MutArrayRef<i32> out) noexcept;

// Normalization scale factor so constellation achieves `target_power`.
[[nodiscard]] Result<f64> modnorm(ArrayRef<c64> ref_constellation, NormMode mode,
                                  f64 target_power = 1.0) noexcept;

// M-FSK baseband modulation & non-coherent matched-filter demodulation.
// `fsk_mod` writes `symbols.size() * nsamp` complex samples.
// `fsk_demod` writes `samples.size() / nsamp` integer symbols.
[[nodiscard]] Error fsk_mod(ArrayRef<i32> symbols, i32 order, f64 freq_sep, i32 nsamp, f64 fs,
                            bool continuous_phase, SymbolOrder mapping,
                            MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error fsk_demod(ArrayRef<c64> samples, i32 order, f64 freq_sep, i32 nsamp, f64 fs,
                              SymbolOrder mapping, MutArrayRef<i32> out,
                              Allocator* alloc = nullptr);

// OFDM modulation & demodulation.
// `in` is `nfft x nsym` (column-major); `out` has `(nfft + cplen) * nsym` samples.
[[nodiscard]] Error ofdm_mod(MatRef<c64> in, usize cplen, MutArrayRef<c64> out,
                             Allocator* alloc = nullptr);
// `in` has `(nfft + cplen) * nsym` samples; `out` is `nfft x nsym` (column-major).
[[nodiscard]] Error ofdm_demod(ArrayRef<c64> in, usize cplen, usize sym_offset, MutMatRef<c64> out,
                               Allocator* alloc = nullptr);

// Multi-ring APSK constellation & generic constellation mod/demod.
// `phase_offsets` may be empty (defaults to pi / ring_sizes[r]).
[[nodiscard]] Result<Array<c64>> apsk_constellation(ArrayRef<usize> ring_sizes, ArrayRef<f64> radii,
                                                    ArrayRef<f64> phase_offsets = {},
                                                    Allocator* alloc = nullptr);
[[nodiscard]] Error genqam_mod(ArrayRef<i32> symbols, ArrayRef<c64> constellation,
                               MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error genqam_demod(ArrayRef<c64> samples, ArrayRef<c64> constellation,
                                 MutArrayRef<i32> out) noexcept;
[[nodiscard]] Error apsk_mod(ArrayRef<i32> symbols, ArrayRef<usize> ring_sizes, ArrayRef<f64> radii,
                             ArrayRef<f64> phase_offsets, ArrayRef<i32> symbol_mapping,
                             MutArrayRef<c64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error apsk_demod(ArrayRef<c64> samples, ArrayRef<usize> ring_sizes,
                               ArrayRef<f64> radii, ArrayRef<f64> phase_offsets,
                               ArrayRef<i32> symbol_mapping, MutArrayRef<i32> out,
                               Allocator* alloc = nullptr);

// Analog & MSK modulation / demodulation (1-D channel kernels).
[[nodiscard]] Error pm_mod(ArrayRef<f64> x, f64 fc, f64 fs, f64 phase_dev, f64 init_phase,
                           MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error pm_demod(ArrayRef<f64> y, f64 fc, f64 fs, f64 phase_dev, f64 init_phase,
                             MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error am_mod(ArrayRef<f64> x, f64 fc, f64 fs, f64 init_phase, f64 carrier_amp,
                           MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error fm_mod(ArrayRef<f64> x, f64 fc, f64 fs, f64 freq_dev, f64 init_phase,
                           MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error fm_demod(ArrayRef<f64> y, f64 fc, f64 fs, f64 freq_dev, f64 init_phase,
                             MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error ssb_mod(ArrayRef<f64> x, f64 fc, f64 fs, f64 init_phase, bool upper,
                            MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error msk_mod_diff(ByteRef bits, i32 nsamp, f64 init_phase, MutArrayRef<c64> out,
                                 Allocator* alloc = nullptr);
// Demodulates differential MSK and returns final carrier phase in [0, 2*pi).
[[nodiscard]] Result<f64> msk_demod_diff(ArrayRef<c64> samples, i32 nsamp, f64 init_phase,
                                         MutByteRef out_bits) noexcept;

// ============================================================================
// Pulse-Shaping FIR Design & Companding
// ============================================================================

// Raised-cosine / root-raised-cosine FIR (unit energy).
// Writes `span * sps + 1` taps into `out`.
[[nodiscard]] Error rcos_design(f64 beta, usize span, usize sps, RcosShape shape,
                                MutArrayRef<f64> out) noexcept;

// Gaussian pulse-shaping FIR (unit area, GMSK).
// Writes `span * sps + 1` taps into `out`.
[[nodiscard]] Error gauss_design(f64 bt, usize span, usize sps, MutArrayRef<f64> out) noexcept;

// Mu-law and A-law compressor / expander (`out.size() >= in.size()`).
[[nodiscard]] Error compand(ArrayRef<f64> in, f64 param, f64 peak_v, CompandMode mode,
                            MutArrayRef<f64> out) noexcept;

// Rectangular pulse repetition (`out` is `(x.rows() * n) x x.cols()`, column-major)
// and integrate-and-dump averaging (`out` is `(x.rows() / n) x x.cols()`, column-major).
[[nodiscard]] Error rectpulse_2d(MatRef<f64> x, usize n, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error intdump_2d(MatRef<f64> x, usize n, MutMatRef<f64> out) noexcept;

// Bit / digit base conversions & padded row-major vector-to-matrix reshape.
[[nodiscard]] Error bit_to_int(ArrayRef<f64> bits, i32 n_bits, bool msb_first,
                               MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error int_to_bit(ArrayRef<f64> ints, i32 n_bits, bool msb_first,
                               MutMatRef<f64> out) noexcept;
[[nodiscard]] Error bit_to_int_2d(MatRef<f64> bits, i32 n_bits, bool msb_first, bool is_signed,
                                  MutMatRef<f64> out) noexcept;
[[nodiscard]] Error int_to_bit_2d(MatRef<f64> ints, i32 n_bits, bool msb_first,
                                  MutMatRef<f64> out) noexcept;
[[nodiscard]] bool validate_nonneg_integers(ArrayRef<f64> v) noexcept;
[[nodiscard]] Error bi2de_2d(MatRef<f64> digits, i32 base, bool msb_first,
                             MutArrayRef<f64> out) noexcept;
[[nodiscard]] usize de2bi_auto_width(ArrayRef<f64> vals, i32 base) noexcept;
[[nodiscard]] Error de2bi_2d(ArrayRef<f64> vals, usize width, i32 base, bool msb_first,
                             MutMatRef<f64> out) noexcept;
[[nodiscard]] Error vec2mat_rowmajor(ArrayRef<f64> v, usize cols, f64 pad_val,
                                     MutMatRef<f64> out) noexcept;
[[nodiscard]] Error vec2mat_rowmajor_complex(ArrayRef<c64> v, usize cols, c64 pad_val,
                                             MutMatRef<c64> out) noexcept;

// ============================================================================
// Multiplicative Scrambling & Error Metrics
// ============================================================================

// Self-synchronizing multiplicative scrambler / descrambler.
// `poly` has length `degree + 1` with `poly[0] != 0`; `state` has length `degree`
// and is updated in-place; `out_bits.size() >= in_bits.size()`.
[[nodiscard]] Error scramble(ByteRef in_bits, ByteRef poly, MutByteRef state,
                             MutByteRef out_bits) noexcept;
[[nodiscard]] Error descramble(ByteRef in_bits, ByteRef poly, MutByteRef state,
                               MutByteRef out_bits) noexcept;

// Bit error count and ratio between non-negative integer symbol streams `a` and `b` (`a.size() == b.size()`).
// If `bits_per_symbol <= 0`, automatically selects minimal bit width covering max(a, b).
[[nodiscard]] Result<ErrorStats> bit_error_rate(ArrayRef<u64> a, ArrayRef<u64> b,
                                                i32 bits_per_symbol = 0) noexcept;

// Symbol error count and ratio between `a` and `b` (`a.size() == b.size()`).
[[nodiscard]] Result<ErrorStats> sym_error_rate(ArrayRef<f64> a, ArrayRef<f64> b) noexcept;

// ============================================================================
// Linear Block Coding (GF(2))
// ============================================================================

struct BlockCodeMatrices {
    Array<u8> h; // (n - k) x n column-major parity-check matrix (0/1)
    Array<u8> g; // k x n column-major generator matrix (0/1)
    usize n = 0;
    usize k = 0;

    BlockCodeMatrices() noexcept = default;
    explicit BlockCodeMatrices(Allocator* alloc) noexcept : h(alloc), g(alloc) {}
    BlockCodeMatrices(Array<u8> h_in, Array<u8> g_in, usize n_in, usize k_in) noexcept
        : h(keel::move(h_in)), g(keel::move(g_in)), n(n_in), k(k_in) {}

    [[nodiscard]] MatRef<u8> h_view() const noexcept KEEL_LIFETIMEBOUND { return MatRef<u8>(h.as_ref(), n - k, n); }
    [[nodiscard]] MatRef<u8> g_view() const noexcept KEEL_LIFETIMEBOUND { return MatRef<u8>(g.as_ref(), k, n); }
};

struct CyclPolyResult {
    Array<u8> polys; // num_polys x poly_len column-major (0/1)
    usize num_polys = 0;
    usize poly_len = 0;

    CyclPolyResult() noexcept = default;
    explicit CyclPolyResult(Allocator* alloc) noexcept : polys(alloc) {}
    CyclPolyResult(Array<u8> polys_in, usize num_polys_in, usize poly_len_in) noexcept
        : polys(keel::move(polys_in)), num_polys(num_polys_in), poly_len(poly_len_in) {}

    [[nodiscard]] MatRef<u8> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<u8>(polys.as_ref(), num_polys, poly_len);
    }
};

// Default GF(2) primitive polynomial bitmask for degree m in [2, 16] (0 if out of range).
[[nodiscard]] u64 default_prim_poly(i32 m) noexcept;

// Systematic generator <-> parity-check matrix conversion (column-major, 0/1).
// `mat` is `rows x cols` (`rows < cols`); `out` must have shape `(cols - rows) x cols`.
[[nodiscard]] Error gen2par(MatRef<u8> mat, MutMatRef<u8> out) noexcept;

// Hamming code generator/parity matrices for order `m >= 2`.
// `prim_mask == 0` selects `default_prim_poly(m)`.
[[nodiscard]] Result<BlockCodeMatrices> hammgen(i32 m, u64 prim_mask = 0,
                                                Allocator* alloc = nullptr);

// Generator polynomials over GF(2) of degree `n - k` dividing `x^n + 1` (ascending powers).
[[nodiscard]] Result<CyclPolyResult> cyclpoly(i32 n, i32 k,
                                              CyclPolyMode mode = CyclPolyMode::Min,
                                              Allocator* alloc = nullptr);
[[nodiscard]] Result<CyclPolyResult> cyclpoly_weight(i32 n, i32 k, i32 target_weight,
                                                     Allocator* alloc = nullptr);

// Cyclic code generator & parity-check matrices from ascending-power `gen_poly`.
[[nodiscard]] Result<BlockCodeMatrices> cyclgen(i32 n, ByteRef gen_poly, bool systematic = true,
                                                Allocator* alloc = nullptr);

// Standard-array syndrome decoding table (`2^nk x n` column-major, 0/1) for `nk x n` matrix `h`.
[[nodiscard]] Error syndtable(MatRef<u8> h, MutMatRef<u8> out, Allocator* alloc = nullptr);

// Linear block encoder (all column-major): `msg_words` (`num_words x k`) * `g` (`k x n`) -> `code_words` (`num_words x n`).
[[nodiscard]] Error block_encode(MatRef<u8> msg_words, MatRef<u8> g,
                                 MutMatRef<u8> code_words) noexcept;

// Syndrome-based systematic linear block decoder (all column-major).
// `code_words` is `num_words x n`, `g` is `k x n`, `h` is `(n - k) x n`, `msg_words` is `num_words x k`.
// Optional `err_counts` (if non-empty) receives per-word corrected bit counts (`num_words`).
[[nodiscard]] Error block_decode(MatRef<u8> code_words, MatRef<u8> g, MatRef<u8> h,
                                 MutMatRef<u8> msg_words, MutArrayRef<i32> err_counts = {},
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error block_decode_ex(MatRef<u8> code_words, MatRef<u8> g, MatRef<u8> h,
                                    MutMatRef<u8> msg_words, MutArrayRef<i32> err_counts,
                                    MutMatRef<u8> corrected_code, Allocator* alloc = nullptr);

// ============================================================================
// Convolutional Coding & Viterbi Decoding
// ============================================================================

struct Trellis {
    usize num_input_symbols = 0;
    usize num_output_symbols = 0;
    usize num_states = 0;
    Array<u32> next_states; // num_states x num_input_symbols (column-major)
    Array<u32> outputs;     // num_states x num_input_symbols (column-major)

    Trellis() noexcept = default;
    explicit Trellis(Allocator* alloc) noexcept : next_states(alloc), outputs(alloc) {}
    Trellis(usize num_in, usize num_out, usize states, Array<u32> next_in,
            Array<u32> out_in) noexcept
        : num_input_symbols(num_in),
          num_output_symbols(num_out),
          num_states(states),
          next_states(keel::move(next_in)),
          outputs(keel::move(out_in)) {}

    [[nodiscard]] MatRef<u32> next_states_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<u32>(next_states.as_ref(), num_states, num_input_symbols);
    }
    [[nodiscard]] MatRef<u32> outputs_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<u32>(outputs.as_ref(), num_states, num_input_symbols);
    }
};

// Rate-1/n feed-forward convolutional trellis from constraint length K and octal code generators.
[[nodiscard]] Result<Trellis> poly2trellis(i32 constraint_len, ArrayRef<u64> octal_generators,
                                           Allocator* alloc = nullptr);
// Generalized rate-k/n (optionally recursive systematic / feedback) convolutional trellis.
[[nodiscard]] Result<Trellis> poly2trellis(ArrayRef<i32> constraint_lens, MatRef<u64> octal_generators,
                                           ArrayRef<u64> feedback_octal = {},
                                           Allocator* alloc = nullptr);

// Rate-1/n convolutional encoder (`out_bits` has length `msg_bits.size() * out_bits_per_sym`).
[[nodiscard]] Error convenc(ByteRef msg_bits, const Trellis& trellis, MutByteRef out_bits) noexcept;
[[nodiscard]] Error convenc(ByteRef msg_bits, MatRef<u32> next_states, MatRef<u32> outputs,
                            i32 out_bits_per_sym, MutByteRef out_bits) noexcept;
[[nodiscard]] usize convenc_output_len(usize msg_bit_len, i32 in_bits_per_sym,
                                       i32 out_bits_per_sym, ByteRef punc_pat) noexcept;
[[nodiscard]] Error convenc_ex(ByteRef msg_bits, MatRef<u32> next_states, MatRef<u32> outputs,
                               i32 in_bits_per_sym, i32 out_bits_per_sym, usize init_state,
                               ByteRef punc_pat, MutByteRef out_bits,
                               usize* final_state_out = nullptr) noexcept;

enum class VitDecOpMode : u8 {
    Trunc = 0,
    Term = 1,
    Cont = 2,
};

enum class VitDecType : u8 {
    Hard = 0,
    Unquant = 1,
    Soft = 2,
};

// Rate-1/n hard-decision Viterbi decoder (`terminated == true` starts traceback at state 0).
[[nodiscard]] Error vitdec_hard(ByteRef code_bits, const Trellis& trellis, bool terminated,
                                MutByteRef out_bits, Allocator* alloc = nullptr);
[[nodiscard]] Error vitdec_hard(ByteRef code_bits, MatRef<u32> next_states, MatRef<u32> outputs,
                                i32 out_bits_per_sym, bool terminated, MutByteRef out_bits,
                                Allocator* alloc = nullptr);
[[nodiscard]] Result<usize> vitdec_num_steps(usize rx_len, i32 out_bits_per_sym,
                                             ByteRef punc_pat) noexcept;
[[nodiscard]] Error vitdec_ex(ArrayRef<f64> rx_vals, MatRef<u32> next_states, MatRef<u32> outputs,
                              i32 in_bits_per_sym, i32 out_bits_per_sym, usize tblen,
                              VitDecOpMode op_mode, VitDecType dec_type, i32 nsdec,
                              ByteRef punc_pat, ArrayRef<f64> init_metric,
                              MatRef<u32> init_states, MatRef<u32> init_inputs,
                              MutByteRef out_bits, MutArrayRef<f64> final_metric = {},
                              MutMatRef<u32> final_states = {}, MutMatRef<u32> final_inputs = {},
                              Allocator* alloc = nullptr);

// ============================================================================
// Source Coding (Huffman, Arithmetic, Quantization, Lloyd-Max, DPCM)
// ============================================================================

struct HuffmanDict {
    Array<u32> offsets; // length K + 1; symbol i code is bits[offsets[i] .. offsets[i+1])
    Array<u8> bits;     // concatenated 0/1 code bits
    f64 avg_len = 0.0;

    HuffmanDict() noexcept = default;
    explicit HuffmanDict(Allocator* alloc) noexcept : offsets(alloc), bits(alloc) {}
    HuffmanDict(Array<u32> offsets_in, Array<u8> bits_in, f64 avg_len_in) noexcept
        : offsets(keel::move(offsets_in)), bits(keel::move(bits_in)), avg_len(avg_len_in) {}
};

struct LloydsResult {
    Array<f64> partition; // length K - 1
    Array<f64> codebook;  // length K
    f64 distortion = 0.0;
    f64 rel_distortion = 0.0;

    LloydsResult() noexcept = default;
    explicit LloydsResult(Allocator* alloc) noexcept : partition(alloc), codebook(alloc) {}
    LloydsResult(Array<f64> part_in, Array<f64> cb_in, f64 dist_in, f64 rel_dist_in) noexcept
        : partition(keel::move(part_in)),
          codebook(keel::move(cb_in)),
          distortion(dist_in),
          rel_distortion(rel_dist_in) {}
};

struct DpcmOptResult {
    Array<f64> predictor; // length order + 1, predictor[0] == 0
    Array<f64> partition; // empty if no quantizer requested
    Array<f64> codebook;  // empty if no quantizer requested

    DpcmOptResult() noexcept = default;
    explicit DpcmOptResult(Allocator* alloc) noexcept
        : predictor(alloc), partition(alloc), codebook(alloc) {}
    DpcmOptResult(Array<f64> pred_in, Array<f64> part_in, Array<f64> cb_in) noexcept
        : predictor(keel::move(pred_in)),
          partition(keel::move(part_in)),
          codebook(keel::move(cb_in)) {}
};

[[nodiscard]] Result<HuffmanDict> huffman_dict(ArrayRef<f64> probs, Allocator* alloc = nullptr);
[[nodiscard]] Result<HuffmanDict> huffman_dict_ex(ArrayRef<f64> probs, usize n_ary = 2u,
                                                  bool min_var = false, Allocator* alloc = nullptr);
[[nodiscard]] Error copy_huffman_digits(ArrayRef<f64> in, MutArrayRef<u8> out) noexcept;
[[nodiscard]] bool is_strictly_increasing(ArrayRef<f64> v) noexcept;
[[nodiscard]] Result<Array<u8>> huffman_encode(ArrayRef<usize> sym_indices, const HuffmanDict& dict,
                                               Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<u8>> huffman_encode(ArrayRef<usize> sym_indices, ArrayRef<u32> offsets,
                                               ByteRef dict_bits, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<usize>> huffman_decode(ByteRef bits, const HuffmanDict& dict,
                                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<usize>> huffman_decode(ByteRef bits, ArrayRef<u32> offsets,
                                                  ByteRef dict_bits, Allocator* alloc = nullptr);

// Arithmetic coding for 0-based symbol indices `seq[i] in [0, counts.size() - 1]`.
[[nodiscard]] Result<Array<u8>> arith_encode(ArrayRef<usize> seq, ArrayRef<u64> counts,
                                             Allocator* alloc = nullptr);
[[nodiscard]] Error arith_decode(ByteRef code_bits, ArrayRef<u64> counts, usize len,
                                 MutArrayRef<usize> out_seq, Allocator* alloc = nullptr);

// Scalar quantizer: `out_idx[i] = count(partition < sig[i]) in [0, partition.size()]`.
[[nodiscard]] Error quantiz_index(ArrayRef<f64> sig, ArrayRef<f64> partition,
                                  MutArrayRef<usize> out_idx) noexcept;
// Quantizes `sig` into `out_idx` and `out_quant` and returns mean squared distortion.
[[nodiscard]] Result<f64> quantiz(ArrayRef<f64> sig, ArrayRef<f64> partition,
                                  ArrayRef<f64> codebook, MutArrayRef<usize> out_idx,
                                  MutArrayRef<f64> out_quant) noexcept;

// Lloyd-Max scalar quantizer designer (from explicit initial codebook or uniform `init_k` levels).
[[nodiscard]] Result<LloydsResult> lloyds(ArrayRef<f64> training, ArrayRef<f64> init_codebook,
                                          f64 tol = 1e-7, Allocator* alloc = nullptr);
[[nodiscard]] Result<LloydsResult> lloyds(ArrayRef<f64> training, usize init_k, f64 tol = 1e-7,
                                          Allocator* alloc = nullptr);

// Differential Pulse Code Modulation (`predictor` has length M + 1 with leading placeholder).
[[nodiscard]] Error dpcm_encode(ArrayRef<f64> sig, ArrayRef<f64> codebook, ArrayRef<f64> partition,
                                ArrayRef<f64> predictor, MutArrayRef<usize> out_idx,
                                MutArrayRef<f64> out_qerr, Allocator* alloc = nullptr);
[[nodiscard]] Error dpcm_decode(ArrayRef<usize> idx, ArrayRef<f64> codebook,
                                ArrayRef<f64> predictor, MutArrayRef<f64> out_sig,
                                MutArrayRef<f64> out_qerr, Allocator* alloc = nullptr);

// Yule-Walker + Levinson-Durbin DPCM predictor (and optional Lloyd-Max residual quantizer).
[[nodiscard]] Result<DpcmOptResult> dpcm_opt(ArrayRef<f64> training, i32 order,
                                             Allocator* alloc = nullptr);
[[nodiscard]] Result<DpcmOptResult> dpcm_opt(ArrayRef<f64> training, i32 order, usize init_k,
                                             Allocator* alloc = nullptr);
[[nodiscard]] Result<DpcmOptResult> dpcm_opt(ArrayRef<f64> training, i32 order,
                                             ArrayRef<f64> init_codebook,
                                             Allocator* alloc = nullptr);

// ============================================================================
// MIL-STD-188-110 QAM & Channel Metrics (qfunc, berawgn, noisebw)
// ============================================================================

// Returns MIL-STD-188-110 QAM constellation table for order in {16, 32, 64, 256} (empty otherwise).
[[nodiscard]] ArrayRef<c64> mil188_constellation(i32 order) noexcept;

[[nodiscard]] Error mil188_qam_mod(ArrayRef<i32> symbols, i32 order,
                                   MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error mil188_qam_demod(ArrayRef<c64> samples, i32 order,
                                     MutArrayRef<i32> out) noexcept;

// Standard Gaussian Q-function Q(x) = 0.5 * erfc(x / sqrt(2)).
[[nodiscard]] f64 qfunc(f64 x) noexcept;

enum class AwgnMod : u8 {
    Psk = 0,
    Qam,
    Pam,
    Fsk,
    Dpsk,
};

// Analytical BER in AWGN for `ebno_db` (dB), modulation family `mod`, and constellation size `order`.
[[nodiscard]] Result<f64> ber_awgn(f64 ebno_db, AwgnMod mod, i32 order) noexcept;

enum class AwgnModEx : u8 {
    Psk = 0,
    Oqpsk = 1,
    Dpsk = 2,
    Pam = 3,
    Qam = 4,
    Fsk = 5,
    Msk = 6,
    Cpfsk = 7,
};

struct BerSerResult {
    f64 ber = 0.0;
    f64 ser = 0.0;
};

enum class SnrModeEx : u8 {
    EbNo = 0,
    EsNo = 1,
    Snr = 2,
    SnrSc = 3,
};

enum class ErrCmpMode : u8 {
    Overall = 0,
    RowWise = 1,
    ColWise = 2,
};

[[nodiscard]] Result<BerSerResult> ber_awgn_ex(f64 ebno_db, AwgnModEx mod, i32 order,
                                               bool diff_or_noncoh, f64 mod_index = 0.5,
                                               i32 k_min = 1) noexcept;
[[nodiscard]] Error ber_awgn_ex_array(ArrayRef<f64> ebno_db, AwgnModEx mod, i32 order,
                                      bool diff_or_noncoh, f64 mod_index, i32 k_min,
                                      MutArrayRef<f64> out_ber,
                                      MutArrayRef<f64> out_ser = {}) noexcept;
[[nodiscard]] Error convert_snr_ex_array(ArrayRef<f64> snr_in, SnrModeEx in_mode, SnrModeEx out_mode,
                                         f64 bits_per_symbol, f64 coding_rate, f64 sps,
                                         f64 n_fft, f64 n_act, bool is_real_sig,
                                         MutArrayRef<f64> out) noexcept;
[[nodiscard]] Result<f64> wgn_noise_sigma_ex(f64 p_val, f64 imp, bool is_dbm, bool is_linear,
                                             bool is_complex) noexcept;
[[nodiscard]] Error apply_bsc_ex(ArrayRef<f64> x, ArrayRef<f64> uniforms, f64 p,
                                 MutArrayRef<f64> out_data,
                                 MutArrayRef<f64> out_err = {}) noexcept;
[[nodiscard]] Error bit_error_rate_2d(MatRef<f64> a, MatRef<f64> b, i32 bits_per_symbol,
                                      ErrCmpMode mode, MutArrayRef<f64> counts,
                                      MutArrayRef<f64> ratios,
                                      MutMatRef<f64> loc = {}) noexcept;
[[nodiscard]] Error sym_error_rate_2d(MatRef<f64> a, MatRef<f64> b, ErrCmpMode mode,
                                      MutArrayRef<f64> counts, MutArrayRef<f64> ratios,
                                      MutMatRef<f64> loc = {}) noexcept;

// Equivalent noise bandwidth of discrete filter H(z) = B(z) / A(z) sampled over `n_samp` points.
[[nodiscard]] Result<f64> noise_bw(ArrayRef<f64> b, ArrayRef<f64> a, i32 n_samp = 1024,
                                   f64 fs = 1.0) noexcept;

// ============================================================================
// Stage 4A Domain Kernels (Analog/MSK, Modulation, Channel, Coding, System Objects)
// ============================================================================

enum class SnrMode : u8 {
    EbNo = 0,
    EsNo = 1,
    Snr = 2,
};

// Coherent AM/SSB envelope detection per column using 5th-order Butterworth LPF + filtfilt.
[[nodiscard]] Error coherent_demod_2d(MatRef<f64> y, f64 fc, f64 fs, f64 ini_phase, f64 dc_offset,
                                    MutMatRef<f64> out, Allocator* alloc = nullptr);

// Non-differential MSK bit pre-coding / post-decoding and 2-D MSK modulation / demodulation.
[[nodiscard]] Error msk_nondiff_encode_2d(MatRef<u8> in_bits, MutMatRef<u8> out_bits) noexcept;
[[nodiscard]] Error msk_nondiff_decode_2d(MatRef<u8> diff_bits, MutMatRef<u8> out_bits) noexcept;
[[nodiscard]] Error msk_mod_2d(MatRef<u8> bits, i32 nsamp, f64 init_phase, MutMatRef<c64> out,
                               Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> msk_demod_2d(MatRef<c64> samples, i32 nsamp, f64 init_phase,
                                       MutMatRef<u8> out_bits) noexcept;

// Symbol validation/conversion, real genqam, unit-power scaling, bit/symbol packing, APSK helpers.
[[nodiscard]] Error check_and_convert_symbols(ArrayRef<f64> x, i32 max_exclusive,
                                              MutArrayRef<i32> out) noexcept;
[[nodiscard]] Error genqam_mod_real(ArrayRef<i32> symbols, ArrayRef<f64> constellation,
                                    MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error scale_unit_power_real(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error scale_unit_power_complex(ArrayRef<c64> in, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error pack_bits_to_symbols_2d(MatRef<f64> bits, usize bps,
                                            MutMatRef<f64> syms) noexcept;
[[nodiscard]] Error unpack_symbols_to_bits_2d(MatRef<f64> syms, usize bps,
                                              MutMatRef<f64> bits) noexcept;
[[nodiscard]] Result<usize> apsk_validate_ring_sizes(ArrayRef<f64> raw_m,
                                                     MutArrayRef<usize> out) noexcept;
[[nodiscard]] bool all_finite(ArrayRef<f64> v) noexcept;
[[nodiscard]] Error apsk_gray_mapping(ArrayRef<usize> ring_sizes, MutArrayRef<i32> out) noexcept;

// Channel power, BSC, Rician/Rayleigh fading, array metrics, SNR conversion, IQ/eye/scatter.
[[nodiscard]] f64 db_to_linear_power(f64 val_db, bool is_dbm) noexcept;
[[nodiscard]] f64 awgn_noise_sigma(f64 snr_db, f64 sig_pow_db, bool is_complex) noexcept;
[[nodiscard]] f64 wgn_noise_sigma(f64 p_val, bool is_dbm, bool is_linear, bool is_complex) noexcept;
[[nodiscard]] f64 avg_power_real(ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 avg_power_complex(ArrayRef<c64> x) noexcept;
[[nodiscard]] Error apply_bsc(ArrayRef<f64> x, ArrayRef<f64> uniforms, f64 p,
                              MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error apply_rician_fade(ArrayRef<c64> x, ArrayRef<c64> cn01, f64 k_factor,
                                      MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error qfunc_array(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error ber_awgn_array(ArrayRef<f64> ebno_db, AwgnMod mod, i32 order,
                                   MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error convert_snr_array(ArrayRef<f64> snr_in, SnrMode in_mode, SnrMode out_mode,
                                      i32 bits_per_symbol, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Result<ErrorStats> bit_error_rate_f64(ArrayRef<f64> a, ArrayRef<f64> b,
                                                    i32 bits_per_symbol = 0) noexcept;
[[nodiscard]] Error sym_error_rate_cols(MatRef<f64> a, MatRef<f64> b, MutArrayRef<f64> counts,
                                        MutArrayRef<f64> ratios) noexcept;
[[nodiscard]] Error sym_error_rate_rows(MatRef<f64> a, MatRef<f64> b, MutArrayRef<f64> counts,
                                        MutArrayRef<f64> ratios) noexcept;
[[nodiscard]] Error iq_imbalance(ArrayRef<c64> x, f64 amp_db, f64 ph_deg,
                                 MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error eyediagram_traces(ArrayRef<c64> x, usize n, f64 period, usize offset,
                                      MutArrayRef<f64> t_out, MutMatRef<f64> y_out) noexcept;
[[nodiscard]] Error scatterplot_decimate(ArrayRef<c64> x, usize n, usize offset,
                                         MutArrayRef<f64> re_out,
                                         MutArrayRef<f64> im_out) noexcept;

// Block & convolutional coding Value-marshaling kernels.
[[nodiscard]] Result<u64> pack_prim_poly_mask(ArrayRef<f64> bits, i32 m) noexcept;
[[nodiscard]] Result<i32> parse_cyclgen_poly(ArrayRef<f64> raw, MutArrayRef<u8> out_bits) noexcept;
[[nodiscard]] bool validate_binary_01(ArrayRef<f64> v) noexcept;
[[nodiscard]] Error pack_block_words_decimal(ArrayRef<f64> vals, usize bits_per_word,
                                             MutMatRef<u8> out_words) noexcept;
[[nodiscard]] Error unpack_block_words_decimal(MatRef<u8> words,
                                               MutArrayRef<f64> out_vals) noexcept;
[[nodiscard]] Error pack_block_words_binary_vec(ArrayRef<f64> bits, usize word_len,
                                                MutMatRef<u8> out_words) noexcept;
[[nodiscard]] Error unpack_block_words_binary_vec(MatRef<u8> words,
                                                  MutArrayRef<f64> out_bits) noexcept;
[[nodiscard]] Error pack_block_words_transpose(MatRef<u8> words, MutMatRef<f64> out_mat) noexcept;
[[nodiscard]] bool validate_trellis_tables(ArrayRef<f64> next_states, ArrayRef<f64> outputs,
                                           usize num_states, usize num_output_symbols) noexcept;
[[nodiscard]] Error read_trellis_tables(ArrayRef<f64> next_states, ArrayRef<f64> outputs,
                                        MutArrayRef<u32> out_ns,
                                        MutArrayRef<u32> out_out) noexcept;

// Source coding & random-source kernels.
[[nodiscard]] usize arith_min_word_len(ArrayRef<u64> counts) noexcept;
[[nodiscard]] Error huffman_validate_probs(ArrayRef<f64> probs) noexcept;
[[nodiscard]] Error huffman_map_symbols(ArrayRef<f64> sig, ArrayRef<f64> dict_syms,
                                        MutArrayRef<usize> out_idx) noexcept;
[[nodiscard]] Error huffman_unmap_symbols(ArrayRef<usize> sym_idx, ArrayRef<f64> dict_syms,
                                          MutArrayRef<f64> out_sig) noexcept;
[[nodiscard]] Error dpcm_validate_indices(ArrayRef<f64> indx, usize codebook_size,
                                          MutArrayRef<usize> out_idx) noexcept;
[[nodiscard]] bool has_positive_range(ArrayRef<f64> v) noexcept;
[[nodiscard]] Error parse_randsrc_alphabet(MatRef<c64> raw, bool raw_complex,
                                           Array<c64>& out_alpha, Array<f64>& out_cdf,
                                           bool& out_complex);
[[nodiscard]] Error sample_cdf_real(ArrayRef<c64> alpha, ArrayRef<f64> cdf,
                                    ArrayRef<f64> uniforms, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error sample_cdf_complex(ArrayRef<c64> alpha, ArrayRef<f64> cdf,
                                       ArrayRef<f64> uniforms, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error parse_randerr_spec(MatRef<f64> raw, usize n, Array<i32>& out_counts,
                                       Array<f64>& out_cdf);
[[nodiscard]] Error fill_randerr_from_uniforms(ArrayRef<i32> counts, ArrayRef<f64> cdf,
                                               ArrayRef<f64> uniforms,
                                               MutMatRef<f64> out_col_major,
                                               Allocator* alloc = nullptr);

// System Object kernels (Barker, DBPSK, QPSK, RaisedCosine, CRC, SymbolSynchronizer).
[[nodiscard]] ArrayRef<i32> barker_seq(i32 len) noexcept;
[[nodiscard]] Error barker_step(i32 len, usize& cursor, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error dbpsk_mod_step(MatRef<f64> x, f64 phase_rot, f64& prev_phase,
                                   MutMatRef<c64> out) noexcept;
[[nodiscard]] Error dbpsk_demod_step(MatRef<c64> x, f64 phase_rot, c64& prev_sym,
                                     MutMatRef<f64> out) noexcept;
[[nodiscard]] Error qpsk_mod_step(MatRef<f64> x, f64 phase_offset, bool bit_input, bool gray,
                                  MutMatRef<c64> out) noexcept;
[[nodiscard]] Error qpsk_demod_step(MatRef<c64> x, f64 phase_offset, bool bit_output, bool gray,
                                    MutMatRef<f64> out) noexcept;
[[nodiscard]] Result<Array<f64>> rcos_filter_taps(f64 rolloff, i32 span, i32 sps, bool sqrt_shape,
                                                  f64 gain, Allocator* alloc = nullptr);
[[nodiscard]] Error rcos_tx_step(MatRef<c64> x, ArrayRef<f64> taps, usize sps,
                                 MutMatRef<c64> delay_state, MutMatRef<c64> out) noexcept;
[[nodiscard]] Error rcos_rx_step(MatRef<c64> x, ArrayRef<f64> taps, usize decimation,
                                 usize decimation_offset, MutMatRef<c64> delay_state,
                                 MutMatRef<c64> out) noexcept;
[[nodiscard]] Result<Array<u8>> crc_parse_poly_text(StringRef text, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<u8>> crc_parse_poly_numeric(ArrayRef<f64> vals,
                                                       Allocator* alloc = nullptr);
[[nodiscard]] Error crc_generate(ByteRef msg_bits, ByteRef poly, MutByteRef out_bits,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error crc_detect(ByteRef in_bits, ByteRef poly, MutByteRef out_msg,
                               bool& err_flag, Allocator* alloc = nullptr);

struct SymbolSyncState {
    c64 interp_buf[3] = {c64(0.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0)};
    c64 ted_buf[4] = {c64(0.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0)};
    f64 loop_filt_state = 0.0;
    f64 loop_prev_in = 0.0;
    f64 nco_counter = 0.0;
    f64 mu = 0.0;
    bool prev_strobe = false;
    i32 strobe_history = 0;
};

// SymbolSynchronizer end + Wave 4A-1 M01 Modulation/Demodulation/OFDM/MSK/APSK Kernels
void symbol_sync_reset(SymbolSyncState& st) noexcept;
[[nodiscard]] Error symbol_sync_step(ArrayRef<c64> x, i32 sps, f64 damping, f64 norm_loop_bw,
                                     f64 detector_gain, bool is_gardner, SymbolSyncState& st,
                                     Array<c64>& out_syms, Array<f64>* out_terr = nullptr);

// Validation helpers for M01 digital/analog modulation.
[[nodiscard]] bool all_finite_integers_in_range(ArrayRef<f64> v, f64 lo, f64 hi) noexcept;
[[nodiscard]] bool validate_permutation_0_to_m(ArrayRef<f64> v, usize m, MutArrayRef<i32> out,
                                               Allocator* alloc = nullptr);
[[nodiscard]] bool validate_msk_init_phases(ArrayRef<f64> phases) noexcept;

// Constellation generators & LLR / approx-LLR demodulation.
[[nodiscard]] Error psk_constellation(i32 order, f64 phase_offset, SymbolOrder mapping,
                                      MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error qam_constellation(i32 order, SymbolOrder mapping, ArrayRef<i32> custom_map,
                                      bool unit_power, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error mil188_constellation_scaled(i32 order, bool unit_power,
                                         MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error constellation_llr(ArrayRef<c64> samples, ArrayRef<c64> constellation,
                                      f64 noise_var, SoftDemodMode mode,
                                      MutArrayRef<f64> out_llr) noexcept;

// Per-column 2-D DPSK, FSK, and MSK (differential & non-differential) kernels.
[[nodiscard]] Error dpsk_mod_2d(MatRef<i32> syms, i32 order, f64 phase_rot, SymbolOrder mapping,
                                MutMatRef<c64> out) noexcept;
[[nodiscard]] Error dpsk_demod_2d(MatRef<c64> samples, i32 order, f64 phase_rot, SymbolOrder mapping,
                                  MutMatRef<i32> out) noexcept;
[[nodiscard]] Error fsk_mod_2d(MatRef<i32> syms, i32 order, f64 freq_sep, i32 nsamp, f64 fs,
                               bool continuous_phase, SymbolOrder mapping,
                               MutMatRef<c64> out) noexcept;
[[nodiscard]] Error fsk_demod_2d(MatRef<c64> samples, i32 order, f64 freq_sep, i32 nsamp, f64 fs,
                                 SymbolOrder mapping, MutMatRef<i32> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error msk_mod_2d_channels(MatRef<u8> bits, i32 nsamp, bool nondiff,
                                        ArrayRef<f64> init_phases, MutMatRef<c64> out,
                                        MutArrayRef<f64> phase_out, Allocator* alloc = nullptr);
[[nodiscard]] Error msk_demod_2d_channels(MatRef<c64> samples, i32 nsamp, bool nondiff,
                                          ArrayRef<f64> init_phases, MutMatRef<u8> out_bits,
                                          MutArrayRef<f64> phase_out,
                                          MutMatRef<c64> state_out = {}) noexcept;

// APSK contourwise-Gray mapping (rings >= 2, ring sizes divisible by 4, total pow2)
// and mapped APSK constellation builder (symbol s maps to constellation[s]).
[[nodiscard]] Error apsk_contourwise_gray_mapping(ArrayRef<usize> ring_sizes,
                                                  MutArrayRef<i32> out) noexcept;
[[nodiscard]] Error apsk_gray_mapping_strict(ArrayRef<usize> ring_sizes,
                                             MutArrayRef<i32> out) noexcept;
[[nodiscard]] Result<Array<c64>> apsk_constellation_mapped(ArrayRef<usize> ring_sizes,
                                                            ArrayRef<f64> radii,
                                                            ArrayRef<f64> phase_offsets,
                                                            ArrayRef<i32> symbol_mapping,
                                                            Allocator* alloc = nullptr);

// Extended OFDM modulation & demodulation with ifftshift/fftshift, vector CP, nulls, pilots,
// oversampling, symoffset compensation, and 3-D MIMO support.
[[nodiscard]] Error ofdm_mod_ex(ArrayRef<c64> data_3d, usize n_data, usize n_sym, usize n_tx,
                                usize nfft, ArrayRef<usize> cp_lens, ArrayRef<usize> null_idx0,
                                ArrayRef<usize> pilot_idx0, ArrayRef<c64> pilots_3d,
                                f64 os_factor, MutMatRef<c64> out_2d,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error ofdm_demod_ex(MatRef<c64> y_2d, usize nfft, ArrayRef<usize> cp_lens,
                                  usize sym_offset, ArrayRef<usize> null_idx0,
                                  ArrayRef<usize> pilot_idx0, f64 os_factor,
                                  MutArrayRef<c64> data_out_3d, MutArrayRef<c64> pilots_out_3d,
                                  Allocator* alloc = nullptr);

// Coherent AM/SSB envelope detection with explicit custom LPF numerator/denominator.
[[nodiscard]] Error coherent_demod_2d_lpf(MatRef<f64> y, f64 fc, f64 fs, f64 ini_phase,
                                        f64 dc_offset, ArrayRef<f64> b, ArrayRef<f64> a,
                                        MutMatRef<f64> out, Allocator* alloc = nullptr);

// Complex rectangular pulse repetition & integrate-and-dump averaging.
[[nodiscard]] Error rectpulse_2d_complex(MatRef<c64> x, usize n, MutMatRef<c64> out) noexcept;
[[nodiscard]] Error intdump_2d_complex(MatRef<c64> x, usize n, MutMatRef<c64> out) noexcept;

// OFDM parameter validation & 1-based-to-0-based index conversion helpers.
[[nodiscard]] Error convert_ofdm_indices_1to0(ArrayRef<f64> raw, usize nfft,
                                              MutArrayRef<usize> out) noexcept;
[[nodiscard]] Error parse_ofdm_cplens(ArrayRef<f64> raw, usize n_sym, usize nfft,
                                      MutArrayRef<usize> out) noexcept;
[[nodiscard]] usize ofdm_total_samples(ArrayRef<usize> cp_lens, usize nfft, f64 os_factor) noexcept;

} // namespace stem::comm
