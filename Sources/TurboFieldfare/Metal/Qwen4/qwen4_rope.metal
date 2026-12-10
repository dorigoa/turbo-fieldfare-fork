#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen4 precise RoPE kernel (plan section S15).
//
// RoPE64 (3.5 "Layer di attention con QSA" and "RoPE precisa"): the first
// 64 dimensions of every row rotate as the pairs (i, i + 32) for i in
// 0..31; dimensions 64 onwards pass through unchanged. The inverse
// frequencies are the Hugging Face table computed on the CPU in FP32 and
// passed in as a buffer; the angle is the FP32 product
// `float(position) * inv_freq[i]`; sine and cosine use the `precise::`
// MSL functions (not `fast::`), accurate to position 2^20 - 1.
//
// Positions arrive as a UInt32 buffer, one per token, so the indexer's
// block keys (S17) simply pass `4n` in the same buffer.
// ============================================================================

// Sine and cosine of the RoPE angle for one (position, frequency index).
// Shared helper: the QSA indexer module (S17, ordered after this one in
// `shaderModules`) calls it for its query and block-key rotations.
static inline void qwen4_rope_cossin(uint position,
                                     device const float* inv_freq,
                                     uint i,
                                     thread float& sin_out,
                                     thread float& cos_out) {
    const float angle = float(position) * inv_freq[i];
    sin_out = precise::sin(angle);
    cos_out = precise::cos(angle);
}

// ----------------------------------------------------------------------------
// Precise RoPE64, in place on FP16 rows [tokens][numHeads * headDim].
// One thread per (token, head, pair): 32 pairs per row, so the grid is
// tokens * numHeads * 32 threads. Each thread reads its two elements,
// rotates them in FP32 and writes them back; no element is touched by two
// threads, so in place is safe.
// ----------------------------------------------------------------------------
[[kernel]]
void qwen4_rope_precise(
    device       half*  x         [[buffer(0)]],   // [tokens * numHeads * headDim] FP16, in place
    device const uint*  positions [[buffer(1)]],   // [tokens] UInt32 (block keys: 4n)
    device const float* inv_freq  [[buffer(2)]],   // [32] FP32 Hugging Face table
    constant     uint&  headDim   [[buffer(3)]],
    constant     uint&  numHeads  [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint pairs_per_row = numHeads * 32u;
    const uint token = tid / pairs_per_row;
    const uint rem   = tid % pairs_per_row;
    const uint head  = rem / 32u;
    const uint i     = rem % 32u;

    float s, c;
    qwen4_rope_cossin(positions[token], inv_freq, i, s, c);

    const size_t base = (size_t(token) * numHeads + head) * headDim + i;
    const float xi = float(x[base]);
    const float xj = float(x[base + 32u]);
    x[base]      = half(xi * c - xj * s);
    x[base + 32u] = half(xi * s + xj * c);
}

// ----------------------------------------------------------------------------
// Test-only (S15): the same helper, writing the FP32 sine and cosine of
// every (token, frequency index) so the tests can check `precise::sin` /
// `precise::cos` against a Double reference without the FP16 round trip.
// One thread per (token, i): grid = tokens * 32 threads.
// ----------------------------------------------------------------------------
[[kernel]]
void qwen4_rope_cossin_f32(
    device const uint*  positions [[buffer(0)]],   // [tokens] UInt32
    device const float* inv_freq  [[buffer(1)]],   // [32] FP32 table
    device       float* sin_out   [[buffer(2)]],   // [tokens * 32] FP32
    device       float* cos_out   [[buffer(3)]],   // [tokens * 32] FP32
    uint tid [[thread_position_in_grid]]
) {
    float s, c;
    qwen4_rope_cossin(positions[tid / 32u], inv_freq, tid % 32u, s, c);
    sin_out[tid] = s;
    cos_out[tid] = c;
}