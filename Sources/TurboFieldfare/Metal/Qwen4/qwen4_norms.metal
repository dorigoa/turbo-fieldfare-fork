#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen4 normalization and router kernels (plan section S14).
//
// Two local differences from the Qwen3.6 kernels this module replaces:
//   - the DeltaNet gated RMSNorm multiplies by SIGMOIDE(z) instead of
//     silu(z) (3.5 "Layer lineare": o_j = RMSNorm(o_j; linear_attn.norm)
//     * sigmoid(z_j)), and the gate is evaluated in FP32;
//   - the MoE router consumes FP32 logits produced by the BF16 router GEMV
//     (3.5 "Blocco MoE": W_gate BF16, accumulo FP32).
//
// `linear_attn.norm` uses the plain stored weight w (3.3: the Qwen4 norm
// weights are already shifted, but linear_attn.norm is not).
//
// All math is FP32; only the buffer types narrow the values. Dispatch: one
// threadgroup of 256 threads per (head, token) for the norm kernels.
// ============================================================================

constant constexpr uint kQwen4NormMaxSimdGroups = 8;

// Block sum-of-squares over D FP32 elements with a two-stage simd tree.
// Returns the sum broadcast to every thread via threadgroup memory slot 0.
// (Local copy: Qwen4 modules share no helpers across files, S13 report.)
static inline float qwen4_norm_block_sum_sq(device const half* x,
                                            uint  D,
                                            uint  lid,
                                            uint  lsize,
                                            uint  simd_lane_id,
                                            uint  simd_group_id,
                                            uint  simdgroups,
                                            threadgroup float* partial) {
    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        float v = float(x[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        float t = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        t = simd_sum(t);
        if (simd_lane_id == 0) {
            partial[0] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

// ----------------------------------------------------------------------------
// Gated per-head RMSNorm with a sigmoid gate (DeltaNet output norm, 3.5):
// Grid.x = head, grid.y = token.
//
//   inv = rsqrt(mean(o_i^2) + eps)          per (token, head), headDim = 128
//   y_i = o_i * inv * w[i] * sigmoid(z_i)   sigmoid in FP32
//
// `o`, `z` and `out` share the [tokens * numHeads * headDim] layout; `w`
// is the shared [headDim] BF16 weight, used plain (no 1 + w shift).
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_gated_rmsnorm_sigmoid(
    device const half*   o        [[buffer(0)]],   // [tokens * numHeads * headDim] FP16
    device const half*   z        [[buffer(1)]],   // same layout
    device const bfloat* weight   [[buffer(2)]],   // [headDim] BF16, shared, plain w
    device       half*   out      [[buffer(3)]],   // same layout
    constant     uint&   headDim  [[buffer(4)]],
    constant     uint&   numHeads [[buffer(5)]],
    constant     float&  eps      [[buffer(6)]],
    uint2 head_row         [[threadgroup_position_in_grid]],
    uint2 tid2             [[thread_position_in_threadgroup]],
    uint2 tsize2           [[threads_per_threadgroup]],
    uint  simd_lane_id     [[thread_index_in_simdgroup]],
    uint  simd_group_id    [[simdgroup_index_in_threadgroup]],
    uint  simdgroups       [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[kQwen4NormMaxSimdGroups];
    const uint head  = head_row.x;
    const uint token = head_row.y;
    const uint lid   = tid2.x;
    const uint lsize = tsize2.x;
    const size_t base = (size_t(token) * numHeads + head) * headDim;
    device const half* oh = o + base;
    device const half* zh = z + base;
    device       half* yh = out + base;

    const float sumSq = qwen4_norm_block_sum_sq(oh, headDim, lid, lsize,
                                                simd_lane_id, simd_group_id,
                                                simdgroups, partial);
    const float inv = rsqrt(sumSq / float(headDim) + eps);

    for (uint i = lid; i < headDim; i += lsize) {
        float v = float(oh[i]) * inv * float(weight[i]);
        yh[i] = half(v / (1.0f + exp(-float(zh[i]))));
    }
}