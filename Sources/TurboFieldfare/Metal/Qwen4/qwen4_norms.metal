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

// Two-stage simd tree reducing each thread's local accumulator. Broadcast
// to every thread of the threadgroup via slot 0 (qwen4_norm_block_sum_sq
// uses the same tail after its own accumulation loop).
static inline float qwen4_norm_block_reduce(float acc,
                                            uint  simd_lane_id,
                                            uint  simd_group_id,
                                            uint  simdgroups,
                                            threadgroup float* partial) {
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
// ----------------------------------------------------------------------------
// BF16 matrix-vector product with an FP32 result (MoE router logits, 3.5
// "Blocco MoE": logit = W_gate * x, W_gate BF16 [m][n], accumulo FP32).
// Grid.x = output row i, grid.y = token t; one threadgroup of 256 threads
// reduces one row.
//
//   y[t * m + i] = sum_j w[i * n + j] * x[t * n + j]   (FP32 accumulation)
//
// `w` is row-major [m][n] BF16; `x` is [tokens][n] FP16 (the GR/attention
// output); `y` is [tokens][m] FP32 — the router consumes it directly, with
// no FP16 narrowing (the Qwen3.6 router reads FP16 logits instead).
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_gemv_bf16_f32(
    device const bfloat* w          [[buffer(0)]],   // [m * n] BF16 row-major
    device const half*   x          [[buffer(1)]],   // [tokens * n] FP16
    device       float*  y          [[buffer(2)]],   // [tokens * m] FP32
    constant     uint&   m          [[buffer(3)]],
    constant     uint&   n          [[buffer(4)]],
    uint2 row_token      [[threadgroup_position_in_grid]],
    uint2 tid2           [[thread_position_in_threadgroup]],
    uint2 tsize2         [[threads_per_threadgroup]],
    uint  simd_lane_id   [[thread_index_in_simdgroup]],
    uint  simd_group_id  [[simdgroup_index_in_threadgroup]],
    uint  simdgroups     [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[kQwen4NormMaxSimdGroups];
    const uint row   = row_token.x;
    const uint token = row_token.y;
    device const bfloat* wr = w + size_t(row) * n;
    device const half*   xr = x + size_t(token) * n;

    float acc = 0.0f;
    for (uint j = tid2.x; j < n; j += tsize2.x) {
        acc = fma(float(wr[j]), float(xr[j]), acc);
    }
    y[size_t(token) * m + row] = qwen4_norm_block_reduce(acc, simd_lane_id,
                                                         simd_group_id,
                                                         simdgroups, partial);
}

// ----------------------------------------------------------------------------
// MoE router top-K over FP32 logits (3.5 "Blocco MoE": top-8, w_e = softmax
// dei soli 8 logit scelti). One threadgroup of 256 threads per token row.
//
// The Qwen3.6 kernel `qwen_router_topk` (qwen_head.metal) reads FP16
// logits; Qwen4 logits are FP32 (BF16 GEMV, FP32 accumulation) and the
// Qwen3.6 kernel must not change (2.3), so this is a new kernel. Renormalizing
// the full softmax over the K selected entries is mathematically the softmax
// over the K selected logits; the two-stage max/sum below mirrors the Qwen3.6
// selection rules: ties -> LOWEST index (strict `>` scanning i ascending),
// descending weight order.
//
//   p[i] = exp(logit[i] - max) / sum(exp(logit[j] - max))   (FP32, all E)
//   pick K largest; weights[k] = p[i_k] / sum of the K selected p's
//
// `logits`: FP32 [rows][E]; `indices`: UInt32 [rows][K]; `weights`: FP32
// [rows][K], both in selection order. E <= 256, K <= 8.
// ----------------------------------------------------------------------------
constant constexpr uint kQwen4RouterMaxExperts = 256;
constant constexpr uint kQwen4RouterMaxTopK    = 8;
constant constexpr uint kQwen4RouterThreads    = 256;

[[kernel, max_total_threads_per_threadgroup(kQwen4RouterThreads)]]
void qwen4_router_topk_f32(
    device const float* logits  [[buffer(0)]],   // rows * E FP32 (BF16 GEMV output)
    device       uint*  indices [[buffer(1)]],   // rows * K selected expert ids
    device     float*   weights [[buffer(2)]],   // rows * K renormalized FP32
    constant     uint&  experts [[buffer(3)]],   // E <= 256
    constant     uint&  topK    [[buffer(4)]],   // K <= 8, K <= E
    uint2 tg_position     [[threadgroup_position_in_grid]],
    uint2 tid2            [[thread_position_in_threadgroup]],
    uint  simd_lane_id    [[thread_index_in_simdgroup]],
    uint  simd_group_id   [[simdgroup_index_in_threadgroup]],
    uint  simdgroups      [[simdgroups_per_threadgroup]]
) {
    threadgroup float p[kQwen4RouterMaxExperts];
    threadgroup float partial[kQwen4RouterThreads / 32];
    const uint lid = tid2.x;
    const uint E = min(experts, kQwen4RouterMaxExperts);

    logits  += size_t(tg_position.y) * experts;
    indices += size_t(tg_position.y) * topK;
    weights += size_t(tg_position.y) * topK;

    const float v = (lid < E) ? logits[lid] : -1.0e30f;
    p[lid] = v;

    // Two-stage block max over the E logits.
    float mx = simd_max(v);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        float t = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : -1.0e30f;
        t = simd_max(t);
        if (simd_lane_id == 0) {
            partial[0] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = partial[0];
    // Every simdgroup must have read the max before the sum below reuses
    // `partial`: without this barrier simdgroup 0 can store its sum into
    // `partial[0]` first, and a slower simdgroup then takes that sum for the
    // max (S22 step 4: wrong, nondeterministic experts from ~128 rows).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax: exp relative to the max, block sum, divide.
    const float e = (lid < E) ? exp(p[lid] - mx) : 0.0f;
    float sum = simd_sum(e);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = sum;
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
    p[lid] = e / partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Greedy selection on one thread: scan i ascending with strict `>`, so
    // equal probabilities keep the LOWEST index (documented tie rule).
    if (lid == 0) {
        const uint K = min(topK, kQwen4RouterMaxTopK);
        uint  isel[kQwen4RouterMaxTopK];
        float wsel[kQwen4RouterMaxTopK];
        float acc = 0.0f;
        for (uint k = 0u; k < K; k++) {
            uint best = 0u;
            for (uint i = 1u; i < E; i++) {
                if (p[i] > p[best]) {
                    best = i;
                }
            }
            isel[k] = best;
            wsel[k] = p[best];
            acc += p[best];
            p[best] = -2.0f;   // consumed: below every valid probability
        }
        // A softmax over at least one finite logit always has acc > 0.
        const float inv = (acc > 0.0f) ? 1.0f / acc : 0.0f;
        for (uint k = 0u; k < K; k++) {
            indices[k] = isel[k];
            weights[k] = wsel[k] * inv;
        }
    }
}
