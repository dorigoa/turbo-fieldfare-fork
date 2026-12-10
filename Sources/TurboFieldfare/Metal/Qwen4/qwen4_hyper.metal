#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen4 hyper-connection kernels (plan section S13).
//
// The hyper-connection stream H is FP32 [token][hcCount * sliceDim] and stays
// FP32 between kernels (D5). Every activation handed to another kernel is
// FP16, like the rest of the runtime. All math is FP32; only the buffer
// types below narrow the values.
//
// Gated Residual (3.5), per token:
//   n    = RMSNormG(H; hc_norm)          (qwen4_hc_norm)
//   d    = W_down * n                    (dequant_int4_gemv_simd, reused)
//   a    = silu(d[0:lowRank] / hcCount)  (qwen4_hc_act)
//   inj  = 2 * sigmoid(d[lowRank + m] / hcCount)   (qwen4_hc_act)
//   g    = sigmoid(W_up * a)             (dequant_int4_gemv_simd + qwen4_hc_mix)
//   x    = (1/hcCount) * sum_m g_m * n_m            (qwen4_hc_mix)
//   H_m += inj_m * y                    (qwen4_hc_inject)
//
// The final mixer runs the same kernels with W_down at lowRank rows and no
// inject: FC 250 (C3, S13 range 250-254) selects the no-inject variant of
// qwen4_hc_act.
//
// Dispatch: one threadgroup per token for tile/norm/act/mix (grid.x = T;
// T = 1 is decode, T > 1 is prefill), one per (token, slice) for inject.
// 256 threads per group — a multiple of the 32-lane SIMD width.
// ============================================================================

constant bool FC_QWEN4_HC_NO_INJECT [[function_constant(250)]];

static inline bool qwen4_hc_no_inject() {
    return is_function_constant_defined(FC_QWEN4_HC_NO_INJECT) &&
           FC_QWEN4_HC_NO_INJECT;
}

// At most 256/32 = 8 partial sums per threadgroup; slot 0 is reused after
// the merge to broadcast the reduced value.
constant constexpr uint kQwen4MaxSimdGroups = 8;

// Block reduction over D FP32 elements with a two-stage simd_sum tree.
// Returns the sum broadcast to every thread via threadgroup memory slot 0.
static inline float qwen4_block_sum(device const float* x,
                                    uint  D,
                                    uint  lid,
                                    uint  lsize,
                                    uint  simd_lane_id,
                                    uint  simd_group_id,
                                    uint  simdgroups,
                                    threadgroup float* partial) {
    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        float v = x[i];
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float v = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        v = simd_sum(v);
        if (simd_lane_id == 0) {
            partial[0] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

static inline float qwen4_silu(float v) {
    return v / (1.0f + exp(-v));
}

static inline float qwen4_sigmoid(float v) {
    return 1.0f / (1.0f + exp(-v));
}

// ----------------------------------------------------------------------------
// Embedding tile: replicate the FP16 embedding row into the FP32 stream.
// Grid.x = T tokens.
//
//   H[t][m * sliceDim + c] = e[t][c]   for m = 0..hcCount-1
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_hc_tile(
    device const half* e        [[buffer(0)]],   // [T * sliceDim] FP16
    device float*      H        [[buffer(1)]],   // [T * hcCount * sliceDim] FP32
    constant uint& sliceDim    [[buffer(2)]],
    constant uint& hcCount     [[buffer(3)]],
    uint token                 [[threadgroup_position_in_grid]],
    uint lid                   [[thread_position_in_threadgroup]],
    uint lsize                 [[threads_per_threadgroup]]
) {
    device const half* er = e + size_t(token) * sliceDim;
    device float*      Hr = H + size_t(token) * sliceDim * hcCount;
    for (uint m = 0; m < hcCount; m++) {
        for (uint c = lid; c < sliceDim; c += lsize) {
            Hr[m * sliceDim + c] = float(er[c]);
        }
    }
}

// ----------------------------------------------------------------------------
// RMSNormG over the hyper-connection stream (3.5): per slice, RMSNorm with
// the mean over the slice, then the full-width BF16 weight. Grid.x = T.
//
//   n[t][m * sliceDim + c] = H[t][m * sliceDim + c]
//                             * rsqrt(mean_c(H^2) + eps) * w[m * sliceDim + c]
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_hc_norm(
    device const float*  H         [[buffer(0)]],   // [T * hcCount * sliceDim] FP32
    device const bfloat* weight    [[buffer(1)]],   // [hcCount * sliceDim] BF16
    device half*         out       [[buffer(2)]],   // [T * hcCount * sliceDim] FP16
    constant uint& sliceDim       [[buffer(3)]],
    constant uint& hcCount        [[buffer(4)]],
    constant float& eps           [[buffer(5)]],
    uint token                    [[threadgroup_position_in_grid]],
    uint lid                      [[thread_position_in_threadgroup]],
    uint lsize                    [[threads_per_threadgroup]],
    uint simd_lane_id             [[thread_index_in_simdgroup]],
    uint simd_group_id            [[simdgroup_index_in_threadgroup]],
    uint simdgroups               [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[kQwen4MaxSimdGroups];
    device const float* Hr = H + size_t(token) * sliceDim * hcCount;
    device half*        orr = out + size_t(token) * sliceDim * hcCount;

    for (uint m = 0; m < hcCount; m++) {
        device const float* hs = Hr + m * sliceDim;
        const float sumSq = qwen4_block_sum(hs, sliceDim, lid, lsize,
                                            simd_lane_id, simd_group_id,
                                            simdgroups, partial);
        const float inv = rsqrt(sumSq / float(sliceDim) + eps);
        for (uint i = lid; i < sliceDim; i += lsize) {
            orr[m * sliceDim + i] = half(hs[i] * inv *
                                         float(weight[m * sliceDim + i]));
        }
        // partial is reused by the next slice: wait for the merge to finish.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// Gated Residual activations from d (3.5). Grid.x = T.
//
//   a[c]   = silu(d[c] / hcCount)                     c < lowRank   (FP16)
//   inj[m] = 2 * sigmoid(d[lowRank + m] / hcCount)    m < hcCount   (FP32)
//
// The final mixer uses W_down with lowRank rows and no inject: FC 250 drops
// the inject loop and the inj buffer is not bound.
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_hc_act(
    device const half* d        [[buffer(0)]],   // [T * dLen] FP16, dLen = lowRank + hcCount
    device half*       a        [[buffer(1)]],   // [T * lowRank] FP16
    device float*      inj      [[buffer(2)]],   // [T * hcCount] FP32 (no-inject: unbound)
    constant uint& dLen        [[buffer(3)]],
    constant uint& lowRank     [[buffer(4)]],
    constant uint& hcCount     [[buffer(5)]],
    uint token                 [[threadgroup_position_in_grid]],
    uint lid                   [[thread_position_in_threadgroup]],
    uint lsize                 [[threads_per_threadgroup]]
) {
    device const half* dr = d + size_t(token) * dLen;
    device half*       ar = a + size_t(token) * lowRank;
    const float invCount = 1.0f / float(hcCount);

    for (uint c = lid; c < lowRank; c += lsize) {
        ar[c] = half(qwen4_silu(float(dr[c]) * invCount));
    }

    if (!qwen4_hc_no_inject()) {
        device float* injr = inj + size_t(token) * hcCount;
        for (uint m = lid; m < hcCount; m += lsize) {
            injr[m] = 2.0f * qwen4_sigmoid(float(dr[lowRank + m]) * invCount);
        }
    }
}

// ----------------------------------------------------------------------------
// Final slice average of the sigmoid-gated slices (3.5). Grid.x = T.
// g is the raw W_up output; the sigmoid is applied here.
//
//   x[t][c] = (1/hcCount) * sum_m sigmoid(g[t][m * sliceDim + c])
//                                * n[t][m * sliceDim + c]
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_hc_mix(
    device const half* g        [[buffer(0)]],   // [T * hcCount * sliceDim] FP16 (raw)
    device const half* n        [[buffer(1)]],   // [T * hcCount * sliceDim] FP16
    device half*       x        [[buffer(2)]],   // [T * sliceDim] FP16
    constant uint& sliceDim    [[buffer(3)]],
    constant uint& hcCount     [[buffer(4)]],
    uint token                 [[threadgroup_position_in_grid]],
    uint lid                   [[thread_position_in_threadgroup]],
    uint lsize                 [[threads_per_threadgroup]]
) {
    device const half* gr = g + size_t(token) * sliceDim * hcCount;
    device const half* nr = n + size_t(token) * sliceDim * hcCount;
    device half*       xr = x + size_t(token) * sliceDim;
    const float invCount = 1.0f / float(hcCount);

    for (uint c = lid; c < sliceDim; c += lsize) {
        float acc = 0.0f;
        for (uint m = 0; m < hcCount; m++) {
            float gv = qwen4_sigmoid(float(gr[m * sliceDim + c]));
            acc += gv * float(nr[m * sliceDim + c]);
        }
        xr[c] = half(acc * invCount);
    }
}

// ----------------------------------------------------------------------------
// Inject the layer output into the stream, in FP32 (D5). Grid = (T, hcCount).
// H is updated in place.
//
//   H[t][m * sliceDim + c] += inj[t][m] * y[t][c]
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_hc_inject(
    device float*       H        [[buffer(0)]],   // [T * hcCount * sliceDim] FP32, in place
    device const float* inj      [[buffer(1)]],   // [T * hcCount] FP32
    device const half*  y        [[buffer(2)]],   // [T * sliceDim] FP16
    constant uint& sliceDim     [[buffer(3)]],
    constant uint& hcCount      [[buffer(4)]],
    uint2 token_slice           [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]],
    uint2 tsize2                [[threads_per_threadgroup]]
) {
    const uint token = token_slice.x;
    const uint m     = token_slice.y;
    const uint lid   = tid2.x;
    const uint lsize = tsize2.x;
    device float*       Hr = H  + size_t(token) * sliceDim * hcCount + m * sliceDim;
    device const half*  yr = y  + size_t(token) * sliceDim;
    const float scale = inj[size_t(token) * hcCount + m];
    for (uint c = lid; c < sliceDim; c += lsize) {
        Hr[c] += scale * float(yr[c]);
    }
}