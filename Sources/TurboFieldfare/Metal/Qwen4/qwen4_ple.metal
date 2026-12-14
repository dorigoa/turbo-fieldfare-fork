#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen4 PLE kernels (plan section S16, 3.5 "PLE (solo layer 1)").
//
// The PLE block of layer 1, token count T as a parameter (T = 1 decode,
// T > 1 prefill):
//
//   k = RMSNormG(W_key · e; norm_key)        qwen4_ple_rmsnorm_f16 (FP16 in)
//   q = RMSNormG(H; norm_query)              S13 qwen4_hc_norm (FP32 in),
//                                            reused through the wrapper
//   s_m = (k_m · q_m) / sqrt(sliceDim),
//   s_m = sign(s_m) · sqrt(max(|s_m|, 1e-6)) qwen4_ple_gate
//   G_m = sigmoid(s_m) · v                   qwen4_ple_gate
//   N = RMSNormG(G; norm_conv)               qwen4_ple_rmsnorm_f16 (FP16 in)
//   C_c[t] = Σ_j w_c[j] · N_c[t − 3·(3 − j)] qwen4_ple_conv_add
//   H += G + silu(C)  (FP32)                 qwen4_ple_conv_add
//
// Inter-kernel activations are FP16, the H stream and the conv state are
// FP32 (D5). The module is self-contained: it defines its own `qwen4_ple_`
// helpers and shares none with the other Qwen4 modules.
// ============================================================================

// At most 256/32 = 8 partial sums per threadgroup (the S13 reduction
// shape); slot 0 is reused after the merge to broadcast.
constant constexpr uint kQwen4PLEMaxSimdGroups = 8;

// The PLE block has hcCount = 4 slices of 2048 (3.5: H = 4 × 2048, C4
// `hcCount`); the gate keeps its scores in threadgroup memory.
constant constexpr uint kQwen4PLEMaxSlices = 4;

// Two-stage simd_sum merge of one per-thread accumulator, broadcast
// through threadgroup slot 0 (the qwen4_block_sum reduction of S13,
// applied to a register accumulator so both the sum of squares and the
// dot product share it). Every thread of the threadgroup must call it.
static inline float qwen4_ple_reduce(float acc,
                                     uint simd_lane_id,
                                     uint simd_group_id,
                                     uint simdgroups,
                                     threadgroup float* partial) {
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

static inline float qwen4_ple_silu(float v) {
    return v / (1.0f + exp(-v));
}

static inline float qwen4_ple_sigmoid(float v) {
    return 1.0f / (1.0f + exp(-v));
}

// ----------------------------------------------------------------------------
// RMSNormG over an FP16 input (3.5): per slice of `sliceDim`, RMSNorm with
// the mean of squares over the slice, then the full-width BF16 weight.
// Used for k = RMSNormG(W_key · e; norm_key) and N = RMSNormG(G; norm_conv)
// (both FP16 inputs). Grid.x = T.
//
//   out[t][m * sliceDim + c] = x[t][m * sliceDim + c]
//                              * rsqrt(mean_c(x^2) + eps)
//                              * w[m * sliceDim + c]
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_ple_rmsnorm_f16(
    device const half*   x        [[buffer(0)]],   // [T * hcCount * sliceDim] FP16
    device const bfloat* weight   [[buffer(1)]],   // [hcCount * sliceDim] BF16
    device half*         out      [[buffer(2)]],   // [T * hcCount * sliceDim] FP16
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
    threadgroup float partial[kQwen4PLEMaxSimdGroups];
    device const half* xr = x + size_t(token) * sliceDim * hcCount;
    device half*       orr = out + size_t(token) * sliceDim * hcCount;

    for (uint m = 0; m < hcCount; m++) {
        device const half* xs = xr + m * sliceDim;
        float sumSq = 0.0f;
        for (uint i = lid; i < sliceDim; i += lsize) {
            float v = float(xs[i]);
            sumSq = fma(v, v, sumSq);
        }
        const float inv = rsqrt(qwen4_ple_reduce(sumSq, simd_lane_id,
                                                 simd_group_id, simdgroups,
                                                 partial)
                                / float(sliceDim) + eps);
        for (uint i = lid; i < sliceDim; i += lsize) {
            orr[m * sliceDim + i] = half(float(xs[i]) * inv *
                                         float(weight[m * sliceDim + i]));
        }
        // partial is reused by the next slice: wait for the merge to finish.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// PLE gate (3.5): the four per-slice scores from the k · q dots, the
// signed-sqrt compression, and the sigmoid gate times the broadcast v.
// One threadgroup per token, 256 threads.
//
//   s[t][m]     = (Σ_c k[t][m·sliceDim+c] · q[t][m·sliceDim+c]) / sqrt(sliceDim)
//   s[t][m]     = sign(s) · sqrt(max(|s|, 1e-6))          (mx.sign: 0 stays 0)
//   G[t][m·sliceDim+c] = sigmoid(s[t][m]) · v[t][c]
//
// hcCount must be ≤ kQwen4PLEMaxSlices (PLE: 4).
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_ple_gate(
    device const half* k [[buffer(0)]],   // [T * hcCount * sliceDim] FP16
    device const half* q [[buffer(1)]],   // [T * hcCount * sliceDim] FP16
    device const half* v [[buffer(2)]],   // [T * sliceDim] FP16
    device float*      s [[buffer(3)]],   // [T * hcCount] FP32
    device half*       G [[buffer(4)]],   // [T * hcCount * sliceDim] FP16
    constant uint& sliceDim [[buffer(5)]],
    constant uint& hcCount  [[buffer(6)]],
    uint token                    [[threadgroup_position_in_grid]],
    uint lid                      [[thread_position_in_threadgroup]],
    uint lsize                    [[threads_per_threadgroup]],
    uint simd_lane_id             [[thread_index_in_simdgroup]],
    uint simd_group_id            [[simdgroup_index_in_threadgroup]],
    uint simdgroups               [[simdgroups_per_threadgroup]]
) {
    if (hcCount > kQwen4PLEMaxSlices) { return; }
    threadgroup float partial[kQwen4PLEMaxSimdGroups];
    threadgroup float scores[kQwen4PLEMaxSlices];

    device const half* kr = k + size_t(token) * sliceDim * hcCount;
    device const half* qr = q + size_t(token) * sliceDim * hcCount;

    // Phase 1: the per-slice dots and the signed-sqrt compression.
    for (uint m = 0; m < hcCount; m++) {
        device const half* ks = kr + m * sliceDim;
        device const half* qs = qr + m * sliceDim;
        float acc = 0.0f;
        for (uint i = lid; i < sliceDim; i += lsize) {
            acc = fma(float(ks[i]), float(qs[i]), acc);
        }
        const float dot = qwen4_ple_reduce(acc, simd_lane_id, simd_group_id,
                                           simdgroups, partial);
        if (lid == 0) {
            const float gate = dot / sqrt(float(sliceDim));
            const float magnitude = sqrt(max(abs(gate), 1e-6f));
            const float sign = (gate > 0.0f) ? 1.0f
                             : ((gate < 0.0f) ? -1.0f : 0.0f);
            const float compressed = sign * magnitude;
            scores[m] = compressed;
            s[size_t(token) * hcCount + m] = compressed;
        }
        // partial is reused by the next slice.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: G[t][m·sliceDim+c] = sigmoid(s[t][m]) · v[t][c].
    device const half* vs = v + size_t(token) * sliceDim;
    device half*       Gr = G + size_t(token) * sliceDim * hcCount;
    for (uint m = 0; m < hcCount; m++) {
        const float gated = qwen4_ple_sigmoid(scores[m]);
        device half* Gs = Gr + m * sliceDim;
        for (uint c = lid; c < sliceDim; c += lsize) {
            Gs[c] = half(gated * float(vs[c]));
        }
    }
}

// ----------------------------------------------------------------------------
// PLE dilated causal depthwise conv + residual (3.5 "PLE"): kernel 4,
// dilation 3, FP32 state of the last 9 rows of N. One thread per channel;
// the token loop carries the 9-row window in registers (the
// qwen_deltanet_conv_silu pattern of Qwen3.6), so the SAME kernel serves
// decode (tokens = 1) and prefill (tokens > 1) and the state may be in
// place: every thread reads its own 9 slots before writing them back.
//
//   C[t][c] = w[c][0]·N[t−9][c] + w[c][1]·N[t−6][c]
//           + w[c][2]·N[t−3][c] + w[c][3]·N[t][c]
//   H[t][c] += G[t][c] + silu(C[t][c])        (FP32, in place)
//   state[r][c] = N[t_last − 8 + r][c]        after the last token; zero
//              rows (before the sequence start) contribute 0.
//
// Grid: ceil(channels / 256) threadgroups of 256 threads.
// ----------------------------------------------------------------------------
[[kernel]]
void qwen4_ple_conv_add(
    device const half*   N       [[buffer(0)]],   // [T * channels] FP16
    device const half*   G       [[buffer(1)]],   // [T * channels] FP16
    device const bfloat* w       [[buffer(2)]],   // [channels * 4] BF16 (c*4 + j)
    device float*        H       [[buffer(3)]],   // [T * channels] FP32 in/out
    device float*        C       [[buffer(4)]],   // [T * channels] FP32 out
    device float*        state   [[buffer(5)]],   // [9 * channels] FP32 in/out
    constant uint& channels      [[buffer(6)]],
    constant uint& tokens        [[buffer(7)]],
    uint c               [[thread_position_in_grid]]
) {
    if (c >= channels) { return; }

    // u_r = N[t − 9 + r] for r = 0..8 seen at the first token of the call
    // (u_0 the oldest, u_8 the most recent).
    float u0 = state[c];
    float u1 = state[channels + c];
    float u2 = state[2 * channels + c];
    float u3 = state[3 * channels + c];
    float u4 = state[4 * channels + c];
    float u5 = state[5 * channels + c];
    float u6 = state[6 * channels + c];
    float u7 = state[7 * channels + c];
    float u8 = state[8 * channels + c];

    const device bfloat* wc = w + size_t(c) * 4;
    const float w0 = float(wc[0]);
    const float w1 = float(wc[1]);
    const float w2 = float(wc[2]);
    const float w3 = float(wc[3]);

    for (uint t = 0; t < tokens; t++) {
        const size_t base = size_t(t) * channels + c;
        const float cur = float(N[base]);
        // Taps: N[t−9] = u0, N[t−6] = u3, N[t−3] = u6, N[t] = cur.
        const float acc = fma(w0, u0, fma(w1, u3, fma(w2, u6, w3 * cur)));
        C[base] = acc;
        const float g = float(G[base]);
        H[base] += g + qwen4_ple_silu(acc);
        u0 = u1; u1 = u2; u2 = u3; u3 = u4;
        u4 = u5; u5 = u6; u6 = u7; u7 = u8; u8 = cur;
    }

    state[c] = u0;
    state[channels + c] = u1;
    state[2 * channels + c] = u2;
    state[3 * channels + c] = u3;
    state[4 * channels + c] = u4;
    state[5 * channels + c] = u5;
    state[6 * channels + c] = u6;
    state[7 * channels + c] = u7;
    state[8 * channels + c] = u8;
}