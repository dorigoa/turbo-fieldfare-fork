#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen4 QSA indexer kernels (plan section S17, 3.5 "Indexer QSA").
//
// The indexer of one attention layer, per token p:
//
//   u      = W_idx · x                                (640 = 4×128 + 128)
//   q_idx  = u[0:512] → 4 heads of 128, each RMSNorm(q; q_layernorm) then
//            precise RoPE64 at position p, kept in FP32
//   kraw[p] = u[512:640]                              (128), queued FP32
//   when p ≡ 3 (mod 4) the block n = (p − 3)/4 is complete:
//   kb_n   = RoPE64(RMSNorm(mean_FP32(kraw[4n..4n+3]); k_layernorm), 4n),
//            written in FP16 to the block-key buffer
//
// The raw-key queue [4][128] FP32 is carried across calls in a device
// buffer (D6: one queue per attention layer); slot p mod 4 holds the raw
// key of position p, so at a block boundary (p ≡ 3 mod 4) the four slots
// are exactly the four keys of that block, oldest first.
//
// The RoPE sine/cosine come from the qwen4_rope helper (S15): angle =
// float(position) * inv_freq[i] in FP32, precise::sin / precise::cos, so
// the indexer rotations match the S15 contract up to position 2^20 − 1.
// The norm weights are the plain stored weights (already shifted, S1) and
// eps is 1e-6 (C4 `rmsNormEps`).
//
// Geometry is fixed for Qwen4 (3.2): 4 indexer heads of 128, block size 4.
//
// Dispatch: ONE threadgroup of 128 threads (one dimension per thread)
// processes ALL tokens of the call sequentially. The raw-key queue creates
// a chain dependency between consecutive tokens that a per-token grid
// would not order; T is small per call (decode 1, prefill a chunk), the
// per-token work is a few 128-wide reductions, and the single-threadgroup
// shape makes the queue correct by construction.
// ============================================================================

constant constexpr uint kQwen4IndexerHeads  = 4;
constant constexpr uint kQwen4IndexerDim    = 128;
constant constexpr uint kQwen4IndexerBlock  = 4;
constant constexpr uint kQwen4IndexerRowDim = 640;   // 4×128 query + 128 key

[[kernel]]
void qwen4_indexer_prepare(
    device const half*  u               [[buffer(0)]],   // [T][640] FP16
    device const uint*  positions       [[buffer(1)]],   // [T] UInt32
    device const float* invFreq         [[buffer(2)]],   // [32] FP32
    device const float* qWeight         [[buffer(3)]],   // [128] FP32
    device const float* kWeight         [[buffer(4)]],   // [128] FP32
    device float*       qIdx            [[buffer(5)]],   // [T][4][128] FP32 out
    device float*       queue           [[buffer(6)]],   // [4][128] FP32 in place
    device half*        blockKeys       [[buffer(7)]],   // [maxBlocks][128] FP16 out
    constant uint&      tokens          [[buffer(8)]],
    constant float&     eps             [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]]          // 0..127, one dimension
) {
    threadgroup float warpPart[4];        // the 4 warp partial sums of a head
    threadgroup float mean[kQwen4IndexerDim];

    // Sum of squares of the 128 FP32 values one per-thread element holds
    // (each thread owns dimension `tid`): simd tree + 4 warp partials,
    // broadcast to every thread through shared memory.
    auto reduceSquares = [&](float v) -> float {
        float acc = v * v;
        acc = simd_sum(acc);
        if ((tid & 31u) == 0u) {
            warpPart[tid >> 5u] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = warpPart[0] + warpPart[1] + warpPart[2] + warpPart[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return total;
    };

    for (uint t = 0; t < tokens; t++) {
        const uint p = positions[t];
        device const half* row = u + size_t(t) * kQwen4IndexerRowDim;

        // The four query heads: RMSNorm then precise RoPE64 at position p,
        // written in FP32. The pairs are (i, i + 32) for i in 0..31, so
        // the thread with tid = i (< 32) computes both halves of its pair
        // from the same FP32 angle and writes both: no partner value
        // crosses threads and no element is written twice. Dimensions
        // 64..127 (tid >= 64) pass through unrotated, written by their own
        // thread; dimensions 32..63 belong exclusively to the pair threads.
        for (uint h = 0; h < kQwen4IndexerHeads; h++) {
            device const half* head = row + h * kQwen4IndexerDim;
            const float v = float(head[tid]);
            const float inv = rsqrt(reduceSquares(v) / float(kQwen4IndexerDim) + eps);
            const size_t outBase =
                (size_t(t) * kQwen4IndexerHeads + h) * kQwen4IndexerDim;
            if (tid < 32u) {
                // Lower half of pair (tid, tid + 32): write both halves.
                const float normed = v * inv * qWeight[tid];
                const float pn = float(head[tid + 32u]) * inv * qWeight[tid + 32u];
                float s, c;
                qwen4_rope_cossin(p, invFreq, tid, s, c);
                qIdx[outBase + tid]       = normed * c - pn * s;
                qIdx[outBase + tid + 32u] = pn * c + normed * s;
            } else {
                // Dimensions 32..63 were written by the pair threads above;
                // dimensions 64..127 pass through unrotated.
                if (tid >= 64u) {
                    qIdx[outBase + tid] = v * inv * qWeight[tid];
                }
            }
        }

        // The raw key enters the queue at slot p mod 4 (FP32).
        const float kraw = float(row[kQwen4IndexerHeads * kQwen4IndexerDim + tid]);
        queue[(p % kQwen4IndexerBlock) * kQwen4IndexerDim + tid] = kraw;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // A completed block (p ≡ 3 mod 4): FP32 mean of the four queued
        // raw keys, k_layernorm RMSNorm, precise RoPE64 at position 4n,
        // written in FP16 at block (blockKeysOffset + n).
        if ((p % kQwen4IndexerBlock) == kQwen4IndexerBlock - 1u) {
            float m = 0.0f;
            for (uint j = 0; j < kQwen4IndexerBlock; j++) {
                m += queue[j * kQwen4IndexerDim + tid] * 0.25f;
            }
            mean[tid] = m;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc = m * m;
            acc = simd_sum(acc);
            if ((tid & 31u) == 0u) {
                warpPart[tid >> 5u] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float total = warpPart[0] + warpPart[1] + warpPart[2] + warpPart[3];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv = rsqrt(total / float(kQwen4IndexerDim) + eps);
            const float normed = m * inv * kWeight[tid];
            // The ABSOLUTE block index: the buffer covers the whole
            // sequence (D6: block keys [block][128]), so a call that
            // continues the sequence writes where the index says.
            const uint n = (p - (kQwen4IndexerBlock - 1u)) / kQwen4IndexerBlock;
            const size_t outBase = size_t(n) * kQwen4IndexerDim;
            // Same pair layout as the query rows: the thread with
            // tid = i (< 32) writes both halves of the pair (i, i + 32);
            // dimensions 64..127 pass through unrotated.
            if (tid < 32u) {
                const float pn = mean[tid + 32u] * inv * kWeight[tid + 32u];
                float s, c;
                qwen4_rope_cossin(n * kQwen4IndexerBlock, invFreq, tid, s, c);
                blockKeys[outBase + tid]       = half(normed * c - pn * s);
                blockKeys[outBase + tid + 32u] = half(pn * c + normed * s);
            } else if (tid >= 64u) {
                blockKeys[outBase + tid] = half(normed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}