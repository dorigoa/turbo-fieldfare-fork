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

// ============================================================================
// Exact top-512 block selection (S17 step 3), in two kernels.
//
//   qwen4_indexer_select: grid = slices × queries. One threadgroup (128
//   threads, one key dimension per thread) per (query, slice) streams the
//   slice's blocks n < nc(p), computes
//       score_n = Σ_h relu(q_idx_h · kb_n) / sqrt(128)      (FP32)
//   and keeps the slice's best 512 in threadgroup memory: a threshold
//   (the worst kept candidate, cs[511]) plus a candidate buffer of capacity
//   1024, compacted with a bitonic sort when it fills. The first 1024
//   accepted blocks fill the buffer unconditionally; after that a block is
//   accepted only if it beats the threshold in the TOTAL order
//   (score descending, id ascending — the S17 card's tie rule), which keeps
//   the selection exact: every block the threshold rejects is worse than
//   the final 512th, so the slice's best 512 always survive. The output is
//   the slice's top min(512, blocks) in total order.
//
//   qwen4_indexer_merge: one threadgroup (128 threads) per query. The
//   threadgroup keeps a running top 512 R, best first (512 sentinels at
//   the start), and folds in each non-empty slice list L (best first, as
//   select writes it) in parallel: R[i] ← better(R[i], L[511 − i]) is
//   exactly the top 512 of R ∪ L as a bitonic sequence (Batcher's
//   half-cleaner; ids are unique, so the total order is strict), and a
//   9-stage bitonic merge puts it back in best-first order. It writes
//   blockIds[q][0..512) (Int32, total order) plus the dense flag:
//   nc ≤ 512 → dense = 1 and the ids are 0..nc−1 (every block,
//   S = {0..p}); otherwise dense = 0.
//
//   Before 2026-12-12 thread 0 ran an exact 512-reservoir alone, scanning
//   all 512 slots for the worst at every candidate: 307 ms per layer for a
//   decode at 31K positions and 1.3 s at 130K (M4 Max), which was nearly
//   all of the long-context decode time. The fold gives the same 512 ids
//   in the same order.
//
// Exactness: the per-slice top 512 contains every block of the slice that
// is in the global top 512 (a rejected block is worse than the slice's
// 512th, hence worse than the global 512th), and each fold keeps the best
// 512 of R ∪ L. Ties are resolved by the lowest id in both kernels,
// matching the CPU reference `Qwen4IndexerRef.selectTopBlocks`.
// ============================================================================

constant constexpr uint kQwen4IndexerSelectThreads = 128;
constant constexpr uint kQwen4IndexerCandCap  = 1024;   // candidate buffer
constant constexpr uint kQwen4IndexerTopK     = 512;    // blocks per query

// The total order: a precedes b when a's score is higher, or the scores
// are equal and a's block id is lower (ties: lowest index, S17 card).
static inline bool qwen4_indexer_better(float sa, uint ia,
                                        float sb, uint ib) {
    return sa > sb || (sa == sb && ia < ib);
}

// Bitonic sort of (score, id) pairs, best first under the total order.
// n is a power of two; every thread of the 128-thread threadgroup calls
// it (the barriers are inside).
static inline void qwen4_indexer_bitonic(threadgroup float* s,
                                         threadgroup uint* i,
                                         uint n, uint tid) {
    for (uint k = 2u; k <= n; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint idx = tid; idx < n;
                 idx += kQwen4IndexerSelectThreads) {
                const uint l = idx ^ j;
                if (l > idx) {
                    const bool ascending = ((idx & k) == 0u);
                    const bool swap = ascending
                        ? qwen4_indexer_better(s[l], i[l], s[idx], i[idx])
                        : qwen4_indexer_better(s[idx], i[idx], s[l], i[l]);
                    if (swap) {
                        const float ts = s[idx]; s[idx] = s[l]; s[l] = ts;
                        const uint ti = i[idx]; i[idx] = i[l]; i[l] = ti;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Bitonic merge of a bitonic sequence of (score, id) pairs into best-first
// order: the half-cleaners at distances n/2, n/4, …, 1, each moving the
// better of a pair to the lower index. n is a power of two; every thread of
// the 128-thread threadgroup calls it (the barriers are inside).
static inline void qwen4_indexer_bitonic_merge(threadgroup float* s,
                                               threadgroup uint* i,
                                               uint n, uint tid) {
    for (uint j = n >> 1; j > 0; j >>= 1) {
        for (uint idx = tid; idx < n; idx += kQwen4IndexerSelectThreads) {
            const uint l = idx ^ j;
            if (l > idx && qwen4_indexer_better(s[l], i[l], s[idx], i[idx])) {
                const float ts = s[idx]; s[idx] = s[l]; s[l] = ts;
                const uint ti = i[idx]; i[idx] = i[l]; i[l] = ti;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// Select: per (query, slice) the best 512 blocks under the total order.
// `qIdx` [T][4*128] FP32 (the prepare output), `blockKeys` [maxBlocks][128]
// FP16, `positions` [T] UInt32. Candidates out: `candScore` / `candId`
// [T][slices][512], `candCount` [T][slices] (≤ 512; 0 for a dense query or
// an empty slice).
// ----------------------------------------------------------------------------
[[kernel]]
void qwen4_indexer_select(
    device const float* qIdx       [[buffer(0)]],
    device const half*  blockKeys  [[buffer(1)]],
    device const uint*  positions  [[buffer(2)]],
    device float*       candScore  [[buffer(3)]],
    device uint*        candId     [[buffer(4)]],
    device uint*        candCount  [[buffer(5)]],
    constant uint&      slices     [[buffer(6)]],
    constant uint&      blocksPerSlice [[buffer(7)]],
    uint2 tgid  [[threadgroup_position_in_grid]],   // x = slice, y = query
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    threadgroup float qRow[4 * 128];
    threadgroup float red[4 * 4];          // [head][warp] partial sums
    threadgroup float cs[kQwen4IndexerCandCap];
    threadgroup uint  ci[kQwen4IndexerCandCap];
    threadgroup uint  cnt;
    threadgroup bool  compacted;           // the kept region is sorted

    const uint tid = tid2.x;               // 128 threads, one per dimension
    const uint query = tgid.y;
    const uint slice = tgid.x;
    const uint p = positions[query];
    const uint nc = (p + 1u) / 4u;

    if (tid == 0) {
        cnt = 0;
        compacted = false;
    }

    // The dense rule (nc ≤ 512) and the empty slices write no candidates;
    // the merge kernel handles the dense case from the position alone.
    const uint nStart = slice * blocksPerSlice;
    if (nc <= kQwen4IndexerTopK || nStart >= nc) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            candCount[size_t(query) * slices + slice] = 0;
        }
        return;
    }

    // Stage the query row: 512 FP32 values, 4 values per thread.
    for (uint i = tid; i < 512u; i += kQwen4IndexerSelectThreads) {
        qRow[i] = qIdx[size_t(query) * 512u + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nEnd = min(nStart + blocksPerSlice, nc);
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    for (uint n = nStart; n < nEnd; n++) {
        device const half* kb = blockKeys + size_t(n) * 128u;
        // The four per-head partial products, one dimension per thread.
        float part[4];
        for (uint h = 0; h < 4u; h++) {
            part[h] = qRow[h * 128u + tid] * float(kb[tid]);
        }
        // Per-head reduction: simd tree, then the 4 warp partials.
        for (uint h = 0; h < 4u; h++) {
            const float v = simd_sum(part[h]);
            if (lane == 0u) {
                red[h * 4u + warp] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float score = 0.0f;
            for (uint h = 0; h < 4u; h++) {
                const float s = red[h * 4u + 0] + red[h * 4u + 1]
                              + red[h * 4u + 2] + red[h * 4u + 3];
                score += max(s, 0.0f);
            }
            score = score / sqrt(128.0f);

            // Filling (before the first compaction): accept unconditionally.
            // After that the kept region cs[0..512) is sorted best first and
            // cs[511] is the threshold: accept only a block that beats it
            // under the total order. A rejected block is worse than every
            // kept candidate at every later step (the kept 512th only
            // improves), so it can never re-enter the final top 512.
            bool accept = true;
            if (compacted) {
                accept = qwen4_indexer_better(score, n, cs[511], ci[511]);
            }
            if (accept) {
                cs[cnt] = score;
                ci[cnt] = n;
                cnt++;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compact when the buffer fills: sort all 1024, keep the best 512.
        if (cnt == kQwen4IndexerCandCap) {
            qwen4_indexer_bitonic(cs, ci, kQwen4IndexerCandCap, tid);
            if (tid == 0) {
                cnt = kQwen4IndexerTopK;
                compacted = true;
            }
        }
    }

    // Final: pad the buffer with sentinels, sort, write the top min(512, cnt).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint i = cnt; i < kQwen4IndexerCandCap; i++) {
            cs[i] = -1e30f;
            ci[i] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qwen4_indexer_bitonic(cs, ci, kQwen4IndexerCandCap, tid);

    const uint outCount = min(cnt, kQwen4IndexerTopK);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const size_t base = (size_t(query) * slices + slice) * 512u;
        candCount[size_t(query) * slices + slice] = outCount;
        for (uint i = 0; i < outCount; i++) {
            candScore[base + i] = cs[i];
            candId[base + i] = ci[i];
        }
    }
}

// ----------------------------------------------------------------------------
// Merge: per query, the global top 512 of the slices' candidates.
// `blockIds` [T][512] Int32 (total order, best first), `dense` [T] UInt32
// (1 when nc ≤ 512). The whole threadgroup keeps a running top 512 `R`,
// best first, and folds in one slice list at a time (see the header).
// ----------------------------------------------------------------------------
[[kernel]]
void qwen4_indexer_merge(
    device const float* candScore  [[buffer(0)]],
    device const uint*  candId     [[buffer(1)]],
    device const uint*  candCount  [[buffer(2)]],
    device const uint*  positions  [[buffer(3)]],
    device int*         blockIds   [[buffer(4)]],
    device uint*        dense      [[buffer(5)]],
    constant uint&      slices     [[buffer(6)]],
    uint2 tgid  [[threadgroup_position_in_grid]],   // x = query
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    threadgroup float ms[512];   // R: the running top 512, best first
    threadgroup uint  mi[512];
    threadgroup float bs[512];   // the next slice list, reversed
    threadgroup uint  bi[512];

    const uint tid = tid2.x;
    const uint query = tgid.x;
    const uint p = positions[query];
    const uint nc = (p + 1u) / 4u;

    if (nc <= kQwen4IndexerTopK) {
        // Dense: every block is selected, S = {0..p}.
        if (tid == 0) { dense[query] = 1; }
        for (uint i = tid; i < 512u; i += kQwen4IndexerSelectThreads) {
            blockIds[query * 512u + i] = (i < nc) ? int(i) : 0;
        }
        return;
    }

    // R starts as 512 sentinels, worse than every real candidate (real
    // scores are sums of ReLUs, so ≥ 0).
    for (uint i = tid; i < 512u; i += kQwen4IndexerSelectThreads) {
        ms[i] = -1e30f;
        mi[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0; s < slices; s++) {
        // Every thread reads the same count, so the branch and the
        // barriers below stay uniform across the threadgroup.
        const uint c = candCount[query * slices + s];
        if (c == 0u) {
            continue;
        }
        const size_t cBase = (size_t(query) * slices + s) * 512u;
        // The slice list (best first, `c` entries) loaded reversed and
        // padded with sentinels: bs[i] = list[511 − i].
        for (uint i = tid; i < 512u; i += kQwen4IndexerSelectThreads) {
            const uint src = 511u - i;
            if (src < c) {
                bs[i] = candScore[cBase + src];
                bi[i] = candId[cBase + src];
            } else {
                bs[i] = -1e30f;
                bi[i] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Half-cleaner: the better of R[i] and list[511 − i]. The result
        // holds exactly the top 512 of R ∪ list, as a bitonic sequence.
        for (uint i = tid; i < 512u; i += kQwen4IndexerSelectThreads) {
            if (qwen4_indexer_better(bs[i], bi[i], ms[i], mi[i])) {
                ms[i] = bs[i];
                mi[i] = bi[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Bitonic merge back into best-first order.
        qwen4_indexer_bitonic_merge(ms, mi, 512u, tid);
    }

    if (tid == 0) { dense[query] = 0; }
    for (uint i = tid; i < 512u; i += kQwen4IndexerSelectThreads) {
        blockIds[query * 512u + i] = int(mi[i]);
    }
}
