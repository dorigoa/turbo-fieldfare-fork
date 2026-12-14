#include <metal_stdlib>
using namespace metal;

// Qwen4 sparse attention kernel (plan S18, 3.5 "Layer di attention con
// QSA"). Owned by plan section S18.
//
// One query attends the position set S the indexer selected: the tokens of
// its 512 chosen blocks (`qwen4_indexer_merge` output, `blockIds`) plus the
// incomplete tail `{4·nc .. p}` with `nc = (p + 1) / 4`. The dense flag
// (also the merge output) marks `nc ≤ 512`: then S = {0 .. p} and the merge
// already wrote every block `0 .. nc−1` in `blockIds`, so the kernel counts
// the blocks from `p` instead of reading all 512 slots.
//
// Geometry (3.2 / C4), passed as parameters: 16 query heads of 256 dims over
// 2 KV heads (GQA ratio 8 — query head h reads KV head h / 8), score scale
// 1/16, FP32 softmax with the online max/rescale recurrence. The K/V buffers
// are the D6 cache `[position][2][256]` with `posStride` / `headStride`
// parameters.
//
// Dispatch, same shape as Qwen3.6's `qwen_attention_grouped` (that kernel
// cannot be reused: it walks the contiguous causal range [0, kvStart + t],
// not an arbitrary position set, and 2.3 forbids modifying it):
//
//   - one threadgroup per (KV head, chunk, query token); SIMD group g serves
//     query head kvHead * 8 + g, so the 8 query heads of a GQA group share
//     every K/V row the threadgroup reads;
//   - lane l owns the half4 columns l and l + 32 of the 256-wide head: one
//     row is one coalesced load per column block, the per-position dot is a
//     single simd_sum — no threadgroup barrier anywhere in the loop;
//   - prefill (queryTokens = T, numChunks = 1): chunk 0 walks every block
//     and the tail, and writes the normalized output directly;
//   - decode (queryTokens = 1, numChunks > 1): chunk c walks blocks
//     [c·blocksPerChunk, min((c+1)·blocksPerChunk, B)) and the LAST chunk
//     also walks the tail; each chunk writes its un-normalized online
//     softmax state and Qwen3.6's `qwen_attention_combine` merges the
//     chunks (its signature fits: m/d [rows][chunks] FP32, o
//     [rows][chunks][headDim] FP32, out [rows][headDim] FP16).
//
// An empty chunk leaves (m, d, acc) = (-1e30, 0, 0); the combine weighs it
// by exp(-1e30 - mGlobal) = 0.

constant constexpr uint kQwen4AttnMaxVecs = 2;   // half4 columns per lane: headDim / 128

[[kernel, max_total_threads_per_threadgroup(256)]]
void qwen4_attention_sparse(
    device const half*  q          [[buffer(0)]],   // [T][queryHeads*headDim]
    device const half*  kvK        [[buffer(1)]],   // cache [position][kvHeads*headDim]
    device const half*  kvV        [[buffer(2)]],
    device       half*  out        [[buffer(3)]],   // [T][queryHeads*headDim] (numChunks == 1)
    device       float* mOut       [[buffer(4)]],   // [T*queryHeads][numChunks] (numChunks > 1)
    device       float* dOut       [[buffer(5)]],
    device       float* oOut       [[buffer(6)]],   // [T*queryHeads][numChunks][headDim]
    device const uint*  positions  [[buffer(7)]],   // [T] absolute position p of each query
    device const uint*  denseFlag  [[buffer(8)]],   // [T] 1 when nc ≤ 512 (dense causal)
    device const int*   blockIds   [[buffer(9)]],   // [T][512] selected blocks (merge output)
    constant     uint&  queryHeads [[buffer(10)]],
    constant     uint&  kvHeads    [[buffer(11)]],
    constant     uint&  headDim    [[buffer(12)]],
    constant     uint&  queryTokens [[buffer(13)]],
    constant     float& scale      [[buffer(14)]],
    constant     uint&  numChunks  [[buffer(15)]],
    constant     uint&  blocksPerChunk [[buffer(16)]],
    constant     uint&  posStride  [[buffer(17)]],  // elements between cached positions
    constant     uint&  headStride [[buffer(18)]],  // elements between KV heads
    uint3 tg   [[threadgroup_position_in_grid]],    // (kvHead, chunk, token)
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint kvh = tg.x, chunk = tg.y, t = tg.z;
    const uint qPerKV = queryHeads / kvHeads;
    // No threadgroup barriers below, so idle SIMD groups may leave early.
    if (kvh >= kvHeads || t >= queryTokens || sg >= qPerKV) return;
    const uint h = kvh * qPerKV + sg;
    const uint vecs = headDim / 128u;

    const uint p = positions[t];
    const uint nc = (p + 1u) / 4u;
    // Dense: every block 0..nc−1 is selected (the merge wrote them); sparse:
    // the merge's 512 best blocks.
    const uint totalBlocks = (denseFlag[t] != 0u) ? nc : 512u;
    const uint bStart = chunk * blocksPerChunk;
    const uint bEnd = min(bStart + blocksPerChunk, totalBlocks);
    // The incomplete tail {4·nc .. p} belongs to the last chunk. Empty when
    // p ≡ 3 (mod 4) (4·nc = p + 1).
    const uint tailStart = nc * 4u;
    const bool hasTail = (tailStart <= p) && (chunk == numChunks - 1u);

    device const half4* qrow =
        (device const half4*)(q + ((size_t)t * queryHeads + h) * (size_t)headDim);
    float4 qv[kQwen4AttnMaxVecs];
    float4 acc[kQwen4AttnMaxVecs];
    for (uint j = 0u; j < kQwen4AttnMaxVecs; ++j) {
        qv[j] = j < vecs ? float4(qrow[lane + 32u * j]) : float4(0.f);
        acc[j] = float4(0.f);
    }

    float m = -1e30f;
    float d = 0.f;
    const size_t headOffset = (size_t)kvh * (size_t)headStride;

    // One selected position: score, online softmax update, value accumulation.
    auto attend = [&](uint pos) {
        const size_t base = (size_t)pos * (size_t)posStride + headOffset;
        device const half4* krow = (device const half4*)(kvK + base);
        device const half4* vrow = (device const half4*)(kvV + base);
        float part = 0.f;
        for (uint j = 0u; j < kQwen4AttnMaxVecs; ++j) {
            if (j < vecs) part += dot(qv[j], float4(krow[lane + 32u * j]));
        }
        const float s = simd_sum(part) * scale;
        const float mNew = max(m, s);
        const float alpha = exp(m - mNew);
        const float e = exp(s - mNew);
        d = d * alpha + e;
        for (uint j = 0u; j < kQwen4AttnMaxVecs; ++j) {
            if (j < vecs) acc[j] = acc[j] * alpha + e * float4(vrow[lane + 32u * j]);
        }
        m = mNew;
    };

    for (uint b = bStart; b < bEnd; ++b) {
        const uint n = (uint)blockIds[(size_t)t * 512u + b];
        // A complete block: its four positions 4n .. 4n+3, all ≤ p.
        attend(n * 4u);
        attend(n * 4u + 1u);
        attend(n * 4u + 2u);
        attend(n * 4u + 3u);
    }
    if (hasTail) {
        for (uint pos = tailStart; pos <= p; ++pos) {
            attend(pos);
        }
    }

    if (numChunks == 1u) {
        device half4* orow =
            (device half4*)(out + ((size_t)t * queryHeads + h) * (size_t)headDim);
        const float inv = 1.f / d;
        for (uint j = 0u; j < kQwen4AttnMaxVecs; ++j) {
            if (j < vecs) orow[lane + 32u * j] = half4(acc[j] * inv);
        }
        return;
    }
    const size_t pi = ((size_t)t * queryHeads + h) * (size_t)numChunks + chunk;
    if (lane == 0u) { mOut[pi] = m; dOut[pi] = d; }
    device float4* orow = (device float4*)(oOut + pi * (size_t)headDim);
    for (uint j = 0u; j < kQwen4AttnMaxVecs; ++j) {
        if (j < vecs) orow[lane + 32u * j] = acc[j];
    }
}