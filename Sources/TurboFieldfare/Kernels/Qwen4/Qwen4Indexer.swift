import Foundation
import Metal

/// Swift wrapper for the Qwen4 QSA indexer kernels in `qwen4_indexer.metal`
/// (plan S17, 3.5 "Indexer QSA").
///
/// The indexer of one attention layer turns the FP16 projection `u`
/// (`[T][640]` = 4 query heads of 128 + one raw key of 128 per token) into:
///
///   q_idx  `[T][4][128]` FP32: per head RMSNorm(u; q_layernorm) then
///          precise RoPE64 at the token position (S15 contract);
///   the raw-key queue `[4][128]` FP32, carried across calls in place
///          (slot `p mod 4`);
///   at every `p ≡ 3 (mod 4)` the FP16 block key of block `(p − 3)/4`:
///          FP32 mean of the four queued raw keys, RMSNorm(k_layernorm),
///          precise RoPE64 at position `4n`.
///
/// The exact top-512 block selection (`qwen4_indexer_select` +
/// `qwen4_indexer_merge`) is appended to this wrapper in the same section.
///
/// Qwen3.6 has no indexer, so there is no kernel to reuse here (2.3); the
/// RoPE rotations go through the S15 `qwen4_rope_cossin` Metal helper.
final class Qwen4Indexer {

    /// The QSA geometry (3.2 / C4), fixed for Qwen4.
    static let heads = 4
    static let headDim = 128
    static let compressRatio = 4
    static let budget = 2048
    /// The budget in blocks: `budget / compressRatio`.
    static let topK = budget / compressRatio   // 512
    /// The RMSNorm epsilon (C4 `rmsNormEps`).
    static let eps: Float = 1e-6

    private let psoPrepare: MTLComputePipelineState
    private let psoSelect: MTLComputePipelineState
    private let psoMerge: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoPrepare = try context.pipeline("qwen4_indexer_prepare")
        self.psoSelect = try context.pipeline("qwen4_indexer_select")
        self.psoMerge = try context.pipeline("qwen4_indexer_merge")
    }

    /// `qwen4_indexer_prepare`: from the FP16 `u [T][640]` to the FP32
    /// `qIdx [T][4][128]`, the in-place FP32 raw-key `queue [4][128]`
    /// (zero at the start of a sequence, carried across calls) and the
    /// FP16 block keys of the blocks this call completes.
    ///
    /// `positions` is a `UInt32 [T]` buffer with the absolute position of
    /// each token. The block keys are written at their ABSOLUTE block
    /// index `n = (p − 3)/4` in `blockKeys` (`[maxBlocks][128]`, the whole
    /// sequence), so a call that continues the sequence needs no offset.
    /// `qWeight` / `kWeight` the FP32 `[128]` norm weights (plain stored
    /// weights), `invFreq` the FP32 `[32]` table (`Qwen4RopeRef.invFreq()`).
    ///
    /// One threadgroup of 128 threads processes the tokens sequentially,
    /// so the queue dependency between consecutive tokens is honoured
    /// inside the kernel.
    func encodePrepare(commandBuffer: MTLCommandBuffer,
                       u: MTLBuffer, uOffset: Int = 0,
                       positions: MTLBuffer, positionsOffset: Int = 0,
                       invFreq: MTLBuffer, invFreqOffset: Int = 0,
                       qWeight: MTLBuffer, qWeightOffset: Int = 0,
                       kWeight: MTLBuffer, kWeightOffset: Int = 0,
                       qIdx: MTLBuffer, qIdxOffset: Int = 0,
                       queue: MTLBuffer, queueOffset: Int = 0,
                       blockKeys: MTLBuffer, blockKeysOffset: Int = 0,
                       tokens: Int) {
        guard tokens > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoPrepare)
        enc.setBuffer(u,          offset: uOffset,          index: 0)
        enc.setBuffer(positions,  offset: positionsOffset,  index: 1)
        enc.setBuffer(invFreq,    offset: invFreqOffset,    index: 2)
        enc.setBuffer(qWeight,    offset: qWeightOffset,    index: 3)
        enc.setBuffer(kWeight,    offset: kWeightOffset,    index: 4)
        enc.setBuffer(qIdx,       offset: qIdxOffset,       index: 5)
        enc.setBuffer(queue,      offset: queueOffset,      index: 6)
        enc.setBuffer(blockKeys,  offset: blockKeysOffset,  index: 7)
        var tk = UInt32(tokens)
        enc.setBytes(&tk, length: MemoryLayout<UInt32>.size, index: 8)
        var epsVar = Self.eps
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size, index: 9)
        // One threadgroup of 128 threads (one dimension per thread) runs
        // the whole call sequentially: the queue is a chain across tokens.
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128,
                                                                height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Candidate buffer geometry: per (query, slice) the kernel keeps at
    /// most `Self.topK` candidates.
    static let candidateStride = topK   // 512

    /// `qwen4_indexer_select`: the exact top-512 of each (query, slice)
    /// block range.
    ///
    /// Grid: `numSlices × queries` threadgroups of 128 threads. Query `t`
    /// at position `positions[t]` sees `nc = (p + 1) / 4` blocks; slice `s`
    /// covers blocks `[s·blocksPerSlice, min((s+1)·blocksPerSlice, nc))`.
    /// A query with `nc ≤ 512` (dense rule) and empty slices write count 0;
    /// `qwen4_indexer_merge` handles the dense case from the position.
    ///
    /// `qIdx` the FP32 `[T][4][128]` prepare output, `blockKeys` the FP16
    /// `[maxBlocks][128]` keys, `positions` the `UInt32 [T]` buffer.
    /// Candidates out: `candScore` / `candId` FP32/`UInt32`
    /// `[T][numSlices][512]`, `candCount` `UInt32 [T][numSlices]`.
    ///
    /// `blocksPerSlice · numSlices` must cover the largest `nc` of the
    /// call (decode: 1 query, many slices; prefill: T queries, 1 slice).
    func encodeSelect(commandBuffer: MTLCommandBuffer,
                      qIdx: MTLBuffer, qIdxOffset: Int = 0,
                      blockKeys: MTLBuffer, blockKeysOffset: Int = 0,
                      positions: MTLBuffer, positionsOffset: Int = 0,
                      candScore: MTLBuffer, candScoreOffset: Int = 0,
                      candId: MTLBuffer, candIdOffset: Int = 0,
                      candCount: MTLBuffer, candCountOffset: Int = 0,
                      queries: Int,
                      numSlices: Int,
                      blocksPerSlice: Int) {
        guard queries > 0, numSlices > 0, blocksPerSlice > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoSelect)
        enc.setBuffer(qIdx,       offset: qIdxOffset,       index: 0)
        enc.setBuffer(blockKeys,  offset: blockKeysOffset,  index: 1)
        enc.setBuffer(positions,  offset: positionsOffset,  index: 2)
        enc.setBuffer(candScore,  offset: candScoreOffset,  index: 3)
        enc.setBuffer(candId,     offset: candIdOffset,     index: 4)
        enc.setBuffer(candCount,  offset: candCountOffset,  index: 5)
        var ns = UInt32(numSlices)
        var bps = UInt32(blocksPerSlice)
        enc.setBytes(&ns,  length: MemoryLayout<UInt32>.size, index: 6)
        enc.setBytes(&bps, length: MemoryLayout<UInt32>.size, index: 7)
        // Grid: x = slice, y = query; 128 threads (one key dimension each).
        enc.dispatchThreadgroups(MTLSize(width: numSlices, height: queries,
                                         depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128,
                                                                height: 1,
                                                                depth: 1))
        enc.endEncoding()
    }

    /// `qwen4_indexer_merge`: the global top-512 per query.
    ///
    /// One threadgroup of 128 threads per query, folding the slice lists
    /// into a running top 512 in parallel (bitonic half-cleaner + merge,
    /// see `qwen4_indexer.metal`). Writes `blockIds` the
    /// `Int32 [T][512]` selection in total order (score descending, ties by
    /// lowest block id) and `dense` the `UInt32 [T]` flag: 1 when
    /// `nc ≤ 512` — in that case `blockIds` holds `0 .. nc−1` (every
    /// block, `S = {0..p}`) and the sparse selection does not apply.
    func encodeMerge(commandBuffer: MTLCommandBuffer,
                     candScore: MTLBuffer, candScoreOffset: Int = 0,
                     candId: MTLBuffer, candIdOffset: Int = 0,
                     candCount: MTLBuffer, candCountOffset: Int = 0,
                     positions: MTLBuffer, positionsOffset: Int = 0,
                     blockIds: MTLBuffer, blockIdsOffset: Int = 0,
                     dense: MTLBuffer, denseOffset: Int = 0,
                     queries: Int,
                     numSlices: Int) {
        guard queries > 0, numSlices > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoMerge)
        enc.setBuffer(candScore,  offset: candScoreOffset,  index: 0)
        enc.setBuffer(candId,     offset: candIdOffset,     index: 1)
        enc.setBuffer(candCount,  offset: candCountOffset,  index: 2)
        enc.setBuffer(positions,  offset: positionsOffset,  index: 3)
        enc.setBuffer(blockIds,   offset: blockIdsOffset,   index: 4)
        enc.setBuffer(dense,      offset: denseOffset,      index: 5)
        var ns = UInt32(numSlices)
        enc.setBytes(&ns, length: MemoryLayout<UInt32>.size, index: 6)
        // Grid: x = query; 128 threads fold the slice lists together.
        enc.dispatchThreadgroups(MTLSize(width: queries, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128,
                                                                height: 1,
                                                                depth: 1))
        enc.endEncoding()
    }
}