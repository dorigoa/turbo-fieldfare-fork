import Foundation
import Metal

/// Swift wrapper for the Qwen4 sparse attention kernel in
/// `qwen4_attention.metal` (plan S18, 3.5 "Layer di attention con QSA").
///
/// One query attends the position set the indexer selected (S17): its 512
/// chosen blocks (`blockIds`, `Int32 [T][512]`) plus the incomplete tail
/// `{4·nc .. p}`; the dense flag (`UInt32 [T]`, 1 when `nc ≤ 512`) marks the
/// dense causal case `S = {0 .. p}`, where the merge already wrote every
/// block `0 .. nc−1`.
///
/// Qwen3.6's `qwen_attention_grouped` cannot be reused: it walks the
/// contiguous causal range `[0, kvStart + t]`, not an arbitrary position set
/// (and 2.3 forbids modifying it). Its `qwen_attention_combine` CAN be
/// reused for the decode split: its signature (m/d `[rows][chunks]` FP32,
/// o `[rows][chunks][headDim]` FP32, out `[rows][headDim]` FP16, parameters
/// headDim/numChunks/rows) is exactly the state layout `qwen4_attention_sparse`
/// writes, so the Qwen4 wrapper encodes that pipeline as-is.
///
/// Geometry (3.2 / C4), fixed for Qwen4: 16 query heads of 256 dims over 2
/// KV heads (GQA ratio 8), score scale 1/16, FP32 online softmax. Buffer
/// offsets are in bytes throughout, like the other Qwen wrappers. No
/// function constants (S18's C3 range 280-289 stays free).
final class Qwen4Attention {

    /// The attention geometry (3.2 / C4), fixed for Qwen4.
    static let queryHeads = 16
    static let kvHeads = 2
    static let headDim = 256
    /// GQA ratio: query head h reads KV head h / qPerKV.
    static let qPerKV = queryHeads / kvHeads   // 8
    /// The score scale (3.5): 1/sqrt(headDim) = 1/16.
    static let scale: Float = 1.0 / 16.0
    /// The indexer budget in blocks (`indexerBudget / compressRatio`).
    static let maxBlocks = 512
    /// The most positions one query can attend (3.5): 512 blocks × 4 plus
    /// the tail of at most 3.
    static let maxPositions = maxBlocks * 4 + 3   // 2051

    private let psoSparse: MTLComputePipelineState
    private let psoCombine: MTLComputePipelineState
    private let device: MTLDevice

    /// Per-chunk online-softmax state of a split decode: m and d are
    /// `[rows][chunks]` FP32, o is `[rows][chunks][headDim]` FP32, exactly
    /// the layout `qwen_attention_combine` reads. Allocated on the first
    /// split decode and grown only if a larger shape arrives.
    private var mPartial: MTLBuffer?
    private var dPartial: MTLBuffer?
    private var oPartial: MTLBuffer?

    init(context: MetalContext) throws {
        self.psoSparse = try context.pipeline("qwen4_attention_sparse")
        self.psoCombine = try context.pipeline("qwen_attention_combine")
        self.device = context.device
    }

    /// Chunks and blocks per chunk for a decode over a position budget: the
    /// position split of Qwen3.6 (`QwenAttention.decodeSplit`, reused as-is)
    /// rounded up to whole blocks of four positions.
    static func sparseDecodeSplit(positionBudget: Int)
        -> (chunks: Int, blocksPerChunk: Int) {
        let split = QwenAttention.decodeSplit(kvLen: positionBudget)
        return (split.chunks, max(1, (split.chunkLength + 3) / 4))
    }

    private func partialBuffers(rows: Int, chunks: Int, headDim: Int)
        -> (MTLBuffer, MTLBuffer, MTLBuffer)? {
        let states = rows * chunks * MemoryLayout<Float>.size
        let vectors = states * headDim
        if let m = mPartial, let d = dPartial, let o = oPartial,
           m.length >= states, o.length >= vectors {
            return (m, d, o)
        }
        guard let m = device.makeBuffer(length: states, options: .storageModePrivate),
              let d = device.makeBuffer(length: states, options: .storageModePrivate),
              let o = device.makeBuffer(length: vectors, options: .storageModePrivate)
        else { return nil }
        m.label = "qwen4 attention split m"
        d.label = "qwen4 attention split d"
        o.label = "qwen4 attention split o"
        mPartial = m; dPartial = d; oPartial = o
        return (m, d, o)
    }

    /// `qwen4_attention_sparse`: attention of `queryTokens` queries over the
    /// indexer-selected position sets.
    ///
    /// `q` FP16 `[T][queryHeads * headDim]` (after norm and RoPE); `kvK` /
    /// `kvV` the layer cache `[position][kvHeads * headDim]` with the
    /// `posStride` / `headStride` parameters (the D6 `[posizione][2][256]`
    /// buffers: posStride = kvHeads * headDim, headStride = headDim);
    /// `positions` `UInt32 [T]` the absolute position of each query;
    /// `dense` `UInt32 [T]` the merge's dense flag; `blockIds` `Int32
    /// [T][maxBlocks]` the merge's selection; `out` FP16 like `q`.
    ///
    /// Decode (`queryTokens == 1`) splits the positions over chunks of
    /// `positionBudget` (the caller's bound on |S|; at most
    /// `Self.maxPositions`) and merges them with `qwen_attention_combine`;
    /// prefill (`queryTokens == T`) runs one chunk: one threadgroup per
    /// (KV head, query) with its 8 query heads.
    func encodeSparseAttention(commandBuffer: MTLCommandBuffer,
                               q: MTLBuffer, qOffset: Int = 0,
                               kvK: MTLBuffer, kvKOffset: Int = 0,
                               kvV: MTLBuffer, kvVOffset: Int = 0,
                               out: MTLBuffer, outOffset: Int = 0,
                               positions: MTLBuffer, positionsOffset: Int = 0,
                               dense: MTLBuffer, denseOffset: Int = 0,
                               blockIds: MTLBuffer, blockIdsOffset: Int = 0,
                               queryTokens: Int,
                               positionBudget: Int = Qwen4Attention.maxPositions,
                               posStride: Int = Qwen4Attention.kvHeads * Qwen4Attention.headDim,
                               headStride: Int = Qwen4Attention.headDim,
                               scale: Float = Qwen4Attention.scale) {
        precondition(queryTokens > 0)
        precondition(Self.queryHeads % Self.kvHeads == 0)
        precondition(posStride >= headStride && headStride >= Self.headDim)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }

        // Prefill: one chunk covers every block (totalBlocks ≤ maxBlocks).
        // Decode: split over the position budget.
        var chunks = 1
        var blocksPerChunk = Self.maxBlocks
        var partials: (MTLBuffer, MTLBuffer, MTLBuffer)?
        if queryTokens == 1 {
            let split = Self.sparseDecodeSplit(
                positionBudget: max(4, min(positionBudget, Self.maxPositions)))
            chunks = split.chunks
            blocksPerChunk = split.blocksPerChunk
            if chunks > 1 {
                partials = partialBuffers(rows: Self.queryHeads,
                                          chunks: chunks,
                                          headDim: Self.headDim)
                if partials == nil {
                    chunks = 1
                    blocksPerChunk = Self.maxBlocks
                }
            }
        }

        enc.setComputePipelineState(psoSparse)
        enc.setBuffer(q,        offset: qOffset,        index: 0)
        enc.setBuffer(kvK,      offset: kvKOffset,      index: 1)
        enc.setBuffer(kvV,      offset: kvVOffset,      index: 2)
        enc.setBuffer(out,      offset: outOffset,      index: 3)
        // Unused when chunks == 1, but every declared buffer gets a binding.
        enc.setBuffer(partials?.0 ?? out, offset: 0, index: 4)
        enc.setBuffer(partials?.1 ?? out, offset: 0, index: 5)
        enc.setBuffer(partials?.2 ?? out, offset: 0, index: 6)
        enc.setBuffer(positions, offset: positionsOffset, index: 7)
        enc.setBuffer(dense,     offset: denseOffset,     index: 8)
        enc.setBuffer(blockIds,  offset: blockIdsOffset,  index: 9)
        var qh = UInt32(Self.queryHeads)
        var kh = UInt32(Self.kvHeads)
        var hd = UInt32(Self.headDim)
        var qt = UInt32(queryTokens)
        var sc = scale
        var nc = UInt32(chunks)
        var bpc = UInt32(blocksPerChunk)
        var ps = UInt32(posStride)
        var hs = UInt32(headStride)
        enc.setBytes(&qh,  length: MemoryLayout<UInt32>.size, index: 10)
        enc.setBytes(&kh,  length: MemoryLayout<UInt32>.size, index: 11)
        enc.setBytes(&hd,  length: MemoryLayout<UInt32>.size, index: 12)
        enc.setBytes(&qt,  length: MemoryLayout<UInt32>.size, index: 13)
        enc.setBytes(&sc,  length: MemoryLayout<Float>.size,  index: 14)
        enc.setBytes(&nc,  length: MemoryLayout<UInt32>.size, index: 15)
        enc.setBytes(&bpc, length: MemoryLayout<UInt32>.size, index: 16)
        enc.setBytes(&ps,  length: MemoryLayout<UInt32>.size, index: 17)
        enc.setBytes(&hs,  length: MemoryLayout<UInt32>.size, index: 18)
        enc.dispatchThreadgroups(MTLSize(width: Self.kvHeads,
                                         height: chunks,
                                         depth: queryTokens),
                                 threadsPerThreadgroup: MTLSize(width: 32 * Self.qPerKV,
                                                                height: 1, depth: 1))
        enc.endEncoding()

        guard let partials, chunks > 1,
              let combine = commandBuffer.makeComputeCommandEncoder() else { return }
        combine.setComputePipelineState(psoCombine)
        combine.setBuffer(partials.0, offset: 0, index: 0)
        combine.setBuffer(partials.1, offset: 0, index: 1)
        combine.setBuffer(partials.2, offset: 0, index: 2)
        combine.setBuffer(out, offset: outOffset, index: 3)
        var hdVar = UInt32(Self.headDim)
        var rows = UInt32(Self.queryHeads)
        combine.setBytes(&hdVar, length: MemoryLayout<UInt32>.size, index: 4)
        combine.setBytes(&nc,    length: MemoryLayout<UInt32>.size, index: 5)
        combine.setBytes(&rows,  length: MemoryLayout<UInt32>.size, index: 6)
        combine.dispatchThreadgroups(MTLSize(width: Self.queryHeads,
                                             height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(256, Self.headDim),
                                                                    height: 1, depth: 1))
        combine.endEncoding()
    }
}