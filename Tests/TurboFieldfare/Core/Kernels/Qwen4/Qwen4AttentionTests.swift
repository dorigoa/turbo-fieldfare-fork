import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// S18 step 3: `qwen4_attention_sparse` against the CPU reference
/// `Qwen4AttentionRef` (FP32 softmax, GQA h → h/8, scale 1/16) and the S17
/// selection reference `Qwen4IndexerRef` for the position sets.
///
/// Card cases: dense decode with p = 0, 1, 100, 2.047; sparse decode with
/// random 512-block selections; prefill T = 7 with a different selection
/// per query; positions near 1.048.575 over a 1.048.576-position cache
/// (enabled only with ≥ 32 GB of RAM). Tolerance per C8: the attention
/// softmax + matmul composition is an `fp16ChainedReduction` (1e-2)
/// comparison; the maximum relative error of every case is printed for the
/// report.
///
/// Cache layout (D6): K and V are separate FP16 buffers, each
/// `[position][kvHeads * headDim]` = `[position][2][256]`. The row map of
/// each case yields one `[1024]` row per position: `[0:512]` the K row,
/// `[512:1024]` the V row.
@Suite struct Qwen4AttentionTests {

    private struct AllocFailure: Error {}

    /// One row of the row map: `[kvHeads * headDim]` K values then the same
    /// for V (1024 floats).
    private static let rowDim = 1024

    // MARK: - Helpers (the S15/S16/S17 test patterns)

    private static func u32Buffer(_ ctx: MetalContext, _ values: [UInt32])
        throws -> MTLBuffer {
        guard let buf = values.withUnsafeBufferPointer({ p in
            ctx.device.makeBuffer(bytes: p.baseAddress!,
                                  length: values.count * MemoryLayout<UInt32>.size,
                                  options: .storageModeShared)
        }) else {
            Issue.record("UInt32 alloc failed")
            throw AllocFailure()
        }
        return buf
    }

    private static func i32Buffer(_ ctx: MetalContext, _ values: [Int32])
        throws -> MTLBuffer {
        guard let buf = values.withUnsafeBufferPointer({ p in
            ctx.device.makeBuffer(bytes: p.baseAddress!,
                                  length: values.count * MemoryLayout<Int32>.size,
                                  options: .storageModeShared)
        }) else {
            Issue.record("Int32 alloc failed")
            throw AllocFailure()
        }
        return buf
    }

    /// Round-trip through FP16: the contract for the inter-kernel buffers.
    private static func r16(_ v: [Float]) -> [Float] {
        v.map { Float(Float16($0)) }
    }

    /// S18 report measurements: prints the error of every check.
    private static func note(_ label: String, _ rel: Float) {
        print("S18-MEASURE \(label): rel=\(rel)")
    }

    // MARK: - The run

    /// One query's selection: the position `p`, the merge's dense flag and
    /// its 512 block ids (merge layout, exactly 512 entries).
    private struct Selection {
        var position: Int
        var dense: Bool
        var blocks: [Int32]
    }

    /// A row map: absolute cache position → `[1024]` (K row then V row).
    private typealias RowMap = (Int) -> [Float]?

    /// The positions the kernel will read for one selection (the contract
    /// of `attendedPositions`: blocks × 4 plus the tail).
    private static func selectedPositions(_ sel: Selection) -> [Int] {
        Qwen4AttentionRef.attendedPositions(p: sel.position, dense: sel.dense,
                                            blocks: sel.blocks)
    }

    private struct RunOutput {
        var out: [Float]        // [T][16*256] read back as FP32
    }

    /// One kernel invocation over the given selections and row map. The K/V
    /// buffers hold `cachePositions` rows; unselected rows stay zero (the
    /// kernel reads no other row, and the reference sums only over the
    /// selected ones).
    private static func run(q: [Float],
                            selections: [Selection],
                            rowMap: RowMap,
                            cachePositions: Int) throws -> RunOutput {
        let tokens = selections.count
        let qHeads = Qwen4Attention.queryHeads
        let headDim = Qwen4Attention.headDim
        let qRowDim = qHeads * headDim
        precondition(q.count == tokens * qRowDim)

        let ctx = try MetalContext()
        let kernel = try Qwen4Attention(context: ctx)

        guard let qBuf = Fp16Buffer.make(ctx.device, values: Self.r16(q))
        else {
            Issue.record("FP16 q alloc failed")
            throw AllocFailure()
        }

        var touched = Set<Int>()
        for sel in selections {
            touched.formUnion(Self.selectedPositions(sel))
        }
        var kVals = [Float](repeating: 0, count: cachePositions * 512)
        var vVals = [Float](repeating: 0, count: cachePositions * 512)
        for p in touched {
            guard let row = rowMap(p), row.count == Self.rowDim else {
                Issue.record("no cache row for position \(p)")
                throw AllocFailure()
            }
            for i in 0..<512 {
                kVals[p * 512 + i] = row[i]
                vVals[p * 512 + i] = row[512 + i]
            }
        }
        guard let kBuf = Fp16Buffer.make(ctx.device, values: kVals),
              let vBuf = Fp16Buffer.make(ctx.device, values: vVals),
              let outBuf = Fp16Buffer.make(ctx.device, count: tokens * qRowDim)
        else {
            Issue.record("cache alloc failed")
            throw AllocFailure()
        }
        let posBuf = try Self.u32Buffer(ctx, selections.map { UInt32($0.position) })
        let denseBuf = try Self.u32Buffer(ctx, selections.map { $0.dense ? 1 : 0 })
        var ids = [Int32]()
        for sel in selections {
            precondition(sel.blocks.count == 512)
            ids.append(contentsOf: sel.blocks)
        }
        let idsBuf = try Self.i32Buffer(ctx, ids)

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeSparseAttention(commandBuffer: cb,
                                     q: qBuf, kvK: kBuf, kvV: vBuf,
                                     out: outBuf,
                                     positions: posBuf, dense: denseBuf,
                                     blockIds: idsBuf,
                                     queryTokens: tokens)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed, "command buffer failed")
        return RunOutput(out: Fp16Buffer.read(outBuf, count: tokens * qRowDim))
    }

    /// Compares one run against the CPU reference: per query, the reference
    /// attention over exactly the positions the kernel contract selects
    /// (compacted to `0..<|S|`, the reference is order-independent).
    private static func compare(run: RunOutput,
                                q: [Float],
                                selections: [Selection],
                                rowMap: RowMap,
                                label: String) {
        let qRowDim = Qwen4Attention.queryHeads * Qwen4Attention.headDim
        for (t, sel) in selections.enumerated() {
            let positions = Self.selectedPositions(sel)
            var kCompact = [Float](repeating: 0, count: positions.count * 512)
            var vCompact = [Float](repeating: 0, count: positions.count * 512)
            for (i, p) in positions.enumerated() {
                guard let row = rowMap(p), row.count == Self.rowDim else {
                    Issue.record("\(label): missing cache row \(p)")
                    return
                }
                for d in 0..<512 {
                    kCompact[i * 512 + d] = Self.r16([row[d]])[0]
                    vCompact[i * 512 + d] = Self.r16([row[512 + d]])[0]
                }
            }
            let ref = Qwen4AttentionRef.attention(
                q: Array(q[(t * qRowDim)...((t + 1) * qRowDim - 1)]),
                k: kCompact, v: vCompact,
                positions: Array(0..<positions.count),
                cachePositions: positions.count)
            let actual = Array(run.out[(t * qRowDim)...((t + 1) * qRowDim - 1)])
            let rel = RelError.compute(actual: actual, reference: Self.r16(ref))
            note("\(label) t=\(t) p=\(sel.position) dense=\(sel.dense) "
                + "|S|=\(positions.count)", rel)
            #expect(rel < Tolerance.fp16ChainedReduction,
                    "\(label) t=\(t): rel=\(rel)")
        }
    }

    // MARK: - Random inputs

    private static func randomQuery(tokens: Int, seed: UInt64) -> [Float] {
        var rng = SeedTree(seed).key("attn-q")
        return (0..<(tokens * Qwen4Attention.queryHeads
                         * Qwen4Attention.headDim))
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }
    }

    /// One deterministic `[1024]` row (K then V) per position.
    private static func denseRowMap(_ positions: [Int],
                                    seed: UInt64) -> RowMap {
        var rows = [Int: [Float]]()
        for p in positions {
            var rng = SeedTree(seed).key("attn-row-\(p)")
            rows[p] = (0..<Self.rowDim).map { _ in
                Float(Float16(rng.uniform(-1.0, 1.0)))
            }
        }
        return { rows[$0] }
    }

    /// A random sparse selection at position `p`: 512 distinct blocks out
    /// of `nc` (any set works: the reference sums over the set, the order
    /// is irrelevant).
    private static func randomSelection(p: Int, seed: UInt64, tag: String)
        -> Selection {
        let nc = Qwen4IndexerRef.blockCount(position: p)
        precondition(nc > Qwen4IndexerRef.topK, "sparse needs nc > 512")
        var rng = SeedTree(seed).key("attn-sel-\(tag)")
        var pool = Array(0..<nc)
        var blocks = [Int32]()
        for _ in 0..<Qwen4IndexerRef.topK {
            let i = Int(rng.next() % UInt64(pool.count))
            blocks.append(Int32(pool.remove(at: i)))
        }
        blocks.sort()
        return Selection(position: p, dense: false, blocks: blocks)
    }

    /// The merge's dense-layout block ids: every block `0 .. nc−1` in the
    /// first slots, zeros after (what `qwen4_indexer_merge` writes when
    /// `nc ≤ 512`; the kernel reads exactly those).
    private static func denseSelection(p: Int) -> Selection {
        let nc = Qwen4IndexerRef.blockCount(position: p)
        var blocks = [Int32](repeating: 0, count: 512)
        for i in 0..<nc {
            blocks[i] = Int32(i)
        }
        return Selection(position: p, dense: true, blocks: blocks)
    }

    // MARK: - Dense decode (card: p = 0, 1, 100, 2.047)

    private static func denseDecodeCase(p: Int, seed: UInt64) throws {
        let q = Self.randomQuery(tokens: 1, seed: seed)
        let sel = Self.denseSelection(p: p)
        let rowMap = Self.denseRowMap(Array(0...p), seed: seed)
        let run = try Self.run(q: q, selections: [sel], rowMap: rowMap,
                               cachePositions: p + 1)
        Self.compare(run: run, q: q, selections: [sel], rowMap: rowMap,
                     label: "dense-decode")
    }

    @Test func denseDecodeSmallPositions() throws {
        try Self.denseDecodeCase(p: 0, seed: 1811)
        try Self.denseDecodeCase(p: 1, seed: 1812)
    }

    @Test func denseDecodeMidPosition() throws {
        try Self.denseDecodeCase(p: 100, seed: 1813)
    }

    @Test func denseDecodeAtDenseLimit() throws {
        // p = 2.047: nc = 512, the largest dense position (the merge writes
        // every block 0..511 and dense = 1).
        try Self.denseDecodeCase(p: 2047, seed: 1814)
    }

    // MARK: - Sparse decode (card: random 512-block selections)

    @Test func sparseDecodeRandomSelections() throws {
        for (i, p) in [2051, 5000, 20000].enumerated() {
            let q = Self.randomQuery(tokens: 1, seed: 1820 + UInt64(i))
            let sel = Self.randomSelection(p: p, seed: 1830 + UInt64(i),
                                           tag: "decode-\(p)")
            let positions = Self.selectedPositions(sel)
            let rowMap = Self.denseRowMap(positions, seed: 1840 + UInt64(i))
            let run = try Self.run(q: q, selections: [sel], rowMap: rowMap,
                                   cachePositions: p + 1)
            Self.compare(run: run, q: q, selections: [sel], rowMap: rowMap,
                         label: "sparse-decode")
        }
    }

    // MARK: - Prefill (card: T = 7, a different selection per query)

    @Test func prefillSevenQueriesMixedSelections() throws {
        // Seven queries at consecutive positions: the first ones dense
        // (nc ≤ 512), the last ones sparse with independent random
        // selections — the mixed prefill the runner produces.
        let base = 2045
        var selections = [Selection]()
        for t in 0..<7 {
            let p = base + t
            if Qwen4IndexerRef.isDense(position: p) {
                selections.append(Self.denseSelection(p: p))
            } else {
                selections.append(Self.randomSelection(p: p,
                                                       seed: 1850 + UInt64(t),
                                                       tag: "prefill-\(t)"))
            }
        }
        let q = Self.randomQuery(tokens: 7, seed: 1860)
        var touched = [Int]()
        for sel in selections {
            touched.append(contentsOf: Self.selectedPositions(sel))
        }
        let rowMap = Self.denseRowMap(touched, seed: 1861)
        let run = try Self.run(q: q, selections: selections, rowMap: rowMap,
                               cachePositions: base + 7)
        Self.compare(run: run, q: q, selections: selections, rowMap: rowMap,
                     label: "prefill-7")
    }

    // MARK: - Positions near 1.048.575 (card: ≥ 32 GB of RAM only)

    /// 1.048.576 positions × 2 heads × 256 dims × FP16 = 1 GiB per K/V
    /// buffer; the gate keeps the case off smaller machines.
    private static let hasRamFor1M =
        ProcessInfo.processInfo.physicalMemory >= 32 * 1024 * 1024 * 1024

    @Test(.enabled(if: hasRamFor1M))
    func sparseDecodeNearOneMillion() throws {
        let cachePositions = 1_048_576          // 2^20
        let p = 1_048_574                        // near 2^20 − 1
        let sel = Self.randomSelection(p: p, seed: 1870, tag: "1m")
        let q = Self.randomQuery(tokens: 1, seed: 1871)
        let positions = Self.selectedPositions(sel)

        // The 1 GiB K/V buffers: allocated uninitialised and filled only at
        // the selected rows (the kernel reads no other row).
        let ctx = try MetalContext()
        let kernel = try Qwen4Attention(context: ctx)
        let byteCount = cachePositions * 512 * MemoryLayout<Float16>.size
        guard let kBuf = ctx.device.makeBuffer(length: byteCount,
                                               options: .storageModeShared),
              let vBuf = ctx.device.makeBuffer(length: byteCount,
                                               options: .storageModeShared)
        else {
            Issue.record("1M cache alloc failed")
            throw AllocFailure()
        }
        let kPtr = kBuf.contents().bindMemory(to: Float16.self,
                                              capacity: cachePositions * 512)
        let vPtr = vBuf.contents().bindMemory(to: Float16.self,
                                              capacity: cachePositions * 512)
        var rowMapRows = [Int: [Float]]()
        for pos in positions {
            var rng = SeedTree(1872).key("attn-row-\(pos)")
            let row = (0..<Self.rowDim).map { _ in
                Float(Float16(rng.uniform(-1.0, 1.0)))
            }
            rowMapRows[pos] = row
            for d in 0..<512 {
                kPtr[pos * 512 + d] = Float16(row[d])
                vPtr[pos * 512 + d] = Float16(row[512 + d])
            }
        }
        let rowMap: RowMap = { rowMapRows[$0] }

        guard let qBuf = Fp16Buffer.make(ctx.device, values: Self.r16(q)),
              let outBuf = Fp16Buffer.make(
                  ctx.device,
                  count: Qwen4Attention.queryHeads * Qwen4Attention.headDim)
        else {
            Issue.record("1M q/out alloc failed")
            throw AllocFailure()
        }
        let posBuf = try Self.u32Buffer(ctx, [UInt32(p)])
        let denseBuf = try Self.u32Buffer(ctx, [0])
        let idsBuf = try Self.i32Buffer(ctx, sel.blocks)

        let t0 = DispatchTime.now().uptimeNanoseconds
        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeSparseAttention(commandBuffer: cb,
                                     q: qBuf, kvK: kBuf, kvV: vBuf,
                                     out: outBuf,
                                     positions: posBuf, dense: denseBuf,
                                     blockIds: idsBuf,
                                     queryTokens: 1)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed, "1M command buffer failed")
        let t1 = DispatchTime.now().uptimeNanoseconds
        print("S18-MEASURE 1M-decode: seconds=\(Double(t1 - t0) / 1e9)")

        let out = Fp16Buffer.read(
            outBuf, count: Qwen4Attention.queryHeads * Qwen4Attention.headDim)
        // The reference over the selected rows only, compacted.
        var kCompact = [Float](repeating: 0, count: positions.count * 512)
        var vCompact = [Float](repeating: 0, count: positions.count * 512)
        for (i, pos) in positions.enumerated() {
            let row = Self.r16(rowMapRows[pos]!)
            for d in 0..<512 {
                kCompact[i * 512 + d] = row[d]
                vCompact[i * 512 + d] = row[512 + d]
            }
        }
        let ref = Qwen4AttentionRef.attention(q: Self.r16(q), k: kCompact,
                                              v: vCompact,
                                              positions: Array(0..<positions.count),
                                              cachePositions: positions.count)
        let rel = RelError.compute(actual: out, reference: Self.r16(ref))
        Self.note("1M-decode p=\(p) |S|=\(positions.count)", rel)
        #expect(rel < Tolerance.fp16ChainedReduction,
                "1M-decode: rel=\(rel)")
    }
}