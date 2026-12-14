import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// S17 step 4: `qwen4_indexer_select` + `qwen4_indexer_merge` against the
/// CPU reference `Qwen4IndexerRef` (scores in `Double`, exact top-512 in
/// the total order score-descending / id-ascending).
///
/// Card cases: nc = 513, 600, 2000, 16384 with random keys and with many
/// zero scores (ties), 1 and 64 slices; equal sets where the boundary has
/// no ties, otherwise the C8 rule (≥ 98% overlap, every differing block
/// within 0.5% of the 512th score); real sizes 1 query × nc = 262144 and
/// 64 queries × nc = 16384; the dense rule at p + 1 = 2048, 2051, 2052.
/// Timings are printed for the report (no threshold: performance is S29).
@Suite struct Qwen4IndexerSelectTests {

    private struct AllocFailure: Error {}

    // MARK: - Helpers (the S15/S16 test patterns)

    private static func fp32Buffer(_ ctx: MetalContext, _ values: [Float])
        throws -> MTLBuffer {
        guard let buf = values.withUnsafeBufferPointer({ p in
            ctx.device.makeBuffer(bytes: p.baseAddress!,
                                  length: values.count * MemoryLayout<Float>.size,
                                  options: .storageModeShared)
        }) else {
            Issue.record("FP32 alloc failed")
            throw AllocFailure()
        }
        return buf
    }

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

    private static func readFp32(_ buf: MTLBuffer, _ count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        let base = buf.contents()
        for i in 0..<count {
            out[i] = base.load(fromByteOffset: i * MemoryLayout<Float>.size,
                               as: Float.self)
        }
        return out
    }

    private static func readU32(_ buf: MTLBuffer, _ count: Int) -> [UInt32] {
        var out = [UInt32](repeating: 0, count: count)
        let base = buf.contents()
        for i in 0..<count {
            out[i] = base.load(fromByteOffset: i * MemoryLayout<UInt32>.size,
                               as: UInt32.self)
        }
        return out
    }

    private static func readI32(_ buf: MTLBuffer, _ count: Int) -> [Int32] {
        var out = [Int32](repeating: 0, count: count)
        let base = buf.contents()
        for i in 0..<count {
            out[i] = base.load(fromByteOffset: i * MemoryLayout<Int32>.size,
                               as: Int32.self)
        }
        return out
    }

    /// S17 report measurements: prints the value of every check.
    private static func note(_ label: String, _ value: String) {
        print("S17-MEASURE \(label): \(value)")
    }

    // MARK: - The comparison (card step 4 + C8)

    /// Compares the GPU selection of one query against the CPU reference.
    /// `refScores` is indexed by block id (the reference score of block n).
    ///
    /// Equal sets pass everywhere. When they differ: a clean boundary (the
    /// 512th and 513th reference scores clearly separated, more than
    /// 1e-4·(1 + s512)) must have matched exactly — a difference there is
    /// a kernel bug; otherwise the C8 rule applies (≥ 98% overlap and
    /// every differing block's score within 0.5% of the 512th).
    private static func compareSelection(gpuIds: [Int32],
                                         refScores: [Double],
                                         label: String) {
        let topK = Qwen4IndexerRef.topK
        #expect(gpuIds.count == topK)
        let refTop = Qwen4IndexerRef.selectTopBlocks(
            scores: refScores.map { Float($0) })
        let refSet = Set(refTop.map { Int($0) })
        let gpuSet = Set(gpuIds.map { Int($0) })
        #expect(gpuSet.count == topK, "\(label): duplicate ids in the GPU set")

        if gpuSet == refSet {
            note("\(label) set", "exact")
            return
        }
        // Differing sets: check the boundary margin in the reference.
        let sorted = refScores.sorted(by: >)
        let s512 = sorted[topK - 1]
        let s513 = sorted.count > topK ? sorted[topK] : 0
        let margin = s512 - s513
        if margin > 1e-4 * (1 + s512) {
            let refOnly = refSet.subtracting(gpuSet).sorted()
            let gpuOnly = gpuSet.subtracting(refSet).sorted()
            let msg = "\(label): clean boundary (margin=\(margin)) but "
                + "sets differ: ref-only=\(refOnly) gpu-only=\(gpuOnly)"
            Issue.record("\(msg)")
            return
        }
        // C8 rule.
        let overlap = Double(refSet.intersection(gpuSet).count) / Double(topK)
        note("\(label) set", "C8 overlap=\(overlap) margin=\(margin)")
        #expect(overlap >= 0.98, "\(label): C8 overlap=\(overlap) < 0.98")
        let differing = gpuSet.symmetricDifference(refSet)
        for n in differing {
            let score = refScores[n]
            #expect(abs(score - s512) <= 0.005 * abs(s512),
                    "\(label): block \(n) score \(score) vs 512th \(s512)")
        }
    }

    // MARK: - The run

    /// One select+merge run: `qIdx` [T][512] FP32, `blockKeys`
    /// [maxBlocks][128] (the FP16 values the kernel reads), `positions`
    /// [T], `slices` × `blocksPerSlice` covering every query's nc.
    /// Returns the GPU `blockIds` [T][512] and `dense` [T], and the
    /// timings of the two kernels.
    private struct RunOutput {
        var ids: [[Int32]]
        var dense: [UInt32]
        var selectSeconds: Double
        var mergeSeconds: Double
    }

    private static func runSelectMerge(qIdx: [Float],
                                       blockKeys: [Float16],
                                       positions: [Int],
                                       slices: Int,
                                       blocksPerSlice: Int) throws -> RunOutput {
        let queries = positions.count
        let ctx = try MetalContext()
        let kernel = try Qwen4Indexer(context: ctx)
        let qBuf = try Self.fp32Buffer(ctx, qIdx)
        let pBuf = try Self.u32Buffer(ctx, positions.map { UInt32($0) })
        guard let kBuf = Fp16Buffer.make(ctx.device, halves: blockKeys),
              let candScore = ctx.device.makeBuffer(
                  length: queries * slices * 512 * MemoryLayout<Float>.size,
                  options: .storageModeShared),
              let candId = ctx.device.makeBuffer(
                  length: queries * slices * 512 * MemoryLayout<UInt32>.size,
                  options: .storageModeShared),
              let candCount = ctx.device.makeBuffer(
                  length: queries * slices * MemoryLayout<UInt32>.size,
                  options: .storageModeShared),
              let idsBuf = ctx.device.makeBuffer(
                  length: queries * 512 * MemoryLayout<Int32>.size,
                  options: .storageModeShared),
              let denseBuf = ctx.device.makeBuffer(
                  length: queries * MemoryLayout<UInt32>.size,
                  options: .storageModeShared)
        else {
            Issue.record("select alloc failed")
            throw AllocFailure()
        }

        var selectSeconds: Double = 0
        var mergeSeconds: Double = 0
        let t0 = DispatchTime.now().uptimeNanoseconds
        let cb1 = ctx.queue.makeCommandBuffer()!
        kernel.encodeSelect(commandBuffer: cb1,
                            qIdx: qBuf, blockKeys: kBuf, positions: pBuf,
                            candScore: candScore, candId: candId,
                            candCount: candCount,
                            queries: queries, numSlices: slices,
                            blocksPerSlice: blocksPerSlice)
        cb1.commit(); cb1.waitUntilCompleted()
        #expect(cb1.status == .completed)
        let t1 = DispatchTime.now().uptimeNanoseconds
        selectSeconds = Double(t1 - t0) / 1e9

        let t2 = DispatchTime.now().uptimeNanoseconds
        let cb2 = ctx.queue.makeCommandBuffer()!
        kernel.encodeMerge(commandBuffer: cb2,
                           candScore: candScore, candId: candId,
                           candCount: candCount, positions: pBuf,
                           blockIds: idsBuf, dense: denseBuf,
                           queries: queries, numSlices: slices)
        cb2.commit(); cb2.waitUntilCompleted()
        #expect(cb2.status == .completed)
        let t3 = DispatchTime.now().uptimeNanoseconds
        mergeSeconds = Double(t3 - t2) / 1e9

        let ids = Self.readI32(idsBuf, queries * 512)
        let dense = Self.readU32(denseBuf, queries)
        var perQuery: [[Int32]] = []
        for q in 0..<queries {
            perQuery.append(Array(ids[(q * 512)...((q + 1) * 512 - 1)]))
        }
        return RunOutput(ids: perQuery, dense: dense,
                         selectSeconds: selectSeconds,
                         mergeSeconds: mergeSeconds)
    }

    /// The CPU reference scores of one query: `q` (the FP32 `q_idx` row,
    /// as the kernel reads it) against every block key (`kbF` the FP16
    /// values as Float), in `Double`. Indexed by block id.
    private static func referenceScores(q: [Float],
                                        kbF: [Float],
                                        nc: Int) -> [Double] {
        var out = [Double](repeating: 0, count: nc)
        for n in 0..<nc {
            out[n] = Qwen4IndexerRef.score(
                q: q, kb: Array(kbF[(n * 128)...((n + 1) * 128 - 1)]))
        }
        return out
    }

    // MARK: - Random keys, the card's nc sizes, 1 and 64 slices

    @Test(arguments: [513, 600, 2000, 16_384])
    func randomKeysOneSlice(nc: Int) throws {
        try Self.runRandomCase(nc: nc, slices: 1)
    }

    @Test(arguments: [513, 600, 2000, 16_384])
    func randomKeysManySlices(nc: Int) throws {
        try Self.runRandomCase(nc: nc, slices: 64)
    }

    private static func runRandomCase(nc: Int, slices: Int) throws {
        var rng = SeedTree(17).key("indexer-select-\(nc)-\(slices)")
        // Position with exactly nc complete blocks: p + 1 = 4·nc.
        let p = 4 * nc - 1
        let qIdx = (0..<512).map { _ in rng.uniform(-1.0, 1.0) }
        let blockKeys = (0..<nc * 128).map { _ in
            Float16(rng.uniform(-1.0, 1.0))
        }
        let blocksPerSlice = (nc + slices - 1) / slices

        let out = try Self.runSelectMerge(qIdx: qIdx,
                                          blockKeys: blockKeys,
                                          positions: [p],
                                          slices: slices,
                                          blocksPerSlice: blocksPerSlice)
        #expect(out.dense[0] == 0)

        let scores = Self.referenceScores(q: qIdx,
                                          kbF: blockKeys.map { Float($0) },
                                          nc: nc)
        Self.compareSelection(gpuIds: out.ids[0],
                              refScores: scores,
                              label: "random nc=\(nc) slices=\(slices)")
    }

    // MARK: - Many zero scores (ties)

    /// nc = 600: blocks 0..99 are "leaders" (key = u·c_j, j = 0..99,
    /// distinct well-separated positive scores), blocks 100..599 have key
    /// −u against the four identical query heads u: every dot is negative,
    /// every score is exactly 0 in FP32 and in Double. The 512 boundary
    /// falls inside the zero group: the tie rule (lowest id) must pick
    /// ids 100..501, and the sets must match exactly.
    @Test func tiedZeroScoresLeaders() throws {
        try Self.runTiedCase(nc: 600, leaders: 100, slices: 1)
        try Self.runTiedCase(nc: 600, leaders: 100, slices: 64)
    }

    /// nc = 513, every key −u: all 513 scores are exactly 0; the top 512
    /// is ids 0..511 and only id 512 is out.
    @Test func tiedZeroScoresAllZero() throws {
        try Self.runTiedCase(nc: 513, leaders: 0, slices: 1)
        try Self.runTiedCase(nc: 513, leaders: 0, slices: 64)
    }

    private static func runTiedCase(nc: Int, leaders: Int, slices: Int)
        throws {
        var rng = SeedTree(17).key("indexer-tied-\(nc)-\(leaders)-\(slices)")
        let u = (0..<128).map { _ in rng.uniform(-1.0, 1.0) }
        // The four query heads are identical: q_h = u for every h.
        let qIdx = Array(repeating: u, count: 4).flatMap { $0 }

        var blockKeys: [Float16] = []
        for j in 0..<leaders {
            // Leader j: key = u · c_j with c_j = 1 + 0.01·j (well
            // separated: score spacing ≈ 0.15 ≫ FP16/FP32 noise).
            let c = Float(1.0) + Float(j) * 0.01
            blockKeys.append(contentsOf:
                (0..<128).map { Float16(u[$0] * c) })
        }
        for _ in leaders..<nc {
            // Zero block: key = −u, every head dot ≈ −|u|² < 0 → score 0.
            blockKeys.append(contentsOf: (0..<128).map { Float16(-u[$0]) })
        }
        let p = 4 * nc - 1
        let blocksPerSlice = (nc + slices - 1) / slices

        let out = try Self.runSelectMerge(qIdx: qIdx,
                                          blockKeys: blockKeys,
                                          positions: [p],
                                          slices: slices,
                                          blocksPerSlice: blocksPerSlice)
        #expect(out.dense[0] == 0)

        let scores = Self.referenceScores(q: qIdx,
                                          kbF: blockKeys.map { Float($0) },
                                          nc: nc)
        Self.compareSelection(gpuIds: out.ids[0], refScores: scores,
                              label: "tied nc=\(nc) leaders=\(leaders) "
                                   + "slices=\(slices)")
        // The tie rule is exact here: the leaders first, ordered by their
        // score (score grows with j, so by descending id), then the 512 −
        // leaders lowest ids among the zeros, in ascending id.
        let expected = (0..<leaders).reversed().map { Int32($0) }
            + Array(leaders..<512).map { Int32($0) }
        #expect(out.ids[0] == expected,
                "tied nc=\(nc) leaders=\(leaders): ids != leaders-desc + zeros-asc by the tie rule")
    }

    // MARK: - The dense rule at the card's boundaries

    /// p + 1 = 2048 (nc = 512) and p + 1 = 2051 (nc = 512): dense;
    /// p + 1 = 2052 (nc = 513): sparse with a real top-512.
    @Test func denseRuleBoundaries() throws {
        var rng = SeedTree(17).key("indexer-dense")
        let ncMax = 513
        let qIdx = (0..<512).map { _ in rng.uniform(-1.0, 1.0) }
        let blockKeys = (0..<ncMax * 128).map { _ in
            Float16(rng.uniform(-1.0, 1.0))
        }
        // Three queries at the three boundary positions.
        let positions = [2047, 2050, 2051]
        let out = try Self.runSelectMerge(qIdx: Array(repeating: qIdx,
                                                      count: 3).flatMap { $0 },
                                          blockKeys: blockKeys,
                                          positions: positions,
                                          slices: 1,
                                          blocksPerSlice: ncMax)
        // Dense at nc = 512 (both), sparse at nc = 513.
        #expect(out.dense == [1, 1, 0])
        // Dense ids: 0..nc−1 then zeros.
        for (qi, p) in positions.enumerated() {
            let nc = (p + 1) / 4
            if out.dense[qi] == 1 {
                let ids = out.ids[qi]
                for i in 0..<nc {
                    #expect(ids[i] == Int32(i))
                }
                for i in nc..<512 {
                    #expect(ids[i] == 0)
                }
            }
        }
        // The sparse query (nc = 513): the reference top-512.
        let scores = Self.referenceScores(q: qIdx,
                                          kbF: blockKeys.map { Float($0) },
                                          nc: 513)
        Self.compareSelection(gpuIds: out.ids[2], refScores: scores,
                              label: "dense-boundary nc=513")
    }

    // MARK: - Real sizes (timings for the report)

    /// 1 query at p = 1048575 (nc = 262144, the 1M-context maximum),
    /// 64 slices of 4096 blocks.
    @Test func realSizeOneQuery1M() throws {
        var rng = SeedTree(17).key("indexer-real-1m")
        let nc = 262_144
        let p = 4 * nc - 1        // 1048575
        let qIdx = (0..<512).map { _ in rng.uniform(-1.0, 1.0) }
        let blockKeys = (0..<nc * 128).map { _ in
            Float16(rng.uniform(-1.0, 1.0))
        }
        let out = try Self.runSelectMerge(qIdx: qIdx,
                                          blockKeys: blockKeys,
                                          positions: [p],
                                          slices: 64,
                                          blocksPerSlice: 4096)
        #expect(out.dense[0] == 0)
        Self.note("real 1 query nc=262144 64 slices",
             "select=\(String(format: "%.3f", out.selectSeconds))s "
             + "merge=\(String(format: "%.3f", out.mergeSeconds))s")

        let scores = Self.referenceScores(q: qIdx,
                                          kbF: blockKeys.map { Float($0) },
                                          nc: nc)
        Self.compareSelection(gpuIds: out.ids[0], refScores: scores,
                              label: "real 1 query nc=262144")
    }

    /// 64 queries at nc = 16384 (p = 16383), 1 slice each (prefill shape:
    /// T queries, 1 slice).
    @Test func realSize64Queries() throws {
        var rng = SeedTree(17).key("indexer-real-64q")
        let nc = 16_384
        let queries = 64
        let qIdx = (0..<queries * 512).map { _ in rng.uniform(-1.0, 1.0) }
        let blockKeys = (0..<nc * 128).map { _ in
            Float16(rng.uniform(-1.0, 1.0))
        }
        let positions = Array(repeating: 4 * nc - 1, count: queries)
        let out = try Self.runSelectMerge(qIdx: qIdx,
                                          blockKeys: blockKeys,
                                          positions: positions,
                                          slices: 1,
                                          blocksPerSlice: nc)
        #expect(out.dense.allSatisfy { $0 == 0 })
        Self.note("real 64 queries nc=16384 1 slice",
             "select=\(String(format: "%.3f", out.selectSeconds))s "
             + "merge=\(String(format: "%.3f", out.mergeSeconds))s")

        let kbF = blockKeys.map { Float($0) }
        for q in 0..<queries {
            let row = Array(qIdx[(q * 512)...((q + 1) * 512 - 1)])
            let scores = Self.referenceScores(q: row, kbF: kbF, nc: nc)
            Self.compareSelection(gpuIds: out.ids[q], refScores: scores,
                                  label: "real 64q query=\(q)")
        }
    }
}