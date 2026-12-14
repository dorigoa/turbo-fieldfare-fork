import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// S17 step 2: `qwen4_indexer_prepare` (wrapper `Qwen4Indexer`) against the
/// CPU reference `Qwen4IndexerRef.prepare`: the FP32 `q_idx` rows, the
/// FP16 block keys (mean of the four queued raw keys, norm, RoPE at `4n`)
/// written at their block index, and the raw-key queue carried across
/// calls.
///
/// Tolerances (C8): the FP32 `q_idx` against the Double-math reference
/// within 1e-4 relative (only the FP32 accumulation order differs); the
/// FP16 block keys within the FP16 rounding of the reference values
/// (`Tolerance.fp16Reduction` relative).
@Suite struct Qwen4IndexerPrepareTests {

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

    /// S17 report measurements: prints the error of every check.
    private static func note(_ label: String, _ rel: Float) {
        print("S17-MEASURE \(label): rel=\(rel)")
    }

    // MARK: - The run

    /// Feeds `u` (the FP16-rounded values the kernel sees) through
    /// `qwen4_indexer_prepare` in the given token-range chunks with
    /// absolute positions `start .. start+count-1`, carrying the queue and
    /// the block-key buffer across the calls, and compares against
    /// `Qwen4IndexerRef.prepare` run the same way.
    private static func runAndCompare(chunks: [(start: Int, count: Int)],
                                      u: [Float],
                                      seedLabel: String,
                                      startBlock: Int = 0) throws {
        var wRng = SeedTree(17).key(seedLabel + "-weights")
        let qWeight = (0..<128).map { _ in wRng.uniform(0.8, 1.2) }
        let kWeight = (0..<128).map { _ in wRng.uniform(0.8, 1.2) }
        let invFreq = Qwen4RopeRef.invFreq()
        // The kernel reads the FP16-rounded u; the reference and the queue
        // check must use the same values the buffer holds.
        let u = u.map { Float(Float16($0)) }
        let positions = chunks.flatMap { $0.start..<($0.start + $0.count) }
        let totalTokens = positions.count
        // The kernel writes block keys at the ABSOLUTE block index
        // (firstBlock = chunk.start / 4), so the buffer spans the last
        // position, not the token count.
        let maxBlocks = (positions.max() ?? 0) / 4 + 2

        let ctx = try MetalContext()
        let kernel = try Qwen4Indexer(context: ctx)
        guard let uBuf = Fp16Buffer.make(ctx.device, values: u) else {
            Issue.record("u alloc failed")
            throw AllocFailure()
        }
        let posBuf = try Self.u32Buffer(ctx, positions.map { UInt32($0) })
        let invBuf = try Self.fp32Buffer(ctx, invFreq)
        let qWBuf = try Self.fp32Buffer(ctx, qWeight)
        let kWBuf = try Self.fp32Buffer(ctx, kWeight)
        guard let qIdxBuf = ctx.device.makeBuffer(
                  length: totalTokens * 512 * MemoryLayout<Float>.size,
                  options: .storageModeShared),
              let queueBuf = ctx.device.makeBuffer(
                  length: 4 * 128 * MemoryLayout<Float>.size,
                  options: .storageModeShared),
              let keysBuf = Fp16Buffer.make(ctx.device, count: maxBlocks * 128)
        else {
            Issue.record("prepare alloc failed")
            throw AllocFailure()
        }

        // The CPU twin, call by call, with the same state semantics. When
        // the sequence starts at a position that is not a multiple of 4,
        // the queue already holds the raw keys of the earlier positions;
        // the kernel cannot see them, so the reference starts with the
        // same blind queue and the same block counter.
        var state = Qwen4IndexerRef.PrepareState()
        state.nextBlock = startBlock
        var refQ: [Float] = []
        var gpuQ: [Float] = []
        var refKeysByBlock: [Int: [Float]] = [:]

        var tokenCursor = 0
        for chunk in chunks {
            let slice = Array(u[(tokenCursor * 640)..<((tokenCursor + chunk.count) * 640)])
            let chunkPositions = Array(chunk.start..<chunk.start + chunk.count)

            let cb = ctx.queue.makeCommandBuffer()!
            kernel.encodePrepare(commandBuffer: cb,
                                 u: uBuf, uOffset: tokenCursor * 640 * 2,
                                 positions: posBuf,
                                 positionsOffset: tokenCursor * 4,
                                 invFreq: invBuf,
                                 qWeight: qWBuf, kWeight: kWBuf,
                                 qIdx: qIdxBuf,
                                 queue: queueBuf,
                                 blockKeys: keysBuf,
                                 tokens: chunk.count)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.status == .completed)

            // Every call writes its q_idx rows at offset 0 of the same
            // buffer, so read the slice right after the call.
            gpuQ.append(contentsOf: Self.readFp32(qIdxBuf, chunk.count * 512))

            let blocksBefore = state.nextBlock
            let out = Qwen4IndexerRef.prepare(u: slice,
                                              positions: chunkPositions,
                                              qWeight: qWeight,
                                              kWeight: kWeight,
                                              invFreq: invFreq,
                                              state: &state)
            refQ.append(contentsOf: out.qIdx)
            for (j, key) in stride(from: 0, to: out.blockKeys.count, by: 128)
                .enumerated() {
                refKeysByBlock[blocksBefore + j] =
                    Array(out.blockKeys[key..<key + 128])
            }
            tokenCursor += chunk.count
        }
        #expect(tokenCursor == totalTokens)

        // The GPU q_idx: one FP32 row per token.
        let qRel = RelError.compute(actual: gpuQ, reference: refQ)
        Self.note("q_idx T=\(totalTokens) chunks=\(chunks.count)", qRel)
        #expect(qRel < 1e-4, "q_idx rel=\(qRel)")

        // The GPU block keys, at their block index, FP16-rounded.
        let gpuKeys = Fp16Buffer.read(keysBuf, count: maxBlocks * 128)
        var keyRel: Float = 0
        var keyAbs: Float = 0
        for (n, refKey) in refKeysByBlock {
            let got = Array(gpuKeys[(n * 128)...((n + 1) * 128 - 1)])
            let ref16 = refKey.map { Float(Float16($0)) }
            keyRel = max(keyRel, RelError.compute(actual: got, reference: ref16))
            keyAbs = max(keyAbs, RelError.maxAbsDiff(got, ref16))
        }
        Self.note("blockKeys blocks=\(refKeysByBlock.count)", keyRel)
        #expect(keyRel < Tolerance.fp16Reduction,
                "blockKeys rel=\(keyRel) abs=\(keyAbs)")

        // The queue: the last four raw keys in slot order (slot p mod 4),
        // FP32, exactly the reference's final queue.
        let gpuQueue = Self.readFp32(queueBuf, 4 * 128)
        let refQueue = state.queue.flatMap { $0 }
        let queueAbs = RelError.maxAbsDiff(gpuQueue, refQueue)
        Self.note("queue maxAbs", queueAbs)
        #expect(queueAbs < 1e-6, "queue maxAbs=\(queueAbs)")
    }

    // MARK: - Tests

    /// One call, 8 tokens from position 0: blocks 0 and 1 complete.
    @Test func prepareSingleCall() throws {
        var rng = SeedTree(17).key("indexer-prepare-single")
        let u = (0..<8 * 640).map { _ in rng.uniform(-2.0, 2.0) }
        try Self.runAndCompare(chunks: [(start: 0, count: 8)], u: u,
                               seedLabel: "single")
    }

    /// The queue carries across calls: 10 tokens split 3 + 4 + 3 with
    /// continuous positions (blocks 0, 1 complete; block 2 partial in the
    /// queue at the end).
    @Test func prepareCarriesQueueAcrossCalls() throws {
        var rng = SeedTree(17).key("indexer-prepare-multi")
        let u = (0..<10 * 640).map { _ in rng.uniform(-2.0, 2.0) }
        try Self.runAndCompare(chunks: [(start: 0, count: 3),
                                        (start: 3, count: 4),
                                        (start: 7, count: 3)],
                               u: u, seedLabel: "multi")
    }

    /// A call that starts at a block boundary but not at position 0:
    /// positions 4..12 complete blocks 1 and 2 (block 0, positions 0..3,
    /// belongs to an earlier call whose raw keys the queue would already
    /// hold; starting at a boundary keeps the queue exact).
    @Test func prepareOffsetPositions() throws {
        var rng = SeedTree(17).key("indexer-prepare-offset")
        let u = (0..<9 * 640).map { _ in rng.uniform(-2.0, 2.0) }
        try Self.runAndCompare(chunks: [(start: 4, count: 9)], u: u,
                               seedLabel: "offset", startBlock: 1)
    }

    /// Positions far along the sequence: 2048..2055 (block keys at
    /// position 2051 ≡ 3 mod 4, RoPE at 4n with n = 512, near the dense
    /// boundary of the selection).
    @Test func prepareLargePositions() throws {
        var rng = SeedTree(17).key("indexer-prepare-large-pos")
        let u = (0..<8 * 640).map { _ in rng.uniform(-2.0, 2.0) }
        try Self.runAndCompare(chunks: [(start: 2048, count: 8)], u: u,
                               seedLabel: "large-pos", startBlock: 512)
    }

    /// A decode-shaped call: 1 token at a time, 6 calls, positions
    /// 100..105 (block 25 completes at p = 103; the queue carries the
    /// partial blocks across the six calls).
    @Test func prepareDecodeShape() throws {
        var rng = SeedTree(17).key("indexer-prepare-decode")
        let u = (0..<6 * 640).map { _ in rng.uniform(-2.0, 2.0) }
        try Self.runAndCompare(chunks: [(start: 100, count: 1),
                                        (start: 101, count: 1),
                                        (start: 102, count: 1),
                                        (start: 103, count: 1),
                                        (start: 104, count: 1),
                                        (start: 105, count: 1)],
                               u: u, seedLabel: "decode", startBlock: 25)
    }
}