import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// GPU-versus-CPU tests for the Qwen4 S14 kernels: the gated sigmoid
/// RMSNorm (`qwen4_norms.metal` / `Qwen4Norms`), the BF16 GEMV
/// (`qwen4_gemv_bf16_f32`) and the FP32 router top-K
/// (`qwen4_router_topk_f32`). Small and real (3.2) dimensions, FP32
/// references from `Qwen4NormRef`.
@Suite struct Qwen4NormsTests {

    private static let eps: Float = 1e-6
    private struct AllocFailure: Error {}

    // MARK: - Helpers

    /// FP16 buffer from Float values (round-tripped through FP16 like the
    /// inter-kernel contract).
    private static func fp16Buffer(_ ctx: MetalContext, _ values: [Float])
        throws -> MTLBuffer {
        let halves = values.map { Float16($0) }
        guard let buf = Fp16Buffer.make(ctx.device, halves: halves) else {
            Issue.record("FP16 alloc failed")
            throw AllocFailure()
        }
        return buf
    }

    private static func fp32Buffer(_ ctx: MetalContext,
                                   _ values: [Float]) throws -> MTLBuffer? {
        guard let buf = values.withUnsafeBufferPointer({ p in
            ctx.device.makeBuffer(bytes: p.baseAddress!,
                                  length: values.count * MemoryLayout<Float>.size,
                                  options: .storageModeShared)
        }) else {
            Issue.record("FP32 alloc failed")
            return nil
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

    /// BF16 buffer for weights, plus the Float values the kernel sees.
    private static func bf16Buffer(_ ctx: MetalContext, _ values: [Float])
        throws -> (MTLBuffer, [Float]) {
        let bits = values.map { Quantization.bf16Bits($0) }
        guard let buf = ctx.device.makeBuffer(length: bits.count * 2,
                                              options: .storageModeShared) else {
            Issue.record("BF16 alloc failed")
            throw AllocFailure()
        }
        let ptr = buf.contents().bindMemory(to: UInt16.self, capacity: bits.count)
        for i in 0..<bits.count { ptr[i] = bits[i] }
        return (buf, bits.map { Quantization.bf16ToFloat($0) })
    }

    /// S14 report measurements: prints the relative error of every check.
    private static func note(_ label: String, _ rel: Float) {
        print("S14-MEASURE \(label): rel=\(rel)")
    }

    // MARK: - qwen4_gated_rmsnorm_sigmoid

    private static func runGated(headDim: Int,
                                 numHeads: Int,
                                 tokens: Int,
                                 seed: UInt64) throws {
        var rng = SeedTree(seed).key("gated-\(headDim)-\(numHeads)-\(tokens)")
        let count = tokens * numHeads * headDim
        let o = (0..<count).map { _ in Float16(rng.uniform(-2.0, 2.0)) }
        let z = (0..<count).map { _ in Float16(rng.uniform(-4.0, 4.0)) }
        // linear_attn.norm weights average near 1 (3.3), plain w.
        let w = (0..<headDim).map { _ in rng.uniform(0.5, 1.5) }

        let ctx = try MetalContext()
        let kernel = try Qwen4Norms(context: ctx)
        guard let oBuf = Fp16Buffer.make(ctx.device, halves: o),
              let zBuf = Fp16Buffer.make(ctx.device, halves: z),
              let outBuf = Fp16Buffer.make(ctx.device, count: count)
        else {
            Issue.record("gated alloc failed"); return
        }
        let (wBuf, wVals) = try bf16Buffer(ctx, w)

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeGatedPerHead(commandBuffer: cb, o: oBuf, z: zBuf,
                                  weight: wBuf, out: outBuf,
                                  headDim: UInt32(headDim),
                                  numHeads: numHeads, rows: tokens, eps: eps)
        cb.commit(); cb.waitUntilCompleted()

        let ref = Qwen4NormRef.gatedRmsNormSigmoid(o: o.map { Float($0) },
                                                   z: z.map { Float($0) },
                                                   weight: wVals,
                                                   headDim: headDim,
                                                   numHeads: numHeads,
                                                   eps: eps)
        let actual = Fp16Buffer.read(outBuf, count: count)
        let rel = RelError.compute(actual: actual, reference: ref)
        Self.note("gated headDim=\(headDim) heads=\(numHeads) T=\(tokens)", rel)
        #expect(rel < Tolerance.fp16Reduction,
                "gated headDim=\(headDim) heads=\(numHeads) T=\(tokens): rel=\(rel)")

        // The sigmoid gate halves a large positive o and keeps large
        // negative z values small: a silu gate (Qwen3.6) would differ.
        let maxAbs = actual.map { abs($0) }.max() ?? 0
        #expect(maxAbs <= 8.0,
                "gated headDim=\(headDim): maxAbs=\(maxAbs) suggests the wrong gate")
    }

    // MARK: - qwen4_gemv_bf16_f32

    private static func runGemv(m: Int, n: Int, tokens: Int, seed: UInt64)
        throws {
        var rng = SeedTree(seed).key("gemv-\(m)-\(n)-\(tokens)")
        let w = (0..<m * n).map { _ in rng.uniform(-0.5, 0.5) }
        let x = (0..<tokens * n).map { _ in Float16(rng.uniform(-2.0, 2.0)) }

        let ctx = try MetalContext()
        let kernel = try Qwen4Router(context: ctx)
        let (wBuf, wVals) = try bf16Buffer(ctx, w)
        guard let xBuf = Fp16Buffer.make(ctx.device, halves: x) else {
            Issue.record("gemv x alloc failed"); return
        }
        let y = [Float](repeating: 0, count: tokens * m)
        guard let yBuf = try fp32Buffer(ctx, y) else { return }

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeGemvBf16F32(commandBuffer: cb, w: wBuf, x: xBuf, y: yBuf,
                                 m: m, n: n, tokens: tokens)
        cb.commit(); cb.waitUntilCompleted()

        let ref = Qwen4NormRef.gemvBf16F32(w: wVals,
                                           x: x.map { Float($0) },
                                           m: m, n: n)
        let actual = readFp32(yBuf, tokens * m)
        let rel = RelError.compute(actual: actual, reference: ref)
        Self.note("gemv m=\(m) n=\(n) T=\(tokens)", rel)
        #expect(rel < Tolerance.fp16Reduction,
                "gemv m=\(m) n=\(n) T=\(tokens): rel=\(rel)")
    }

    @Test func gemv_small() throws {
        for t in [1, 7] {
            try Self.runGemv(m: 6, n: 128, tokens: t, seed: 0x14B0 + UInt64(t))
        }
    }

    @Test func gemv_real() throws {
        // 3.4: hidden 2048, 256 experts -> W_gate is [256][2048] BF16.
        for t in [1, 7] {
            try Self.runGemv(m: 256, n: 2048, tokens: t,
                             seed: 0x14B2 + UInt64(t))
        }
    }

    // MARK: - qwen4_router_topk_f32

    private static func u32Buffer(_ ctx: MetalContext, _ count: Int)
        throws -> MTLBuffer? {
        guard let buf = ctx.device.makeBuffer(length: count * 4,
                                              options: .storageModeShared) else {
            Issue.record("UInt32 alloc failed")
            return nil
        }
        return buf
    }

    private static func readU32(_ buf: MTLBuffer, _ count: Int) -> [UInt32] {
        var out = [UInt32](repeating: 0, count: count)
        let base = buf.contents()
        for i in 0..<count {
            out[i] = base.load(fromByteOffset: i * 4, as: UInt32.self)
        }
        return out
    }

    private static func runTopK(experts: Int, topK: Int, rows: Int,
                                logits: [Float], seedKey: String) throws {
        let ctx = try MetalContext()
        let kernel = try Qwen4Router(context: ctx)
        guard let logBuf = try fp32Buffer(ctx, logits),
              let idxBuf = try u32Buffer(ctx, rows * topK),
              let wBuf = try fp32Buffer(ctx, [Float](repeating: 0,
                                                     count: rows * topK))
        else { return }

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeTopK(commandBuffer: cb, logits: logBuf, indices: idxBuf,
                          weights: wBuf, experts: experts, topK: topK,
                          rows: rows)
        cb.commit(); cb.waitUntilCompleted()

        let idx = readU32(idxBuf, rows * topK)
        let w = readFp32(wBuf, rows * topK)
        for r in 0..<rows {
            let row = Array(logits[(r * experts)...((r + 1) * experts - 1)])
            let ref = Qwen4NormRef.routerTopKF32(logits: row, experts: experts,
                                                 topK: topK)
            let gotIdx = Array(idx[(r * topK)...((r + 1) * topK - 1)])
            let gotW = Array(w[(r * topK)...((r + 1) * topK - 1)])
            #expect(gotIdx == ref.indices,
                    "topk \(seedKey) row=\(r): idx=\(gotIdx) ref=\(ref.indices)")
            let rel = RelError.compute(actual: gotW, reference: ref.weights)
            Self.note("topk \(seedKey) row=\(r)", rel)
            #expect(rel < Tolerance.identity,
                    "topk \(seedKey) row=\(r): rel=\(rel)")
            // Weights sum to 1: the softmax over only the selected logits.
            let sum = gotW.reduce(0, +)
            #expect(abs(sum - 1.0) < 1e-4,
                    "topk \(seedKey) row=\(r): sum=\(sum)")
        }
    }

    @Test func routerTopK_small() throws {
        var rng = SeedTree(0x14C0).key("topk-small")
        let logits = (0..<7 * 16).map { _ in rng.uniform(-6.0, 6.0) }
        try Self.runTopK(experts: 16, topK: 8, rows: 7, logits: logits,
                         seedKey: "small")
    }

    @Test func routerTopK_real() throws {
        // 3.4: 256 experts, top-8; rows = 1 decode, rows > 1 prefill chunk.
        var rng = SeedTree(0x14C2).key("topk-real")
        let logits = (0..<3 * 256).map { _ in rng.uniform(-6.0, 6.0) }
        try Self.runTopK(experts: 256, topK: 8, rows: 3, logits: logits,
                         seedKey: "real")
    }

    @Test func routerTopK_manyRowsMatchTheReferenceOnEveryRun() throws {
        // S22 step 4: the max and the sum reductions share `partial`; without
        // the barrier between them a slower simdgroup could read the sum as
        // the max, which picked wrong experts on a varying set of rows once a
        // dispatch held ~128 rows or more (every run at 2048 rows). A prefill
        // chunk of 2048 rows, run repeatedly, must match the CPU reference on
        // every row of every run.
        let experts = 256, topK = 8, rows = 2048, runs = 20
        var rng = SeedTree(0x14C4).key("topk-many-rows")
        let logits = (0..<rows * experts).map { _ in rng.uniform(-6.0, 6.0) }
        var reference: [UInt32] = []
        reference.reserveCapacity(rows * topK)
        for r in 0..<rows {
            let row = Array(logits[(r * experts)..<((r + 1) * experts)])
            reference += Qwen4NormRef.routerTopKF32(logits: row, experts: experts,
                                                    topK: topK).indices
        }
        let ctx = try MetalContext()
        let kernel = try Qwen4Router(context: ctx)
        guard let logBuf = try Self.fp32Buffer(ctx, logits),
              let idxBuf = try Self.u32Buffer(ctx, rows * topK),
              let wBuf = try Self.fp32Buffer(ctx, [Float](repeating: 0,
                                                          count: rows * topK))
        else { return }
        for run in 0..<runs {
            memset(idxBuf.contents(), 0xFF, idxBuf.length)
            let cb = ctx.queue.makeCommandBuffer()!
            kernel.encodeTopK(commandBuffer: cb, logits: logBuf, indices: idxBuf,
                              weights: wBuf, experts: experts, topK: topK,
                              rows: rows)
            cb.commit(); cb.waitUntilCompleted()
            let idx = Self.readU32(idxBuf, rows * topK)
            let wrongRows = (0..<rows).filter {
                idx[($0 * topK)..<(($0 + 1) * topK)]
                    != reference[($0 * topK)..<(($0 + 1) * topK)]
            }
            #expect(wrongRows.isEmpty,
                    "run \(run): \(wrongRows.count) of \(rows) rows differ from the reference, first \(wrongRows.prefix(5))")
        }
    }

    @Test func routerTopK_tiesLowestIndex() throws {
        // Experts 0...6 at 3.0 take the first 7 slots; experts 7 and 9 tie
        // at 1.0 for the last one: the LOWEST index (7) must win.
        var logits = [Float](repeating: 0, count: 256)
        for i in 0..<7 { logits[i] = 3 }
        logits[7] = 1
        logits[9] = 1
        try Self.runTopK(experts: 256, topK: 8, rows: 1, logits: logits,
                         seedKey: "ties")
        // runTopK already compared against the tie-aware reference; assert
        // the documented rule explicitly.
        let ctx = try MetalContext()
        let kernel = try Qwen4Router(context: ctx)
        let logBuf = try Self.fp32Buffer(ctx, logits)!
        let idxBuf = try Self.u32Buffer(ctx, 8)!
        let wBuf = try Self.fp32Buffer(ctx, [Float](repeating: 0, count: 8))!
        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeTopK(commandBuffer: cb, logits: logBuf, indices: idxBuf,
                          weights: wBuf, experts: 256, topK: 8, rows: 1)
        cb.commit(); cb.waitUntilCompleted()
        #expect(Self.readU32(idxBuf, 8) == [0, 1, 2, 3, 4, 5, 6, 7],
                "ties must go to the lowest index")
    }

    // MARK: - Shared-expert gate (existing INT4 GEMV + sigmoid, S14 step 4)

    /// Quantized row fixture packer (S13 report: `packRows` precedent).
    private static func packRow(_ row: Quantization.Int4AffineRow)
        -> (packed: [UInt8], scales: [UInt16], biases: [UInt16]) {
        (packed: row.packed, scales: row.scales, biases: row.biases)
    }

    private static func runSharedGate(n: Int, seed: UInt64) throws {
        var rng = SeedTree(seed).key("shared-gate-\(n)")
        let w = (0..<n).map { _ in rng.uniform(-1.0, 1.0) }
        let x = (0..<n).map { _ in Float16(rng.uniform(-2.0, 2.0)) }
        let row = Quantization.quantizeInt4Affine(w)
        let packed = packRow(row)

        let ctx = try MetalContext()
        let gemv = try DequantInt4GEMV(context: ctx)
        let router = try QwenRouter(context: ctx)
        guard let wBuf = ctx.device.makeBuffer(bytes: packed.packed,
                                               length: packed.packed.count,
                                               options: .storageModeShared),
              let sBuf = packed.scales.withUnsafeBufferPointer({ p in
                  ctx.device.makeBuffer(bytes: p.baseAddress!,
                                        length: p.count * 2,
                                        options: .storageModeShared)
              }),
              let bBuf = packed.biases.withUnsafeBufferPointer({ p in
                  ctx.device.makeBuffer(bytes: p.baseAddress!,
                                        length: p.count * 2,
                                        options: .storageModeShared)
              }),
              let xBuf = Fp16Buffer.make(ctx.device, halves: x),
              let yBuf = Fp16Buffer.make(ctx.device, count: 1),
              let sgBuf = Fp16Buffer.make(ctx.device, count: 1)
        else {
            Issue.record("shared gate alloc failed"); return
        }

        let cb = ctx.queue.makeCommandBuffer()!
        gemv.encode(commandBuffer: cb, weights: wBuf, scales: sBuf,
                    biases: bBuf, x: xBuf, y: yBuf, m: 1, n: UInt32(n))
        router.encodeSigmoid(commandBuffer: cb, x: yBuf, out: sgBuf, count: 1)
        cb.commit(); cb.waitUntilCompleted()

        // Reference: FP32 GEMV on the dequantized row, narrowed to FP16 like
        // the kernel's y buffer, then the FP16 sigmoid.
        let dot = DequantInt4GemvRef.apply(weightRows: [row],
                                           x: x.map { Float($0) }, n: n)[0]
        let expected = 1.0 / (1.0 + exp(-Double(Float16(dot))))
        let actual = Fp16Buffer.read(sgBuf, count: 1)[0]
        let rel = RelError.boundedRel(actual: [actual],
                                      reference: [Float(expected)],
                                      absFloor: 1e-3)
        Self.note("shared gate n=\(n) sg=\(actual)", rel)
        #expect(rel < Tolerance.fp16Reduction,
                "shared gate n=\(n): rel=\(rel)")
    }

    @Test func sharedGate_small() throws {
        try Self.runSharedGate(n: 128, seed: 0x14D0)
    }

    @Test func sharedGate_real() throws {
        // 3.5 "Blocco MoE": W_sg is 1 x 2048 at 4 bits, sg = sigmoid(W_sg*x).
        try Self.runSharedGate(n: 2048, seed: 0x14D2)
    }

    @Test func gatedNorm_small() throws {
        for t in [1, 7] {
            try Self.runGated(headDim: 16, numHeads: 3, tokens: t,
                              seed: 0x14A0 + UInt64(t))
        }
    }

    @Test func gatedNorm_real() throws {
        // 3.2 "Layer lineare": Hv = 32 value heads of dv = 128, T > 1 is a
        // prefill chunk.
        for t in [1, 7] {
            try Self.runGated(headDim: 128, numHeads: 32, tokens: t,
                              seed: 0x14A2 + UInt64(t))
        }
    }
}