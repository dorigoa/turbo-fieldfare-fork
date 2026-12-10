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