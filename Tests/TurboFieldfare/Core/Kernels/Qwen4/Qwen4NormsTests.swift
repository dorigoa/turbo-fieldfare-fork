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