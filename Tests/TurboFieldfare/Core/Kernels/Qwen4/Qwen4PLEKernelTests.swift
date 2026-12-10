import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// S16 steps 3–4: the Qwen4 PLE kernels (`qwen4_ple.metal` / `Qwen4PLE`)
/// against the CPU references `Qwen4PLERef` and `Qwen4HyperRef.rmsNormG`.
///
/// Shapes: small (sliceDim 64, channels 300) and real (sliceDim 2048,
/// hcCount 4, channels 8192, conv kernel 4 dilation 3, state [9][8192]).
/// T = 1 (decode), 5 and 20, plus 20 tokens split into 4 calls of 5 with
/// the conv state carried between the calls. Tolerances per C8: FP16
/// outputs within `Tolerance`, the FP32 conv output, `H` and the state
/// within 1e-4 relative.
@Suite struct Qwen4PLEKernelTests {

    private static let eps: Float = 1e-6
    private struct AllocFailure: Error {}

    // MARK: - Helpers (the S13/S15 test patterns)

    private static func fp32Buffer(_ ctx: MetalContext,
                                   _ values: [Float]) throws -> MTLBuffer {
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

    private static func zeroedFP32Buffer(_ ctx: MetalContext, _ count: Int)
        throws -> MTLBuffer {
        guard let buf = ctx.device.makeBuffer(length: count * MemoryLayout<Float>.size,
                                              options: .storageModeShared) else {
            Issue.record("FP32 alloc failed")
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

    /// BF16 buffer for weights, plus the Float values the kernel sees.
    private static func bf16WeightBuffer(_ ctx: MetalContext, _ values: [Float])
        throws -> (MTLBuffer, [Float]) {
        let bits = values.map { Quantization.bf16Bits($0) }
        guard let buf = ctx.device.makeBuffer(length: bits.count * 2,
                                              options: .storageModeShared) else {
            Issue.record("weight alloc failed")
            throw AllocFailure()
        }
        let ptr = buf.contents().bindMemory(to: UInt16.self, capacity: bits.count)
        for i in 0..<bits.count { ptr[i] = bits[i] }
        return (buf, bits.map { Quantization.bf16ToFloat($0) })
    }

    /// Round-trip through FP16: the contract for the inter-kernel buffers.
    private static func r16(_ v: [Float]) -> [Float] {
        v.map { Float(Float16($0)) }
    }

    /// S16 report measurements: prints the error of every check.
    private static func note(_ label: String, _ rel: Float) {
        print("S16-MEASURE \(label): rel=\(rel)")
    }

    // MARK: - qwen4_ple_rmsnorm_f16

    private static func rmsnormCase(sliceDim: Int, hcCount: Int, tokens: Int,
                                    seed: UInt64) throws {
        var rng = SeedTree(seed).key("ple-rmsnorm-\(sliceDim)-\(tokens)")
        let x = (0..<tokens * hcCount * sliceDim)
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }
        let w = (0..<hcCount * sliceDim).map { _ in rng.uniform(-1.0, 1.0) }

        let ctx = try MetalContext()
        let ple = try Qwen4PLE(context: ctx)
        guard let xBuf = Fp16Buffer.make(ctx.device, values: x),
              let outBuf = Fp16Buffer.make(ctx.device, count: x.count) else {
            Issue.record("FP16 alloc failed"); return
        }
        let (wBuf, wVals) = try Self.bf16WeightBuffer(ctx, w)

        let cb = ctx.queue.makeCommandBuffer()!
        ple.encodeRmsnormF16(commandBuffer: cb, x: xBuf, weight: wBuf,
                             out: outBuf, sliceDim: UInt32(sliceDim),
                             hcCount: hcCount, tokens: tokens, eps: Self.eps)
        cb.commit()
        cb.waitUntilCompleted()

        let ref = Qwen4HyperRef.rmsNormG(h: x, weight: wVals,
                                         sliceDim: sliceDim, hcCount: hcCount,
                                         eps: Self.eps)
        let actual = Fp16Buffer.read(outBuf, count: x.count)
        let rel = RelError.compute(actual: actual, reference: Self.r16(ref))
        Self.note("rmsnormF16 sd=\(sliceDim) T=\(tokens)", rel)
        #expect(rel < Tolerance.fp16Reduction,
                "rmsnormF16 sliceDim=\(sliceDim) T=\(tokens): rel=\(rel)")
    }

    @Test func rmsnormF16SmallShapes() throws {
        try Self.rmsnormCase(sliceDim: 64, hcCount: 4, tokens: 1, seed: 1601)
        try Self.rmsnormCase(sliceDim: 64, hcCount: 4, tokens: 5, seed: 1602)
    }

    @Test func rmsnormF16RealShapes() throws {
        try Self.rmsnormCase(sliceDim: 2048, hcCount: 4, tokens: 1, seed: 1603)
        try Self.rmsnormCase(sliceDim: 2048, hcCount: 4, tokens: 5, seed: 1604)
        try Self.rmsnormCase(sliceDim: 2048, hcCount: 4, tokens: 20, seed: 1605)
    }

    // MARK: - qwen4_ple_gate

    private static func gateCase(sliceDim: Int, hcCount: Int, tokens: Int,
                                 seed: UInt64) throws {
        var rng = SeedTree(seed).key("ple-gate-\(sliceDim)-\(tokens)")
        let k = (0..<tokens * hcCount * sliceDim)
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }
        let q = (0..<tokens * hcCount * sliceDim)
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }
        let v = (0..<tokens * sliceDim)
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }

        let ctx = try MetalContext()
        let ple = try Qwen4PLE(context: ctx)
        guard let kBuf = Fp16Buffer.make(ctx.device, values: k),
              let qBuf = Fp16Buffer.make(ctx.device, values: q),
              let vBuf = Fp16Buffer.make(ctx.device, values: v),
              let gBuf = Fp16Buffer.make(ctx.device, count: k.count) else {
            Issue.record("FP16 alloc failed"); return
        }
        let sBuf = try Self.zeroedFP32Buffer(ctx, tokens * hcCount)

        let cb = ctx.queue.makeCommandBuffer()!
        ple.encodeGate(commandBuffer: cb, k: kBuf, q: qBuf, v: vBuf,
                       s: sBuf, G: gBuf, sliceDim: UInt32(sliceDim),
                       hcCount: hcCount, tokens: tokens)
        cb.commit()
        cb.waitUntilCompleted()

        let ref = Qwen4PLERef.gate(k: k, q: q, v: v,
                                   sliceDim: sliceDim, hcCount: hcCount)
        let actualS = Self.readFp32(sBuf, tokens * hcCount)
        let relS = RelError.compute(actual: actualS, reference: ref.s)
        Self.note("gate-s sd=\(sliceDim) T=\(tokens)", relS)
        #expect(relS < Tolerance.fp16ChainedReduction,
                "gate s sliceDim=\(sliceDim) T=\(tokens): rel=\(relS)")

        let actualG = Fp16Buffer.read(gBuf, count: k.count)
        let relG = RelError.compute(actual: actualG, reference: Self.r16(ref.G))
        Self.note("gate-G sd=\(sliceDim) T=\(tokens)", relG)
        #expect(relG < Tolerance.fp16Reduction,
                "gate G sliceDim=\(sliceDim) T=\(tokens): rel=\(relG)")
    }

    @Test func gateSmallShapes() throws {
        try Self.gateCase(sliceDim: 64, hcCount: 4, tokens: 1, seed: 1611)
        try Self.gateCase(sliceDim: 64, hcCount: 4, tokens: 5, seed: 1612)
    }

    @Test func gateRealShapes() throws {
        try Self.gateCase(sliceDim: 2048, hcCount: 4, tokens: 1, seed: 1613)
        try Self.gateCase(sliceDim: 2048, hcCount: 4, tokens: 5, seed: 1614)
        try Self.gateCase(sliceDim: 2048, hcCount: 4, tokens: 20, seed: 1615)
    }

    // MARK: - qwen4_ple_conv_add

    private static func convCase(channels: Int, tokens: Int, splitInto: Int?,
                                 zeroState: Bool, seed: UInt64) throws {
        var rng = SeedTree(seed).key("ple-conv-\(channels)-\(tokens)-\(splitInto ?? 0)")
        let n = (0..<tokens * channels)
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }
        let g = (0..<tokens * channels)
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }
        let w = (0..<channels * 4).map { _ in rng.uniform(-0.5, 0.5) }
        let stateIn: [Float] = zeroState
            ? [Float](repeating: 0, count: 9 * channels)
            : (0..<9 * channels).map { _ in rng.uniform(-1.0, 1.0) }
        let hIn = (0..<tokens * channels).map { _ in rng.uniform(-1.0, 1.0) }

        let ctx = try MetalContext()
        let ple = try Qwen4PLE(context: ctx)
        guard let nBuf = Fp16Buffer.make(ctx.device, values: n),
              let gBuf = Fp16Buffer.make(ctx.device, values: g) else {
            Issue.record("FP16 alloc failed"); return
        }
        let (wBuf, wVals) = try Self.bf16WeightBuffer(ctx, w)
        let stateBuf = try Self.fp32Buffer(ctx, stateIn)
        let hBuf = try Self.fp32Buffer(ctx, hIn)
        let cBuf = try Self.zeroedFP32Buffer(ctx, tokens * channels)

        let cb = ctx.queue.makeCommandBuffer()!
        let calls = splitInto.map { (tokens + $0 - 1) / $0 } ?? 1
        let perCall = splitInto.map { $0 } ?? tokens
        var done = 0
        var call = 0
        while done < tokens {
            let count = min(perCall, tokens - done)
            ple.encodeConvAdd(commandBuffer: cb,
                              N: nBuf, NOffset: done * channels * 2,
                              G: gBuf, GOffset: done * channels * 2,
                              w: wBuf,
                              H: hBuf, HOffset: done * channels * 4,
                              C: cBuf, COffset: done * channels * 4,
                              state: stateBuf,
                              channels: UInt32(channels),
                              tokens: count)
            done += count
            call += 1
        }
        cb.commit()
        cb.waitUntilCompleted()
        #expect(call == calls)

        let ref = Qwen4PLERef.convAdd(n: n, g: g, w: wVals, state: stateIn,
                                      tokens: tokens, channels: channels)
        let actualC = Self.readFp32(cBuf, tokens * channels)
        let relC = RelError.compute(actual: actualC, reference: ref.C)
        Self.note("conv-C ch=\(channels) T=\(tokens) split=\(splitInto ?? 0) zero=\(zeroState)", relC)
        #expect(relC < 1e-4, "conv C: rel=\(relC)")

        let actualH = Self.readFp32(hBuf, tokens * channels)
        var refH = hIn
        for i in 0..<(tokens * channels) {
            refH[i] += ref.pleOut[i]
        }
        let relH = RelError.compute(actual: actualH, reference: refH)
        Self.note("conv-H ch=\(channels) T=\(tokens) split=\(splitInto ?? 0) zero=\(zeroState)", relH)
        #expect(relH < 1e-4, "conv H: rel=\(relH)")

        let actualState = Self.readFp32(stateBuf, 9 * channels)
        let relState = RelError.compute(actual: actualState, reference: ref.state)
        Self.note("conv-state ch=\(channels) T=\(tokens) split=\(splitInto ?? 0) zero=\(zeroState)", relState)
        #expect(relState < 1e-4, "conv state: rel=\(relState)")
    }

    @Test func convSmallShapes() throws {
        try Self.convCase(channels: 300, tokens: 1, splitInto: nil,
                     zeroState: true, seed: 1621)
        try Self.convCase(channels: 300, tokens: 5, splitInto: nil,
                     zeroState: false, seed: 1622)
    }

    @Test func convRealShapes() throws {
        try Self.convCase(channels: 8192, tokens: 1, splitInto: nil,
                     zeroState: true, seed: 1623)
        try Self.convCase(channels: 8192, tokens: 5, splitInto: nil,
                     zeroState: true, seed: 1624)
        try Self.convCase(channels: 8192, tokens: 20, splitInto: nil,
                     zeroState: false, seed: 1625)
    }

    /// The card's split case: 20 tokens in 4 calls of 5, the FP32 state
    /// carried between the calls, real channels.
    @Test func convSplitCallsCarryTheState() throws {
        try Self.convCase(channels: 8192, tokens: 20, splitInto: 5,
                     zeroState: true, seed: 1626)
        try Self.convCase(channels: 8192, tokens: 20, splitInto: 5,
                     zeroState: false, seed: 1627)
    }

    // MARK: - Full PLE chain (wiring, synthetic weights)

    /// The whole block on real dimensions, T = 5: q from the FP32 stream
    /// (S13 kernel through `encodeQueryNorm`), k from an FP16 "GEMV
    /// output", the gate, N and the conv + residual. Synthetic weights;
    /// the golden chain against `layer1_ple.json` lives in
    /// `Qwen4PLEGoldenTests`.
    @Test func pleChainSyntheticMatchesTheReferences() throws {
        let sliceDim = 2048, hcCount = 4, channels = 8192, tokens = 5
        var rng = SeedTree(1631).key("ple-chain")
        let hIn = (0..<tokens * channels).map { _ in rng.uniform(-1.0, 1.0) }
        let kPre = (0..<tokens * channels)
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }
        let v = (0..<tokens * sliceDim)
            .map { _ in Float(Float16(rng.uniform(-1.0, 1.0))) }
        let wKey = (0..<channels).map { _ in rng.uniform(-1.0, 1.0) }
        let wQuery = (0..<channels).map { _ in rng.uniform(-1.0, 1.0) }
        let wConvNorm = (0..<channels).map { _ in rng.uniform(-1.0, 1.0) }
        let convW = (0..<channels * 4).map { _ in rng.uniform(-0.5, 0.5) }

        let ctx = try MetalContext()
        let ple = try Qwen4PLE(context: ctx)
        // H is the FP32 stream (D5); the intermediates are FP16.
        let hStream = try Self.fp32Buffer(ctx, hIn)
        let sBuf = try Self.zeroedFP32Buffer(ctx, tokens * hcCount)
        let cBuf = try Self.zeroedFP32Buffer(ctx, tokens * channels)
        let stateBuf = try Self.zeroedFP32Buffer(ctx, 9 * channels)
        guard let kPreF16 = Fp16Buffer.make(ctx.device, values: kPre),
              let vBuf = Fp16Buffer.make(ctx.device, values: v),
              let q16 = Fp16Buffer.make(ctx.device, count: tokens * channels),
              let k16 = Fp16Buffer.make(ctx.device, count: tokens * channels),
              let g16 = Fp16Buffer.make(ctx.device, count: tokens * channels),
              let n16 = Fp16Buffer.make(ctx.device, count: tokens * channels)
        else { return }
        let (wKeyBuf, wKeyVals) = try Self.bf16WeightBuffer(ctx, wKey)
        let (wQueryBuf, wQueryVals) = try Self.bf16WeightBuffer(ctx, wQuery)
        let (wConvBuf, wConvVals) = try Self.bf16WeightBuffer(ctx, wConvNorm)
        let (convWBuf, convWVals) = try Self.bf16WeightBuffer(ctx, convW)

        let cb = ctx.queue.makeCommandBuffer()!
        ple.encodeQueryNorm(commandBuffer: cb, H: hStream, weight: wQueryBuf,
                            out: q16, sliceDim: UInt32(sliceDim),
                            hcCount: hcCount, tokens: tokens, eps: Self.eps)
        ple.encodeRmsnormF16(commandBuffer: cb, x: kPreF16, weight: wKeyBuf,
                             out: k16, sliceDim: UInt32(sliceDim),
                             hcCount: hcCount, tokens: tokens, eps: Self.eps)
        ple.encodeGate(commandBuffer: cb, k: k16, q: q16, v: vBuf,
                       s: sBuf, G: g16, sliceDim: UInt32(sliceDim),
                       hcCount: hcCount, tokens: tokens)
        ple.encodeRmsnormF16(commandBuffer: cb, x: g16, weight: wConvBuf,
                             out: n16, sliceDim: UInt32(sliceDim),
                             hcCount: hcCount, tokens: tokens, eps: Self.eps)
        ple.encodeConvAdd(commandBuffer: cb, N: n16, G: g16, w: convWBuf,
                          H: hStream, C: cBuf, state: stateBuf,
                          channels: UInt32(channels), tokens: tokens)
        cb.commit()
        cb.waitUntilCompleted()

        // References (FP32, inputs rounded to FP16 like the buffers).
        let qRef = Self.r16(Qwen4HyperRef.rmsNormG(h: hIn, weight: wQueryVals,
                                              sliceDim: sliceDim,
                                              hcCount: hcCount, eps: Self.eps))
        let kRef = Self.r16(Qwen4HyperRef.rmsNormG(h: Self.r16(kPre), weight: wKeyVals,
                                              sliceDim: sliceDim,
                                              hcCount: hcCount, eps: Self.eps))
        let qAct = Fp16Buffer.read(q16, count: tokens * channels)
        let kAct = Fp16Buffer.read(k16, count: tokens * channels)
        let relQ = RelError.compute(actual: qAct, reference: qRef)
        let relK = RelError.compute(actual: kAct, reference: kRef)
        Self.note("chain-q T=\(tokens)", relQ)
        Self.note("chain-k T=\(tokens)", relK)
        #expect(relQ < Tolerance.fp16Reduction, "chain q: rel=\(relQ)")
        #expect(relK < Tolerance.fp16Reduction, "chain k: rel=\(relK)")

        let gateRef = Qwen4PLERef.gate(k: kRef, q: qRef, v: Self.r16(v),
                                       sliceDim: sliceDim, hcCount: hcCount)
        let sAct = Self.readFp32(sBuf, tokens * hcCount)
        let relS = RelError.compute(actual: sAct, reference: gateRef.s)
        let gAct = Fp16Buffer.read(g16, count: tokens * channels)
        let relG = RelError.compute(actual: gAct, reference: Self.r16(gateRef.G))
        Self.note("chain-s T=\(tokens)", relS)
        Self.note("chain-G T=\(tokens)", relG)
        #expect(relS < Tolerance.fp16ChainedReduction, "chain s: rel=\(relS)")
        #expect(relG < Tolerance.fp16Reduction, "chain G: rel=\(relG)")

        let nRef = Self.r16(Qwen4HyperRef.rmsNormG(h: Self.r16(gateRef.G),
                                              weight: wConvVals,
                                              sliceDim: sliceDim,
                                              hcCount: hcCount, eps: Self.eps))
        let nAct = Fp16Buffer.read(n16, count: tokens * channels)
        let relN = RelError.compute(actual: nAct, reference: nRef)
        Self.note("chain-N T=\(tokens)", relN)
        #expect(relN < Tolerance.fp16Reduction, "chain N: rel=\(relN)")

        // The reference conv consumes the kernel-visible N and G (FP16,
        // read back from the buffers) so the comparison isolates the conv
        // kernel itself; the chained FP16 inputs are already covered by
        // the q/k/s/G/N checks above.
        let convRef = Qwen4PLERef.convAdd(n: nAct, g: gAct, w: convWVals,
                                          state: [Float](repeating: 0,
                                                         count: 9 * channels),
                                          tokens: tokens, channels: channels)
        let cAct = Self.readFp32(cBuf, tokens * channels)
        let relC = RelError.compute(actual: cAct, reference: convRef.C)
        let hAct = Self.readFp32(hStream, tokens * channels)
        var hRef = hIn
        for i in 0..<(tokens * channels) { hRef[i] += convRef.pleOut[i] }
        let relH = RelError.compute(actual: hAct, reference: hRef)
        let stateAct = Self.readFp32(stateBuf, 9 * channels)
        let relState = RelError.compute(actual: stateAct, reference: convRef.state)
        Self.note("chain-C T=\(tokens)", relC)
        Self.note("chain-H T=\(tokens)", relH)
        Self.note("chain-state T=\(tokens)", relState)
        #expect(relC < 1e-4, "chain C: rel=\(relC)")
        #expect(relH < Tolerance.fp16ChainedReduction, "chain H: rel=\(relH)")
        #expect(relState < 1e-4, "chain state: rel=\(relState)")
    }
}