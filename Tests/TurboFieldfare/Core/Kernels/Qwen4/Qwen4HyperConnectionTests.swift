import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Compares the S13 Qwen4 hyper-connection kernels against the CPU
/// references in `Qwen4HyperRef`, and the full Gated Residual chain
/// (norm -> int4 GEMV -> act -> int4 GEMV -> mix -> inject) against the
/// FP32 reference composition with the same quantized weights.
///
/// Small shapes are 4 slices x 64 with rank 16 (the plan's "4 x 64,
/// rango 16"); real shapes are sliceDim 2048, hcCount 4, rank 256,
/// dLen 260 (3.5). T = 1 is decode, T = 7 a small prefill. The projections
/// reuse `DequantInt4GEMV`, which accepts m = 260/256 and n = 8192/256, so
/// the chain exercises the production path. Tolerances per contract C8:
/// FP16 outputs within the existing Tolerances, FP32 `H` within 1e-4
/// relative.
@Suite struct Qwen4HyperConnectionTests {

    private static let eps: Float = 1e-6
    private struct AllocFailure: Error {}

    // MARK: - Helpers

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

    /// S13 report measurements: prints the relative error of every check.
    private static func note(_ label: String, _ rel: Float) {
        print("S13-MEASURE \(label): rel=\(rel)")
    }

    /// Pack quantized rows into the flat buffers `DequantInt4GEMV` binds.
    private static func packRows(_ rows: [Quantization.Int4AffineRow])
        -> (packed: [UInt8], scales: [UInt16], biases: [UInt16]) {
        let m = rows.count
        let n2 = rows[0].packed.count
        let s  = rows[0].scales.count
        var packed = [UInt8](repeating: 0, count: m * n2)
        var scales = [UInt16](repeating: 0, count: m * s)
        var biases = [UInt16](repeating: 0, count: m * s)
        for row in 0..<m {
            for i in 0..<n2 { packed[row * n2 + i] = rows[row].packed[i] }
            for i in 0..<s {
                scales[row * s + i] = rows[row].scales[i]
                biases[row * s + i] = rows[row].biases[i]
            }
        }
        return (packed, scales, biases)
    }

    private static func u16Buffer(_ ctx: MetalContext, _ values: [UInt16]) throws -> MTLBuffer {
        guard let buf = values.withUnsafeBufferPointer({ p in
            ctx.device.makeBuffer(bytes: p.baseAddress!,
                                  length: values.count * MemoryLayout<UInt16>.size,
                                  options: .storageModeShared)
        }) else {
            Issue.record("BF16 side alloc failed")
            throw AllocFailure()
        }
        return buf
    }

    // MARK: - qwen4_hc_tile

    private static func runTile(sliceDim: Int, hcCount: Int, tokens: Int,
                                seed: UInt64) throws {
        var rng = SeedTree(seed).key("hc-tile-\(sliceDim)-\(tokens)")
        let e = (0..<tokens * sliceDim).map { _ in Float16(rng.uniform(-1.0, 1.0)) }

        let ctx = try MetalContext()
        let kernel = try Qwen4HyperConnection(context: ctx)
        guard let eBuf = Fp16Buffer.make(ctx.device, halves: e) else {
            Issue.record("e alloc failed"); return
        }
        let hBuf = try fp32Buffer(ctx, [Float](repeating: 0,
                                               count: tokens * hcCount * sliceDim))

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeTile(commandBuffer: cb, e: eBuf, H: hBuf,
                          sliceDim: UInt32(sliceDim), hcCount: hcCount,
                          tokens: tokens)
        cb.commit(); cb.waitUntilCompleted()

        let ref = Qwen4HyperRef.tile(embedding: e.map { Float($0) },
                                     sliceDim: sliceDim, hcCount: hcCount)
        let actual = readFp32(hBuf, tokens * hcCount * sliceDim)
        let rel = RelError.compute(actual: actual, reference: ref)
        Self.note("tile sliceDim=\(sliceDim) T=\(tokens)", rel)
        // An exact FP16 -> FP32 copy: only the reference indexing could differ.
        #expect(rel <= 1e-4,
                "tile sliceDim=\(sliceDim) T=\(tokens): rel=\(rel)")
    }

    @Test func hcTile_small() throws {
        for t in [1, 7] {
            try Self.runTile(sliceDim: 64, hcCount: 4, tokens: t,
                             seed: 0x13A0 + UInt64(t))
        }
    }

    @Test func hcTile_real() throws {
        for t in [1, 7] {
            try Self.runTile(sliceDim: 2048, hcCount: 4, tokens: t,
                             seed: 0x13A2 + UInt64(t))
        }
    }

    // MARK: - qwen4_hc_norm

    private static func runNorm(sliceDim: Int, hcCount: Int, tokens: Int,
                                seed: UInt64) throws {
        var rng = SeedTree(seed).key("hc-norm-\(sliceDim)-\(tokens)")
        let h = (0..<tokens * hcCount * sliceDim).map { _ in rng.uniform(-1.0, 1.0) }
        let w = (0..<hcCount * sliceDim).map { _ in rng.uniform(0.5, 1.5) }

        let ctx = try MetalContext()
        let kernel = try Qwen4HyperConnection(context: ctx)
        let (wBuf, wRef) = try bf16WeightBuffer(ctx, w)
        let hBuf = try fp32Buffer(ctx, h)
        guard let nBuf = Fp16Buffer.make(ctx.device,
                                         count: tokens * hcCount * sliceDim) else {
            Issue.record("n alloc failed"); return
        }

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeNorm(commandBuffer: cb, H: hBuf, weight: wBuf, out: nBuf,
                          sliceDim: UInt32(sliceDim), hcCount: hcCount,
                          tokens: tokens, eps: eps)
        cb.commit(); cb.waitUntilCompleted()

        let ref = Qwen4HyperRef.rmsNormG(h: h, weight: wRef,
                                         sliceDim: sliceDim, hcCount: hcCount,
                                         eps: eps)
        let actual = Fp16Buffer.read(nBuf, count: tokens * hcCount * sliceDim)
        let rel = RelError.compute(actual: actual, reference: ref)
        Self.note("norm sliceDim=\(sliceDim) T=\(tokens)", rel)
        #expect(rel < Tolerance.fp16Reduction,
                "norm sliceDim=\(sliceDim) T=\(tokens): rel=\(rel)")
    }

    @Test func hcNorm_small() throws {
        for t in [1, 7] {
            try Self.runNorm(sliceDim: 64, hcCount: 4, tokens: t,
                             seed: 0x13B0 + UInt64(t))
        }
    }

    @Test func hcNorm_real() throws {
        for t in [1, 7] {
            try Self.runNorm(sliceDim: 2048, hcCount: 4, tokens: t,
                             seed: 0x13B2 + UInt64(t))
        }
    }

    // MARK: - qwen4_hc_act

    private static func runAct(lowRank: Int, hcCount: Int, tokens: Int,
                               mixer: Bool, seed: UInt64) throws {
        var rng = SeedTree(seed).key("hc-act-\(lowRank)-\(mixer)-\(tokens)")
        let dLen = lowRank + (mixer ? 0 : hcCount)
        let d = (0..<tokens * dLen).map { _ in Float16(rng.uniform(-2.0, 2.0)) }

        let ctx = try MetalContext()
        let kernel = try Qwen4HyperConnection(context: ctx)
        guard let dBuf = Fp16Buffer.make(ctx.device, halves: d),
              let aBuf = Fp16Buffer.make(ctx.device, count: tokens * lowRank)
        else {
            Issue.record("act alloc failed"); return
        }
        var injBuf: MTLBuffer? = nil
        if !mixer {
            injBuf = try fp32Buffer(ctx, [Float](repeating: 0,
                                                 count: tokens * hcCount))
        }

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeAct(commandBuffer: cb, d: dBuf, a: aBuf,
                         inj: injBuf, dLen: UInt32(dLen),
                         lowRank: UInt32(lowRank), hcCount: hcCount,
                         tokens: tokens, mixer: mixer)
        cb.commit(); cb.waitUntilCompleted()

        // The reference act works on one token at a time.
        let dRef = d.map { Float($0) }
        var aRef = [Float]()
        var injRef = [Float]()
        for t in 0..<tokens {
            let row = Array(dRef[(t * dLen)...((t + 1) * dLen - 1)])
            let (aT, injT) = Qwen4HyperRef.act(d: row, lowRank: lowRank,
                                               hcCount: hcCount)
            aRef += aT
            injRef += injT
        }
        let actualA = Fp16Buffer.read(aBuf, count: tokens * lowRank)
        let relA = RelError.compute(actual: actualA, reference: aRef)
        Self.note("act lowRank=\(lowRank) mixer=\(mixer) T=\(tokens)", relA)
        #expect(relA < Tolerance.fp16Reduction,
                "act lowRank=\(lowRank) mixer=\(mixer) T=\(tokens): relA=\(relA)")
        if !mixer {
            let actualInj = readFp32(injBuf!, tokens * hcCount)
            let relInj = RelError.compute(actual: actualInj, reference: injRef)
            Self.note("act-inj lowRank=\(lowRank) T=\(tokens)", relInj)
            #expect(relInj <= 1e-4,
                    "act inj lowRank=\(lowRank) T=\(tokens): relInj=\(relInj)")
        }
    }

    @Test func hcAct_small() throws {
        for t in [1, 7] {
            try Self.runAct(lowRank: 16, hcCount: 4, tokens: t, mixer: false,
                            seed: 0x13C0 + UInt64(t))
        }
    }

    @Test func hcAct_real() throws {
        for t in [1, 7] {
            try Self.runAct(lowRank: 256, hcCount: 4, tokens: t, mixer: false,
                            seed: 0x13C2 + UInt64(t))
        }
    }

    @Test func hcAct_mixer() throws {
        // Final-mixer variant: lowRank rows of d, no inject output.
        try Self.runAct(lowRank: 16, hcCount: 4, tokens: 1, mixer: true,
                        seed: 0x13C4)
        try Self.runAct(lowRank: 256, hcCount: 4, tokens: 7, mixer: true,
                        seed: 0x13C5)
    }

    // MARK: - qwen4_hc_mix

    private static func runMix(sliceDim: Int, hcCount: Int, tokens: Int,
                               seed: UInt64) throws {
        var rng = SeedTree(seed).key("hc-mix-\(sliceDim)-\(tokens)")
        let row = hcCount * sliceDim
        let g = (0..<tokens * row).map { _ in Float16(rng.uniform(-3.0, 3.0)) }
        let n = (0..<tokens * row).map { _ in Float16(rng.uniform(-1.0, 1.0)) }

        let ctx = try MetalContext()
        let kernel = try Qwen4HyperConnection(context: ctx)
        guard let gBuf = Fp16Buffer.make(ctx.device, halves: g),
              let nBuf = Fp16Buffer.make(ctx.device, halves: n),
              let xBuf = Fp16Buffer.make(ctx.device, count: tokens * sliceDim)
        else {
            Issue.record("mix alloc failed"); return
        }

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeMix(commandBuffer: cb, g: gBuf, n: nBuf, x: xBuf,
                         sliceDim: UInt32(sliceDim), hcCount: hcCount,
                         tokens: tokens)
        cb.commit(); cb.waitUntilCompleted()

        let ref = Qwen4HyperRef.mix(g: g.map { Float($0) },
                                    n: n.map { Float($0) },
                                    sliceDim: sliceDim, hcCount: hcCount)
        let actual = Fp16Buffer.read(xBuf, count: tokens * sliceDim)
        let rel = RelError.compute(actual: actual, reference: ref)
        Self.note("mix sliceDim=\(sliceDim) T=\(tokens)", rel)
        #expect(rel < Tolerance.fp16Reduction,
                "mix sliceDim=\(sliceDim) T=\(tokens): rel=\(rel)")
    }

    @Test func hcMix_small() throws {
        for t in [1, 7] {
            try Self.runMix(sliceDim: 64, hcCount: 4, tokens: t,
                            seed: 0x13D0 + UInt64(t))
        }
    }

    @Test func hcMix_real() throws {
        for t in [1, 7] {
            try Self.runMix(sliceDim: 2048, hcCount: 4, tokens: t,
                            seed: 0x13D2 + UInt64(t))
        }
    }

    // MARK: - qwen4_hc_inject

    private static func runInject(sliceDim: Int, hcCount: Int, tokens: Int,
                                  seed: UInt64) throws {
        var rng = SeedTree(seed).key("hc-inject-\(sliceDim)-\(tokens)")
        let h0 = (0..<tokens * hcCount * sliceDim).map { _ in rng.uniform(-1.0, 1.0) }
        let inj = (0..<tokens * hcCount).map { _ in rng.uniform(-2.0, 2.0) }
        let y = (0..<tokens * sliceDim).map { _ in Float16(rng.uniform(-1.0, 1.0)) }

        let ctx = try MetalContext()
        let kernel = try Qwen4HyperConnection(context: ctx)
        let hBuf = try fp32Buffer(ctx, h0)
        let injBuf = try fp32Buffer(ctx, inj)
        guard let yBuf = Fp16Buffer.make(ctx.device, halves: y) else {
            Issue.record("inject alloc failed"); return
        }

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeInject(commandBuffer: cb, H: hBuf, inj: injBuf, y: yBuf,
                            sliceDim: UInt32(sliceDim), hcCount: hcCount,
                            tokens: tokens)
        cb.commit(); cb.waitUntilCompleted()

        let ref = Qwen4HyperRef.inject(h: h0, inj: inj,
                                       y: y.map { Float($0) },
                                       sliceDim: sliceDim, hcCount: hcCount)
        let actual = readFp32(hBuf, tokens * hcCount * sliceDim)
        let rel = RelError.compute(actual: actual, reference: ref)
        Self.note("inject sliceDim=\(sliceDim) T=\(tokens)", rel)
        #expect(rel <= 1e-4,
                "inject sliceDim=\(sliceDim) T=\(tokens): rel=\(rel)")
    }

    @Test func hcInject_small() throws {
        for t in [1, 7] {
            try Self.runInject(sliceDim: 64, hcCount: 4, tokens: t,
                               seed: 0x13E0 + UInt64(t))
        }
    }

    @Test func hcInject_real() throws {
        for t in [1, 7] {
            try Self.runInject(sliceDim: 2048, hcCount: 4, tokens: t,
                               seed: 0x13E2 + UInt64(t))
        }
    }

    // MARK: - Full Gated Residual chain

    /// One GR's weights: BF16 norm, quantized int4 W_down/W_up plus the
    /// device buffers and the FP32 dequantized rows the reference uses.
    private struct GRFixtures {
        let normBuf: MTLBuffer
        let normRef: [Float]
        let downRows: [Quantization.Int4AffineRow]
        let upRows: [Quantization.Int4AffineRow]
        let downDeq: [[Float]]
        let upDeq: [[Float]]
        let wDown: MTLBuffer
        let downScales: MTLBuffer
        let downBiases: MTLBuffer
        let wUp: MTLBuffer
        let upScales: MTLBuffer
        let upBiases: MTLBuffer
    }

    private static func grFixtures(ctx: MetalContext,
                                   sliceDim: Int, hcCount: Int, lowRank: Int,
                                   produceInject: Bool,
                                   rng: inout SplitMix64) throws -> GRFixtures {
        let dLen = lowRank + (produceInject ? hcCount : 0)
        let normF = (0..<hcCount * sliceDim).map { _ in rng.uniform(0.5, 1.5) }
        let (normBuf, normRef) = try bf16WeightBuffer(ctx, normF)

        // W_down is (lowRank + hcCount) x (hcCount * sliceDim): the GEMV
        // input is the full RMSNormG output, one row per output value.
        let nWidth = hcCount * sliceDim
        var downRows = [Quantization.Int4AffineRow]()
        downRows.reserveCapacity(dLen)
        for _ in 0..<dLen {
            let raw = (0..<nWidth).map { _ in rng.uniform(-0.5, 0.5) }
            downRows.append(Quantization.quantizeInt4Affine(raw))
        }
        // W_up is (hcCount * sliceDim) x lowRank.
        var upRows = [Quantization.Int4AffineRow]()
        upRows.reserveCapacity(nWidth)
        for _ in 0..<nWidth {
            let raw = (0..<lowRank).map { _ in rng.uniform(-0.5, 0.5) }
            upRows.append(Quantization.quantizeInt4Affine(raw))
        }
        let downPacked = packRows(downRows)
        let upPacked = packRows(upRows)
        let wDown = try u8Buffer(ctx, downPacked.packed)
        let wUp = try u8Buffer(ctx, upPacked.packed)
        return GRFixtures(normBuf: normBuf, normRef: normRef,
                          downRows: downRows, upRows: upRows,
                          downDeq: downRows.map {
                              Quantization.dequantizeInt4Affine($0, n: nWidth)
                          },
                          upDeq: upRows.map {
                              Quantization.dequantizeInt4Affine($0, n: lowRank)
                          },
                          wDown: wDown,
                          downScales: try u16Buffer(ctx, downPacked.scales),
                          downBiases: try u16Buffer(ctx, downPacked.biases),
                          wUp: wUp,
                          upScales: try u16Buffer(ctx, upPacked.scales),
                          upBiases: try u16Buffer(ctx, upPacked.biases))
    }

    private static func u8Buffer(_ ctx: MetalContext, _ values: [UInt8]) throws -> MTLBuffer {
        guard let buf = values.withUnsafeBufferPointer({ p in
            ctx.device.makeBuffer(bytes: p.baseAddress!,
                                  length: values.count,
                                  options: .storageModeShared)
        }) else {
            Issue.record("weight alloc failed")
            throw AllocFailure()
        }
        return buf
    }

    /// The full chain over `tokens` tokens and `grCount` Gated Residuals:
    /// norm -> W_down GEMV -> act -> W_up GEMV -> mix -> inject, on real
    /// shapes (2048 / 4 / 256 / 260). The reference rounds every
    /// inter-kernel buffer to FP16, like the device contract (D5), so the
    /// only differences left are reduction orders and transcendentals.
    private static func runGRChain(tokens: Int, grCount: Int,
                                   produceInject: Bool,
                                   sliceDim: Int = 2048, hcCount: Int = 4,
                                   lowRank: Int = 256,
                                   seed: UInt64) throws {
        let dLen = lowRank + (produceInject ? hcCount : 0)
        let row = hcCount * sliceDim
        let ctx = try MetalContext()
        var rng = SeedTree(seed).key("hc-chain-\(tokens)-\(grCount)-\(produceInject)")
        var fixes = [GRFixtures]()
        fixes.reserveCapacity(grCount)
        for _ in 0..<grCount {
            fixes.append(try grFixtures(ctx: ctx,
                                        sliceDim: sliceDim, hcCount: hcCount,
                                        lowRank: lowRank,
                                        produceInject: produceInject,
                                        rng: &rng))
        }
        let h0 = (0..<tokens * row).map { _ in rng.uniform(-1.0, 1.0) }

        let kernel = try Qwen4HyperConnection(context: ctx)
        let gemv = try DequantInt4GEMV(context: ctx)
        let hBuf = try fp32Buffer(ctx, h0)
        guard let nBuf = Fp16Buffer.make(ctx.device, count: tokens * row),
              let dBuf = Fp16Buffer.make(ctx.device, count: tokens * dLen),
              let aBuf = Fp16Buffer.make(ctx.device, count: tokens * lowRank),
              let gBuf = Fp16Buffer.make(ctx.device, count: tokens * row),
              let xBuf = Fp16Buffer.make(ctx.device, count: tokens * sliceDim)
        else {
            Issue.record("chain alloc failed"); return
        }
        var injBuf: MTLBuffer? = nil
        if produceInject {
            injBuf = try fp32Buffer(ctx, [Float](repeating: 0,
                                                 count: tokens * hcCount))
        }

        let cb = ctx.queue.makeCommandBuffer()!
        for fx in fixes {
            kernel.encodeNorm(commandBuffer: cb, H: hBuf, weight: fx.normBuf,
                              out: nBuf, sliceDim: UInt32(sliceDim),
                              hcCount: hcCount, tokens: tokens, eps: eps)
            for t in 0..<tokens {
                gemv.encode(commandBuffer: cb, weights: fx.wDown,
                            scales: fx.downScales, biases: fx.downBiases,
                            x: nBuf, xOffset: t * row * 2,
                            y: dBuf, yOffset: t * dLen * 2,
                            m: UInt32(dLen), n: UInt32(row))
            }
            kernel.encodeAct(commandBuffer: cb, d: dBuf, a: aBuf,
                             inj: injBuf, dLen: UInt32(dLen),
                             lowRank: UInt32(lowRank), hcCount: hcCount,
                             tokens: tokens, mixer: !produceInject)
            for t in 0..<tokens {
                gemv.encode(commandBuffer: cb, weights: fx.wUp,
                            scales: fx.upScales, biases: fx.upBiases,
                            x: aBuf, xOffset: t * lowRank * 2,
                            y: gBuf, yOffset: t * row * 2,
                            m: UInt32(row), n: UInt32(lowRank))
            }
            kernel.encodeMix(commandBuffer: cb, g: gBuf, n: nBuf, x: xBuf,
                             sliceDim: UInt32(sliceDim), hcCount: hcCount,
                             tokens: tokens)
            if produceInject {
                kernel.encodeInject(commandBuffer: cb, H: hBuf,
                                    inj: injBuf!, y: xBuf,
                                    sliceDim: UInt32(sliceDim),
                                    hcCount: hcCount, tokens: tokens)
            }
        }
        cb.commit(); cb.waitUntilCompleted()

        // Reference: same quantized weights dequantized in FP32, FP16
        // rounding at every inter-kernel boundary. x/inj buffers hold the
        // LAST GR's values (each GR overwrites them), so the reference
        // keeps only the last GR's x/inj per token too.
        var refH = h0
        var refX = [Float]()
        var refInj = [Float]()
        for t in 0..<tokens {
            var hRow = Array(h0[(t * row)..<((t + 1) * row)])
            var lastX = [Float]()
            var lastInj = [Float]()
            for fx in fixes {
                let n = r16(Qwen4HyperRef.rmsNormG(h: hRow, weight: fx.normRef,
                                                   sliceDim: sliceDim,
                                                   hcCount: hcCount, eps: eps))
                let d = r16(Qwen4HyperRef.matvec(rows: fx.downDeq, x: n))
                let (a, inj) = Qwen4HyperRef.act(d: d, lowRank: lowRank,
                                                 hcCount: hcCount)
                let g = r16(Qwen4HyperRef.matvec(rows: fx.upDeq, x: r16(a)))
                let x = r16(Qwen4HyperRef.mix(g: g, n: n, sliceDim: sliceDim,
                                              hcCount: hcCount))
                if produceInject {
                    hRow = Qwen4HyperRef.inject(h: hRow, inj: inj, y: x,
                                                sliceDim: sliceDim,
                                                hcCount: hcCount)
                    lastInj = inj
                }
                lastX = x
            }
            refX += lastX
            refInj += lastInj
            refH.replaceSubrange((t * row)..<((t + 1) * row), with: hRow)
        }

        let actualH = readFp32(hBuf, tokens * row)
        let relH = RelError.compute(actual: actualH, reference: refH)
        Self.note("chain-H T=\(tokens) gr=\(grCount) inj=\(produceInject)", relH)
        // Chained comparison: the chain passes through two int4 GEMVs and
        // FP16 intermediate buffers, so reduction-order differences can
        // flip an FP16 rounding boundary and move one element by an ulp.
        // C8's fp16ChainedReduction is the tolerance for multi-stage
        // comparisons; the single-kernel FP32 H writes (tile, inject) are
        // held to 1e-4 in their own tests. Measured: ~1.4e-4..2.2e-4
        // (1 GR), ~4.5e-4..9.8e-4 (3 GRs).
        #expect(relH < Tolerance.fp16ChainedReduction,
                "chain H T=\(tokens) gr=\(grCount) inj=\(produceInject): relH=\(relH)")
        let actualX = Fp16Buffer.read(xBuf, count: tokens * sliceDim)
        let relX = RelError.compute(actual: actualX, reference: refX)
        Self.note("chain-X T=\(tokens) gr=\(grCount) inj=\(produceInject)", relX)
        #expect(relX < Tolerance.fp16ChainedReduction,
                "chain x T=\(tokens) gr=\(grCount) inj=\(produceInject): relX=\(relX)")
        if produceInject {
            let actualInj = readFp32(injBuf!, tokens * hcCount)
            let relInj = RelError.compute(actual: actualInj, reference: refInj)
            Self.note("chain-inj T=\(tokens) gr=\(grCount)", relInj)
            // Same chained argument as H: inj derives from the FP16 GEMV
            // output d, whose rounding-boundary flips move one inj element
            // by an ulp. Measured: ~4.1e-4 (3 GRs). The act kernel's own
            // test holds inj to 1e-4 with a directly supplied d.
            #expect(relInj < Tolerance.fp16ChainedReduction,
                    "chain inj T=\(tokens) gr=\(grCount): relInj=\(relInj)")
        }
    }

    @Test func gatedResidualChain_real_inject() throws {
        // One GR with inject, decode and prefill.
        try Self.runGRChain(tokens: 1, grCount: 1, produceInject: true,
                            seed: 0x13F0)
        try Self.runGRChain(tokens: 7, grCount: 1, produceInject: true,
                            seed: 0x13F1)
    }

    @Test func gatedResidualChain_real_mixer() throws {
        // The final mixer: 256-row W_down, no inject.
        try Self.runGRChain(tokens: 1, grCount: 1, produceInject: false,
                            seed: 0x13F2)
        try Self.runGRChain(tokens: 7, grCount: 1, produceInject: false,
                            seed: 0x13F3)
    }

    @Test func gatedResidualChain_real_threeGR() throws {
        // Three chained GRs with inject: the plan's "catena di 3 GR + inject".
        try Self.runGRChain(tokens: 1, grCount: 3, produceInject: true,
                            seed: 0x13F4)
        try Self.runGRChain(tokens: 7, grCount: 3, produceInject: true,
                            seed: 0x13F5)
    }
}