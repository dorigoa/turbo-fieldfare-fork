import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// GPU-versus-CPU tests for the Qwen4 S15 precise RoPE kernels
/// (`qwen4_rope.metal` / `Qwen4Rope`): the sine/cosine helper against a
/// `Double` reference at positions up to 2^20 - 1, the FP16 in-place
/// rotation against `Qwen4RopeRef`, and the S9 golden
/// `Tests/Qwen4Fixtures/model/rope.json` (the `float64` column asserted,
/// the `mlx` column only noted: it comes from `mx.fast.rope`).
@Suite struct Qwen4RopeTests {

    private struct AllocFailure: Error {}

    // MARK: - Helpers

    private static func fp32Buffer(_ ctx: MetalContext,
                                   _ values: [Float]) -> MTLBuffer? {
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

    private static func u32Buffer(_ ctx: MetalContext,
                                  _ values: [UInt32]) -> MTLBuffer? {
        guard let buf = values.withUnsafeBufferPointer({ p in
            ctx.device.makeBuffer(bytes: p.baseAddress!,
                                  length: values.count * MemoryLayout<UInt32>.size,
                                  options: .storageModeShared)
        }) else {
            Issue.record("UInt32 alloc failed")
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

    /// S15 report measurements: prints the max absolute error of a check.
    private static func note(_ label: String, _ maxAbs: Float) {
        print("S15-MEASURE \(label): maxAbs=\(maxAbs)")
    }

    /// The fixture positions of `rope.json` plus the S15 card's list.
    private static let cardPositions: [Int] =
        [0, 1, 3, 4_095, 65_535, 262_143, 524_287, 1_048_575]

    // MARK: - qwen4_rope_cossin_f32 vs Double

    @Test func cossinPreciseUpTo1M() throws {
        var rng = SeedTree(15).key("rope-cossin-random")
        var positions = Self.cardPositions
        positions += (0..<1_000).map { _ in Int(rng.next() % 1_048_576) }

        let invFreq = Qwen4RopeRef.invFreq()
        let ctx = try MetalContext()
        let kernel = try Qwen4Rope(context: ctx)
        guard let posBuf = Self.u32Buffer(ctx, positions.map { UInt32($0) }),
              let invBuf = Self.fp32Buffer(ctx, invFreq),
              let sinBuf = ctx.device.makeBuffer(
                  length: positions.count * 32 * MemoryLayout<Float>.size,
                  options: .storageModeShared),
              let cosBuf = ctx.device.makeBuffer(
                  length: positions.count * 32 * MemoryLayout<Float>.size,
                  options: .storageModeShared)
        else {
            Issue.record("cossin alloc failed"); return
        }

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodeCossinF32(commandBuffer: cb, positions: posBuf,
                               invFreq: invBuf, rows: positions.count,
                               sin: sinBuf, cos: cosBuf)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let sinOut = Self.readFp32(sinBuf, positions.count * 32)
        let cosOut = Self.readFp32(cosBuf, positions.count * 32)
        var maxSinErr: Float = 0
        var maxCosErr: Float = 0
        for (row, p) in positions.enumerated() {
            for i in 0..<32 {
                let ref = Qwen4RopeRef.cossin(position: p, invFreq: invFreq,
                                              index: i)
                let k = row * 32 + i
                maxSinErr = max(maxSinErr, abs(Float(ref.sin) - sinOut[k]))
                maxCosErr = max(maxCosErr, abs(Float(ref.cos) - cosOut[k]))
            }
        }
        Self.note("cossin positions=card+1000random (max p=1048575)",
                  max(maxSinErr, maxCosErr))
        // C8: precise RoPE against the Double reference with the same FP32
        // angle, absolute <= 1e-5; the S15 card asks 1e-6.
        #expect(maxSinErr <= 1e-6, "sin maxAbs=\(maxSinErr)")
        #expect(maxCosErr <= 1e-6, "cos maxAbs=\(maxCosErr)")

        // The card's table itself, position by position, for the report.
        for p in Self.cardPositions {
            var rowSin: Float = 0
            var rowCos: Float = 0
            for i in 0..<32 {
                let ref = Qwen4RopeRef.cossin(position: p, invFreq: invFreq,
                                              index: i)
                let k = positions.firstIndex(of: p)! * 32 + i
                rowSin = max(rowSin, abs(Float(ref.sin) - sinOut[k]))
                rowCos = max(rowCos, abs(Float(ref.cos) - cosOut[k]))
            }
            Self.note("cossin position=\(p)", max(rowSin, rowCos))
        }
    }

    // MARK: - qwen4_rope_precise vs CPU (FP16 in place)

    private static func runRotation(headDim: Int,
                                    numHeads: Int,
                                    tokens: Int,
                                    seed: UInt64) throws {
        var rng = SeedTree(seed).key("rope-\(headDim)-\(numHeads)-\(tokens)")
        let count = tokens * numHeads * headDim
        let x = (0..<count).map { _ in Float16(rng.uniform(-3.0, 3.0)) }
        let positions = (0..<tokens).map { _ in Int(rng.next() % 1_048_576) }
        let invFreq = Qwen4RopeRef.invFreq()

        let ctx = try MetalContext()
        let kernel = try Qwen4Rope(context: ctx)
        guard let xBuf = Fp16Buffer.make(ctx.device, halves: x),
              let posBuf = Self.u32Buffer(ctx, positions.map { UInt32($0) }),
              let invBuf = Self.fp32Buffer(ctx, invFreq)
        else {
            Issue.record("rotation alloc failed"); return
        }

        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodePrecise(commandBuffer: cb, x: xBuf, positions: posBuf,
                             invFreq: invBuf, headDim: UInt32(headDim),
                             numHeads: numHeads, rows: tokens)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let actual = Fp16Buffer.read(xBuf, count: count)
        let ref = Qwen4RopeRef.rotate(x: x.map { Float($0) },
                                      positions: positions,
                                      invFreq: invFreq,
                                      headDim: headDim,
                                      numHeads: numHeads)
        let maxAbs = RelError.maxAbsDiff(actual, ref)
        Self.note("rotation headDim=\(headDim) heads=\(numHeads) T=\(tokens)",
                  maxAbs)
        // S15 card: FP16 rotation against the CPU, absolute <= 2e-3.
        #expect(maxAbs <= 2e-3,
                "headDim=\(headDim) heads=\(numHeads): maxAbs=\(maxAbs)")

        // Dimensions 64 onwards pass through untouched.
        var untouchedMax: Float = 0
        for row in 0..<tokens {
            for head in 0..<numHeads {
                let base = (row * numHeads + head) * headDim
                for i in 64..<headDim {
                    untouchedMax = max(untouchedMax,
                                       abs(actual[base + i] - Float(x[base + i])))
                }
            }
        }
        #expect(untouchedMax == 0, "tail changed: maxAbs=\(untouchedMax)")
    }

    /// 16 query/KV heads of 256 (3.5 "Layer di attention con QSA").
    @Test func rotationRealAttentionHeads() throws {
        try Self.runRotation(headDim: 256, numHeads: 16, tokens: 7, seed: 151)
    }

    /// 4 indexer heads of 128 (3.5 "Indexer QSA").
    @Test func rotationRealIndexerHeads() throws {
        try Self.runRotation(headDim: 128, numHeads: 4, tokens: 7, seed: 152)
    }

    // MARK: - rope.json golden (S9)

    private struct RopeFixture {
        let positions: [Int]
        let invFreq: [Float]
        let input: [Float]        // [T][256] FP32
        let mlx: [Float]          // mx.fast.rope output, noted only
        let float64: [Double]     // 3.5 reference: FP32 angle, Double math
    }

    private static func loadRopeFixture() throws -> RopeFixture {
        let url = Qwen4TestResources.fixtures
            .appendingPathComponent("model/rope.json")
        let data = try Data(contentsOf: url)
        let json = try JSONSerialization.jsonObject(with: data)
        guard let dict = json as? [String: Any],
              let positions = dict["positions"] as? [Int],
              let invDoubles = dict["inv_freq"] as? [Double]
        else {
            Issue.record("rope.json: missing positions/inv_freq")
            throw AllocFailure()
        }
        func floats(_ key: String) -> [Float] {
            guard let arr = dict[key] as? [String: Any],
                  let b64 = arr["f32b64"] as? String,
                  let raw = Data(base64Encoded: b64)
            else {
                Issue.record("rope.json: bad \(key)")
                return []
            }
            return raw.withUnsafeBytes { buf in
                (0..<raw.count / 4).map {
                    buf.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)
                }
            }
        }
        func doubles(_ key: String) -> [Double] {
            guard let arr = dict[key] as? [String: Any],
                  let b64 = arr["f64b64"] as? String,
                  let raw = Data(base64Encoded: b64)
            else {
                Issue.record("rope.json: bad \(key)")
                return []
            }
            return raw.withUnsafeBytes { buf in
                (0..<raw.count / 8).map {
                    buf.loadUnaligned(fromByteOffset: $0 * 8, as: Double.self)
                }
            }
        }
        return RopeFixture(positions: positions,
                           invFreq: invDoubles.map { Float($0) },
                           input: floats("input"),
                           mlx: floats("mlx"),
                           float64: doubles("float64"))
    }

    @Test func ropeGoldenFloat64() throws {
        let fixture = try Self.loadRopeFixture()
        let rows = fixture.positions.count
        #expect(fixture.input.count == rows * 256)
        #expect(fixture.float64.count == rows * 256)
        #expect(fixture.mlx.count == rows * 256)
        #expect(fixture.invFreq.count == 32)

        // The CPU table matches the golden's, up to one FP32 ulp.
        let computed = Qwen4RopeRef.invFreq()
        var invMaxRel: Float = 0
        for i in 0..<32 {
            let a = computed[i]
            let b = fixture.invFreq[i]
            invMaxRel = max(invMaxRel, abs(a - b) / max(abs(b), 1e-30))
        }
        Self.note("invFreq CPU vs golden", invMaxRel)
        #expect(invMaxRel <= 1e-6, "invFreq rel=\(invMaxRel)")

        // The kernel rotates the FP16-rounded golden input in place.
        let x = fixture.input.map { Float16($0) }
        let ctx = try MetalContext()
        let kernel = try Qwen4Rope(context: ctx)
        guard let xBuf = Fp16Buffer.make(ctx.device, halves: x),
              let posBuf = Self.u32Buffer(ctx, fixture.positions.map { UInt32($0) }),
              let invBuf = Self.fp32Buffer(ctx, fixture.invFreq)
        else {
            Issue.record("golden alloc failed"); return
        }
        let cb = ctx.queue.makeCommandBuffer()!
        kernel.encodePrecise(commandBuffer: cb, x: xBuf, positions: posBuf,
                             invFreq: invBuf, headDim: 256, numHeads: 1,
                             rows: rows)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let actual = Fp16Buffer.read(xBuf, count: rows * 256)
        let golden = fixture.float64.map { Float($0) }
        let maxAbs = RelError.maxAbsDiff(actual, golden)
        let rel = RelError.compute(actual: actual, reference: golden)
        Self.note("rope.json GPU FP16 vs float64 column", maxAbs)
        // FP16 in/out around the Double golden: FP16 rounding floor plus the
        // FP32 angle the golden itself uses (C8 measures the sine/cosine
        // before the FP16 conversion; test above pins that at 1e-6).
        #expect(rel < Tolerance.fp16Reduction,
                "rope.json rel=\(rel) maxAbs=\(maxAbs)")

        // Per position, for the report.
        for (row, p) in fixture.positions.enumerated() {
            var rowMax: Float = 0
            for i in 0..<256 {
                rowMax = max(rowMax,
                             abs(actual[row * 256 + i] - golden[row * 256 + i]))
            }
            Self.note("rope.json position=\(p)", rowMax)
        }

        // The mlx column is mx.fast.rope (fast math): noted, not asserted.
        let mlxMax = RelError.maxAbsDiff(fixture.mlx, golden)
        print("S15-MEASURE rope.json mlx column vs float64: maxAbs=\(mlxMax)")
    }
}