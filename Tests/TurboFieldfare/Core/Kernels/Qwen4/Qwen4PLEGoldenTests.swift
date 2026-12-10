import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// S16 step 4 (golden half): the full PLE chain on the real model
/// weights against `Tests/Qwen4Fixtures/model/layer1_ple.json` (C7),
/// starting from the golden `H_in` and `e`: k, v, q, s, G, N, C, ple_out
/// with per-token cosine ≥ 0.999 (C8 "modello contro i golden").
///
/// The PLE weights are not in the fixture, so this suite reads them from
/// the resident index of the installed `scratch/qwen4.gturbo` and is
/// enabled only when the model is present (C9): without the model the
/// suite skips itself and stays green. The chain mirrors the production
/// path S21 will wire: int4 GEMV (`DequantInt4GEMV`) for the key/value
/// projections, `Qwen4PLE` for the norms, the gate and the conv +
/// residual, with the FP16 inter-kernel buffers and the FP32 `H` stream
/// (D5). The golden `e` goes through the FP16 shared-buffer rounding of
/// D8.
@Suite("Qwen4PLEGolden", .enabled(if: Qwen4TestResources.hasModel))
struct Qwen4PLEGoldenTests {

    private static let eps: Float = 1e-6
    private static let sliceDim = 2048
    private static let hcCount = 4
    private static let channels = 8192

    private struct AllocFailure: Error {}

    // MARK: - Fixture loading

    private static func f32FromEntry(_ entry: [String: Any],
                                     _ name: String) throws -> [Float] {
        guard let b64 = entry["f32b64"] as? String,
              let shape = entry["shape"] as? [Int],
              let raw = Data(base64Encoded: b64)
        else {
            Issue.record("layer1_ple.json: bad \(name) entry")
            throw AllocFailure()
        }
        let count = shape.reduce(1, *)
        precondition(raw.count == count * 4, "\(name): \(raw.count) bytes")
        return raw.withUnsafeBytes { buf in
            (0..<count).map {
                buf.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)
            }
        }
    }

    private static func loadGolden() throws -> [String: [Float]] {
        let url = Qwen4TestResources.fixtures
            .appendingPathComponent("model/layer1_ple.json")
        let data = try Data(contentsOf: url)
        guard let dict = try JSONSerialization.jsonObject(with: data)
                as? [String: Any]
        else {
            Issue.record("layer1_ple.json: not a JSON object")
            throw AllocFailure()
        }
        let names = ["H_in", "e", "k", "v", "q", "s", "G", "N", "C",
                     "ple_out", "H_after_ple"]
        var out = [String: [Float]]()
        for name in names {
            guard let entry = dict[name] as? [String: Any] else {
                Issue.record("layer1_ple.json: missing \(name)")
                throw AllocFailure()
            }
            out[name] = try f32FromEntry(entry, name)
        }
        return out
    }

    // MARK: - Resident weights

    /// One resident region (weights, scales or biases) of the installed
    /// `model_weights.bin`, as an MTLBuffer.
    private static func residentBuffer(_ ctx: MetalContext,
                                       handle: FileHandle,
                                       entry: ResidentIndexEntry,
                                       offset: UInt64,
                                       size: UInt64,
                                       what: String) throws -> MTLBuffer {
        precondition(size > 0, "\(what): empty region")
        try handle.seek(toOffset: offset)
        let data = handle.readData(ofLength: Int(size))
        guard data.count == Int(size) else {
            Issue.record("\(what): read \(data.count) of \(size) bytes")
            throw AllocFailure()
        }
        guard let buf = data.withUnsafeBytes({ raw in
            ctx.device.makeBuffer(bytes: raw.baseAddress!,
                                  length: data.count,
                                  options: .storageModeShared)
        }) else {
            Issue.record("\(what): alloc failed")
            throw AllocFailure()
        }
        return buf
    }

    private static func entry(_ index: ResidentIndex, _ name: String)
        throws -> ResidentIndexEntry {
        guard let entry = index.entries[name] else {
            Issue.record("resident index has no \(name)")
            throw AllocFailure()
        }
        return entry
    }

    // MARK: - Comparison

    private static func cosine(_ lhs: [Float], _ rhs: [Float]) -> Double {
        var dot = 0.0, normL = 0.0, normR = 0.0
        for index in 0..<lhs.count {
            dot += Double(lhs[index]) * Double(rhs[index])
            normL += Double(lhs[index]) * Double(lhs[index])
            normR += Double(rhs[index]) * Double(rhs[index])
        }
        return dot / (sqrt(normL) * sqrt(normR))
    }

    /// Minimum per-token cosine across the golden tokens; the card's
    /// threshold is 0.999 for every quantity.
    private static func checkCosine(_ label: String,
                                    actual: [Float],
                                    golden: [Float],
                                    tokens: Int,
                                    width: Int) {
        var worst = Double.greatestFiniteMagnitude
        for t in 0..<tokens {
            let a = Array(actual[(t * width)...((t + 1) * width - 1)])
            let g = Array(golden[(t * width)...((t + 1) * width - 1)])
            worst = min(worst, cosine(a, g))
        }
        print("S16-MEASURE golden \(label): min per-token cosine \(worst)")
        #expect(worst >= 0.999, "golden \(label): cosine \(worst)")
    }

    // MARK: - The golden chain

    @Test func pleChainMatchesTheLayer1Golden() throws {
        let golden = try Self.loadGolden()
        guard let modelURL = Qwen4TestResources.modelURL else {
            Issue.record("the suite is enabled but the model URL is nil")
            return
        }
        let weightsURL = modelURL.appendingPathComponent("model_weights.bin")
        let index = try ResidentIndexReader.load(fileURL: weightsURL)
        let handle = try FileHandle(forReadingFrom: weightsURL)
        defer { try? handle.close() }

        let keyW = try Self.entry(index, "model.layers.1.ple.key_proj.weight")
        let valW = try Self.entry(index, "model.layers.1.ple.value_proj.weight")
        let normKey = try Self.entry(index, "model.layers.1.ple.norm_key.weight")
        let normQuery = try Self.entry(index, "model.layers.1.ple.norm_query.weight")
        let normConv = try Self.entry(index, "model.layers.1.ple.norm_conv.weight")
        let convW = try Self.entry(index, "model.layers.1.ple.conv1d.weight")

        let tokens = golden["H_in"]!.count / Self.channels
        #expect(tokens == 5, "the layer1 golden covers the first 5 p0 tokens")

        let ctx = try MetalContext()
        let ple = try Qwen4PLE(context: ctx)
        let gemv = try DequantInt4GEMV(context: ctx)

        // Golden inputs: the FP32 H stream and the dequantized n-gram
        // embedding through the FP16 shared buffer (D8).
        let hIn = golden["H_in"]!
        let e16 = Self.r16(golden["e"]!)
        guard let hBuf = Self.fp32Buffer(ctx, hIn),
              let eBuf = Fp16Buffer.make(ctx.device, values: e16)
        else { return }

        // Projections: int4 GEMV per token (x = e16 [T][2048]).
        let kPreBuf = Fp16Buffer.make(ctx.device,
                                      count: tokens * Self.channels)!
        let vBuf = Fp16Buffer.make(ctx.device,
                                   count: tokens * Self.sliceDim)!
        let keyWB = try Self.residentBuffer(ctx, handle: handle, entry: keyW,
                                            offset: keyW.fileOffset,
                                            size: keyW.sizeBytes,
                                            what: "key_proj.weight")
        let keySB = try Self.residentBuffer(ctx, handle: handle, entry: keyW,
                                            offset: keyW.scaleOffset,
                                            size: keyW.scaleSize,
                                            what: "key_proj.scales")
        let keyBB = try Self.residentBuffer(ctx, handle: handle, entry: keyW,
                                            offset: keyW.biasOffset,
                                            size: keyW.biasSize,
                                            what: "key_proj.biases")
        let valWB = try Self.residentBuffer(ctx, handle: handle, entry: valW,
                                            offset: valW.fileOffset,
                                            size: valW.sizeBytes,
                                            what: "value_proj.weight")
        let valSB = try Self.residentBuffer(ctx, handle: handle, entry: valW,
                                            offset: valW.scaleOffset,
                                            size: valW.scaleSize,
                                            what: "value_proj.scales")
        let valBB = try Self.residentBuffer(ctx, handle: handle, entry: valW,
                                            offset: valW.biasOffset,
                                            size: valW.biasSize,
                                            what: "value_proj.biases")

        // Intermediates: FP16 activations, FP32 scores/C/H/state.
        let kBuf = Fp16Buffer.make(ctx.device,
                                   count: tokens * Self.channels)!
        let qBuf = Fp16Buffer.make(ctx.device,
                                   count: tokens * Self.channels)!
        let gBuf = Fp16Buffer.make(ctx.device,
                                   count: tokens * Self.channels)!
        let nBuf = Fp16Buffer.make(ctx.device,
                                   count: tokens * Self.channels)!
        let sBuf = Self.zeroedFP32Buffer(ctx, tokens * Self.hcCount)!
        let cBuf = Self.zeroedFP32Buffer(ctx, tokens * Self.channels)!
        let stateBuf = Self.zeroedFP32Buffer(ctx,
                                             9 * Self.channels)!

        let normKeyB = try Self.residentBuffer(ctx, handle: handle,
                                               entry: normKey,
                                               offset: normKey.fileOffset,
                                               size: normKey.sizeBytes,
                                               what: "norm_key")
        let normQueryB = try Self.residentBuffer(ctx, handle: handle,
                                                 entry: normQuery,
                                                 offset: normQuery.fileOffset,
                                                 size: normQuery.sizeBytes,
                                                 what: "norm_query")
        let normConvB = try Self.residentBuffer(ctx, handle: handle,
                                                entry: normConv,
                                                offset: normConv.fileOffset,
                                                size: normConv.sizeBytes,
                                                what: "norm_conv")
        let convWB = try Self.residentBuffer(ctx, handle: handle, entry: convW,
                                             offset: convW.fileOffset,
                                             size: convW.sizeBytes,
                                             what: "conv1d")

        let cb = ctx.queue.makeCommandBuffer()!
        for t in 0..<tokens {
            gemv.encode(commandBuffer: cb,
                        weights: keyWB,
                        scales: keySB,
                        biases: keyBB,
                        x: eBuf, xOffset: t * Self.sliceDim * 2,
                        y: kPreBuf, yOffset: t * Self.channels * 2,
                        m: UInt32(Self.channels), n: UInt32(Self.sliceDim))
            gemv.encode(commandBuffer: cb,
                        weights: valWB,
                        scales: valSB,
                        biases: valBB,
                        x: eBuf, xOffset: t * Self.sliceDim * 2,
                        y: vBuf, yOffset: t * Self.sliceDim * 2,
                        m: UInt32(Self.sliceDim), n: UInt32(Self.sliceDim))
        }
        ple.encodeRmsnormF16(commandBuffer: cb, x: kPreBuf, weight: normKeyB,
                             out: kBuf, sliceDim: UInt32(Self.sliceDim),
                             hcCount: Self.hcCount, tokens: tokens, eps: Self.eps)
        ple.encodeQueryNorm(commandBuffer: cb, H: hBuf, weight: normQueryB,
                            out: qBuf, sliceDim: UInt32(Self.sliceDim),
                            hcCount: Self.hcCount, tokens: tokens, eps: Self.eps)
        ple.encodeGate(commandBuffer: cb, k: kBuf, q: qBuf, v: vBuf,
                       s: sBuf, G: gBuf, sliceDim: UInt32(Self.sliceDim),
                       hcCount: Self.hcCount, tokens: tokens)
        ple.encodeRmsnormF16(commandBuffer: cb, x: gBuf, weight: normConvB,
                             out: nBuf, sliceDim: UInt32(Self.sliceDim),
                             hcCount: Self.hcCount, tokens: tokens, eps: Self.eps)
        ple.encodeConvAdd(commandBuffer: cb, N: nBuf, G: gBuf, w: convWB,
                          H: hBuf, C: cBuf, state: stateBuf,
                          channels: UInt32(Self.channels), tokens: tokens)
        cb.commit()
        cb.waitUntilCompleted()

        // Comparisons against the golden, per-token cosine ≥ 0.999.
        let kAct = Fp16Buffer.read(kBuf, count: tokens * Self.channels)
        let vAct = Fp16Buffer.read(vBuf, count: tokens * Self.sliceDim)
        let qAct = Fp16Buffer.read(qBuf, count: tokens * Self.channels)
        let sAct = Self.readFp32(sBuf, tokens * Self.hcCount)
        let gAct = Fp16Buffer.read(gBuf, count: tokens * Self.channels)
        let nAct = Fp16Buffer.read(nBuf, count: tokens * Self.channels)
        let cAct = Self.readFp32(cBuf, tokens * Self.channels)
        let hAct = Self.readFp32(hBuf, tokens * Self.channels)

        Self.checkCosine("k", actual: kAct, golden: golden["k"]!,
                         tokens: tokens, width: Self.channels)
        Self.checkCosine("v", actual: vAct, golden: golden["v"]!,
                         tokens: tokens, width: Self.sliceDim)
        Self.checkCosine("q", actual: qAct, golden: golden["q"]!,
                         tokens: tokens, width: Self.channels)
        Self.checkCosine("s", actual: sAct, golden: golden["s"]!,
                         tokens: tokens, width: Self.hcCount)
        Self.checkCosine("G", actual: gAct, golden: golden["G"]!,
                         tokens: tokens, width: Self.channels)
        Self.checkCosine("N", actual: nAct, golden: golden["N"]!,
                         tokens: tokens, width: Self.channels)
        Self.checkCosine("C", actual: cAct, golden: golden["C"]!,
                         tokens: tokens, width: Self.channels)

        // ple_out = H_after − H_in (the kernel folds it into H in place).
        var pleOut = [Float](repeating: 0, count: hAct.count)
        for i in 0..<hAct.count { pleOut[i] = hAct[i] - hIn[i] }
        Self.checkCosine("ple_out", actual: pleOut, golden: golden["ple_out"]!,
                         tokens: tokens, width: Self.channels)
        Self.checkCosine("H_after_ple", actual: hAct,
                         golden: golden["H_after_ple"]!,
                         tokens: tokens, width: Self.channels)
    }

    // MARK: - Small helpers (the S13/S15 test patterns)

    private static func fp32Buffer(_ ctx: MetalContext,
                                   _ values: [Float]) -> MTLBuffer? {
        values.withUnsafeBufferPointer { p in
            ctx.device.makeBuffer(bytes: p.baseAddress!,
                                  length: values.count * MemoryLayout<Float>.size,
                                  options: .storageModeShared)
        }
    }

    private static func zeroedFP32Buffer(_ ctx: MetalContext, _ count: Int)
        -> MTLBuffer? {
        ctx.device.makeBuffer(length: count * MemoryLayout<Float>.size,
                              options: .storageModeShared)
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

    private static func r16(_ v: [Float]) -> [Float] {
        v.map { Float(Float16($0)) }
    }
}