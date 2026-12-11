import Foundation
import Metal

/// Token-at-a-time decode runner for Qwen4 (S21).
///
/// Step 2 skeleton: embedding → hyper-connection tile → final GR mixer →
/// lm_head GEMV, with no transformer layers yet (steps 3–6 add the GR
/// blocks, DeltaNet, PLE, attention and MoE). Prefill v1 is one token per
/// `produce` call, like Qwen3.6's `produce`; the Qwen4 cache advances in
/// lockstep.
///
/// `@unchecked Sendable` like `QwenHybridForwardRunner`: the Metal objects
/// are thread-safe for encoding and the debug taps are test-only
/// single-thread state.
final class Qwen4ForwardRunner: LogitProducer,
                                ContinuableLogitProducer,
                                ContextWindowReporting, @unchecked Sendable {

    // MARK: - State

    /// Internal (not public) so the later-step tests can drive the runner.
    let model: Model
    let ctx: MetalContext
    internal let cache: Qwen4Cache
    let cfg: ArchConfig
    let qwen4: Qwen4Config
    public let maxContext: Int

    // Derived geometry.
    let hiddenSize: Int
    let vocabSize: Int
    let hcCount: Int
    let hcLowRank: Int
    /// `hcCount * hiddenSize`: width of the FP32 hyper-connection stream.
    let hWidth: Int

    // Kernels.
    let embedding: EmbedLookupInt4
    let gemv4: DequantInt4GEMV
    let hc: Qwen4HyperConnection

    // MARK: - Work buffers (one decode row; prefill v1 is token at a time)

    /// Embedding row `e`, FP16 [hiddenSize] (raw dequant, `outScale: 1`).
    let embeddedBuffer: MTLBuffer
    /// Hyper-connection stream `H`, FP32 [hWidth] (D5: stays FP32).
    let hBuffer: MTLBuffer
    /// GR norm output `n`, FP16 [hWidth].
    let grNormBuffer: MTLBuffer
    /// GR `d`, FP16 [hcLowRank + hcCount] (the final mixer writes
    /// [hcLowRank]: its W_down has no per-slice rows).
    let grDownBuffer: MTLBuffer
    /// GR `a`, FP16 [hcLowRank].
    let grActBuffer: MTLBuffer
    /// GR W_up output `g`, FP16 [hWidth].
    let grUpBuffer: MTLBuffer
    /// Final mixer output `x`, FP16 [hiddenSize] (golden `mixer`).
    let mixerBuffer: MTLBuffer
    /// RoPE inverse frequencies, FP32 [32]: `1/powf(1e7, Float(2i)/64)`
    /// (the validation-target reference table, rebuilt here; step 6).
    let invFreqBuffer: MTLBuffer

    // MARK: - Debug taps (test-only)

    /// Point of the forward pass whose state a `HiddenTap` records.
    internal enum HiddenTapPoint: Hashable {
        /// Right after the embedding lookup: `e`, FP16 [hiddenSize].
        case afterEmbedding
        /// After layer `layer` injected into `H`: FP32 [hWidth].
        case afterLayer(Int)
        /// After the final GR mixer: `x`, FP16 [hiddenSize].
        case afterFinalMixer
    }

    /// Per-point tap rows: `rows` rows of the point's width and dtype, row
    /// for token in produce order.
    internal struct HiddenTap {
        internal let points: [HiddenTapPoint]
        internal let rows: Int
    }

    /// The tap set by a test before the run; production leaves it `nil`.
    internal var debugHiddenTap: HiddenTap?

    /// The layer whose internal quantities (C7 golden keys) the layer code
    /// records while it runs (steps 3–6); `nil` in production.
    internal var debugInternalsLayer: Int?

    /// Test-only: when set, the layer loop (added in steps 3–6) stops right
    /// after this layer, before the remaining layers, the final mixer and
    /// the lm_head, so the tapped layer's work buffers survive for
    /// `tappedInternals`. `produce` still advances the cache.
    internal var debugStopAfterLayer: Int?

    /// Recorded tap rows of the current generation, one buffer per point.
    internal private(set) var tappedHidden: [HiddenTapPoint: MTLBuffer] = [:]
    /// Tokens recorded so far (one row per point each).
    internal private(set) var tappedHiddenCount = 0
    /// Recorded internals of `debugInternalsLayer`, keyed by C7 golden name.
    /// The values are the runner's own work buffers, so the tapped layer
    /// must be the last layer of the run or later layers overwrite them.
    internal private(set) var tappedInternals: [String: MTLBuffer] = [:]

    /// Test-only (steps 3–6): the layer code records its work buffers under
    /// their C7 golden keys when it runs `debugInternalsLayer`. The entries
    /// merge, so the mixer and the MoE block of the same layer contribute
    /// their own keys.
    internal func recordInternals(layer: Int, _ entries: [String: MTLBuffer]) {
        guard layer == debugInternalsLayer else { return }
        for (key, buffer) in entries {
            tappedInternals[key] = buffer
        }
    }

    // MARK: - Init

    init(model: Model, context: MetalContext, maxContext: Int) throws {
        guard model.family == .qwen4Moe, let qwen4 = model.qwen4BlockConfig else {
            throw ModelError.archMismatch(
                field: "modelFamily",
                expected: ModelFamily.qwen4Moe.rawValue,
                actual: model.family.rawValue)
        }
        self.model = model
        self.ctx = context
        self.cfg = model.config
        self.qwen4 = qwen4
        self.maxContext = maxContext
        self.hiddenSize = cfg.hiddenSize
        self.vocabSize = cfg.vocabSize
        self.hcCount = qwen4.hcCount
        self.hcLowRank = qwen4.hcLowRank
        self.hWidth = qwen4.hcCount * cfg.hiddenSize

        self.cache = try Qwen4Cache(device: context.device,
                                    config: cfg,
                                    qwen4: qwen4,
                                    maxContext: maxContext)
        self.embedding = try EmbedLookupInt4(context: context)
        self.gemv4 = try DequantInt4GEMV(context: context)
        self.hc = try Qwen4HyperConnection(context: context)

        self.embeddedBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4Embedded")
        self.hBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float32.self, name: "qwen4H")
        self.grNormBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4GRNorm")
        self.grDownBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcLowRank + hcCount,
            element: Float16.self, name: "qwen4GRDown")
        self.grActBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcLowRank,
            element: Float16.self, name: "qwen4GRAct")
        self.grUpBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4GRUp")
        self.mixerBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4Mixer")
        self.invFreqBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: Self.ropePairs,
            element: Float32.self, name: "qwen4InvFreq")
        // The runtime cannot use TurboFieldfareValidation's reference table;
        // rebuild the identical FP32 frequencies (S15, map S21).
        var frequencies = [Float](repeating: 0, count: Self.ropePairs)
        for i in 0..<Self.ropePairs {
            frequencies[i] = 1 / powf(1e7, Float(2 * i) / 64)
        }
        let invFreqRow = invFreqBuffer.contents().bindMemory(
            to: Float.self, capacity: Self.ropePairs)
        invFreqRow.update(from: frequencies, count: frequencies.count)
    }

    /// `Qwen4Rope.pairs`: headDim/2 of the precise RoPE (step 6).
    private static let ropePairs = 32

    // MARK: - LogitProducer

    public func reset() {
        cache.reset()
        tappedHidden = [:]
        tappedHiddenCount = 0
        tappedInternals = [:]
    }

    /// Runs one token at `position`: embedding → hyper-connection tile →
    /// final GR mixer → lm_head GEMV, leaving FP16 logits in `logits`. One
    /// token per call is also prefill v1 (S22 adds the blocked prefill).
    public func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        guard position >= 0 else {
            throw PrefillError.prefillCursorMismatch(
                "Qwen4 produce at negative position \(position)")
        }
        guard position < maxContext else {
            throw ModelError.contextExceedsModel(requested: position, maximum: maxContext)
        }
        guard position == cache.position else {
            throw PrefillError.prefillCursorMismatch(
                "Qwen4 produce at \(position) but the cache is at \(cache.position)")
        }
        precondition(token >= 0, "token ids are non-negative, got \(token)")
        precondition(logits.length >= vocabSize * MemoryLayout<Float16>.size,
                     "logits buffer holds \(logits.length) bytes, need \(vocabSize * MemoryLayout<Float16>.size)")
        var commandBuffer = try makeCommandBuffer()

        // Embedding: 4-bit affine lookup of row `token` (3.5). Qwen4 applies
        // no post-embedding scale, so the raw dequant row (`outScale: 1`).
        let emb = model.qwen4Embedding
        embedding.encode(
            commandBuffer: commandBuffer,
            table: emb.buffer, tableOffset: Int(emb.offset),
            scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
            biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
            out: embeddedBuffer,
            tokenId: UInt32(token), d: UInt32(hiddenSize), outScale: 1.0)
        recordHiddenTap(.afterEmbedding, in: commandBuffer)

        // Hyper-connection tile: `e` replicated over the `hcCount` slices
        // into the FP32 stream `H` (D5).
        hc.encodeTile(
            commandBuffer: commandBuffer,
            e: embeddedBuffer, H: hBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: 1)

        // Final GR mixer (3.5): RMSNormG over `H` → W_down → gated act
        // (mixer variant: `a` only, no inject) → W_up → slice average.
        let mixerNorm = model.qwen4MixerHCNorm
        let mixerDown = model.qwen4MixerInputMixDown
        let mixerUp = model.qwen4MixerInputMixUp
        hc.encodeNorm(
            commandBuffer: commandBuffer,
            H: hBuffer,
            weight: mixerNorm.buffer, weightOffset: Int(mixerNorm.offset),
            out: grNormBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: 1, eps: Float(qwen4.rmsNormEps))
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: mixerDown.buffer, weightsOffset: Int(mixerDown.offset),
            scales: mixerDown.buffer, scalesOffset: Int(mixerDown.scaleOffset),
            biases: mixerDown.buffer, biasesOffset: Int(mixerDown.biasOffset),
            x: grNormBuffer, y: grDownBuffer,
            m: UInt32(hcLowRank), n: UInt32(hWidth))
        hc.encodeAct(
            commandBuffer: commandBuffer,
            d: grDownBuffer, a: grActBuffer,
            dLen: UInt32(hcLowRank), lowRank: UInt32(hcLowRank),
            hcCount: hcCount, tokens: 1, mixer: true)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: mixerUp.buffer, weightsOffset: Int(mixerUp.offset),
            scales: mixerUp.buffer, scalesOffset: Int(mixerUp.scaleOffset),
            biases: mixerUp.buffer, biasesOffset: Int(mixerUp.biasOffset),
            x: grActBuffer, y: grUpBuffer,
            m: UInt32(hWidth), n: UInt32(hcLowRank))
        hc.encodeMix(
            commandBuffer: commandBuffer,
            g: grUpBuffer, n: grNormBuffer, x: mixerBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: 1)
        recordHiddenTap(.afterFinalMixer, in: commandBuffer)

        // lm_head GEMV: FP16 logits into the caller's buffer. Qwen4 has no
        // final norm and no softcap (3.5).
        let head = model.qwen4LMHead
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: head.buffer, weightsOffset: Int(head.offset),
            scales: head.buffer, scalesOffset: Int(head.scaleOffset),
            biases: head.buffer, biasesOffset: Int(head.biasOffset),
            x: mixerBuffer, y: logits,
            m: UInt32(vocabSize), n: UInt32(hiddenSize))

        commandBuffer.commit()
        await commandBuffer.completed()
        finishHiddenTapRow()
        // The n-gram history consumes the token after its rows were read
        // (step 5 reads them from `cache.ngramRows(for:)` before encoding).
        cache.advanceNgramHistory(with: Int(token))
        cache.advance(by: 1)
    }

    // MARK: - ContinuableLogitProducer

    /// D7: the Qwen4 cache continues exactly where the state is, so the
    /// only legal continuation is onto `cache.position`.
    public var continuationPosition: Int { cache.position }

    public func prepareForContinuation(expectedPosition: Int) throws {
        guard expectedPosition == cache.position else {
            throw PrefillError.prefillCursorMismatch(
                "Qwen4 continuation expects position \(expectedPosition), the cache is at \(cache.position)")
        }
    }

    // MARK: - Command buffers

    /// A fresh command buffer on the shared queue.
    func makeCommandBuffer() throws -> MTLCommandBuffer {
        guard let commandBuffer = ctx.queue.makeCommandBuffer() else {
            throw Qwen4RunnerError.commandBufferFailed
        }
        return commandBuffer
    }

    // MARK: - Taps

    /// Bytes of one recorded row for `point` (dtype and width per point).
    private func tapRowBytes(_ point: HiddenTapPoint) -> Int {
        switch point {
        case .afterEmbedding, .afterFinalMixer:
            return hiddenSize * MemoryLayout<Float16>.size
        case .afterLayer:
            return hWidth * MemoryLayout<Float32>.size
        }
    }

    /// GPU-side blit of the current row into the tap buffer so the recorded
    /// state is the one at `point`, whatever the later steps do to the work
    /// buffers. Runs while encoding; the test reads `tappedHidden` after the
    /// command buffer completes.
    func recordHiddenTap(_ point: HiddenTapPoint,
                         in commandBuffer: MTLCommandBuffer) {
        guard let tap = debugHiddenTap,
              tap.points.contains(point),
              tappedHiddenCount < tap.rows else { return }
        let rowBytes = tapRowBytes(point)
        let source: MTLBuffer
        switch point {
        case .afterEmbedding: source = embeddedBuffer
        case .afterLayer: source = hBuffer
        case .afterFinalMixer: source = mixerBuffer
        }
        let destination: MTLBuffer
        if let existing = tappedHidden[point] {
            destination = existing
        } else {
            let bytes = tap.rows * rowBytes
            guard let buffer = ctx.device.makeBuffer(length: bytes,
                                                     options: .storageModeShared) else {
                preconditionFailure("tapped hidden allocation failed (\(bytes) B)")
            }
            tappedHidden[point] = buffer
            destination = buffer
        }
        let offset = tappedHiddenCount * rowBytes
        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        blit.copy(from: source, sourceOffset: 0,
                  to: destination, destinationOffset: offset,
                  size: rowBytes)
        blit.endEncoding()
    }

    /// Closes the current token's tap rows: every tapped point wrote row
    /// `tappedHiddenCount`, the next call writes the following row. Called
    /// once per `produce`.
    func finishHiddenTapRow(count: Int = 1) {
        guard let tap = debugHiddenTap,
              tappedHiddenCount + count <= tap.rows else { return }
        tappedHiddenCount += count
    }

    // MARK: - Allocation

    /// Allocate one shared-storage work buffer.
    private static func makeWorkBuffer<E>(device: MTLDevice, elementCount: Int,
                                          element: E.Type, name: String) throws -> MTLBuffer {
        let bytes = elementCount * MemoryLayout<E>.size
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw Qwen4RunnerError.bufferAllocationFailed(name: name, bytes: bytes)
        }
        return buffer
    }
}

/// Errors of the Qwen4 decode runner (S21).
enum Qwen4RunnerError: Error, CustomStringConvertible {
    case bufferAllocationFailed(name: String, bytes: Int)
    case commandBufferFailed

    var description: String {
        switch self {
        case .bufferAllocationFailed(let name, let bytes):
            return "Qwen4 runner work buffer \(name) allocation failed (\(bytes) B)"
        case .commandBufferFailed:
            return "Qwen4 runner command buffer creation failed"
        }
    }
}
