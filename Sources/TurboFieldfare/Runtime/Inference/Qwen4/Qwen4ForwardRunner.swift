import Foundation
import Metal

/// Token-at-a-time decode runner for Qwen4 (S21).
///
/// Step 2 skeleton: embedding → hyper-connection tile → final GR mixer →
/// lm_head GEMV. Step 3 added the layer-0 attention GR and Gated DeltaNet;
/// step 4 the layer-0 MLP GR and MoE block; step 5 the PLE and the layer
/// loop; step 6 the full-attention layers with the QSA indexer (layers 0–3).
/// Step 7 runs all `cfg.numLayers`. Prefill v1 is one token per `produce`
/// call, like Qwen3.6's `produce`; the Qwen4 cache advances in lockstep.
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

    // DeltaNet geometry (3.2, Qwen4Config).
    let keyHeads: Int
    let keyDim: Int
    let valueHeads: Int
    let valueDim: Int
    /// `2 · keyHeads · keyDim + valueDim`: the qkv conv channel count.
    let qkvChannels: Int

    /// The number of layers `produce` runs: all `cfg.numLayers` (step 7). The
    /// linear layers carry the PLE on `qwen4.pleLayer`, the attention layers
    /// are the ones with `fullAttentionLayerMask != 0`.
    let implementedLayerCount: Int

    /// The indexer decode split (S17): `indexerSlices` slices of
    /// `Qwen4Indexer.topK` blocks each, covering the largest `nc` of
    /// `maxContext` (`(maxContext − 1 + 1) / compressRatio` blocks).
    let indexerSlices: Int

    // Kernels.
    let embedding: EmbedLookupInt4
    let gemv4: DequantInt4GEMV
    let hc: Qwen4HyperConnection
    let qwen4Norms: Qwen4Norms
    let qwenNorms: QwenNorms
    let deltaPrep: QwenDeltaNetPrep
    let deltaScan: QwenDeltaNetScan
    /// BF16 router GEMV + FP32 top-8 (S14); not the Qwen3.6 FP16 router.
    let router4: Qwen4Router
    /// Qwen3.6 router chain reused for the shared-expert scalar sigmoid.
    let qwenRouter: QwenRouter
    /// The Qwen3.6 MoE kernels reused for Qwen4 (S13; C5 blob layout).
    let moe: QwenMoE
    /// The Qwen4 PLE kernels (S16) for the pinned PLE layer (step 5).
    let ple: Qwen4PLE
    /// The precise RoPE64 kernel (S15) for the attention q/k (step 6).
    let rope: Qwen4Rope
    /// The QSA indexer kernels (S17) of the attention layers (step 6).
    let indexer: Qwen4Indexer
    /// The Qwen4 sparse/dense attention kernel (S18) (step 6).
    let qwen4Attn: Qwen4Attention
    /// The Qwen3.6 attention kernels reused for Qwen4 (QG split, KV write,
    /// output gate; 2.3 reuse, S12/S18).
    let qwenAttn: QwenAttention
    /// The live n-gram store (S19, D8): the PLE block reads its 16 rows per
    /// token from here. Kept as a property so it outlives `Model.load`'s
    /// fail-closed open (map S21).
    let ngramStore: Qwen4NgramStore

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

    // Layer work buffers (step 3: layer-0 GR attention + DeltaNet). One set,
    // reused per layer because decode runs one token at a time.

    /// GR inject `inj`, FP32 [hcCount] (golden `gr_attn_inj`).
    let grInjectBuffer: MTLBuffer
    /// GR output `x` (the mixer input), FP16 [hiddenSize] (golden
    /// `gr_attn_x`).
    let grOutputBuffer: MTLBuffer
    /// DeltaNet `qkv` projection, FP16 [qkvChannels] (golden `qkv_raw`).
    let qkvBuffer: MTLBuffer
    /// DeltaNet `z` projection, FP16 [valueDim] (golden `z`).
    let zBuffer: MTLBuffer
    /// DeltaNet `a` projection, FP16 [valueHeads] (golden `a`).
    let dnABuffer: MTLBuffer
    /// DeltaNet `b` projection, FP16 [valueHeads] (golden `b`).
    let dnBBuffer: MTLBuffer
    /// Conv + SiLU output, FP16 [qkvChannels] (golden `conv_out`; the `v`
    /// slice starts at `2 · keyHeads · keyDim` elements).
    let convOutBuffer: MTLBuffer
    /// L2-normalized and scaled q, FP16 [keyHeads · keyDim] (golden `q`).
    let dnQBuffer: MTLBuffer
    /// L2-normalized k, FP16 [keyHeads · keyDim] (golden `k`).
    let dnKBuffer: MTLBuffer
    /// Per-value-head beta, FP32 [valueHeads] (golden `beta`).
    let betaBuffer: MTLBuffer
    /// Per-value-head decay, FP32 [valueHeads] (golden `g`).
    let decayBuffer: MTLBuffer
    /// Scan output `o`, FP16 [valueDim] (golden `core_out`).
    let coreOutBuffer: MTLBuffer
    /// Gated-norm output, FP16 [valueDim] (golden `gated_out`).
    let gatedOutBuffer: MTLBuffer
    /// Mixer output `y` (out projection), FP16 [hiddenSize] (golden
    /// `mixer_out`).
    let layerOutputBuffer: MTLBuffer

    // MoE work buffers (step 4). One set, reused per layer like the layer
    // buffers above.

    /// MLP GR work buffers: dedicated to the MLP GR (the attention GR keeps
    /// its own) so the tapped `gr_attn_*` internals survive the MoE pass.
    /// MLP GR norm output `n`, FP16 [hWidth].
    let mlpNormBuffer: MTLBuffer
    /// MLP GR `d`, FP16 [hcLowRank + hcCount].
    let mlpDownBuffer: MTLBuffer
    /// MLP GR `a`, FP16 [hcLowRank].
    let mlpActBuffer: MTLBuffer
    /// MLP GR W_up output `g`, FP16 [hWidth].
    let mlpUpBuffer: MTLBuffer
    /// MLP GR output `x` (the MoE input), FP16 [hiddenSize] (golden
    /// `gr_mlp_x`).
    let mlpOutputBuffer: MTLBuffer
    /// MLP GR inject `inj_m`, FP32 [hcCount] (golden `gr_mlp_inj`).
    let mlpInjectBuffer: MTLBuffer
    /// BF16 router GEMV output, FP32 [numExperts] (golden `router_logits`).
    let routerLogitsBuffer: MTLBuffer
    /// Top-`topK` expert ids, UInt32 [topK] (golden `router_top_ids`).
    let routerTopIdsBuffer: MTLBuffer
    /// Renormalized top-`topK` weights, FP32 [topK] (golden
    /// `router_top_weights`).
    let routerTopWeightsBuffer: MTLBuffer
    /// Routed expert SiLU activations, FP16 [topK · moeIntermediateSize].
    let expertActsBuffer: MTLBuffer
    /// Unweighted per-slot down projections, FP16 [topK · hiddenSize].
    let routedOutBuffer: MTLBuffer
    /// Shared-expert activations, FP16 [moeIntermediateSize].
    let sharedActsBuffer: MTLBuffer
    /// Shared-expert down projection (pre-gate), FP16 [hiddenSize] (golden
    /// `shared_out`; the golden carries the positive `sg` factor, so the
    /// cosine is unaffected, like Qwen3.6).
    let sharedOutBuffer: MTLBuffer
    /// Shared-expert scalar gate `sg`, FP16 [1].
    let sharedGateBuffer: MTLBuffer
    /// Routed weighted sum Σ w·down, FP16 [hiddenSize] (golden `routed_out`).
    let routedSumBuffer: MTLBuffer
    /// MoE block output `y` = routed + sg·shared, FP16 [hiddenSize] (golden
    /// `moe_out`).
    let moeOutBuffer: MTLBuffer
    /// Zero [hiddenSize] FP16: the `encodeResidual` residual input (Qwen4
    /// has no residual inside the block; the inject is separate).
    let zeroHiddenBuffer: MTLBuffer
    /// Zero [1] FP16: the `encodeResidual` gate for the routed-sum tap.
    let zeroScalarBuffer: MTLBuffer
    /// One C5-layout blob per layer holding the three resident shared-expert
    /// tensors (gate/up/down weights, scales, biases), blitted at init like
    /// Qwen3.6's `stageAllSharedExpertBlobs`.
    let sharedBlobBuffers: [MTLBuffer]
    /// Test-only: `H` right after the DeltaNet inject of the tapped layer
    /// (golden `H_mid`). The MLP inject (step 4) updates `H` in place, so
    /// the value is blit here while it is still the mid-layer one.
    let hMidSnapshotBuffer: MTLBuffer

    // PLE work buffers (step 5, layer `qwen4.pleLayer`). One set, like the
    // layer buffers: decode runs one token at a time and the PLE exists on a
    // single layer.

    /// Fetched n-gram embedding `e`, FP16 [hiddenSize] (`store.fetch` output;
    /// golden `e`).
    let pleNgramBuffer: MTLBuffer
    /// PLE key pre-norm `W_key · e`, FP16 [hWidth].
    let pleKeyRawBuffer: MTLBuffer
    /// PLE key `k = RMSNormG(W_key · e; norm_key)`, FP16 [hWidth] (golden
    /// `k`).
    let pleKeyBuffer: MTLBuffer
    /// PLE value `v = W_value · e`, FP16 [hiddenSize] (golden `v`).
    let pleValueBuffer: MTLBuffer
    /// PLE query `q = RMSNormG(H; norm_query)`, FP16 [hWidth] (golden `q`).
    let pleQueryBuffer: MTLBuffer
    /// PLE signed-square-root scores `s`, FP32 [hcCount] (golden `s`).
    let pleScoreBuffer: MTLBuffer
    /// PLE gated value `G`, FP16 [hWidth] (golden `G`).
    let pleGBuffer: MTLBuffer
    /// PLE conv input `N = RMSNormG(G; norm_conv)`, FP16 [hWidth] (golden
    /// `N`).
    let pleNBuffer: MTLBuffer
    /// PLE dilated conv output `C` (pre-SiLU), FP32 [hWidth] (golden `C`).
    let pleConvOutBuffer: MTLBuffer
    /// Test-only: `H` entering the PLE (golden `H_in`), blit before the PLE
    /// kernels update it in place.
    let hPLEInSnapshotBuffer: MTLBuffer
    /// Test-only: `H` right after the PLE residual (golden `H_after_ple`).
    let hAfterPLESnapshotBuffer: MTLBuffer

    // Attention work buffers (step 6, `fullAttentionLayerMask` layers). One
    // set, reused per layer like the other layer buffers. Geometry from the
    // `Qwen4Attention` contract (3.2 / C4): 16 query heads, 2 KV heads,
    // headDim 256.

    /// Absolute decode position, UInt32 [1]: written on the CPU per
    /// `produce` and read by the RoPE, indexer and attention kernels.
    let positionsBuffer: MTLBuffer
    /// q_proj output `qg`, FP16 [queryHeads · 2 · headDim].
    let attnQGBuffer: MTLBuffer
    /// Split query (pre-norm), FP16 [queryHeads · headDim].
    let attnQBuffer: MTLBuffer
    /// Split gate, FP16 [queryHeads · headDim] (golden `gate`).
    let attnGateBuffer: MTLBuffer
    /// k_proj output (pre-norm), FP16 [kvHeads · headDim].
    let attnKBuffer: MTLBuffer
    /// v_proj output, FP16 [kvHeads · headDim] (golden `v`).
    let attnVBuffer: MTLBuffer
    /// Normed q, FP16 [queryHeads · headDim]; the precise RoPE rewrites it
    /// in place (golden `q_rope`; the pre-RoPE value is the snapshot below).
    let attnQNormedBuffer: MTLBuffer
    /// Normed k, FP16 [kvHeads · headDim]; the precise RoPE rewrites it in
    /// place (golden `k_rope`).
    let attnKNormedBuffer: MTLBuffer
    /// Attention output (pre-gate), FP16 [queryHeads · headDim] (golden
    /// `attn_out`).
    let attnOutBuffer: MTLBuffer
    /// Gated attention output `attn · sigmoid(gate)`, FP16 [queryHeads ·
    /// headDim] (golden `gated`).
    let attnGatedBuffer: MTLBuffer
    /// Test-only: normed pre-RoPE q (golden `q`), blit before the RoPE.
    let attnQPreRopeSnapshotBuffer: MTLBuffer
    /// Test-only: normed pre-RoPE k (golden `k`), blit before the RoPE.
    let attnKPreRopeSnapshotBuffer: MTLBuffer

    // Indexer work buffers (step 6, S17).

    /// Indexer projection output `u`, FP16 [4 · 128 + 128] (the golden
    /// `idx_kraw` is the trailing 128 elements).
    let idxUBuffer: MTLBuffer
    /// Indexer query `q_idx`, FP32 [4 · 128] (golden `idx_q`, post-norm and
    /// RoPE).
    let idxQBuffer: MTLBuffer
    /// Per-(query, slice) candidate scores, FP32 [indexerSlices · 512].
    let idxCandScoreBuffer: MTLBuffer
    /// Per-(query, slice) candidate block ids, UInt32 [indexerSlices · 512].
    let idxCandIdBuffer: MTLBuffer
    /// Per-(query, slice) candidate counts, UInt32 [indexerSlices].
    let idxCandCountBuffer: MTLBuffer
    /// Merged block selection, Int32 [512].
    let idxBlockIdsBuffer: MTLBuffer
    /// Merged dense flag, UInt32 [1].
    let idxDenseBuffer: MTLBuffer
    /// The indexer RMSNorm weights of every attention layer, converted from
    /// the stored BF16 to the FP32 the S17 kernels read (128 elements each).
    let indexerQNormWeights: [Int: MTLBuffer]
    let indexerKNormWeights: [Int: MTLBuffer]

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

    /// Test-only (step-8 diagnostic): when non-nil, the hidden tap records
    /// only the produces at these absolute positions (the runner's `cache`
    /// position during `produce`); `HiddenTap.rows` then counts the captured
    /// positions in produce order, not every token. `nil` keeps the steps
    /// 2–7 behaviour: one row per produce.
    internal var debugTapPositions: Set<Int>?

    /// Set by `recordHiddenTap` when the current produce captured a row;
    /// consumed by `finishHiddenTapRow` in position-filter mode.
    private var pendingTapRow = false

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
    /// Test-only (step 5): the 16 n-gram rows the PLE of `debugInternalsLayer`
    /// read for the last token of the run (golden `rows`). The rows live on
    /// the CPU (the hasher), not in a work buffer, so they are recorded here
    /// rather than in `tappedInternals`. `nil` until a tapped PLE runs.
    internal private(set) var tappedNgramRows: [Int]?

    /// Test-only (step 8): the QSA selection of one attention layer at one
    /// absolute position, copied out of the indexer work buffers.
    internal struct Qwen4QsaSample {
        /// The merged block selection, Int32 [512] (score descending, ties
        /// by lowest block id — the `encodeMerge` total order).
        internal let blockIds: MTLBuffer
        /// The merged dense flag, UInt32 [1] (1 when `nc ≤ 512`).
        internal let dense: MTLBuffer
        /// Per-slice candidate scores, FP32 [indexerSlices · 512].
        internal let candScore: MTLBuffer
        /// Per-slice candidate block ids, UInt32 [indexerSlices · 512].
        internal let candId: MTLBuffer
        /// Per-slice candidate counts, UInt32 [indexerSlices].
        internal let candCount: MTLBuffer
    }

    /// The (layer, position) key of a captured QSA sample.
    internal struct Qwen4QsaSampleKey: Hashable {
        internal let layer: Int
        internal let position: Int
    }

    /// Test-only (step 8): the attention layers whose QSA selection is
    /// captured; empty in production.
    internal var debugQsaCaptureLayers: Set<Int> = []

    /// Test-only (step 8): the absolute positions at which the QSA selection
    /// of `debugQsaCaptureLayers` is captured; empty in production.
    internal var debugQsaCapturePositions: Set<Int> = []

    /// Test-only (step 8): when non-nil, the merged dense flag (UInt32 [1],
    /// 1 when `nc ≤ 512`) written by `encodeMerge` is blitted into this shared
    /// buffer at `position * 4` for every attention layer, so a test can check
    /// the QSA path is active across the whole run. The flag is a function of
    /// the position alone, so the attention layers write the same value.
    /// Production leaves it nil.
    internal var debugDenseFlags: MTLBuffer?

    /// Captured QSA samples keyed by (layer, position); cleared by `reset()`.
    internal private(set) var tappedQsaSamples: [Qwen4QsaSampleKey: Qwen4QsaSample] = [:]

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
        self.keyHeads = qwen4.linearNumKeyHeads
        self.keyDim = qwen4.linearKeyHeadDim
        self.valueHeads = qwen4.linearNumValueHeads
        self.valueDim = qwen4.linearNumValueHeads * qwen4.linearValueHeadDim
        self.qkvChannels = 2 * qwen4.linearNumKeyHeads * qwen4.linearKeyHeadDim
            + self.valueDim
        // Step 7: the full model, all `cfg.numLayers` layers.
        self.implementedLayerCount = cfg.numLayers
        // The indexer decode split covers the largest `nc` of `maxContext`
        // (S17): `(maxContext − 1 + 1) / compressRatio` blocks in slices of
        // `Qwen4Indexer.topK`.
        let maxIndexerBlocks = (maxContext + qwen4.indexerCompressRatio - 1)
            / qwen4.indexerCompressRatio
        self.indexerSlices = max(
            1, (maxIndexerBlocks + Qwen4Indexer.topK - 1) / Qwen4Indexer.topK)

        self.cache = try Qwen4Cache(device: context.device,
                                    config: cfg,
                                    qwen4: qwen4,
                                    maxContext: maxContext)
        self.embedding = try EmbedLookupInt4(context: context)
        self.gemv4 = try DequantInt4GEMV(context: context)
        self.hc = try Qwen4HyperConnection(context: context)
        self.qwen4Norms = try Qwen4Norms(context: context)
        self.qwenNorms = try QwenNorms(context: context)
        self.deltaPrep = try QwenDeltaNetPrep(context: context)
        self.deltaScan = try QwenDeltaNetScan(context: context)
        self.router4 = try Qwen4Router(context: context)
        self.qwenRouter = try QwenRouter(context: context)
        self.moe = try QwenMoE(context: context)
        self.ple = try Qwen4PLE(context: context)
        self.rope = try Qwen4Rope(context: context)
        self.indexer = try Qwen4Indexer(context: context)
        self.qwen4Attn = try Qwen4Attention(context: context)
        self.qwenAttn = try QwenAttention(context: context)
        // The PLE block (step 5) reads its n-gram rows from a live store;
        // `Model.load` opened one only for the fail-closed check.
        self.ngramStore = try model.openQwen4NgramStore()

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

        self.grInjectBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcCount,
            element: Float32.self, name: "qwen4GRInject")
        self.grOutputBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4GROutput")
        self.qkvBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: qkvChannels,
            element: Float16.self, name: "qwen4QKV")
        self.zBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueDim,
            element: Float16.self, name: "qwen4Z")
        self.dnABuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueHeads,
            element: Float16.self, name: "qwen4DeltaNetA")
        self.dnBBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueHeads,
            element: Float16.self, name: "qwen4DeltaNetB")
        self.convOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: qkvChannels,
            element: Float16.self, name: "qwen4ConvOut")
        self.dnQBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: keyHeads * keyDim,
            element: Float16.self, name: "qwen4DeltaNetQ")
        self.dnKBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: keyHeads * keyDim,
            element: Float16.self, name: "qwen4DeltaNetK")
        self.betaBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueHeads,
            element: Float32.self, name: "qwen4Beta")
        self.decayBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueHeads,
            element: Float32.self, name: "qwen4Decay")
        self.coreOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueDim,
            element: Float16.self, name: "qwen4CoreOut")
        self.gatedOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueDim,
            element: Float16.self, name: "qwen4GatedOut")
        self.layerOutputBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4LayerOutput")

        // MoE block (step 4).
        let inter = cfg.moeIntermediateSize
        let slots = cfg.topKExperts
        self.mlpNormBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4MLPGRNorm")
        self.mlpDownBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcLowRank + hcCount,
            element: Float16.self, name: "qwen4MLPGRDown")
        self.mlpActBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcLowRank,
            element: Float16.self, name: "qwen4MLPGRAct")
        self.mlpUpBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4MLPGRUp")
        self.mlpOutputBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4MLPGROutput")
        self.mlpInjectBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcCount,
            element: Float32.self, name: "qwen4MLPGRInject")
        self.routerLogitsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: cfg.numExperts,
            element: Float32.self, name: "qwen4RouterLogits")
        self.routerTopIdsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: slots,
            element: UInt32.self, name: "qwen4RouterTopIds")
        self.routerTopWeightsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: slots,
            element: Float32.self, name: "qwen4RouterTopWeights")
        self.expertActsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: slots * inter,
            element: Float16.self, name: "qwen4ExpertActs")
        self.routedOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: slots * hiddenSize,
            element: Float16.self, name: "qwen4RoutedOut")
        self.sharedActsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: inter,
            element: Float16.self, name: "qwen4SharedActs")
        self.sharedOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4SharedOut")
        self.sharedGateBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: 1,
            element: Float16.self, name: "qwen4SharedGate")
        self.routedSumBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4RoutedSum")
        self.moeOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4MoEOut")
        self.zeroHiddenBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4ZeroHidden")
        self.zeroScalarBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: 1,
            element: Float16.self, name: "qwen4ZeroScalar")
        memset(zeroHiddenBuffer.contents(), 0, zeroHiddenBuffer.length)
        memset(zeroScalarBuffer.contents(), 0, zeroScalarBuffer.length)
        self.hMidSnapshotBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float32.self, name: "qwen4HMidSnapshot")
        self.sharedBlobBuffers = try Self.stageSharedExpertBlobs(
            device: context.device, queue: context.queue, model: model,
            hidden: hiddenSize, inter: inter, layers: cfg.numLayers)

        // PLE block (step 5).
        self.pleNgramBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4PLENgram")
        self.pleKeyRawBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4PLEKeyRaw")
        self.pleKeyBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4PLEKey")
        self.pleValueBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4PLEValue")
        self.pleQueryBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4PLEQuery")
        self.pleScoreBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcCount,
            element: Float32.self, name: "qwen4PLEScore")
        self.pleGBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4PLEG")
        self.pleNBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float16.self, name: "qwen4PLEN")
        self.pleConvOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float32.self, name: "qwen4PLEConvOut")
        self.hPLEInSnapshotBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float32.self, name: "qwen4PLEHInSnapshot")
        self.hAfterPLESnapshotBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float32.self, name: "qwen4PLEHAfterSnapshot")

        // Attention block (step 6).
        let queryHeads = Qwen4Attention.queryHeads
        let kvHeads = Qwen4Attention.kvHeads
        let headDim = Qwen4Attention.headDim
        let queryRowDim = queryHeads * headDim
        let kvRowDim = kvHeads * headDim
        self.positionsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: 1,
            element: UInt32.self, name: "qwen4Positions")
        self.attnQGBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryHeads * 2 * headDim,
            element: Float16.self, name: "qwen4AttnQG")
        self.attnQBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim,
            element: Float16.self, name: "qwen4AttnQ")
        self.attnGateBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim,
            element: Float16.self, name: "qwen4AttnGate")
        self.attnKBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: kvRowDim,
            element: Float16.self, name: "qwen4AttnK")
        self.attnVBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: kvRowDim,
            element: Float16.self, name: "qwen4AttnV")
        self.attnQNormedBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim,
            element: Float16.self, name: "qwen4AttnQNormed")
        self.attnKNormedBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: kvRowDim,
            element: Float16.self, name: "qwen4AttnKNormed")
        self.attnOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim,
            element: Float16.self, name: "qwen4AttnOut")
        self.attnGatedBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim,
            element: Float16.self, name: "qwen4AttnGated")
        self.attnQPreRopeSnapshotBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim,
            element: Float16.self, name: "qwen4AttnQPreRopeSnapshot")
        self.attnKPreRopeSnapshotBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: kvRowDim,
            element: Float16.self, name: "qwen4AttnKPreRopeSnapshot")

        // Indexer block (step 6, S17).
        let indexerU = (qwen4.indexerHeads + 1) * qwen4.indexerHeadDim
        self.idxUBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: indexerU,
            element: Float16.self, name: "qwen4IndexerU")
        self.idxQBuffer = try Self.makeWorkBuffer(
            device: context.device,
            elementCount: qwen4.indexerHeads * qwen4.indexerHeadDim,
            element: Float32.self, name: "qwen4IndexerQ")
        self.idxCandScoreBuffer = try Self.makeWorkBuffer(
            device: context.device,
            elementCount: indexerSlices * Qwen4Indexer.topK,
            element: Float32.self, name: "qwen4IndexerCandScore")
        self.idxCandIdBuffer = try Self.makeWorkBuffer(
            device: context.device,
            elementCount: indexerSlices * Qwen4Indexer.topK,
            element: UInt32.self, name: "qwen4IndexerCandId")
        self.idxCandCountBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: indexerSlices,
            element: UInt32.self, name: "qwen4IndexerCandCount")
        self.idxBlockIdsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: Qwen4Indexer.topK,
            element: Int32.self, name: "qwen4IndexerBlockIds")
        self.idxDenseBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: 1,
            element: UInt32.self, name: "qwen4IndexerDense")

        // The S17 indexer kernels read FP32 norm weights; the checkpoint
        // stores BF16 (the repack never quantizes norms). Convert the 128
        // elements of every attention layer once, at init.
        var qNormWeights: [Int: MTLBuffer] = [:]
        var kNormWeights: [Int: MTLBuffer] = [:]
        for layer in 0..<cfg.numLayers where cfg.fullAttentionLayerMask[layer] != 0 {
            qNormWeights[layer] = try Self.fp32CopyOfBF16(
                model.qwen4IndexerQLayerNorm(layer: layer),
                device: context.device, name: "qwen4IndexerQNorm\(layer)")
            kNormWeights[layer] = try Self.fp32CopyOfBF16(
                model.qwen4IndexerKLayerNorm(layer: layer),
                device: context.device, name: "qwen4IndexerKNorm\(layer)")
        }
        self.indexerQNormWeights = qNormWeights
        self.indexerKNormWeights = kNormWeights
    }

    /// Copies one stored BF16 tensor into a fresh FP32 shared work buffer
    /// (the S17 indexer kernels read FP32 norm weights).
    private static func fp32CopyOfBF16(_ view: TensorView,
                                       device: MTLDevice,
                                       name: String) throws -> MTLBuffer {
        guard view.dtype == 1 else {
            throw Qwen4RunnerError.unexpectedDtype(
                name: name, expected: 1, actual: view.dtype)
        }
        let count = Int(view.length / 2)
        let buffer = try makeWorkBuffer(device: device, elementCount: count,
                                        element: Float.self, name: name)
        let raw = UnsafeRawBufferPointer(start: view.buffer.contents(),
                                         count: Int(view.offset + view.length))
        let destination = buffer.contents().assumingMemoryBound(to: Float.self)
        for index in 0..<count {
            let bits = UInt32(raw.load(
                fromByteOffset: Int(view.offset) + index * 2, as: UInt16.self))
            destination[index] = Float(bitPattern: bits << 16)
        }
        return buffer
    }

    /// Blits the three resident shared-expert tensors (gate/up/down weights,
    /// scales, biases) of every layer into one C5-layout blob per layer, the
    /// Qwen3.6 `stageAllSharedExpertBlobs` pattern: `QwenMoE.expertOffsets`
    /// gives the intra-blob byte offsets and the two MoE kernels then run the
    /// shared expert as a one-slot pass.
    private static func stageSharedExpertBlobs(
        device: MTLDevice, queue: MTLCommandQueue, model: Model,
        hidden: Int, inter: Int, layers: Int
    ) throws -> [MTLBuffer] {
        let offsets = QwenMoE.expertOffsets(hidden: hidden, inter: inter)
        var blobs: [MTLBuffer] = []
        blobs.reserveCapacity(layers)
        for layer in 0..<layers {
            blobs.append(try makeWorkBuffer(
                device: device,
                elementCount: QwenMoE.expertBlobBytes(hidden: hidden, inter: inter),
                element: UInt8.self, name: "qwen4SharedBlob\(layer)"))
        }
        guard let commandBuffer = queue.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw Qwen4RunnerError.commandBufferFailed
        }
        for (layer, blob) in blobs.enumerated() {
            let sections: [(view: TensorView,
                            weight: UInt32, scales: UInt32, biases: UInt32)] = [
                (try model.qwen4SharedExpertGate(layer: layer),
                 offsets.gateWOff, offsets.gateSOff, offsets.gateBOff),
                (try model.qwen4SharedExpertUp(layer: layer),
                 offsets.upWOff, offsets.upSOff, offsets.upBOff),
                (try model.qwen4SharedExpertDown(layer: layer),
                 offsets.downWOff, offsets.downSOff, offsets.downBOff),
            ]
            for section in sections {
                blit.copy(from: section.view.buffer,
                          sourceOffset: Int(section.view.offset),
                          to: blob, destinationOffset: Int(section.weight),
                          size: Int(section.view.length))
                blit.copy(from: section.view.buffer,
                          sourceOffset: Int(section.view.scaleOffset),
                          to: blob, destinationOffset: Int(section.scales),
                          size: Int(section.view.scaleLength))
                blit.copy(from: section.view.buffer,
                          sourceOffset: Int(section.view.biasOffset),
                          to: blob, destinationOffset: Int(section.biases),
                          size: Int(section.view.biasLength))
            }
        }
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return blobs
    }

    /// `Qwen4Rope.pairs`: headDim/2 of the precise RoPE (step 6).
    private static let ropePairs = 32

    // MARK: - LogitProducer

    public func reset() {
        cache.reset()
        tappedHidden = [:]
        tappedHiddenCount = 0
        tappedInternals = [:]
        tappedNgramRows = nil
        tappedQsaSamples = [:]
        pendingTapRow = false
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

        // Layer loop (S21 steps 5–7): all `cfg.numLayers` layers. The linear
        // layers run Gated DeltaNet (PLE on `qwen4.pleLayer`), the attention
        // layers run the QSA indexer + sparse attention. Each layer is the
        // attention GR + mixer + inject, then the MLP GR + MoE + inject. A
        // debug run stops right after a layer so its work buffers survive for
        // `tappedInternals`.
        for layer in 0..<implementedLayerCount {
            if layer == qwen4.pleLayer {
                // The PLE reads its n-gram rows from the cache history before
                // the layer is encoded (3.5 "PLE", D8); the history advances
                // only at the end of `produce`.
                try runPLE(commandBuffer: commandBuffer, token: token, layer: layer)
            }
            if cfg.fullAttentionLayerMask[layer] != 0 {
                try runAttentionLayer(commandBuffer: commandBuffer,
                                      layer: layer, position: position)
            } else {
                try runLinearLayerMixer(commandBuffer: commandBuffer, layer: layer)
            }
            try await runLayerMoE(commandBuffer: &commandBuffer, layer: layer)
            recordHiddenTap(.afterLayer(layer), in: commandBuffer)
            if debugStopAfterLayer == layer {
                commandBuffer.commit()
                await commandBuffer.completed()
                finishHiddenTapRow()
                cache.advanceNgramHistory(with: Int(token))
                cache.advance(by: 1)
                return
            }
        }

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

    // MARK: - PLE block (step 5)

    /// The PLE block of the pinned PLE layer (3.5 "PLE (solo layer 1)", D8),
    /// run before the layer's GR attention mixer. The 16 n-gram rows are read
    /// from the cache history **before** the layer is encoded (the history
    /// advances only at the end of `produce`), the store dequantizes them
    /// into `e`, and the S16 kernels turn `e` and `H` into the residual
    /// `G + silu(C)` added to `H` in place:
    ///
    ///   k = RMSNormG(W_key · e; norm_key),  v = W_value · e
    ///   q = RMSNormG(H; norm_query)
    ///   s, G = gate(k, q, v)                (signed-sqrt scores, gated value)
    ///   N = RMSNormG(G; norm_conv)
    ///   C = dilated conv(N),  H += G + silu(C)   (conv state in the cache)
    ///
    /// `fetch` is a synchronous SSD read (16 × 72 B for decode); S29 may make
    /// it async or batch it. The PLE internals are recorded under the
    /// `ple_`-prefixed golden keys so they do not collide with the DeltaNet
    /// `q`/`k`/`v` keys the same layer records later.
    private func runPLE(commandBuffer: MTLCommandBuffer,
                        token: Int32, layer: Int) throws {
        precondition(layer == qwen4.pleLayer,
                     "the PLE block only exists on layer \(qwen4.pleLayer)")
        let epsilon = Float(qwen4.rmsNormEps)

        // Test-only `H_in`: `H` entering the PLE (the previous layer's output).
        if layer == debugInternalsLayer,
           let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(from: hBuffer, sourceOffset: 0,
                      to: hPLEInSnapshotBuffer, destinationOffset: 0,
                      size: hWidth * MemoryLayout<Float32>.size)
            blit.endEncoding()
        }

        // 1. n-gram rows from the cache history (does not advance it), then
        //    the store dequantizes the 16 × 72 B records into `e`.
        let rows = cache.ngramRows(for: Int(token))
        if layer == debugInternalsLayer {
            tappedNgramRows = rows
        }
        try ngramStore.fetch(rows: [rows.map { UInt64(truncatingIfNeeded: $0) }],
                             into: pleNgramBuffer)

        // 2. k = RMSNormG(W_key · e; norm_key); v = W_value · e.
        let keyProj = try model.qwen4PLEKeyProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: keyProj.buffer, weightsOffset: Int(keyProj.offset),
            scales: keyProj.buffer, scalesOffset: Int(keyProj.scaleOffset),
            biases: keyProj.buffer, biasesOffset: Int(keyProj.biasOffset),
            x: pleNgramBuffer, y: pleKeyRawBuffer,
            m: UInt32(hWidth), n: UInt32(hiddenSize))
        let normKey = try model.qwen4PLENormKey(layer: layer)
        ple.encodeRmsnormF16(
            commandBuffer: commandBuffer,
            x: pleKeyRawBuffer, weight: normKey.buffer,
            weightOffset: Int(normKey.offset), out: pleKeyBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: 1, eps: epsilon)
        let valueProj = try model.qwen4PLEValueProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: valueProj.buffer, weightsOffset: Int(valueProj.offset),
            scales: valueProj.buffer, scalesOffset: Int(valueProj.scaleOffset),
            biases: valueProj.buffer, biasesOffset: Int(valueProj.biasOffset),
            x: pleNgramBuffer, y: pleValueBuffer,
            m: UInt32(hiddenSize), n: UInt32(hiddenSize))

        // 3. q = RMSNormG(H; norm_query) (S13 kernel via the PLE wrapper).
        let normQuery = try model.qwen4PLENormQuery(layer: layer)
        ple.encodeQueryNorm(
            commandBuffer: commandBuffer,
            H: hBuffer, weight: normQuery.buffer,
            weightOffset: Int(normQuery.offset), out: pleQueryBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: 1, eps: epsilon)

        // 4. s, G = gate(k, q, v): signed-sqrt per-slice scores, gated value.
        ple.encodeGate(
            commandBuffer: commandBuffer,
            k: pleKeyBuffer, q: pleQueryBuffer, v: pleValueBuffer,
            s: pleScoreBuffer, G: pleGBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: 1)

        // 5. N = RMSNormG(G; norm_conv).
        let normConv = try model.qwen4PLENormConv(layer: layer)
        ple.encodeRmsnormF16(
            commandBuffer: commandBuffer,
            x: pleGBuffer, weight: normConv.buffer,
            weightOffset: Int(normConv.offset), out: pleNBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: 1, eps: epsilon)

        // 6. H += G + silu(C), C the dilated causal conv of N; the FP32 9-tap
        //    conv state lives in the cache (zero at the sequence start).
        let conv = try model.qwen4PLEConv1D(layer: layer)
        ple.encodeConvAdd(
            commandBuffer: commandBuffer,
            N: pleNBuffer, G: pleGBuffer,
            w: conv.buffer, wOffset: Int(conv.offset),
            H: hBuffer, C: pleConvOutBuffer,
            state: cache.pleConvStateBuffer, stateOffset: 0,
            channels: UInt32(hWidth), tokens: 1)

        // Test-only `H_after_ple`: `H` right after the PLE residual, before
        // the GR attention inject updates it.
        if layer == debugInternalsLayer,
           let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(from: hBuffer, sourceOffset: 0,
                      to: hAfterPLESnapshotBuffer, destinationOffset: 0,
                      size: hWidth * MemoryLayout<Float32>.size)
            blit.endEncoding()
        }

        // Test-only PLE internals (C7 golden keys of `layer1_ple.json`,
        // `ple_`-prefixed; the test maps them back). `ple_out` is derived by
        // the test as `H_after_ple − H_in` (the kernel folds it into `H`).
        recordInternals(layer: layer, [
            "ple_e": pleNgramBuffer,
            "ple_k": pleKeyBuffer,
            "ple_v": pleValueBuffer,
            "ple_q": pleQueryBuffer,
            "ple_s": pleScoreBuffer,
            "ple_G": pleGBuffer,
            "ple_N": pleNBuffer,
            "ple_C": pleConvOutBuffer,
            "ple_H_in": hPLEInSnapshotBuffer,
            "ple_H_after_ple": hAfterPLESnapshotBuffer,
        ])
    }

    // MARK: - Attention GR (steps 3, 6)

    /// The attention GR of `layer` (3.5): RMSNormG over `H`, W_down, gated
    /// act (writes `inj`), W_up, slice average into `grOutputBuffer`. Shared
    /// by the linear (DeltaNet) and the full-attention mixers; the GR work
    /// buffers are the ones the final mixer uses (only one GR runs at a
    /// time). Records the `gr_attn_*` golden keys when `layer` is tapped.
    private func runAttentionGR(commandBuffer: MTLCommandBuffer,
                                layer: Int) throws {
        let epsilon = Float(qwen4.rmsNormEps)
        let attnNorm = try model.qwen4AttnHCNorm(layer: layer)
        let attnDown = try model.qwen4AttnInputMixDown(layer: layer)
        let attnUp = try model.qwen4AttnInputMixUp(layer: layer)
        hc.encodeNorm(
            commandBuffer: commandBuffer,
            H: hBuffer,
            weight: attnNorm.buffer, weightOffset: Int(attnNorm.offset),
            out: grNormBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: 1, eps: epsilon)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: attnDown.buffer, weightsOffset: Int(attnDown.offset),
            scales: attnDown.buffer, scalesOffset: Int(attnDown.scaleOffset),
            biases: attnDown.buffer, biasesOffset: Int(attnDown.biasOffset),
            x: grNormBuffer, y: grDownBuffer,
            m: UInt32(hcLowRank + hcCount), n: UInt32(hWidth))
        hc.encodeAct(
            commandBuffer: commandBuffer,
            d: grDownBuffer, a: grActBuffer,
            inj: grInjectBuffer,
            dLen: UInt32(hcLowRank + hcCount), lowRank: UInt32(hcLowRank),
            hcCount: hcCount, tokens: 1, mixer: false)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: attnUp.buffer, weightsOffset: Int(attnUp.offset),
            scales: attnUp.buffer, scalesOffset: Int(attnUp.scaleOffset),
            biases: attnUp.buffer, biasesOffset: Int(attnUp.biasOffset),
            x: grActBuffer, y: grUpBuffer,
            m: UInt32(hWidth), n: UInt32(hcLowRank))
        hc.encodeMix(
            commandBuffer: commandBuffer,
            g: grUpBuffer, n: grNormBuffer, x: grOutputBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: 1)
        recordInternals(layer: layer, [
            "gr_attn_n": grNormBuffer,
            "gr_attn_d": grDownBuffer,
            "gr_attn_x": grOutputBuffer,
            "gr_attn_inj": grInjectBuffer,
        ])
    }

    // MARK: - Linear layer mixer (step 3)

    /// One linear (Gated DeltaNet) layer's mixer: the attention GR produces
    /// `x` and `inj`, the DeltaNet maps `x` to `y`, and the inject adds
    /// `inj ⊙ y` to `H` in place (3.5). The MLP GR and MoE are separate
    /// (steps 4–7). `layer` must be a linear layer.
    private func runLinearLayerMixer(commandBuffer: MTLCommandBuffer,
                                     layer: Int) throws {
        precondition(cfg.fullAttentionLayerMask[layer] == 0,
                     "layer \(layer) is a full-attention layer")
        let epsilon = Float(qwen4.rmsNormEps)
        let qkBytes = keyHeads * keyDim * MemoryLayout<Float16>.size

        try runAttentionGR(commandBuffer: commandBuffer, layer: layer)

        // Gated DeltaNet (3.5): the GR output `x` feeds the 4-bit qkv/z/a/b
        // projections, the causal conv + SiLU with the FP32 3-tap state in
        // the cache, the per-head L2 on q/k, the 1/sqrt(keyDim) scale on q,
        // the beta/decay gates, the in-place FP32 state scan, the gated
        // per-head RMSNorm with sigmoid(z), and the out projection.
        let inProjQKV = try model.qwen4InProjQKV(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: inProjQKV.buffer, weightsOffset: Int(inProjQKV.offset),
            scales: inProjQKV.buffer, scalesOffset: Int(inProjQKV.scaleOffset),
            biases: inProjQKV.buffer, biasesOffset: Int(inProjQKV.biasOffset),
            x: grOutputBuffer, y: qkvBuffer,
            m: UInt32(qkvChannels), n: UInt32(hiddenSize))
        let inProjZ = try model.qwen4InProjZ(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: inProjZ.buffer, weightsOffset: Int(inProjZ.offset),
            scales: inProjZ.buffer, scalesOffset: Int(inProjZ.scaleOffset),
            biases: inProjZ.buffer, biasesOffset: Int(inProjZ.biasOffset),
            x: grOutputBuffer, y: zBuffer,
            m: UInt32(valueDim), n: UInt32(hiddenSize))
        let inProjA = try model.qwen4InProjA(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: inProjA.buffer, weightsOffset: Int(inProjA.offset),
            scales: inProjA.buffer, scalesOffset: Int(inProjA.scaleOffset),
            biases: inProjA.buffer, biasesOffset: Int(inProjA.biasOffset),
            x: grOutputBuffer, y: dnABuffer,
            m: UInt32(valueHeads), n: UInt32(hiddenSize))
        let inProjB = try model.qwen4InProjB(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: inProjB.buffer, weightsOffset: Int(inProjB.offset),
            scales: inProjB.buffer, scalesOffset: Int(inProjB.scaleOffset),
            biases: inProjB.buffer, biasesOffset: Int(inProjB.biasOffset),
            x: grOutputBuffer, y: dnBBuffer,
            m: UInt32(valueHeads), n: UInt32(hiddenSize))

        let conv = try model.qwen4LinearConv1D(layer: layer)
        guard let convOffset = cache.convStateByteOffset(layer: layer) else {
            preconditionFailure("linear layer \(layer) has no conv state slot")
        }
        deltaPrep.encodeConvSilu(
            commandBuffer: commandBuffer,
            qkv: qkvBuffer,
            convWeight: conv.buffer, weightOffset: Int(conv.offset),
            stateIn: cache.convStateBuffer, stateInOffset: convOffset,
            y: convOutBuffer,
            stateOut: cache.convStateBuffer, stateOutOffset: convOffset,
            channels: UInt32(qkvChannels), tokens: 1)

        qwenNorms.encodeL2PerHead(
            commandBuffer: commandBuffer,
            x: convOutBuffer, xOffset: 0,
            out: dnQBuffer, outOffset: 0,
            headDim: UInt32(keyDim), numHeads: keyHeads, rows: 1, eps: epsilon)
        qwenNorms.encodeL2PerHead(
            commandBuffer: commandBuffer,
            x: convOutBuffer, xOffset: qkBytes,
            out: dnKBuffer, outOffset: 0,
            headDim: UInt32(keyDim), numHeads: keyHeads, rows: 1, eps: epsilon)
        deltaPrep.encodeScale(
            commandBuffer: commandBuffer,
            x: dnQBuffer, xOffset: 0, out: dnQBuffer, outOffset: 0,
            scale: 1.0 / sqrt(Float(keyDim)),
            n: keyHeads * keyDim)

        let aLog = try model.qwen4ALog(layer: layer)
        let dtBias = try model.qwen4DtBias(layer: layer)
        deltaPrep.encodeGates(
            commandBuffer: commandBuffer,
            a: dnABuffer, b: dnBBuffer,
            aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
            dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
            betaOut: betaBuffer, decayOut: decayBuffer,
            heads: UInt32(valueHeads), tokens: 1)

        guard let deltaOffset = cache.deltaStateByteOffset(layer: layer) else {
            preconditionFailure("linear layer \(layer) has no DeltaNet state slot")
        }
        deltaScan.encodeScan(
            commandBuffer: commandBuffer,
            q: dnQBuffer, qOffset: 0,
            k: dnKBuffer, kOffset: 0,
            v: convOutBuffer, vOffset: 2 * qkBytes,
            beta: betaBuffer, decay: decayBuffer,
            state: cache.deltaStateBuffer, stateOffset: deltaOffset,
            o: coreOutBuffer,
            tokens: 1,
            valueHeads: valueHeads, keyHeads: keyHeads,
            keyDim: keyDim, valueDim: qwen4.linearValueHeadDim,
            vRowStride: qkvChannels)

        let deltaNorm = try model.qwen4DeltaNetNorm(layer: layer)
        qwen4Norms.encodeGatedPerHead(
            commandBuffer: commandBuffer,
            o: coreOutBuffer, z: zBuffer,
            weight: deltaNorm.buffer, weightOffset: Int(deltaNorm.offset),
            out: gatedOutBuffer,
            headDim: UInt32(qwen4.linearValueHeadDim),
            numHeads: valueHeads, rows: 1, eps: epsilon)

        let outProj = try model.qwen4OutProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: outProj.buffer, weightsOffset: Int(outProj.offset),
            scales: outProj.buffer, scalesOffset: Int(outProj.scaleOffset),
            biases: outProj.buffer, biasesOffset: Int(outProj.biasOffset),
            x: gatedOutBuffer, y: layerOutputBuffer,
            m: UInt32(hiddenSize), n: UInt32(valueDim))

        // Hyper-connection inject: H += inj ⊙ y (3.5), in place.
        hc.encodeInject(
            commandBuffer: commandBuffer,
            H: hBuffer,
            inj: grInjectBuffer,
            y: layerOutputBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: 1)

        // The MLP inject (step 4) updates `H` in place later in the same
        // `produce`, so the tapped `H_mid` is blit here while `H` still
        // holds the post-DeltaNet value.
        if layer == debugInternalsLayer,
           let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(from: hBuffer, sourceOffset: 0,
                      to: hMidSnapshotBuffer, destinationOffset: 0,
                      size: hWidth * MemoryLayout<Float32>.size)
            blit.endEncoding()
        }

        // Test-only internals under the C7 golden keys (step 3; the
        // `gr_attn_*` keys come from `runAttentionGR`). `v` is the conv
        // output slice at `2 · qkBytes`; the test applies that offset.
        // `g` is the decay the gates kernel writes: the Qwen4 golden stores
        // `compute_g`, i.e. the decay, not the pre-exponential value, so no
        // CPU recomputation is needed (unlike Qwen3.6). The DeltaNet keys
        // keep dedicated buffers, so the references stay valid until the
        // test reads them.
        recordInternals(layer: layer, [
            "qkv_raw": qkvBuffer,
            "z": zBuffer,
            "a": dnABuffer,
            "b": dnBBuffer,
            "conv_out": convOutBuffer,
            "q": dnQBuffer,
            "k": dnKBuffer,
            "v": convOutBuffer,
            "beta": betaBuffer,
            "g": decayBuffer,
            "core_out": coreOutBuffer,
            "gated_out": gatedOutBuffer,
            "mixer_out": layerOutputBuffer,
            "H_mid": hMidSnapshotBuffer,
            "state_heads0to3": cache.deltaStateBuffer,
        ])
    }

    // MARK: - Attention layer (step 6)

    /// One full-attention layer's mixer (3.5 "Layer di attention con QSA"),
    /// one token: the attention GR produces `x` and `inj`, the q/k/v
    /// projections plus per-head norms and the precise RoPE64 feed the KV
    /// cache, the S17 indexer selects the positions (dense causal under the
    /// 2.048-token budget), the S18 kernel runs the attention over that set,
    /// the output gate and o_proj produce `y`, and the inject adds
    /// `inj ⊙ y` to `H` in place. The MLP GR and MoE are separate
    /// (step 4). `layer` must satisfy `fullAttentionLayerMask[layer] != 0`.
    private func runAttentionLayer(commandBuffer: MTLCommandBuffer,
                                   layer: Int, position: Int) throws {
        precondition(cfg.fullAttentionLayerMask[layer] != 0,
                     "layer \(layer) is a linear layer")
        guard let kvSlot = cache.attentionSlot[layer],
              let queueOffset = cache.rawKeyQueueByteOffset(layer: layer),
              let qNormWeights = indexerQNormWeights[layer],
              let kNormWeights = indexerKNormWeights[layer] else {
            preconditionFailure("attention layer \(layer) has no cache slot")
        }
        let epsilon = Float(qwen4.rmsNormEps)
        let queryHeads = Qwen4Attention.queryHeads
        let kvHeads = Qwen4Attention.kvHeads
        let headDim = Qwen4Attention.headDim
        let queryRowDim = queryHeads * headDim
        let kvRowDim = kvHeads * headDim

        try runAttentionGR(commandBuffer: commandBuffer, layer: layer)

        // The absolute position every kernel reads (shared memory, CPU).
        positionsBuffer.contents()
            .assumingMemoryBound(to: UInt32.self)[0] = UInt32(position)

        // q/k/v projections of the GR output `x` (3.5; Qwen4 has no input
        // norm outside the GR).
        let qProj = try model.qwen4QProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: qProj.buffer, weightsOffset: Int(qProj.offset),
            scales: qProj.buffer, scalesOffset: Int(qProj.scaleOffset),
            biases: qProj.buffer, biasesOffset: Int(qProj.biasOffset),
            x: grOutputBuffer, y: attnQGBuffer,
            m: UInt32(queryHeads * 2 * headDim), n: UInt32(hiddenSize))
        // Per head the q_proj rows are [query 256][gate 256]: split them.
        qwenAttn.encodeSplitQG(
            commandBuffer: commandBuffer,
            qg: attnQGBuffer, q: attnQBuffer, gate: attnGateBuffer,
            queryHeads: queryHeads, headDim: headDim, rows: 1)
        let qNorm = try model.qwen4QNorm(layer: layer)
        qwenNorms.encodePerHead(
            commandBuffer: commandBuffer,
            x: attnQBuffer,
            weight: qNorm.buffer, weightOffset: Int(qNorm.offset),
            out: attnQNormedBuffer,
            headDim: UInt32(headDim), numHeads: queryHeads, rows: 1,
            eps: epsilon, mode: .plain)
        let kProj = try model.qwen4KProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: kProj.buffer, weightsOffset: Int(kProj.offset),
            scales: kProj.buffer, scalesOffset: Int(kProj.scaleOffset),
            biases: kProj.buffer, biasesOffset: Int(kProj.biasOffset),
            x: grOutputBuffer, y: attnKBuffer,
            m: UInt32(kvRowDim), n: UInt32(hiddenSize))
        let vProj = try model.qwen4VProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: vProj.buffer, weightsOffset: Int(vProj.offset),
            scales: vProj.buffer, scalesOffset: Int(vProj.scaleOffset),
            biases: vProj.buffer, biasesOffset: Int(vProj.biasOffset),
            x: grOutputBuffer, y: attnVBuffer,
            m: UInt32(kvRowDim), n: UInt32(hiddenSize))
        let kNorm = try model.qwen4KNorm(layer: layer)
        qwenNorms.encodePerHead(
            commandBuffer: commandBuffer,
            x: attnKBuffer,
            weight: kNorm.buffer, weightOffset: Int(kNorm.offset),
            out: attnKNormedBuffer,
            headDim: UInt32(headDim), numHeads: kvHeads, rows: 1,
            eps: epsilon, mode: .plain)

        // Test-only: keep the normalized, not yet rotated q and k (golden
        // `q` / `k`) before the RoPE rewrites them in place.
        if layer == debugInternalsLayer,
           let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(from: attnQNormedBuffer, sourceOffset: 0,
                      to: attnQPreRopeSnapshotBuffer, destinationOffset: 0,
                      size: queryRowDim * MemoryLayout<Float16>.size)
            blit.copy(from: attnKNormedBuffer, sourceOffset: 0,
                      to: attnKPreRopeSnapshotBuffer, destinationOffset: 0,
                      size: kvRowDim * MemoryLayout<Float16>.size)
            blit.endEncoding()
        }

        // Precise RoPE64 in place on the rotated q/k (3.5 "RoPE precisa"):
        // the first 64 dimensions, the FP32 angle `Float(p) · inv_freq_i`,
        // `invFreqBuffer` rebuilt at init (S15).
        rope.encodePrecise(
            commandBuffer: commandBuffer,
            x: attnQNormedBuffer, positions: positionsBuffer,
            invFreq: invFreqBuffer,
            headDim: UInt32(headDim), numHeads: queryHeads, rows: 1)
        rope.encodePrecise(
            commandBuffer: commandBuffer,
            x: attnKNormedBuffer, positions: positionsBuffer,
            invFreq: invFreqBuffer,
            headDim: UInt32(headDim), numHeads: kvHeads, rows: 1)

        // KV write at the absolute position (the cache is per-attention-slot
        // `[position][kvHeads][headDim]`; the offset stays at the slot base
        // and the kernels index absolute positions).
        qwenAttn.encodeKVWrite(
            commandBuffer: commandBuffer,
            k: attnKNormedBuffer, v: attnVBuffer,
            kvK: cache.kBuffers[kvSlot], kvV: cache.vBuffers[kvSlot],
            rows: 1, kvHeads: kvHeads, headDim: headDim,
            kvStart: UInt32(position), posStride: kvRowDim,
            headStride: headDim)

        // QSA indexer (S17): the u projection, then prepare (FP32 q_idx with
        // norm + RoPE, the raw-key queue and the completed block keys live
        // in the cache), the slice selection and the global merge. The dense
        // rule (`nc ≤ 512` → `S = {0..p}`) comes from the position inside
        // the kernels: no CPU branch.
        let indexProj = try model.qwen4IndexerIndexQKProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: indexProj.buffer, weightsOffset: Int(indexProj.offset),
            scales: indexProj.buffer, scalesOffset: Int(indexProj.scaleOffset),
            biases: indexProj.buffer, biasesOffset: Int(indexProj.biasOffset),
            x: grOutputBuffer, y: idxUBuffer,
            m: UInt32((qwen4.indexerHeads + 1) * qwen4.indexerHeadDim),
            n: UInt32(hiddenSize))
        indexer.encodePrepare(
            commandBuffer: commandBuffer,
            u: idxUBuffer, positions: positionsBuffer,
            invFreq: invFreqBuffer,
            qWeight: qNormWeights, qWeightOffset: 0,
            kWeight: kNormWeights, kWeightOffset: 0,
            qIdx: idxQBuffer,
            queue: cache.rawKeyQueueBuffer, queueOffset: queueOffset,
            blockKeys: cache.blockKeyBuffers[kvSlot], blockKeysOffset: 0,
            tokens: 1)
        indexer.encodeSelect(
            commandBuffer: commandBuffer,
            qIdx: idxQBuffer,
            blockKeys: cache.blockKeyBuffers[kvSlot],
            positions: positionsBuffer,
            candScore: idxCandScoreBuffer, candId: idxCandIdBuffer,
            candCount: idxCandCountBuffer,
            queries: 1, numSlices: indexerSlices,
            blocksPerSlice: Qwen4Indexer.topK)
        indexer.encodeMerge(
            commandBuffer: commandBuffer,
            candScore: idxCandScoreBuffer, candId: idxCandIdBuffer,
            candCount: idxCandCountBuffer, positions: positionsBuffer,
            blockIds: idxBlockIdsBuffer, dense: idxDenseBuffer,
            queries: 1, numSlices: indexerSlices)

        // Test-only (step 8): capture the QSA selection of the captured
        // layers at the captured positions. The blit is encoded here, in the
        // same command buffer as the merge, because the indexer work buffers
        // are reused by the next layer.
        if debugQsaCaptureLayers.contains(layer),
           debugQsaCapturePositions.contains(position) {
            recordQsaSample(layer: layer, position: position,
                            in: commandBuffer)
        }

        // Test-only (step 8): record the merged dense flag of every attention
        // layer at every position. The flag is a function of the position
        // alone, so the layers write the same value; the blit sits in the same
        // command buffer as the merge, like the QSA sample above.
        if let flags = debugDenseFlags,
           let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(from: idxDenseBuffer, sourceOffset: 0,
                      to: flags,
                      destinationOffset: position * MemoryLayout<UInt32>.size,
                      size: MemoryLayout<UInt32>.size)
            blit.endEncoding()
        }

        // Attention over the selected positions (dense causal under the
        // budget, the 512 chosen blocks above it): the rotated q reads the
        // KV cache at absolute positions, the output lands pre-gate in
        // `attnOutBuffer` (golden `attn_out`).
        qwen4Attn.encodeSparseAttention(
            commandBuffer: commandBuffer,
            q: attnQNormedBuffer,
            kvK: cache.kBuffers[kvSlot], kvV: cache.vBuffers[kvSlot],
            out: attnOutBuffer,
            positions: positionsBuffer, dense: idxDenseBuffer,
            blockIds: idxBlockIdsBuffer, queryTokens: 1)

        // Output gate `attn · sigmoid(gate)` (3.5) and the o projection.
        qwenAttn.encodeGate(
            commandBuffer: commandBuffer,
            attn: attnOutBuffer, gate: attnGateBuffer,
            out: attnGatedBuffer, count: queryRowDim)
        let oProj = try model.qwen4OProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: oProj.buffer, weightsOffset: Int(oProj.offset),
            scales: oProj.buffer, scalesOffset: Int(oProj.scaleOffset),
            biases: oProj.buffer, biasesOffset: Int(oProj.biasOffset),
            x: attnGatedBuffer, y: layerOutputBuffer,
            m: UInt32(hiddenSize), n: UInt32(queryRowDim))

        // Hyper-connection inject: H += inj ⊙ y (3.5), in place.
        hc.encodeInject(
            commandBuffer: commandBuffer,
            H: hBuffer,
            inj: grInjectBuffer,
            y: layerOutputBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: 1)

        // Test-only internals under the C7 golden keys (step 6). The
        // attention `q`/`k`/`v` do not collide with the PLE keys (the PLE
        // exists on layer 1 only), so they keep the golden names. `idx_kraw`
        // is the trailing 128 elements of `idxUBuffer` (the test applies the
        // offset); `idx_block_keys` lives in the cache block-key buffer and
        // the test reads it there.
        recordInternals(layer: layer, [
            "q": attnQPreRopeSnapshotBuffer,
            "gate": attnGateBuffer,
            "k": attnKPreRopeSnapshotBuffer,
            "v": attnVBuffer,
            "q_rope": attnQNormedBuffer,
            "k_rope": attnKNormedBuffer,
            "idx_q": idxQBuffer,
            "idx_kraw": idxUBuffer,
            "attn_out": attnOutBuffer,
            "gated": attnGatedBuffer,
            "mixer_out": layerOutputBuffer,
        ])
    }

    // MARK: - MoE block (step 4)

    /// One MoE block (3.5 "Blocco MoE") following the mixer of `layer`, one
    /// token: the MLP GR produces `x` and `inj_m`, the BF16 router picks the
    /// top-8 experts, the routed blobs are streamed from the layer file (C5)
    /// after a readback of the ids, the shared expert runs as a one-slot
    /// pass over the pre-staged resident blob, and the block output
    /// `y = routed + sg·shared` injects into `H` (Qwen4 has no residual
    /// inside the block).
    ///
    /// The top-8 ids live on the GPU after the router kernel, so the pass
    /// commits and waits once to read them back, streams the expert blobs,
    /// and continues on a fresh command buffer (`inout`), the Qwen3.6
    /// `runMoELayer` pattern. The Qwen4 golden lists the top-8 in descending
    /// weight order with ties by ascending expert id — the same order
    /// `Qwen4Router.encodeTopK` selects in — so no reordering happens here.
    private func runLayerMoE(commandBuffer: inout MTLCommandBuffer,
                             layer: Int) async throws {
        let hidden = hiddenSize
        let inter = cfg.moeIntermediateSize
        let slots = cfg.topKExperts

        // MLP GR (3.5): same kernels and shapes as the attention GR, with
        // the MLP weights and dedicated buffers (golden `gr_mlp_x`,
        // `gr_mlp_inj`).
        let mlpNorm = try model.qwen4MLPHCNorm(layer: layer)
        let mlpDown = try model.qwen4MLPInputMixDown(layer: layer)
        let mlpUp = try model.qwen4MLPInputMixUp(layer: layer)
        hc.encodeNorm(
            commandBuffer: commandBuffer,
            H: hBuffer,
            weight: mlpNorm.buffer, weightOffset: Int(mlpNorm.offset),
            out: mlpNormBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: 1, eps: Float(qwen4.rmsNormEps))
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: mlpDown.buffer, weightsOffset: Int(mlpDown.offset),
            scales: mlpDown.buffer, scalesOffset: Int(mlpDown.scaleOffset),
            biases: mlpDown.buffer, biasesOffset: Int(mlpDown.biasOffset),
            x: mlpNormBuffer, y: mlpDownBuffer,
            m: UInt32(hcLowRank + hcCount), n: UInt32(hWidth))
        hc.encodeAct(
            commandBuffer: commandBuffer,
            d: mlpDownBuffer, a: mlpActBuffer,
            inj: mlpInjectBuffer,
            dLen: UInt32(hcLowRank + hcCount), lowRank: UInt32(hcLowRank),
            hcCount: hcCount, tokens: 1, mixer: false)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: mlpUp.buffer, weightsOffset: Int(mlpUp.offset),
            scales: mlpUp.buffer, scalesOffset: Int(mlpUp.scaleOffset),
            biases: mlpUp.buffer, biasesOffset: Int(mlpUp.biasOffset),
            x: mlpActBuffer, y: mlpUpBuffer,
            m: UInt32(hWidth), n: UInt32(hcLowRank))
        hc.encodeMix(
            commandBuffer: commandBuffer,
            g: mlpUpBuffer, n: mlpNormBuffer, x: mlpOutputBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: 1)

        // Router: BF16 GEMV with FP32 accumulation (never quantized, C5),
        // then the FP32 top-8 with renormalized softmax weights.
        let router = try model.qwen4Router(layer: layer)
        router4.encodeGemvBf16F32(
            commandBuffer: commandBuffer,
            w: router.buffer, wOffset: Int(router.offset),
            x: mlpOutputBuffer, y: routerLogitsBuffer,
            m: cfg.numExperts, n: hidden, tokens: 1)
        router4.encodeTopK(
            commandBuffer: commandBuffer,
            logits: routerLogitsBuffer,
            indices: routerTopIdsBuffer,
            weights: routerTopWeightsBuffer,
            experts: cfg.numExperts, topK: slots)

        // The routed experts are read from the layer file (C5), so the ids
        // must be on the CPU first: commit, read them back, stream the
        // blobs, and continue on a fresh command buffer.
        commandBuffer.commit()
        await commandBuffer.completed()
        let idsRaw = UnsafeMutableRawBufferPointer(
            start: routerTopIdsBuffer.contents(),
            count: slots * MemoryLayout<UInt32>.size)
        let experts = (0..<slots).map {
            Int(idsRaw.load(fromByteOffset: $0 * MemoryLayout<UInt32>.size,
                            as: UInt32.self))
        }
        let blobs = try await model.fetchRoutedExperts(layer: layer,
                                                       experts: experts)
        guard let routedArgBuffer = moe.makeBlobsArgumentBuffer(
            blobs: blobs.map(\.buffer), slots: slots)
        else {
            throw Qwen4RunnerError.argumentBufferFailed(name: "routedBlobs")
        }
        commandBuffer = try makeCommandBuffer()

        // C5 intra-blob offsets (routed and shared experts share the
        // layout); the routed slot buffers start at the blob beginning.
        let offsets = QwenMoE.expertOffsets(hidden: hidden, inter: inter)

        // Routed: silu(gate·x) ⊙ (up·x) per slot, then the down projection.
        moe.encodeGateUpSilu(
            commandBuffer: commandBuffer,
            blobsArgBuffer: routedArgBuffer, blobs: blobs.map(\.buffer),
            offsets: offsets,
            x: mlpOutputBuffer, acts: expertActsBuffer,
            hidden: hidden, inter: inter, slots: slots)
        moe.encodeDown(
            commandBuffer: commandBuffer,
            blobsArgBuffer: routedArgBuffer, blobs: blobs.map(\.buffer),
            offsets: offsets,
            acts: expertActsBuffer, routedOut: routedOutBuffer,
            hidden: hidden, inter: inter, slots: slots)

        // Shared expert: the same two kernels as a one-slot pass over the
        // resident tensors pre-staged at init (`sharedBlobBuffers`).
        let sharedBlob = sharedBlobBuffers[layer]
        guard let sharedArgBuffer = moe.makeBlobsArgumentBuffer(
            blobs: [sharedBlob], slots: 1)
        else {
            throw Qwen4RunnerError.argumentBufferFailed(name: "sharedBlob")
        }
        moe.encodeGateUpSilu(
            commandBuffer: commandBuffer,
            blobsArgBuffer: sharedArgBuffer, blobs: [sharedBlob],
            offsets: offsets,
            x: mlpOutputBuffer, acts: sharedActsBuffer,
            hidden: hidden, inter: inter, slots: 1)
        moe.encodeDown(
            commandBuffer: commandBuffer,
            blobsArgBuffer: sharedArgBuffer, blobs: [sharedBlob],
            offsets: offsets,
            acts: sharedActsBuffer, routedOut: sharedOutBuffer,
            hidden: hidden, inter: inter, slots: 1)

        // sg = sigmoid(W_sg · x): 4-bit GEMV (1×hidden) and the elementwise
        // sigmoid, in place on the FP16 scalar (the Qwen3.6 sigmoid kernel).
        let gateScalar = try model.qwen4SharedExpertGateScalar(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: gateScalar.buffer, weightsOffset: Int(gateScalar.offset),
            scales: gateScalar.buffer, scalesOffset: Int(gateScalar.scaleOffset),
            biases: gateScalar.buffer, biasesOffset: Int(gateScalar.biasOffset),
            x: mlpOutputBuffer, y: sharedGateBuffer,
            m: 1, n: UInt32(hidden))
        qwenRouter.encodeSigmoid(
            commandBuffer: commandBuffer,
            x: sharedGateBuffer, out: sharedGateBuffer, count: 1)

        // Test-only: the routed contribution alone (the golden
        // `routed_out`): the residual kernel with zero residual and shared
        // inputs reduces to the weighted sum Σ w·down.
        if layer == debugInternalsLayer {
            moe.encodeResidual(
                commandBuffer: commandBuffer,
                residual: zeroHiddenBuffer,
                routedOut: routedOutBuffer,
                sharedOut: zeroHiddenBuffer,
                routingW: routerTopWeightsBuffer,
                sg: zeroScalarBuffer,
                y: routedSumBuffer,
                hidden: hidden, slots: slots)
        }

        // y = Σ w·routed + sg·shared (3.5); Qwen4 has no residual inside
        // the block, so the residual input is zero and the golden `moe_out`
        // is `y` itself.
        moe.encodeResidual(
            commandBuffer: commandBuffer,
            residual: zeroHiddenBuffer,
            routedOut: routedOutBuffer,
            sharedOut: sharedOutBuffer,
            routingW: routerTopWeightsBuffer,
            sg: sharedGateBuffer,
            y: moeOutBuffer,
            hidden: hidden, slots: slots)

        // Hyper-connection inject: H += inj_m ⊙ y (3.5), in place.
        hc.encodeInject(
            commandBuffer: commandBuffer,
            H: hBuffer,
            inj: mlpInjectBuffer,
            y: moeOutBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: 1)

        // Test-only MoE internals of the tapped layer (C7 golden keys).
        // `routed_out` is the weighted sum, not the per-slot projections;
        // `shared_out` is the pre-gate shared projection: the golden row
        // carries the sg factor (a positive scalar, so the cosine is
        // unaffected, like Qwen3.6); `H_out` is `hBuffer` after the inject.
        recordInternals(layer: layer, [
            "gr_mlp_x": mlpOutputBuffer,
            "gr_mlp_inj": mlpInjectBuffer,
            "router_logits": routerLogitsBuffer,
            "router_top_ids": routerTopIdsBuffer,
            "router_top_weights": routerTopWeightsBuffer,
            "routed_out": routedSumBuffer,
            "shared_out": sharedOutBuffer,
            "moe_out": moeOutBuffer,
            "H_out": hBuffer,
        ])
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
        if let filter = debugTapPositions, !filter.contains(cache.position) {
            return
        }
        pendingTapRow = true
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
        guard let tap = debugHiddenTap else { return }
        if debugTapPositions != nil {
            // Position-filter mode: one row per captured produce.
            guard pendingTapRow, tappedHiddenCount + 1 <= tap.rows else {
                pendingTapRow = false
                return
            }
            pendingTapRow = false
            tappedHiddenCount += 1
            return
        }
        guard tappedHiddenCount + count <= tap.rows else { return }
        tappedHiddenCount += count
    }

    /// Test-only (step 8): copies the indexer work buffers of `layer` at
    /// `position` into a fresh `Qwen4QsaSample`. The blit is encoded while
    /// `runAttentionLayer` runs, so the copy lands before the next layer
    /// overwrites the work buffers; the test reads the samples after the
    /// command buffer of `produce` completes.
    private func recordQsaSample(layer: Int, position: Int,
                                 in commandBuffer: MTLCommandBuffer) {
        let key = Qwen4QsaSampleKey(layer: layer, position: position)
        if tappedQsaSamples[key] == nil {
            let candidateElements = indexerSlices * Qwen4Indexer.topK
            do {
                let sample = Qwen4QsaSample(
                    blockIds: try Self.makeWorkBuffer(
                        device: ctx.device,
                        elementCount: Qwen4Indexer.topK,
                        element: Int32.self, name: "qsaBlockIds"),
                    dense: try Self.makeWorkBuffer(
                        device: ctx.device, elementCount: 1,
                        element: UInt32.self, name: "qsaDense"),
                    candScore: try Self.makeWorkBuffer(
                        device: ctx.device, elementCount: candidateElements,
                        element: Float.self, name: "qsaCandScore"),
                    candId: try Self.makeWorkBuffer(
                        device: ctx.device, elementCount: candidateElements,
                        element: UInt32.self, name: "qsaCandId"),
                    candCount: try Self.makeWorkBuffer(
                        device: ctx.device, elementCount: indexerSlices,
                        element: UInt32.self, name: "qsaCandCount"))
                tappedQsaSamples[key] = sample
            } catch {
                preconditionFailure("QSA sample allocation failed: \(error)")
            }
        }
        guard let sample = tappedQsaSamples[key],
              let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        blit.copy(from: idxBlockIdsBuffer, sourceOffset: 0,
                  to: sample.blockIds, destinationOffset: 0,
                  size: Qwen4Indexer.topK * MemoryLayout<Int32>.size)
        blit.copy(from: idxDenseBuffer, sourceOffset: 0,
                  to: sample.dense, destinationOffset: 0,
                  size: MemoryLayout<UInt32>.size)
        blit.copy(from: idxCandScoreBuffer, sourceOffset: 0,
                  to: sample.candScore, destinationOffset: 0,
                  size: indexerSlices * Qwen4Indexer.topK
                        * MemoryLayout<Float>.size)
        blit.copy(from: idxCandIdBuffer, sourceOffset: 0,
                  to: sample.candId, destinationOffset: 0,
                  size: indexerSlices * Qwen4Indexer.topK
                        * MemoryLayout<UInt32>.size)
        blit.copy(from: idxCandCountBuffer, sourceOffset: 0,
                  to: sample.candCount, destinationOffset: 0,
                  size: indexerSlices * MemoryLayout<UInt32>.size)
        blit.endEncoding()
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
    case argumentBufferFailed(name: String)
    case unexpectedDtype(name: String, expected: UInt8, actual: UInt8)

    var description: String {
        switch self {
        case .bufferAllocationFailed(let name, let bytes):
            return "Qwen4 runner work buffer \(name) allocation failed (\(bytes) B)"
        case .commandBufferFailed:
            return "Qwen4 runner command buffer creation failed"
        case .argumentBufferFailed(let name):
            return "Qwen4 runner \(name) argument buffer allocation failed"
        case .unexpectedDtype(let name, let expected, let actual):
            return "Qwen4 runner tensor \(name) has dtype \(actual), expected \(expected)"
        }
    }
}
