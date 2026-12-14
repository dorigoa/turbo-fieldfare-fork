import Foundation
import Metal

/// Token-at-a-time decode runner for Qwen4 (S21), with the S22 chunked
/// prefill.
///
/// Step 2 skeleton: embedding → hyper-connection tile → final GR mixer →
/// lm_head GEMV. Step 3 added the layer-0 attention GR and Gated DeltaNet;
/// step 4 the layer-0 MLP GR and MoE block; step 5 the PLE and the layer
/// loop; step 6 the full-attention layers with the QSA indexer (layers 0–3).
/// Step 7 runs all `cfg.numLayers`. S22 adds `prefillChunked`: the forward
/// pass over `T` rows at a time (the linear layers and the MoE since step 2,
/// the PLE since step 3, the attention projections, the KV write and the
/// QSA indexer since step 4, with the sparse attention dispatched one query
/// at a time), in chunks of `min(config.chunkTokens, maxPrefillChunkTokens)`.
///
/// `@unchecked Sendable` like `QwenHybridForwardRunner`: the Metal objects
/// are thread-safe for encoding and the debug taps are test-only
/// single-thread state.
final class Qwen4ForwardRunner: LogitProducer,
                                ChunkedPrefillRunner,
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

    /// S22: the largest prefill chunk the work buffers are sized for. The
    /// Qwen4 runner plans its own spans (map S22 §2): the 256-token cap of
    /// `PrefillChunkPlanner` exists for the Gemma vision scratch and the
    /// Qwen3.6 KV ring, neither of which applies here, so the chunk is
    /// `min(config.chunkTokens, maxPrefillChunkTokens)`.
    static let maxPrefillChunkTokens = 2048

    /// S22: the chunked-prefill commit state (Qwen3.6 pattern): a prefill
    /// that wrote KV rows without committing leaves the runner dirty until
    /// `reset()`.
    var chunkCommitState = PrefillChunkCommitState()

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

    // MARK: - Work buffers
    //
    // S22: the buffers the chunked prefill writes with `T` rows are sized
    // `maxPrefillChunkTokens` rows at init (map S22 §5, the adopted option);
    // decode and prefill share them, with decode on row 0 (offset 0), like
    // the Qwen3.6 runner. The PLE work buffers joined them at step 3; the
    // attention/indexer work buffers stay one row until step 4 gives them
    // the `T`-row path; the decode-only snapshots stay one row.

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
    // layer buffers: the PLE exists on a single layer. S22 step 3: sized
    // `maxPrefillChunkTokens` rows — decode uses row 0 (offset 0), the
    // chunked prefill row `t` of the chunk.

    /// Fetched n-gram embedding `e`, FP16 [hiddenSize] (`store.fetch` output;
    /// golden `e`); `maxPrefillChunkTokens` rows, one per chunk token.
    let pleNgramBuffer: MTLBuffer
    /// PLE key pre-norm `W_key · e`, FP16 [hWidth] per row.
    let pleKeyRawBuffer: MTLBuffer
    /// PLE key `k = RMSNormG(W_key · e; norm_key)`, FP16 [hWidth] per row
    /// (golden `k`).
    let pleKeyBuffer: MTLBuffer
    /// PLE value `v = W_value · e`, FP16 [hiddenSize] per row (golden `v`).
    let pleValueBuffer: MTLBuffer
    /// PLE query `q = RMSNormG(H; norm_query)`, FP16 [hWidth] per row
    /// (golden `q`).
    let pleQueryBuffer: MTLBuffer
    /// PLE signed-square-root scores `s`, FP32 [hcCount] per row (golden
    /// `s`).
    let pleScoreBuffer: MTLBuffer
    /// PLE gated value `G`, FP16 [hWidth] per row (golden `G`).
    let pleGBuffer: MTLBuffer
    /// PLE conv input `N = RMSNormG(G; norm_conv)`, FP16 [hWidth] per row
    /// (golden `N`).
    let pleNBuffer: MTLBuffer
    /// PLE dilated conv output `C` (pre-SiLU), FP32 [hWidth] per row (golden
    /// `C`).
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

    /// Absolute position of every chunk row, UInt32 [chunkRows]: written
    /// on the CPU per `produce` (row 0) and per prefill chunk (all rows)
    /// and read by the RoPE, indexer and attention kernels.
    let positionsBuffer: MTLBuffer
    /// q_proj output `qg`, FP16 [chunkRows][queryHeads · 2 · headDim].
    let attnQGBuffer: MTLBuffer
    /// Split query (pre-norm), FP16 [chunkRows][queryHeads · headDim].
    let attnQBuffer: MTLBuffer
    /// Split gate, FP16 [chunkRows][queryHeads · headDim] (golden `gate`).
    let attnGateBuffer: MTLBuffer
    /// k_proj output (pre-norm), FP16 [chunkRows][kvHeads · headDim].
    let attnKBuffer: MTLBuffer
    /// v_proj output, FP16 [chunkRows][kvHeads · headDim] (golden `v`).
    let attnVBuffer: MTLBuffer
    /// Normed q, FP16 [chunkRows][queryHeads · headDim]; the precise RoPE
    /// rewrites it in place (golden `q_rope`; the pre-RoPE value is the
    /// snapshot below).
    let attnQNormedBuffer: MTLBuffer
    /// Normed k, FP16 [chunkRows][kvHeads · headDim]; the precise RoPE
    /// rewrites it in place (golden `k_rope`).
    let attnKNormedBuffer: MTLBuffer
    /// Attention output (pre-gate), FP16 [chunkRows][queryHeads · headDim]
    /// (golden `attn_out`).
    let attnOutBuffer: MTLBuffer
    /// Gated attention output `attn · sigmoid(gate)`, FP16 [chunkRows]
    /// [queryHeads · headDim] (golden `gated`).
    let attnGatedBuffer: MTLBuffer
    /// Test-only: normed pre-RoPE q (golden `q`), blit before the RoPE.
    /// Decode-only, one row.
    let attnQPreRopeSnapshotBuffer: MTLBuffer
    /// Test-only: normed pre-RoPE k (golden `k`), blit before the RoPE.
    /// Decode-only, one row.
    let attnKPreRopeSnapshotBuffer: MTLBuffer

    // Indexer work buffers (step 6, S17; S22 step 4: one row per chunk
    // token).

    /// Indexer projection output `u`, FP16 [chunkRows][4 · 128 + 128] (the
    /// golden `idx_kraw` is the trailing 128 elements).
    let idxUBuffer: MTLBuffer
    /// Indexer query `q_idx`, FP32 [chunkRows][4 · 128] (golden `idx_q`,
    /// post-norm and RoPE).
    let idxQBuffer: MTLBuffer
    /// Per-(query, slice) candidate scores, FP32 [chunkRows]
    /// [indexerSlices · 512].
    let idxCandScoreBuffer: MTLBuffer
    /// Per-(query, slice) candidate block ids, UInt32 [chunkRows]
    /// [indexerSlices · 512].
    let idxCandIdBuffer: MTLBuffer
    /// Per-(query, slice) candidate counts, UInt32 [chunkRows]
    /// [indexerSlices].
    let idxCandCountBuffer: MTLBuffer
    /// Merged block selection, Int32 [chunkRows][512].
    let idxBlockIdsBuffer: MTLBuffer
    /// Merged dense flag, UInt32 [chunkRows].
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

    /// S29 step 1: the opt-in phase profiler (nil = off, the production
    /// default). A test attaches one, runs `produce`/`prefillChunked`, then
    /// calls its `finish()` for the per-phase GPU and I/O totals. While it
    /// is attached the runner commits extra command buffers at the phase
    /// boundaries; the queue order, and the results, are unchanged.
    internal var phaseProfiler: Qwen4PhaseProfiler?

    /// S29: when profiling, commits the filled buffer tagged with `phase`
    /// and swaps in a fresh one; a no-op while the profiler is off. The
    /// extra commit does not change the queue order or the results.
    private func rotateProfiled(_ commandBuffer: inout MTLCommandBuffer,
                                _ phase: Qwen4PhaseProfiler.Phase) throws {
        guard let profiler = phaseProfiler else { return }
        commandBuffer.commit()
        profiler.recordGPU(commandBuffer, phase)
        commandBuffer = try makeCommandBuffer()
    }

    /// S29: tags the buffer the caller is about to commit with `gemv`
    /// while profiling; a no-op while the profiler is off.
    private func tagProfiled(_ commandBuffer: MTLCommandBuffer,
                             _ phase: Qwen4PhaseProfiler.Phase) {
        phaseProfiler?.recordGPU(commandBuffer, phase)
    }

    /// S29: runs `body` timing the phase while profiling, otherwise runs
    /// it directly.
    private func profiledWall<T>(_ phase: Qwen4PhaseProfiler.Phase,
                                 _ body: () throws -> T) rethrows -> T {
        guard let profiler = phaseProfiler else { return try body() }
        return try profiler.measureWall(phase, body)
    }

    /// S29: the async counterpart of `profiledWall(_:_)`; a distinct name
    /// keeps the sync and async helpers unambiguous at the call sites.
    private func profiledWallAsync<T>(_ phase: Qwen4PhaseProfiler.Phase,
                                      _ body: () async throws -> T) async rethrows -> T {
        guard let profiler = phaseProfiler else { return try await body() }
        return try await profiler.measureWallAsync(phase, body)
    }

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

        // S23: the GPU working-set admission (3.4), before anything is
        // allocated. Resident weights + KV + indexer block keys + state +
        // work buffers must fit the device's recommended maximum; the error
        // names the largest context that does.
        try Qwen4GPUAdmission.admit(
            cfg: cfg, qwen4: qwen4, maxContext: maxContext,
            residentBytes: UInt64(model.residentBuffer.buffer.length),
            recommendedMaxWorkingSetSize: context.device.recommendedMaxWorkingSetSize)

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

        // S22: the chunked-prefill row count the shared work buffers carry.
        let chunkRows = Self.maxPrefillChunkTokens

        self.embeddedBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4Embedded")
        self.hBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float32.self, name: "qwen4H")
        self.grNormBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4GRNorm")
        self.grDownBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: (hcLowRank + hcCount) * chunkRows,
            element: Float16.self, name: "qwen4GRDown")
        self.grActBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcLowRank * chunkRows,
            element: Float16.self, name: "qwen4GRAct")
        self.grUpBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4GRUp")
        self.mixerBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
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
            device: context.device, elementCount: hcCount * chunkRows,
            element: Float32.self, name: "qwen4GRInject")
        self.grOutputBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4GROutput")
        self.qkvBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: qkvChannels * chunkRows,
            element: Float16.self, name: "qwen4QKV")
        self.zBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueDim * chunkRows,
            element: Float16.self, name: "qwen4Z")
        self.dnABuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueHeads * chunkRows,
            element: Float16.self, name: "qwen4DeltaNetA")
        self.dnBBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueHeads * chunkRows,
            element: Float16.self, name: "qwen4DeltaNetB")
        self.convOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: qkvChannels * chunkRows,
            element: Float16.self, name: "qwen4ConvOut")
        self.dnQBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: keyHeads * keyDim * chunkRows,
            element: Float16.self, name: "qwen4DeltaNetQ")
        self.dnKBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: keyHeads * keyDim * chunkRows,
            element: Float16.self, name: "qwen4DeltaNetK")
        self.betaBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueHeads * chunkRows,
            element: Float32.self, name: "qwen4Beta")
        self.decayBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueHeads * chunkRows,
            element: Float32.self, name: "qwen4Decay")
        self.coreOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueDim * chunkRows,
            element: Float16.self, name: "qwen4CoreOut")
        self.gatedOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: valueDim * chunkRows,
            element: Float16.self, name: "qwen4GatedOut")
        self.layerOutputBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4LayerOutput")

        // MoE block (step 4).
        let inter = cfg.moeIntermediateSize
        let slots = cfg.topKExperts
        self.mlpNormBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4MLPGRNorm")
        self.mlpDownBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: (hcLowRank + hcCount) * chunkRows,
            element: Float16.self, name: "qwen4MLPGRDown")
        self.mlpActBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcLowRank * chunkRows,
            element: Float16.self, name: "qwen4MLPGRAct")
        self.mlpUpBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4MLPGRUp")
        self.mlpOutputBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4MLPGROutput")
        self.mlpInjectBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcCount * chunkRows,
            element: Float32.self, name: "qwen4MLPGRInject")
        self.routerLogitsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: cfg.numExperts * chunkRows,
            element: Float32.self, name: "qwen4RouterLogits")
        self.routerTopIdsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: slots * chunkRows,
            element: UInt32.self, name: "qwen4RouterTopIds")
        self.routerTopWeightsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: slots * chunkRows,
            element: Float32.self, name: "qwen4RouterTopWeights")
        self.expertActsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: slots * inter * chunkRows,
            element: Float16.self, name: "qwen4ExpertActs")
        self.routedOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: slots * hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4RoutedOut")
        self.sharedActsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: inter * chunkRows,
            element: Float16.self, name: "qwen4SharedActs")
        self.sharedOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4SharedOut")
        self.sharedGateBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: chunkRows,
            element: Float16.self, name: "qwen4SharedGate")
        self.routedSumBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize,
            element: Float16.self, name: "qwen4RoutedSum")
        self.moeOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4MoEOut")
        self.zeroHiddenBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4ZeroHidden")
        self.zeroScalarBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: chunkRows,
            element: Float16.self, name: "qwen4ZeroScalar")
        memset(zeroHiddenBuffer.contents(), 0, zeroHiddenBuffer.length)
        memset(zeroScalarBuffer.contents(), 0, zeroScalarBuffer.length)
        self.hMidSnapshotBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth,
            element: Float32.self, name: "qwen4HMidSnapshot")
        self.sharedBlobBuffers = try Self.stageSharedExpertBlobs(
            device: context.device, queue: context.queue, model: model,
            hidden: hiddenSize, inter: inter, layers: cfg.numLayers)

        // PLE block (step 5; S22 step 3). The chunk's `T` rows share the
        // decode buffers: `pleNgramBuffer` carries the chunk's n-gram rows
        // fetched in one read, and every PLE activation has `chunkRows` rows
        // (decode on row 0).
        self.pleNgramBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4PLENgram")
        self.pleKeyRawBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4PLEKeyRaw")
        self.pleKeyBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4PLEKey")
        self.pleValueBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hiddenSize * chunkRows,
            element: Float16.self, name: "qwen4PLEValue")
        self.pleQueryBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4PLEQuery")
        self.pleScoreBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hcCount * chunkRows,
            element: Float32.self, name: "qwen4PLEScore")
        self.pleGBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4PLEG")
        self.pleNBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
            element: Float16.self, name: "qwen4PLEN")
        self.pleConvOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: hWidth * chunkRows,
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
        // S22 steps 2–4: one row per chunk token (decode uses row 0).
        // The step-2 hybrid wrote the attention row by row into one
        // position slot; the step-4 `T`-query path writes one position
        // and one row of every attention and indexer buffer per token.
        self.positionsBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: chunkRows,
            element: UInt32.self, name: "qwen4Positions")
        self.attnQGBuffer = try Self.makeWorkBuffer(
            device: context.device,
            elementCount: queryHeads * 2 * headDim * chunkRows,
            element: Float16.self, name: "qwen4AttnQG")
        self.attnQBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim * chunkRows,
            element: Float16.self, name: "qwen4AttnQ")
        self.attnGateBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim * chunkRows,
            element: Float16.self, name: "qwen4AttnGate")
        self.attnKBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: kvRowDim * chunkRows,
            element: Float16.self, name: "qwen4AttnK")
        self.attnVBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: kvRowDim * chunkRows,
            element: Float16.self, name: "qwen4AttnV")
        self.attnQNormedBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim * chunkRows,
            element: Float16.self, name: "qwen4AttnQNormed")
        self.attnKNormedBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: kvRowDim * chunkRows,
            element: Float16.self, name: "qwen4AttnKNormed")
        self.attnOutBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim * chunkRows,
            element: Float16.self, name: "qwen4AttnOut")
        self.attnGatedBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim * chunkRows,
            element: Float16.self, name: "qwen4AttnGated")
        // The pre-RoPE snapshots are test-only and decode-only (the
        // internals golden reads one row), so they stay one row.
        self.attnQPreRopeSnapshotBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: queryRowDim,
            element: Float16.self, name: "qwen4AttnQPreRopeSnapshot")
        self.attnKPreRopeSnapshotBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: kvRowDim,
            element: Float16.self, name: "qwen4AttnKPreRopeSnapshot")

        // Indexer block (step 6, S17; S22 step 4: one row per chunk
        // token, the merged buffers `[T]`/`[T][512]`, the candidate
        // buffers `[T][indexerSlices][512]` and `[T][indexerSlices]`).
        let indexerU = (qwen4.indexerHeads + 1) * qwen4.indexerHeadDim
        self.idxUBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: indexerU * chunkRows,
            element: Float16.self, name: "qwen4IndexerU")
        self.idxQBuffer = try Self.makeWorkBuffer(
            device: context.device,
            elementCount: qwen4.indexerHeads * qwen4.indexerHeadDim
                * chunkRows,
            element: Float32.self, name: "qwen4IndexerQ")
        self.idxCandScoreBuffer = try Self.makeWorkBuffer(
            device: context.device,
            elementCount: chunkRows * indexerSlices * Qwen4Indexer.topK,
            element: Float32.self, name: "qwen4IndexerCandScore")
        self.idxCandIdBuffer = try Self.makeWorkBuffer(
            device: context.device,
            elementCount: chunkRows * indexerSlices * Qwen4Indexer.topK,
            element: UInt32.self, name: "qwen4IndexerCandId")
        self.idxCandCountBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: chunkRows * indexerSlices,
            element: UInt32.self, name: "qwen4IndexerCandCount")
        self.idxBlockIdsBuffer = try Self.makeWorkBuffer(
            device: context.device,
            elementCount: Qwen4Indexer.topK * chunkRows,
            element: Int32.self, name: "qwen4IndexerBlockIds")
        self.idxDenseBuffer = try Self.makeWorkBuffer(
            device: context.device, elementCount: chunkRows,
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
        // The KV is back at position 0, so a prefill from 0 overwrites the
        // ranges the prefix snapshots address (D7, as the Qwen3.6 runner).
        cache.discardStoredSnapshots()
        chunkCommitState.reset()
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
                try runAttentionLayer(commandBuffer: &commandBuffer,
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

        tagProfiled(commandBuffer, .gemv)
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
        // S29: the fetch is the synchronous SSD read the card times.
        try profiledWall(.ngram) {
            try ngramStore.fetch(
                rows: [rows.map { UInt64(truncatingIfNeeded: $0) }],
                into: pleNgramBuffer)
        }

        try encodePLERow(commandBuffer: commandBuffer, layer: layer,
                         hOffset: 0, ngramOffset: 0)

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

    /// The PLE encodes of one row (steps 2–6 of `runPLE`), at `hOffset` in
    /// `H` and `ngramOffset` in `pleNgramBuffer`. Decode only (row 0); the
    /// chunked prefill runs the `T`-row path in `runPLEChunk` (S22 step 3).
    private func encodePLERow(commandBuffer: MTLCommandBuffer,
                              layer: Int,
                              hOffset: Int,
                              ngramOffset: Int) throws {
        let epsilon = Float(qwen4.rmsNormEps)

        // 2. k = RMSNormG(W_key · e; norm_key); v = W_value · e.
        let keyProj = try model.qwen4PLEKeyProj(layer: layer)
        gemv4.encode(
            commandBuffer: commandBuffer,
            weights: keyProj.buffer, weightsOffset: Int(keyProj.offset),
            scales: keyProj.buffer, scalesOffset: Int(keyProj.scaleOffset),
            biases: keyProj.buffer, biasesOffset: Int(keyProj.biasOffset),
            x: pleNgramBuffer, xOffset: ngramOffset, y: pleKeyRawBuffer,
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
            x: pleNgramBuffer, xOffset: ngramOffset, y: pleValueBuffer,
            m: UInt32(hiddenSize), n: UInt32(hiddenSize))

        // 3. q = RMSNormG(H; norm_query) (S13 kernel via the PLE wrapper).
        let normQuery = try model.qwen4PLENormQuery(layer: layer)
        ple.encodeQueryNorm(
            commandBuffer: commandBuffer,
            H: hBuffer, HOffset: hOffset, weight: normQuery.buffer,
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
            H: hBuffer, HOffset: hOffset, C: pleConvOutBuffer,
            state: cache.pleConvStateBuffer, stateOffset: 0,
            channels: UInt32(hWidth), tokens: 1)
    }

    /// S22 (step 3): the PLE block of the chunked prefill. The chunk's
    /// n-gram rows are collected in token order — the history advances per
    /// token, exactly as `produce` does at the end of each call — and
    /// fetched in ONE read into the `T`-row `pleNgramBuffer` (the store
    /// supports `T` tokens; a per-row fetch would race the GPU reads of the
    /// previous row). The S16 kernels then run over the whole chunk: the
    /// key/value projections are per-row GEMVs into chunk row `t`
    /// (bit-identical to the decode projections, as in the step 2
    /// deviation), while the norms, the gate and the dilated conv run once
    /// with `tokens: T`. The conv carries the 9-row window from — and back
    /// to — the cache state in a single dispatch, across rows and chunks,
    /// as in decode.
    private func runPLEChunk(commandBuffer: MTLCommandBuffer,
                             layer: Int, rows: Int,
                             tokens: ArraySlice<Int32>, tokenOffset: Int) throws {
        precondition(layer == qwen4.pleLayer,
                     "the PLE block only exists on layer \(qwen4.pleLayer)")
        var pleRows: [[UInt64]] = []
        pleRows.reserveCapacity(rows)
        for t in 0..<rows {
            let token = Int(tokens[tokens.startIndex + tokenOffset + t])
            pleRows.append(cache.ngramRows(for: token)
                .map { UInt64(truncatingIfNeeded: $0) })
            cache.advanceNgramHistory(with: token)
        }
        // S29: the fetch is the synchronous SSD read the card times (one
        // call for the whole chunk).
        try profiledWall(.ngram) {
            try ngramStore.fetch(rows: pleRows, into: pleNgramBuffer)
        }
        let epsilon = Float(qwen4.rmsNormEps)
        // GEMV offsets are in BYTES (map S22 step-2 stride lesson).
        let pleRowBytes = hiddenSize * MemoryLayout<Float16>.size
        let keyRowBytes = hWidth * MemoryLayout<Float16>.size
        let valueRowBytes = hiddenSize * MemoryLayout<Float16>.size

        // 2. k-raw = W_key · e and v = W_value · e: one GEMV per row into
        //    chunk row `t` (decode reads the same projections at row 0).
        let keyProj = try model.qwen4PLEKeyProj(layer: layer)
        let valueProj = try model.qwen4PLEValueProj(layer: layer)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: keyProj.buffer, weightsOffset: Int(keyProj.offset),
                scales: keyProj.buffer, scalesOffset: Int(keyProj.scaleOffset),
                biases: keyProj.buffer, biasesOffset: Int(keyProj.biasOffset),
                x: pleNgramBuffer, xOffset: t * pleRowBytes,
                y: pleKeyRawBuffer, yOffset: t * keyRowBytes,
                m: UInt32(hWidth), n: UInt32(hiddenSize))
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: valueProj.buffer, weightsOffset: Int(valueProj.offset),
                scales: valueProj.buffer, scalesOffset: Int(valueProj.scaleOffset),
                biases: valueProj.buffer, biasesOffset: Int(valueProj.biasOffset),
                x: pleNgramBuffer, xOffset: t * pleRowBytes,
                y: pleValueBuffer, yOffset: t * valueRowBytes,
                m: UInt32(hiddenSize), n: UInt32(hiddenSize))
        }

        // 3. k = RMSNormG(k-raw; norm_key), q = RMSNormG(H; norm_query).
        let normKey = try model.qwen4PLENormKey(layer: layer)
        ple.encodeRmsnormF16(
            commandBuffer: commandBuffer,
            x: pleKeyRawBuffer, weight: normKey.buffer,
            weightOffset: Int(normKey.offset), out: pleKeyBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: rows, eps: epsilon)
        let normQuery = try model.qwen4PLENormQuery(layer: layer)
        ple.encodeQueryNorm(
            commandBuffer: commandBuffer,
            H: hBuffer, weight: normQuery.buffer,
            weightOffset: Int(normQuery.offset), out: pleQueryBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: rows, eps: epsilon)

        // 4. s, G = gate(k, q, v).
        ple.encodeGate(
            commandBuffer: commandBuffer,
            k: pleKeyBuffer, q: pleQueryBuffer, v: pleValueBuffer,
            s: pleScoreBuffer, G: pleGBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: rows)

        // 5. N = RMSNormG(G; norm_conv).
        let normConv = try model.qwen4PLENormConv(layer: layer)
        ple.encodeRmsnormF16(
            commandBuffer: commandBuffer,
            x: pleGBuffer, weight: normConv.buffer,
            weightOffset: Int(normConv.offset), out: pleNBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: rows, eps: epsilon)

        // 6. H += G + silu(C): the dilated causal conv over the chunk's rows
        //    in one dispatch, the 9-row window in and out of the cache state
        //    in place (zero at the sequence start), as in decode.
        let conv = try model.qwen4PLEConv1D(layer: layer)
        ple.encodeConvAdd(
            commandBuffer: commandBuffer,
            N: pleNBuffer, G: pleGBuffer,
            w: conv.buffer, wOffset: Int(conv.offset),
            H: hBuffer, C: pleConvOutBuffer,
            state: cache.pleConvStateBuffer, stateOffset: 0,
            channels: UInt32(hWidth), tokens: rows)
    }

    // MARK: - Attention GR (steps 3, 6)

    /// The attention GR of `layer` (3.5): RMSNormG over `H`, W_down, gated
    /// act (writes `inj`), W_up, slice average into `grOutputBuffer`. Shared
    /// by the linear (DeltaNet) and the full-attention mixers; the GR work
    /// buffers are the ones the final mixer uses (only one GR runs at a
    /// time). Records the `gr_attn_*` golden keys when `layer` is tapped.
    private func runAttentionGR(commandBuffer: MTLCommandBuffer,
                                layer: Int, hOffset: Int = 0) throws {
        let epsilon = Float(qwen4.rmsNormEps)
        let attnNorm = try model.qwen4AttnHCNorm(layer: layer)
        let attnDown = try model.qwen4AttnInputMixDown(layer: layer)
        let attnUp = try model.qwen4AttnInputMixUp(layer: layer)
        hc.encodeNorm(
            commandBuffer: commandBuffer,
            H: hBuffer, HOffset: hOffset,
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
    private func runAttentionLayer(commandBuffer: inout MTLCommandBuffer,
                                   layer: Int, position: Int,
                                   hOffset: Int = 0,
                                   positionsOffset: Int = 0) throws {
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

        try runAttentionGR(commandBuffer: commandBuffer, layer: layer,
                           hOffset: hOffset)

        // The absolute position every kernel reads (shared memory, CPU).
        // S22: the chunked prefill runs one row at a time on the `T`-row
        // `H`; each row writes and reads its own position slot, so the CPU
        // write never races the GPU reads of the previous row.
        positionsBuffer.contents()
            .assumingMemoryBound(to: UInt32.self)[positionsOffset
                / MemoryLayout<UInt32>.size] = UInt32(position)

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
            positionsOffset: positionsOffset,
            invFreq: invFreqBuffer,
            headDim: UInt32(headDim), numHeads: queryHeads, rows: 1)
        rope.encodePrecise(
            commandBuffer: commandBuffer,
            x: attnKNormedBuffer, positions: positionsBuffer,
            positionsOffset: positionsOffset,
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
        // S29: close the GR + projections + RoPE + KV-write buffer here.
        try rotateProfiled(&commandBuffer, .gemv)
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
            positionsOffset: positionsOffset,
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
            positions: positionsBuffer, positionsOffset: positionsOffset,
            candScore: idxCandScoreBuffer, candId: idxCandIdBuffer,
            candCount: idxCandCountBuffer,
            queries: 1, numSlices: indexerSlices,
            blocksPerSlice: Qwen4Indexer.topK)
        indexer.encodeMerge(
            commandBuffer: commandBuffer,
            candScore: idxCandScoreBuffer, candId: idxCandIdBuffer,
            candCount: idxCandCountBuffer, positions: positionsBuffer,
            positionsOffset: positionsOffset,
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

        // S29: close the indexer buffer (u projection, prepare, select,
        // merge, and the debug blits that must stay behind it).
        try rotateProfiled(&commandBuffer, .indexer)
        // Attention over the selected positions (dense causal under the
        // budget, the 512 chosen blocks above it): the rotated q reads the
        // KV cache at absolute positions, the output lands pre-gate in
        // `attnOutBuffer` (golden `attn_out`).
        qwen4Attn.encodeSparseAttention(
            commandBuffer: commandBuffer,
            q: attnQNormedBuffer,
            kvK: cache.kBuffers[kvSlot], kvV: cache.vBuffers[kvSlot],
            out: attnOutBuffer,
            positions: positionsBuffer, positionsOffset: positionsOffset,
            dense: idxDenseBuffer,
            blockIds: idxBlockIdsBuffer, queryTokens: 1)
        // S29: close the sparse-attention buffer.
        try rotateProfiled(&commandBuffer, .attention)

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
            H: hBuffer, HOffset: hOffset,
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
        // S29: the buffer up to the router is the GR + router `gemv` phase.
        tagProfiled(commandBuffer, .gemv)
        commandBuffer.commit()
        await commandBuffer.completed()
        let idsRaw = UnsafeMutableRawBufferPointer(
            start: routerTopIdsBuffer.contents(),
            count: slots * MemoryLayout<UInt32>.size)
        let experts = (0..<slots).map {
            Int(idsRaw.load(fromByteOffset: $0 * MemoryLayout<UInt32>.size,
                            as: UInt32.self))
        }
        let blobs = try await profiledWallAsync(.expert) {
            try await model.fetchRoutedExperts(layer: layer, experts: experts)
        }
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

    // MARK: - Chunked prefill (S22)

    /// S22: the chunked prefill entry (the `ChunkedPrefillRunner` shape of
    /// Qwen3.6; the conformance declaration lands with step 6). Runs the
    /// forward pass over `T` rows at a time in chunks of
    /// `min(config.chunkTokens, maxPrefillChunkTokens)`: the embedding of
    /// the chunk's tokens, then, per layer, the PLE (one n-gram read for the
    /// whole chunk), the linear (Gated DeltaNet) mixer or the full-attention
    /// mixer (one row at a time until step 4), each followed by the MoE
    /// block on the `T` rows, then the final GR mixer and the lm_head of the
    /// last row. The work buffers carry `maxPrefillChunkTokens` rows; decode
    /// keeps using row 0. The result seed is always `.logitsWritten`
    /// (Qwen never fuses greedy into prefill), whatever `outputMode` asks.
    func prefillChunked(tokens: ArraySlice<Int32>,
                        startPosition: Int,
                        outputMode: PrefillOutputMode,
                        config: PrefillRuntimeConfig,
                        into logits: MTLBuffer,
                        onProgress: (Int) -> Void) async throws -> PrefillResult {
        try chunkCommitState.requireClean(operation: "chunked prefill")
        guard config.mode == .chunked else {
            throw PrefillError.chunkedUnsupported(
                "Qwen4 chunked prefill requires a chunked PrefillRuntimeConfig")
        }
        guard startPosition >= 0 else {
            throw PrefillError.prefillCursorMismatch(
                "Qwen4 chunked prefill at negative startPosition \(startPosition)")
        }
        guard cache.position == startPosition else {
            throw PrefillError.prefillCursorMismatch(
                "Qwen4 chunked prefill at \(startPosition) but the cache is at \(cache.position)")
        }
        guard tokens.count <= maxContext - startPosition else {
            throw ModelError.contextExceedsModel(
                requested: startPosition + tokens.count, maximum: maxContext)
        }
        if tokens.isEmpty {
            return PrefillResult(newPosition: startPosition, seed: .logitsWritten)
        }
        precondition(tokens.allSatisfy { $0 >= 0 },
                     "token ids are non-negative")
        precondition(logits.length >= vocabSize * MemoryLayout<Float16>.size,
                     "logits buffer holds \(logits.length) bytes, need \(vocabSize * MemoryLayout<Float16>.size)")

        chunkCommitState.markDirty(startPosition: startPosition, tokenCount: tokens.count)
        // The Qwen4 runner plans its own spans (map S22 §2): the planner's
        // 256-token cap belongs to the Gemma vision scratch and the Qwen3.6
        // KV ring, neither of which applies to Qwen4.
        let chunk = max(1, min(config.chunkTokens, Self.maxPrefillChunkTokens))
        let spans = Self.prefillSpans(tokenCount: tokens.count,
                                      startPosition: startPosition,
                                      chunkTokens: chunk)
        try await PrefillSpanIteration.forEachSpan(spans) { index, span in
            try await runPrefillChunk(tokens, span: span,
                                      writeFinalHead: index == spans.count - 1,
                                      into: logits)
            onProgress(span.completedCount)
        }
        // D7: every finished prompt prefill stores one snapshot of the
        // recurrent state at its end (the cache keeps two, the oldest
        // evicted), so an exact extension of the prompt can rewind there and
        // continue instead of re-prefilling.
        cache.store(cache.snapshot())
        chunkCommitState.markCommitted()
        return PrefillResult(newPosition: startPosition + tokens.count,
                             seed: .logitsWritten)
    }

    /// The chunk spans of a Qwen4 prefill (map S22 §2): like
    /// `PrefillChunkPlanner.spans` but at the runner's own chunk size.
    private static func prefillSpans(tokenCount: Int,
                                     startPosition: Int,
                                     chunkTokens: Int) -> [PrefillChunkSpan] {
        precondition(tokenCount >= 0, "prefill tokenCount must be non-negative")
        precondition(startPosition >= 0, "prefill startPosition must be non-negative")
        precondition(chunkTokens >= 1, "prefill chunkTokens must be positive")
        guard tokenCount > 0 else { return [] }
        var spans: [PrefillChunkSpan] = []
        spans.reserveCapacity((tokenCount + chunkTokens - 1) / chunkTokens)
        var offset = 0
        while offset < tokenCount {
            let count = min(chunkTokens, tokenCount - offset)
            let completed = offset + count
            spans.append(PrefillChunkSpan(tokenOffset: offset,
                                          tokenCount: count,
                                          startPosition: startPosition + offset,
                                          completedCount: completed))
            offset = completed
        }
        return spans
    }

    /// Runs one chunk: the embedding of the chunk's `T` tokens into the
    /// first `T` rows of `embeddedBuffer`, the hyper-connection tile, then
    /// the layer loop (PLE, linear or attention mixer, MoE), the final GR
    /// mixer over the rows, and the lm_head of the last row into `logits`
    /// when `writeFinalHead`. The MoE block closes and reopens the command
    /// buffer around its CPU wait, like the Qwen3.6 prefill.
    private func runPrefillChunk(_ tokens: ArraySlice<Int32>,
                                 span: PrefillChunkSpan,
                                 writeFinalHead: Bool,
                                 into logits: MTLBuffer) async throws {
        let rows = span.tokenCount
        var commandBuffer = try makeCommandBuffer()
        let rowBytes = hiddenSize * MemoryLayout<Float16>.size

        // Embedding: 4-bit affine lookup of each row (3.5), no post-embedding
        // scale (`outScale: 1`), into the first `rows` rows.
        let emb = model.qwen4Embedding
        for t in 0..<rows {
            embedding.encode(
                commandBuffer: commandBuffer,
                table: emb.buffer, tableOffset: Int(emb.offset),
                scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                out: embeddedBuffer, outOffset: t * rowBytes,
                tokenId: UInt32(tokens[tokens.startIndex + span.tokenOffset + t]),
                d: UInt32(hiddenSize), outScale: 1.0)
        }

        // Hyper-connection tile: the chunk's `e` rows replicated over the
        // `hcCount` slices into the FP32 stream `H` (D5).
        hc.encodeTile(
            commandBuffer: commandBuffer,
            e: embeddedBuffer, H: hBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: rows)

        // Layer loop (3.5): the PLE on `qwen4.pleLayer`, the linear
        // (Gated DeltaNet) mixer or the full-attention mixer, each followed
        // by the MoE block, all on the full `T`-row path (S22 steps 2–4).
        for layer in 0..<implementedLayerCount {
            if layer == qwen4.pleLayer {
                try runPLEChunk(commandBuffer: commandBuffer, layer: layer,
                                rows: rows, tokens: tokens,
                                tokenOffset: span.tokenOffset)
            }
            if cfg.fullAttentionLayerMask[layer] != 0 {
                // Step 4: the `T`-query attention and QSA path over the
                // chunk's rows.
                try runAttentionLayerPrefill(
                    commandBuffer: &commandBuffer, layer: layer,
                    rows: rows, startPosition: span.startPosition)
            } else {
                try runLinearLayerMixerPrefill(commandBuffer: commandBuffer,
                                               layer: layer, rows: rows)
            }
            try await runLayerMoEPrefill(commandBuffer: &commandBuffer,
                                         layer: layer, rows: rows)
        }

        // Final GR mixer (3.5) over the chunk's rows: RMSNormG → W_down →
        // gated act (mixer variant: `a` only, no inject) → W_up → slice
        // average.
        let mixerNorm = model.qwen4MixerHCNorm
        let mixerDown = model.qwen4MixerInputMixDown
        let mixerUp = model.qwen4MixerInputMixUp
        let normRowBytes = hWidth * MemoryLayout<Float16>.size
        let downRowBytes = (hcLowRank + hcCount) * MemoryLayout<Float16>.size
        let actRowBytes = hcLowRank * MemoryLayout<Float16>.size
        hc.encodeNorm(
            commandBuffer: commandBuffer,
            H: hBuffer,
            weight: mixerNorm.buffer, weightOffset: Int(mixerNorm.offset),
            out: grNormBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: rows, eps: Float(qwen4.rmsNormEps))
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: mixerDown.buffer, weightsOffset: Int(mixerDown.offset),
                scales: mixerDown.buffer, scalesOffset: Int(mixerDown.scaleOffset),
                biases: mixerDown.buffer, biasesOffset: Int(mixerDown.biasOffset),
                x: grNormBuffer, xOffset: t * normRowBytes,
                y: grDownBuffer, yOffset: t * downRowBytes,
                m: UInt32(hcLowRank), n: UInt32(hWidth))
        }
        hc.encodeAct(
            commandBuffer: commandBuffer,
            d: grDownBuffer, a: grActBuffer,
            // The buffer row stride is `hcLowRank + hcCount` (the GR variant
            // writes the full row); the mixer reads the first `hcLowRank`
            // elements of each row, so `dLen` must be the stride, not the
            // low rank (decode reads row 0 only, where they coincide).
            dLen: UInt32(hcLowRank + hcCount), lowRank: UInt32(hcLowRank),
            hcCount: hcCount, tokens: rows, mixer: true)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: mixerUp.buffer, weightsOffset: Int(mixerUp.offset),
                scales: mixerUp.buffer, scalesOffset: Int(mixerUp.scaleOffset),
                biases: mixerUp.buffer, biasesOffset: Int(mixerUp.biasOffset),
                x: grActBuffer, xOffset: t * actRowBytes,
                y: grUpBuffer, yOffset: t * normRowBytes,
                m: UInt32(hWidth), n: UInt32(hcLowRank))
        }
        hc.encodeMix(
            commandBuffer: commandBuffer,
            g: grUpBuffer, n: grNormBuffer, x: mixerBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: rows)

        // lm_head on the last row only, in the final span (as in `produce`
        // and the Qwen3.6 prefill): FP16 logits into the caller's buffer, no
        // final norm and no softcap (3.5).
        if writeFinalHead {
            let head = model.qwen4LMHead
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: head.buffer, weightsOffset: Int(head.offset),
                scales: head.buffer, scalesOffset: Int(head.scaleOffset),
                biases: head.buffer, biasesOffset: Int(head.biasOffset),
                x: mixerBuffer, xOffset: (rows - 1) * rowBytes, y: logits,
                m: UInt32(vocabSize), n: UInt32(hiddenSize))
        }

        tagProfiled(commandBuffer, .gemv)
        commandBuffer.commit()
        await commandBuffer.completed()
        cache.advance(by: rows)
    }

    /// The attention GR of `layer` over the chunk's `rows` (3.5): the same
    /// kernels as the decode GR with `tokens: rows`. The 4-bit projections
    /// run one GEMV per row — bit-identical to the decode path; the MPP GEMM
    /// of the Qwen3.6 prefill would open the GEMM-vs-GEMV gap the S22 test
    /// forbids (Qwen3.6 S20 needed an approved 0.997 deviation for it), so
    /// S29 may revisit it with a measured tolerance.
    private func runAttentionGRPrefill(commandBuffer: MTLCommandBuffer,
                                       layer: Int, rows: Int) throws {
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
            tokens: rows, eps: epsilon)
        let normRowBytes = hWidth * MemoryLayout<Float16>.size
        let downRowBytes = (hcLowRank + hcCount) * MemoryLayout<Float16>.size
        let actRowBytes = hcLowRank * MemoryLayout<Float16>.size
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: attnDown.buffer, weightsOffset: Int(attnDown.offset),
                scales: attnDown.buffer, scalesOffset: Int(attnDown.scaleOffset),
                biases: attnDown.buffer, biasesOffset: Int(attnDown.biasOffset),
                x: grNormBuffer, xOffset: t * normRowBytes,
                y: grDownBuffer, yOffset: t * downRowBytes,
                m: UInt32(hcLowRank + hcCount), n: UInt32(hWidth))
        }
        hc.encodeAct(
            commandBuffer: commandBuffer,
            d: grDownBuffer, a: grActBuffer,
            inj: grInjectBuffer,
            dLen: UInt32(hcLowRank + hcCount), lowRank: UInt32(hcLowRank),
            hcCount: hcCount, tokens: rows, mixer: false)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: attnUp.buffer, weightsOffset: Int(attnUp.offset),
                scales: attnUp.buffer, scalesOffset: Int(attnUp.scaleOffset),
                biases: attnUp.buffer, biasesOffset: Int(attnUp.biasOffset),
                x: grActBuffer, xOffset: t * actRowBytes,
                y: grUpBuffer, yOffset: t * normRowBytes,
                m: UInt32(hWidth), n: UInt32(hcLowRank))
        }
        hc.encodeMix(
            commandBuffer: commandBuffer,
            g: grUpBuffer, n: grNormBuffer, x: grOutputBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: rows)
    }

    /// One attention layer's mixer over the chunk's `rows` (3.5, S22 step
    /// 4): the decode path (`runAttentionLayer`) with `tokens: rows` /
    /// `rows:` / `queries: rows` and the `T`-query indexer and sparse
    /// attention. The 4-bit projections run one GEMV per row —
    /// bit-identical to the decode path (the step-2 deviation). The KV
    /// write lands at the chunk's absolute positions before the indexer
    /// and the attention read them; the indexer `prepare` carries the raw
    /// -key queue chain across the chunk's tokens in one dispatch and
    /// writes the completed block keys at their absolute indices, so the
    /// selection of every query sees exactly the state the decode at that
    /// position would see.
    private func runAttentionLayerPrefill(commandBuffer: inout MTLCommandBuffer,
                                          layer: Int, rows: Int,
                                          startPosition: Int) throws {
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

        try runAttentionGRPrefill(commandBuffer: commandBuffer, layer: layer,
                                  rows: rows)

        // The absolute position of every chunk row, in one CPU write
        // before the encodes (the GPU reads are ordered behind it; the
        // decode hybrid wrote one slot per row instead).
        let positions = positionsBuffer.contents()
            .assumingMemoryBound(to: UInt32.self)
        for t in 0..<rows {
            positions[t] = UInt32(startPosition + t)
        }

        // q/k/v projections of the GR output `x`, one GEMV per row.
        let qProj = try model.qwen4QProj(layer: layer)
        let kProj = try model.qwen4KProj(layer: layer)
        let vProj = try model.qwen4VProj(layer: layer)
        let xRowBytes = hiddenSize * MemoryLayout<Float16>.size
        let qgRowBytes = queryHeads * 2 * headDim * MemoryLayout<Float16>.size
        let kvRowBytes = kvRowDim * MemoryLayout<Float16>.size
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: qProj.buffer, weightsOffset: Int(qProj.offset),
                scales: qProj.buffer, scalesOffset: Int(qProj.scaleOffset),
                biases: qProj.buffer, biasesOffset: Int(qProj.biasOffset),
                x: grOutputBuffer, xOffset: t * xRowBytes,
                y: attnQGBuffer, yOffset: t * qgRowBytes,
                m: UInt32(queryHeads * 2 * headDim), n: UInt32(hiddenSize))
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: kProj.buffer, weightsOffset: Int(kProj.offset),
                scales: kProj.buffer, scalesOffset: Int(kProj.scaleOffset),
                biases: kProj.buffer, biasesOffset: Int(kProj.biasOffset),
                x: grOutputBuffer, xOffset: t * xRowBytes,
                y: attnKBuffer, yOffset: t * kvRowBytes,
                m: UInt32(kvRowDim), n: UInt32(hiddenSize))
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: vProj.buffer, weightsOffset: Int(vProj.offset),
                scales: vProj.buffer, scalesOffset: Int(vProj.scaleOffset),
                biases: vProj.buffer, biasesOffset: Int(vProj.biasOffset),
                x: grOutputBuffer, xOffset: t * xRowBytes,
                y: attnVBuffer, yOffset: t * kvRowBytes,
                m: UInt32(kvRowDim), n: UInt32(hiddenSize))
        }
        // Per head the q_proj rows are [query 256][gate 256]: split them.
        qwenAttn.encodeSplitQG(
            commandBuffer: commandBuffer,
            qg: attnQGBuffer, q: attnQBuffer, gate: attnGateBuffer,
            queryHeads: queryHeads, headDim: headDim, rows: rows)
        let qNorm = try model.qwen4QNorm(layer: layer)
        qwenNorms.encodePerHead(
            commandBuffer: commandBuffer,
            x: attnQBuffer,
            weight: qNorm.buffer, weightOffset: Int(qNorm.offset),
            out: attnQNormedBuffer,
            headDim: UInt32(headDim), numHeads: queryHeads, rows: rows,
            eps: epsilon, mode: .plain)
        let kNorm = try model.qwen4KNorm(layer: layer)
        qwenNorms.encodePerHead(
            commandBuffer: commandBuffer,
            x: attnKBuffer,
            weight: kNorm.buffer, weightOffset: Int(kNorm.offset),
            out: attnKNormedBuffer,
            headDim: UInt32(headDim), numHeads: kvHeads, rows: rows,
            eps: epsilon, mode: .plain)

        // Precise RoPE64 in place on the rotated q/k (3.5): the first 64
        // dimensions at the chunk's absolute positions.
        rope.encodePrecise(
            commandBuffer: commandBuffer,
            x: attnQNormedBuffer, positions: positionsBuffer,
            invFreq: invFreqBuffer,
            headDim: UInt32(headDim), numHeads: queryHeads, rows: rows)
        rope.encodePrecise(
            commandBuffer: commandBuffer,
            x: attnKNormedBuffer, positions: positionsBuffer,
            invFreq: invFreqBuffer,
            headDim: UInt32(headDim), numHeads: kvHeads, rows: rows)

        // KV write at the chunk's absolute positions.
        qwenAttn.encodeKVWrite(
            commandBuffer: commandBuffer,
            k: attnKNormedBuffer, v: attnVBuffer,
            kvK: cache.kBuffers[kvSlot], kvV: cache.vBuffers[kvSlot],
            rows: rows, kvHeads: kvHeads, headDim: headDim,
            kvStart: UInt32(startPosition), posStride: kvRowDim,
            headStride: headDim)

        // QSA indexer (S17) over the chunk's `rows` queries: the u
        // projection (one GEMV per row), the prepare chain (the raw-key
        // queue and the block keys live in the cache), the slice
        // selection and the global merge, exactly as the decode with
        // `queries: rows` instead of 1.
        // S29: close the GR + projections + RoPE + KV-write buffer here.
        try rotateProfiled(&commandBuffer, .gemv)
        let indexProj = try model.qwen4IndexerIndexQKProj(layer: layer)
        let uRowBytes = (qwen4.indexerHeads + 1) * qwen4.indexerHeadDim
            * MemoryLayout<Float16>.size
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: indexProj.buffer, weightsOffset: Int(indexProj.offset),
                scales: indexProj.buffer, scalesOffset: Int(indexProj.scaleOffset),
                biases: indexProj.buffer, biasesOffset: Int(indexProj.biasOffset),
                x: grOutputBuffer, xOffset: t * xRowBytes,
                y: idxUBuffer, yOffset: t * uRowBytes,
                m: UInt32((qwen4.indexerHeads + 1) * qwen4.indexerHeadDim),
                n: UInt32(hiddenSize))
        }
        indexer.encodePrepare(
            commandBuffer: commandBuffer,
            u: idxUBuffer, positions: positionsBuffer,
            invFreq: invFreqBuffer,
            qWeight: qNormWeights, qWeightOffset: 0,
            kWeight: kNormWeights, kWeightOffset: 0,
            qIdx: idxQBuffer,
            queue: cache.rawKeyQueueBuffer, queueOffset: queueOffset,
            blockKeys: cache.blockKeyBuffers[kvSlot], blockKeysOffset: 0,
            tokens: rows)
        indexer.encodeSelect(
            commandBuffer: commandBuffer,
            qIdx: idxQBuffer,
            blockKeys: cache.blockKeyBuffers[kvSlot],
            positions: positionsBuffer,
            candScore: idxCandScoreBuffer, candId: idxCandIdBuffer,
            candCount: idxCandCountBuffer,
            queries: rows, numSlices: indexerSlices,
            blocksPerSlice: Qwen4Indexer.topK)
        indexer.encodeMerge(
            commandBuffer: commandBuffer,
            candScore: idxCandScoreBuffer, candId: idxCandIdBuffer,
            candCount: idxCandCountBuffer, positions: positionsBuffer,
            blockIds: idxBlockIdsBuffer, dense: idxDenseBuffer,
            queries: rows, numSlices: indexerSlices)

        // Test-only (step 4): capture the QSA selection of the captured
        // layers at the captured positions that fall in this chunk. The
        // blit reads the row `position − startPosition` of the merged
        // buffers, in the same command buffer as the merge (the indexer
        // work buffers are reused by the next layer).
        if debugQsaCaptureLayers.contains(layer) {
            for position in debugQsaCapturePositions.sorted() {
                let row = position - startPosition
                if row >= 0, row < rows {
                    recordQsaSample(layer: layer, position: position,
                                    row: row, in: commandBuffer)
                }
            }
        }

        // S29: close the indexer buffer (u projection, prepare, select,
        // merge, and the debug blits that must stay behind it).
        try rotateProfiled(&commandBuffer, .indexer)
        // Sparse attention over the selected positions (dense causal under
        // the budget, the 512 chosen blocks above it): the rotated q reads
        // the KV cache at absolute positions, the output lands pre-gate in
        // `attnOutBuffer`.
        //
        // S22 step 4 deviation (reported): the dispatch runs one query per
        // call (`queryTokens: 1`, the decode split of positions) instead
        // of the kernel's single-chunk multi-query path (`queryTokens:
        // rows`). The multi-query path is correct (S18 tests it against
        // the CPU reference) but its online softmax accumulates over one
        // chunk, while the decode accumulates over the 63-chunk split plus
        // `qwen_attention_combine`; the two are equal up to FP reassociation
        // only, and on p4 that reassociation flips a near-tied MoE router
        // decision (measured: last-position cosine 0.9755 vs the decode,
        // below the card's 0.9999, top-1 unchanged). One query per call is
        // bit-identical to the decode at every position, which is what the
        // card's invariance and equality tests require. The per-call
        // encoder overhead is the price; S29 may revisit the single-chunk
        // path with a measured and approved tolerance.
        let queryRowBytes = queryRowDim * MemoryLayout<Float16>.size
        for t in 0..<rows {
            qwen4Attn.encodeSparseAttention(
                commandBuffer: commandBuffer,
                q: attnQNormedBuffer, qOffset: t * queryRowBytes,
                kvK: cache.kBuffers[kvSlot], kvV: cache.vBuffers[kvSlot],
                out: attnOutBuffer, outOffset: t * queryRowBytes,
                positions: positionsBuffer,
                positionsOffset: t * MemoryLayout<UInt32>.size,
                dense: idxDenseBuffer,
                denseOffset: t * MemoryLayout<UInt32>.size,
                blockIds: idxBlockIdsBuffer,
                blockIdsOffset: t * Qwen4Indexer.topK
                    * MemoryLayout<Int32>.size,
                queryTokens: 1)
        }
        // S29: close the sparse-attention buffer.
        try rotateProfiled(&commandBuffer, .attention)

        // Output gate `attn · sigmoid(gate)` (3.5) and the o projection,
        // one GEMV per row.
        for t in 0..<rows {
            qwenAttn.encodeGate(
                commandBuffer: commandBuffer,
                attn: attnOutBuffer, attnOffset: t * queryRowBytes,
                gate: attnGateBuffer, gateOffset: t * queryRowBytes,
                out: attnGatedBuffer, outOffset: t * queryRowBytes,
                count: queryRowDim)
        }
        let oProj = try model.qwen4OProj(layer: layer)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: oProj.buffer, weightsOffset: Int(oProj.offset),
                scales: oProj.buffer, scalesOffset: Int(oProj.scaleOffset),
                biases: oProj.buffer, biasesOffset: Int(oProj.biasOffset),
                x: attnGatedBuffer, xOffset: t * queryRowBytes,
                y: layerOutputBuffer, yOffset: t * xRowBytes,
                m: UInt32(hiddenSize), n: UInt32(queryRowDim))
        }

        // Hyper-connection inject: H += inj ⊙ y (3.5), in place.
        hc.encodeInject(
            commandBuffer: commandBuffer,
            H: hBuffer,
            inj: grInjectBuffer,
            y: layerOutputBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: rows)
    }

    /// One linear (Gated DeltaNet) layer's mixer over the chunk's `rows`
    /// (3.5): the decode path with `tokens: rows`/`rows:` and row offsets.
    /// The 4-bit projections run one GEMV per row (see
    /// `runAttentionGRPrefill`); the conv and the scan carry their FP32
    /// states across the chunk's rows inside the cache, exactly as across
    /// the decode calls.
    private func runLinearLayerMixerPrefill(commandBuffer: MTLCommandBuffer,
                                            layer: Int, rows: Int) throws {
        precondition(cfg.fullAttentionLayerMask[layer] == 0,
                     "layer \(layer) is a full-attention layer")
        let epsilon = Float(qwen4.rmsNormEps)
        let qkBytes = keyHeads * keyDim * MemoryLayout<Float16>.size
        let xRowBytes = hiddenSize * MemoryLayout<Float16>.size
        let qkvRowBytes = qkvChannels * MemoryLayout<Float16>.size
        let zRowBytes = valueDim * MemoryLayout<Float16>.size
        let abRowBytes = valueHeads * MemoryLayout<Float16>.size
        let coreRowBytes = valueDim * MemoryLayout<Float16>.size
        let outRowBytes = hiddenSize * MemoryLayout<Float16>.size

        try runAttentionGRPrefill(commandBuffer: commandBuffer, layer: layer, rows: rows)

        // Gated DeltaNet (3.5): the GR output `x` feeds the 4-bit qkv/z/a/b
        // projections (one GEMV per row), the causal conv + SiLU with the
        // FP32 3-tap state in the cache, the per-head L2 on q/k, the
        // 1/sqrt(keyDim) scale on q, the beta/decay gates, the in-place FP32
        // state scan over the rows, the gated per-head RMSNorm with
        // sigmoid(z), and the out projection.
        let inProjQKV = try model.qwen4InProjQKV(layer: layer)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: inProjQKV.buffer, weightsOffset: Int(inProjQKV.offset),
                scales: inProjQKV.buffer, scalesOffset: Int(inProjQKV.scaleOffset),
                biases: inProjQKV.buffer, biasesOffset: Int(inProjQKV.biasOffset),
                x: grOutputBuffer, xOffset: t * xRowBytes,
                y: qkvBuffer, yOffset: t * qkvRowBytes,
                m: UInt32(qkvChannels), n: UInt32(hiddenSize))
        }
        let inProjZ = try model.qwen4InProjZ(layer: layer)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: inProjZ.buffer, weightsOffset: Int(inProjZ.offset),
                scales: inProjZ.buffer, scalesOffset: Int(inProjZ.scaleOffset),
                biases: inProjZ.buffer, biasesOffset: Int(inProjZ.biasOffset),
                x: grOutputBuffer, xOffset: t * xRowBytes,
                y: zBuffer, yOffset: t * zRowBytes,
                m: UInt32(valueDim), n: UInt32(hiddenSize))
        }
        let inProjA = try model.qwen4InProjA(layer: layer)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: inProjA.buffer, weightsOffset: Int(inProjA.offset),
                scales: inProjA.buffer, scalesOffset: Int(inProjA.scaleOffset),
                biases: inProjA.buffer, biasesOffset: Int(inProjA.biasOffset),
                x: grOutputBuffer, xOffset: t * xRowBytes,
                y: dnABuffer, yOffset: t * abRowBytes,
                m: UInt32(valueHeads), n: UInt32(hiddenSize))
        }
        let inProjB = try model.qwen4InProjB(layer: layer)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: inProjB.buffer, weightsOffset: Int(inProjB.offset),
                scales: inProjB.buffer, scalesOffset: Int(inProjB.scaleOffset),
                biases: inProjB.buffer, biasesOffset: Int(inProjB.biasOffset),
                x: grOutputBuffer, xOffset: t * xRowBytes,
                y: dnBBuffer, yOffset: t * abRowBytes,
                m: UInt32(valueHeads), n: UInt32(hiddenSize))
        }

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
            channels: UInt32(qkvChannels), tokens: rows)

        // Per-head L2 on q and k: the qkv row stride covers the chunk rows
        // (the k slice starts at `2 · keyHeads · keyDim` elements).
        qwenNorms.encodeL2PerHead(
            commandBuffer: commandBuffer,
            x: convOutBuffer, xOffset: 0,
            out: dnQBuffer, outOffset: 0,
            headDim: UInt32(keyDim), numHeads: keyHeads, rows: rows,
            eps: epsilon, xRowStride: qkvChannels)
        qwenNorms.encodeL2PerHead(
            commandBuffer: commandBuffer,
            x: convOutBuffer, xOffset: qkBytes,
            out: dnKBuffer, outOffset: 0,
            headDim: UInt32(keyDim), numHeads: keyHeads, rows: rows,
            eps: epsilon, xRowStride: qkvChannels)
        deltaPrep.encodeScale(
            commandBuffer: commandBuffer,
            x: dnQBuffer, xOffset: 0, out: dnQBuffer, outOffset: 0,
            scale: 1.0 / sqrt(Float(keyDim)),
            n: rows * keyHeads * keyDim)

        let aLog = try model.qwen4ALog(layer: layer)
        let dtBias = try model.qwen4DtBias(layer: layer)
        deltaPrep.encodeGates(
            commandBuffer: commandBuffer,
            a: dnABuffer, b: dnBBuffer,
            aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
            dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
            betaOut: betaBuffer, decayOut: decayBuffer,
            heads: UInt32(valueHeads), tokens: rows)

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
            tokens: rows,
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
            numHeads: valueHeads, rows: rows, eps: epsilon)

        let outProj = try model.qwen4OutProj(layer: layer)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: outProj.buffer, weightsOffset: Int(outProj.offset),
                scales: outProj.buffer, scalesOffset: Int(outProj.scaleOffset),
                biases: outProj.buffer, biasesOffset: Int(outProj.biasOffset),
                x: gatedOutBuffer, xOffset: t * coreRowBytes,
                y: layerOutputBuffer, yOffset: t * outRowBytes,
                m: UInt32(hiddenSize), n: UInt32(valueDim))
        }

        // Hyper-connection inject: H += inj ⊙ y (3.5), in place.
        hc.encodeInject(
            commandBuffer: commandBuffer,
            H: hBuffer,
            inj: grInjectBuffer,
            y: layerOutputBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: rows)
    }

    /// One MoE block (3.5) over the chunk's `rows` (S22): the MLP GR with
    /// `tokens: rows`, the BF16 router GEMV + FP32 top-8 in one dispatch,
    /// the ids read back, the chunk's expert union fetched in groups with
    /// the CPU/GPU overlap of the Qwen3.6 prefill (map S22 §4.3), the shared
    /// expert and the residual per row, and the inject into `H`. Qwen4 has
    /// no residual inside the block (the residual input is zero) and no
    /// pair reordering (the router kernel's order is the golden order).
    private func runLayerMoEPrefill(commandBuffer: inout MTLCommandBuffer,
                                    layer: Int, rows: Int) async throws {
        let hidden = hiddenSize
        let inter = cfg.moeIntermediateSize
        let slots = cfg.topKExperts
        let rowBytes = hidden * MemoryLayout<Float16>.size
        let interBytes = inter * MemoryLayout<Float16>.size
        let weightBytes = MemoryLayout<Float>.size
        let idBytes = MemoryLayout<UInt32>.size
        let gateBytes = MemoryLayout<Float16>.size
        let normRowBytes = hWidth * MemoryLayout<Float16>.size
        let downRowBytes = (hcLowRank + hcCount) * MemoryLayout<Float16>.size
        let actRowBytes = hcLowRank * MemoryLayout<Float16>.size

        // MLP GR (3.5): same kernels and shapes as the attention GR, with
        // the MLP weights and dedicated buffers.
        let mlpNorm = try model.qwen4MLPHCNorm(layer: layer)
        let mlpDown = try model.qwen4MLPInputMixDown(layer: layer)
        let mlpUp = try model.qwen4MLPInputMixUp(layer: layer)
        hc.encodeNorm(
            commandBuffer: commandBuffer,
            H: hBuffer,
            weight: mlpNorm.buffer, weightOffset: Int(mlpNorm.offset),
            out: mlpNormBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount,
            tokens: rows, eps: Float(qwen4.rmsNormEps))
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: mlpDown.buffer, weightsOffset: Int(mlpDown.offset),
                scales: mlpDown.buffer, scalesOffset: Int(mlpDown.scaleOffset),
                biases: mlpDown.buffer, biasesOffset: Int(mlpDown.biasOffset),
                x: mlpNormBuffer, xOffset: t * normRowBytes,
                y: mlpDownBuffer, yOffset: t * downRowBytes,
                m: UInt32(hcLowRank + hcCount), n: UInt32(hWidth))
        }
        hc.encodeAct(
            commandBuffer: commandBuffer,
            d: mlpDownBuffer, a: mlpActBuffer,
            inj: mlpInjectBuffer,
            dLen: UInt32(hcLowRank + hcCount), lowRank: UInt32(hcLowRank),
            hcCount: hcCount, tokens: rows, mixer: false)
        for t in 0..<rows {
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: mlpUp.buffer, weightsOffset: Int(mlpUp.offset),
                scales: mlpUp.buffer, scalesOffset: Int(mlpUp.scaleOffset),
                biases: mlpUp.buffer, biasesOffset: Int(mlpUp.biasOffset),
                x: mlpActBuffer, xOffset: t * actRowBytes,
                y: mlpUpBuffer, yOffset: t * normRowBytes,
                m: UInt32(hWidth), n: UInt32(hcLowRank))
        }
        hc.encodeMix(
            commandBuffer: commandBuffer,
            g: mlpUpBuffer, n: mlpNormBuffer, x: mlpOutputBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: rows)

        // Router: BF16 GEMV with FP32 accumulation over the rows (never
        // quantized, C5), then the FP32 top-8 with renormalized softmax
        // weights in one dispatch (compact [rows][slots] rows).
        let router = try model.qwen4Router(layer: layer)
        router4.encodeGemvBf16F32(
            commandBuffer: commandBuffer,
            w: router.buffer, wOffset: Int(router.offset),
            x: mlpOutputBuffer, y: routerLogitsBuffer,
            m: cfg.numExperts, n: hidden, tokens: rows)
        router4.encodeTopK(
            commandBuffer: commandBuffer,
            logits: routerLogitsBuffer,
            indices: routerTopIdsBuffer,
            weights: routerTopWeightsBuffer,
            experts: cfg.numExperts, topK: slots, rows: rows)

        // The routed experts are read from the layer file (C5), so the ids
        // must be on the CPU first: commit, read the rows' ids back, stream
        // the blobs, and continue on a fresh command buffer.
        // S29: the buffer up to the router is the GR + router `gemv` phase.
        tagProfiled(commandBuffer, .gemv)
        commandBuffer.commit()
        await commandBuffer.completed()
        let idsRaw = UnsafeMutableRawBufferPointer(
            start: routerTopIdsBuffer.contents(),
            count: rows * slots * idBytes)
        var union: [Int] = []
        var unionSeen = Set<Int>()
        for t in 0..<rows {
            for slot in 0..<slots {
                let id = Int(idsRaw.load(
                    fromByteOffset: (t * slots + slot) * idBytes,
                    as: UInt32.self))
                if unionSeen.insert(id).inserted {
                    union.append(id)
                }
            }
        }
        union.sort()

        // C5 intra-blob offsets (routed and shared experts share the
        // layout); the routed slot buffers start at the blob beginning.
        let offsets = QwenMoE.expertOffsets(hidden: hidden, inter: inter)

        // The chunk's expert union, in groups of at most half the layer's
        // pread slot count, with the CPU/GPU overlap of the Qwen3.6 prefill:
        // while the GPU executes the current group's command buffer, the CPU
        // reads the next group around the in-flight slots.
        let cacheSlotCount = model.routedExpertCacheSlotCount(layer: layer) ?? 16
        let fetchGroups: [[Int]] = stride(from: 0, to: union.count,
                                          by: max(1, cacheSlotCount / 2)).map {
            Array(union[$0..<min($0 + max(1, cacheSlotCount / 2), union.count)])
        }
        var nextFetch: Task<([TensorView], Set<Int>), any Error>?
        func startFetch(_ group: [Int], avoiding: Set<Int>)
            -> Task<([TensorView], Set<Int>), any Error>? {
            guard let plan = try? model.planRoutedExpertsIfPossible(
                layer: layer, experts: group, avoidingSlots: avoiding)
            else { return nil }
            return Task {
                // S29: the wall time of the read; it overlaps GPU work by
                // design, so it is a span, not an exclusive cost.
                let views = try await profiledWallAsync(.expert) {
                    try await model.fetchRoutedExperts(plan: plan)
                }
                return (views, Set(plan.assignedSlots))
            }
        }
        // First group: the streamer's slots are all free (the chunk before
        // this layer's MoE drained every window).
        nextFetch = startFetch(fetchGroups[0], avoiding: [])
        var inFlightGroupBuffer: MTLCommandBuffer?
        for (groupIndex, group) in fetchGroups.enumerated() {
            // This group's blobs: read while the GPU ran the previous group,
            // or while it was idle, for the first group.
            let blobs: [TensorView]
            let usedSlots: Set<Int>
            if let task = nextFetch {
                let fetched = try await task.value
                blobs = fetched.0
                usedSlots = fetched.1
            } else {
                // Serial fallback (a half-slot group cannot fail to place,
                // so this is only for unexpected plan refusals): close the
                // previous window first, then replan over all slots.
                if let previous = inFlightGroupBuffer {
                    await previous.completed()
                    inFlightGroupBuffer = nil
                }
                blobs = try await profiledWallAsync(.expert) {
                    try await model.fetchRoutedExperts(layer: layer,
                                                       experts: group)
                }
                usedSlots = Set(0..<cacheSlotCount)
            }

            // Close the previous group's GPU window: its slots become
            // evictable for the plan started just after the commit below.
            if let previous = inFlightGroupBuffer {
                await previous.completed()
            }

            let blobByExpert = Dictionary(
                uniqueKeysWithValues: zip(group, blobs.map(\.buffer)))
            commandBuffer = try makeCommandBuffer()
            // One argument buffer per expert of this group, reused by every
            // row that routes to it.
            var groupArgBuffers: [Int: MTLBuffer] = [:]
            groupArgBuffers.reserveCapacity(group.count)
            for id in group {
                guard let blob = blobByExpert[id],
                      let argBuffer = moe.makeBlobsArgumentBuffer(
                          blobs: [blob], slots: 1)
                else {
                    throw Qwen4RunnerError.argumentBufferFailed(name: "routedBlob")
                }
                groupArgBuffers[id] = argBuffer
            }
            // Every (row, slot) pair whose expert is in this group: the
            // one-slot pass writes row t, slot j's activations and projection
            // at (t*slots+j).
            for t in 0..<rows {
                for slot in 0..<slots {
                    let id = idsRaw.load(
                        fromByteOffset: (t * slots + slot) * idBytes,
                        as: UInt32.self)
                    guard let blob = blobByExpert[Int(id)],
                          let argBuffer = groupArgBuffers[Int(id)] else { continue }
                    let actsOffset = (t * slots + slot) * interBytes
                    let routedOffset = (t * slots + slot) * rowBytes
                    moe.encodeGateUpSilu(
                        commandBuffer: commandBuffer,
                        blobsArgBuffer: argBuffer, blobs: [blob],
                        offsets: offsets,
                        x: mlpOutputBuffer, xOffset: t * rowBytes,
                        acts: expertActsBuffer, actsOffset: actsOffset,
                        hidden: hidden, inter: inter, slots: 1)
                    moe.encodeDown(
                        commandBuffer: commandBuffer,
                        blobsArgBuffer: argBuffer, blobs: [blob],
                        offsets: offsets,
                        acts: expertActsBuffer, actsOffset: actsOffset,
                        routedOut: routedOutBuffer, routedOutOffset: routedOffset,
                        hidden: hidden, inter: inter, slots: 1)
                }
            }
            // S29: the group's compute buffer is `gemv`-phase GPU work.
            tagProfiled(commandBuffer, .gemv)
            commandBuffer.commit()
            // The GPU now reads `usedSlots`: plan and fetch the next group
            // around them while it runs.
            if groupIndex + 1 < fetchGroups.count {
                nextFetch = startFetch(fetchGroups[groupIndex + 1],
                                       avoiding: usedSlots)
            }
            inFlightGroupBuffer = commandBuffer
        }
        // Close the last group's window before the shared expert.
        if let last = inFlightGroupBuffer {
            await last.completed()
        }

        // Shared expert and residual, per row, on a fresh command buffer:
        // the shared expert runs as a one-slot pass over the resident
        // tensors pre-staged at init (`sharedBlobBuffers`).
        commandBuffer = try makeCommandBuffer()
        let sharedBlob = sharedBlobBuffers[layer]
        guard let sharedArgBuffer = moe.makeBlobsArgumentBuffer(
            blobs: [sharedBlob], slots: 1)
        else {
            throw Qwen4RunnerError.argumentBufferFailed(name: "sharedBlob")
        }
        let gateScalar = try model.qwen4SharedExpertGateScalar(layer: layer)
        for t in 0..<rows {
            moe.encodeGateUpSilu(
                commandBuffer: commandBuffer,
                blobsArgBuffer: sharedArgBuffer, blobs: [sharedBlob],
                offsets: offsets,
                x: mlpOutputBuffer, xOffset: t * rowBytes,
                acts: sharedActsBuffer, actsOffset: t * interBytes,
                hidden: hidden, inter: inter, slots: 1)
            moe.encodeDown(
                commandBuffer: commandBuffer,
                blobsArgBuffer: sharedArgBuffer, blobs: [sharedBlob],
                offsets: offsets,
                acts: sharedActsBuffer, actsOffset: t * interBytes,
                routedOut: sharedOutBuffer, routedOutOffset: t * rowBytes,
                hidden: hidden, inter: inter, slots: 1)
            // sg = sigmoid(W_sg · x): 4-bit GEMV (1×hidden) and the
            // elementwise sigmoid, in place on the row's FP16 scalar.
            gemv4.encode(
                commandBuffer: commandBuffer,
                weights: gateScalar.buffer, weightsOffset: Int(gateScalar.offset),
                scales: gateScalar.buffer, scalesOffset: Int(gateScalar.scaleOffset),
                biases: gateScalar.buffer, biasesOffset: Int(gateScalar.biasOffset),
                x: mlpOutputBuffer, xOffset: t * rowBytes,
                y: sharedGateBuffer, yOffset: t * gateBytes,
                m: 1, n: UInt32(hidden))
            qwenRouter.encodeSigmoid(
                commandBuffer: commandBuffer,
                x: sharedGateBuffer, xOffset: t * gateBytes,
                out: sharedGateBuffer, outOffset: t * gateBytes,
                count: 1)
            // y = Σ w·routed + sg·shared (3.5); Qwen4 has no residual inside
            // the block, so the residual input is zero.
            moe.encodeResidual(
                commandBuffer: commandBuffer,
                residual: zeroHiddenBuffer, residualOffset: t * rowBytes,
                routedOut: routedOutBuffer,
                routedOutOffset: t * slots * rowBytes,
                sharedOut: sharedOutBuffer, sharedOutOffset: t * rowBytes,
                routingW: routerTopWeightsBuffer,
                routingWOffset: t * slots * weightBytes,
                sg: sharedGateBuffer, sgOffset: t * gateBytes,
                y: moeOutBuffer, yOffset: t * rowBytes,
                hidden: hidden, slots: slots)
        }

        // Hyper-connection inject: H += inj_m ⊙ y (3.5), in place.
        hc.encodeInject(
            commandBuffer: commandBuffer,
            H: hBuffer,
            inj: mlpInjectBuffer,
            y: moeOutBuffer,
            sliceDim: UInt32(hiddenSize), hcCount: hcCount, tokens: rows)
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

    // MARK: - Prefix reuse (D7)

    /// D7 prefix reuse: puts the runner back at the end of a previously
    /// prefilled prompt. Every finished `prefillChunked` stores a snapshot
    /// of the recurrent state at its end (DeltaNet, conv, PLE conv, raw-key
    /// queues, n-gram history; ≈ 63 MiB; at most two). Rewinding to one of
    /// those positions restores that state and truncates the KV and block
    /// -key tail there, so the caller continues from it; any other target
    /// throws `QwenRewindError.rewindUnsupported` and the caller re-prefills
    /// (the Qwen3.6 contract of `LanguageModelRunner.rewind(to:)`).
    public func rewind(to position: Int) throws {
        guard position <= cache.position,
              let snapshot = cache.storedSnapshots.last(where: { $0.position == position })
        else {
            throw QwenRewindError.rewindUnsupported(position: position)
        }
        try cache.restore(snapshot)
        // Legal after `restore`: the state position equals the target.
        try cache.truncate(to: position)
        // Snapshots past the new tail address KV the next prefill overwrites.
        cache.discardStoredSnapshots(after: position)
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
    private func recordQsaSample(layer: Int, position: Int, row: Int = 0,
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
        // S22 step 4: the merged buffers hold one row per query
        // (`blockIds` [T][512], `dense` [T], the candidate buffers
        // `[T][indexerSlices][512]` and `[T][indexerSlices]`); the decode
        // captures row 0, the chunked prefill the chunk row of the
        // captured position.
        let blockIdsOffset =
            row * Qwen4Indexer.topK * MemoryLayout<Int32>.size
        let denseOffset = row * MemoryLayout<UInt32>.size
        let candOffset =
            row * indexerSlices * Qwen4Indexer.topK
        blit.copy(from: idxBlockIdsBuffer, sourceOffset: blockIdsOffset,
                  to: sample.blockIds, destinationOffset: 0,
                  size: Qwen4Indexer.topK * MemoryLayout<Int32>.size)
        blit.copy(from: idxDenseBuffer, sourceOffset: denseOffset,
                  to: sample.dense, destinationOffset: 0,
                  size: MemoryLayout<UInt32>.size)
        blit.copy(from: idxCandScoreBuffer,
                  sourceOffset: candOffset * MemoryLayout<Float>.size,
                  to: sample.candScore, destinationOffset: 0,
                  size: indexerSlices * Qwen4Indexer.topK
                        * MemoryLayout<Float>.size)
        blit.copy(from: idxCandIdBuffer,
                  sourceOffset: candOffset * MemoryLayout<UInt32>.size,
                  to: sample.candId, destinationOffset: 0,
                  size: indexerSlices * Qwen4Indexer.topK
                        * MemoryLayout<UInt32>.size)
        blit.copy(from: idxCandCountBuffer,
                  sourceOffset: row * indexerSlices
                        * MemoryLayout<UInt32>.size,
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
    /// S23: the projected GPU working set at the requested context does not
    /// fit the device's recommended maximum (3.4).
    case gpuWorkingSetExceeds(deviceLimitBytes: UInt64, projectedBytes: UInt64,
                              requestedContext: Int, maxContextFits: Int)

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
        case .gpuWorkingSetExceeds(let limit, let projected, let requested, let fits):
            return "Qwen4 context \(requested) projects a GPU working set of \(projected) B "
                + "(resident weights + KV + indexer block keys + state + work buffers); "
                + "this device recommends at most \(limit) B. "
                + "The largest context that fits is \(fits)."
        }
    }
}
