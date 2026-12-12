import Foundation

/// The GPU working-set admission at Qwen4 load time (S23, 3.4).
///
/// The host-RAM rule lives in `ContextAdmission`; this is its Metal-heap
/// counterpart, checked in `Qwen4ForwardRunner.init` before the runner
/// allocates anything: the resident weights mapped on the device, the FP16
/// KV cache, the indexer block keys, the linear state and the work buffers
/// must fit `MTLDevice.recommendedMaxWorkingSetSize`. When they do not, the
/// error names the largest context that does.
///
/// The work-buffer figure is an estimate that mirrors the runner's init
/// allocations buffer for buffer; buffers below one page and the kernels'
/// thread-state scratch are omitted, and a projection that still undercounts
/// fails loudly at allocation time (`bufferAllocationFailed`). S30 measures
/// the real working set and refines the figures.
enum Qwen4GPUAdmission {

    /// The bytes per context token that grow with the context: the FP16 KV
    /// term (20,480 B at the pinned geometry) plus the indexer block keys
    /// (640 B) plus the chunk-rounded indexer candidate buffers, whose
    /// slices round the block count up to whole chunks of
    /// `compressRatio × topK` blocks.
    static func gpuBytesPerContextToken(cfg: ArchConfig, qwen4: Qwen4Config) -> UInt64 {
        let kvPerToken = ContextAdmission.fp16KVBytes(config: cfg, maxContext: 1)
        let candidateNumerator = UInt64(Qwen4ForwardRunner.maxPrefillChunkTokens)
            * UInt64(8 * Qwen4Indexer.topK + 4)
        let candidateDenominator = UInt64(qwen4.indexerCompressRatio * Qwen4Indexer.topK)
        // Round the per-token rate up: the candidate buffers round their
        // block count up, so the real growth never undershoots this.
        let candidatePerToken = (candidateNumerator + candidateDenominator - 1)
            / candidateDenominator
        return kvPerToken + UInt64(qwen4IndexerBlockKeyBytesPerToken) + candidatePerToken
    }

    /// The indexer block keys the footprint charges per token (3.4):
    /// 10 × 128 × 2 B / 4 = 640 B. Read from the footprint so the two
    /// admission rules cannot drift apart.
    static var qwen4IndexerBlockKeyBytesPerToken: Int {
        Int(ModelFootprint.qwen4Provisional.indexerBlockKeyBytesPerToken)
    }

    /// The constant part of the GPU working set: the resident weights, the
    /// linear state, and the runner's work buffers at context 0 — which
    /// already carries one chunk of slack, because the candidate buffers
    /// floor their slice count at 1.
    static func fixedGPUBytes(cfg: ArchConfig, qwen4: Qwen4Config, residentBytes: UInt64) -> UInt64 {
        let footprint = ModelFootprint.qwen4Provisional
        return residentBytes + footprint.linearStateBytes
            + workBufferBytes(cfg: cfg, qwen4: qwen4, maxContext: 0)
    }

    /// The runner's own work-buffer bytes at `maxContext`, mirroring
    /// `Qwen4ForwardRunner.init` buffer for buffer. The three indexer
    /// candidate buffers carry `indexerSlices`, the only context-dependent
    /// term; everything else is charged once at the chunk row count.
    static func workBufferBytes(cfg: ArchConfig, qwen4: Qwen4Config, maxContext: Int) -> UInt64 {
        let hidden = cfg.hiddenSize
        let hWidth = qwen4.hcCount * hidden
        let hcLow = qwen4.hcLowRank
        let hc = qwen4.hcCount
        let valueHeads = qwen4.linearNumValueHeads
        let valueDim = valueHeads * qwen4.linearValueHeadDim
        let keyRows = qwen4.linearNumKeyHeads * qwen4.linearKeyHeadDim
        let qkvChannels = 2 * qwen4.linearNumKeyHeads * qwen4.linearKeyHeadDim + valueDim
        let inter = cfg.moeIntermediateSize
        let slots = cfg.topKExperts
        let rows = Qwen4ForwardRunner.maxPrefillChunkTokens
        let queryHeads = Qwen4Attention.queryHeads
        let kvHeads = Qwen4Attention.kvHeads
        let headDim = Qwen4Attention.headDim
        let indexerU = (qwen4.indexerHeads + 1) * qwen4.indexerHeadDim
        let indexerQ = qwen4.indexerHeads * qwen4.indexerHeadDim
        let topK = Qwen4Indexer.topK
        let fullLayers = cfg.fullAttentionLayerMask.reduce(0) { $0 + ($1 == 0 ? 0 : 1) }

        // The runner's slice count, the same formula its init uses.
        let maxIndexerBlocks = (maxContext + qwen4.indexerCompressRatio - 1)
            / qwen4.indexerCompressRatio
        let slices = max(1, (maxIndexerBlocks + topK - 1) / topK)

        var total: UInt64 = 0
        func add(_ elements: Int, _ bytesPerElement: Int) {
            total += UInt64(max(elements, 0)) * UInt64(bytesPerElement)
        }

        // Embedding, hyper-connection and the final GR mixer.
        add(hidden * rows, 2)                       // embedded
        add(hWidth * rows, 4)                       // h
        add(hWidth * rows, 2)                       // grNorm
        add((hcLow + hc) * rows, 2)                 // grDown
        add(hcLow * rows, 2)                        // grAct
        add(hWidth * rows, 2)                       // grUp
        add(hidden * rows, 2)                       // mixer
        add(hc * rows, 4)                           // grInject
        add(hidden * rows, 2)                       // grOutput
        add(hWidth, 4)                              // hMidSnapshot

        // Gated DeltaNet block.
        add(qkvChannels * rows, 2)                  // qkv
        add(valueDim * rows, 2)                     // z
        add(valueHeads * rows, 4)                   // dnA
        add(valueHeads * rows, 4)                   // dnB
        add(qkvChannels * rows, 2)                  // convOut
        add(keyRows * rows, 2)                      // dnQ
        add(keyRows * rows, 2)                      // dnK
        add(valueHeads * rows, 4)                   // beta
        add(valueHeads * rows, 4)                   // decay
        add(valueDim * rows, 2)                     // coreOut
        add(valueDim * rows, 2)                     // gatedOut
        add(hidden * rows, 2)                       // layerOutput

        // MoE block, including the staged shared-expert blobs (one expert
        // stride per layer, 3.4).
        add(hWidth * rows, 2)                       // mlpNorm
        add((hcLow + hc) * rows, 2)                 // mlpDown
        add(hcLow * rows, 2)                        // mlpAct
        add(hWidth * rows, 2)                       // mlpUp
        add(hidden * rows, 2)                       // mlpOutput
        add(hc * rows, 4)                           // mlpInject
        add(cfg.numExperts * rows, 4)               // routerLogits
        add(slots * rows, 4)                        // routerTopIds
        add(slots * rows, 4)                        // routerTopWeights
        add(slots * inter * rows, 2)                // expertActs
        add(slots * hidden * rows, 2)               // routedOut
        add(inter * rows, 2)                        // sharedActs
        add(hidden * rows, 2)                       // sharedOut
        add(hidden * rows, 2)                       // moeOut
        add(hidden * rows, 2)                       // zeroHidden
        total += UInt64(cfg.numLayers) * UInt64(QwenMoE.expertBlobBytes(hidden: hidden, inter: inter))

        // PLE block.
        add(hidden * rows, 2)                       // pleNgram
        add(hWidth * rows, 2)                       // pleKeyRaw
        add(hWidth * rows, 2)                       // pleKey
        add(hidden * rows, 2)                       // pleValue
        add(hWidth * rows, 2)                       // pleQuery
        add(hc * rows, 4)                           // pleScore
        add(hWidth * rows, 2)                       // pleG
        add(hWidth * rows, 2)                       // pleN
        add(hWidth * rows, 4)                       // pleConvOut
        add(2 * hWidth, 4)                          // the two PLE snapshots

        // Attention and indexer.
        add(queryHeads * 2 * headDim * rows, 2)     // attnQG
        add(queryHeads * headDim * rows, 2)         // attnQ
        add(queryHeads * headDim * rows, 2)         // attnGate
        add(kvHeads * headDim * rows, 2)            // attnK
        add(kvHeads * headDim * rows, 2)            // attnV
        add(queryHeads * headDim * rows, 2)         // attnQNormed
        add(kvHeads * headDim * rows, 2)            // attnKNormed
        add(queryHeads * headDim * rows, 2)         // attnOut
        add(queryHeads * headDim * rows, 2)         // attnGated
        add(indexerU * rows, 2)                     // idxU
        add(indexerQ * rows, 4)                     // idxQ
        add(rows * slices * topK, 4)                // idxCandScore
        add(rows * slices * topK, 4)                // idxCandId
        add(rows * slices, 4)                       // idxCandCount
        add(topK * rows, 4)                         // idxBlockIds
        add(fullLayers * 2 * qwen4.indexerHeadDim, 4)  // the FP32 norm copies

        // Omitted on purpose (each below one page, listed here so a later
        // edit notices): invFreq, sharedGate, routedSum, zeroScalar,
        // positions, idxDense and the two pre-RoPE snapshots.
        return total
    }

    /// Throws `Qwen4RunnerError.gpuWorkingSetExceeds` when the projected
    /// working set at `maxContext` does not fit the device's recommended
    /// maximum; the error carries the largest context that does.
    static func admit(cfg: ArchConfig, qwen4: Qwen4Config, maxContext: Int,
                      residentBytes: UInt64,
                      recommendedMaxWorkingSetSize: UInt64) throws {
        let footprint = ModelFootprint.qwen4Provisional
        let projected = ContextAdmission.gpuWorkingSetBytes(
            config: cfg, maxContext: maxContext, residentBytes: residentBytes,
            footprint: footprint,
            workBufferBytes: workBufferBytes(cfg: cfg, qwen4: qwen4, maxContext: maxContext))
        guard projected > recommendedMaxWorkingSetSize else { return }
        let fits = ContextAdmission.largestGPUFittingContext(
            fixedBytes: fixedGPUBytes(cfg: cfg, qwen4: qwen4, residentBytes: residentBytes),
            bytesPerToken: gpuBytesPerContextToken(cfg: cfg, qwen4: qwen4),
            budgetBytes: recommendedMaxWorkingSetSize)
        throw Qwen4RunnerError.gpuWorkingSetExceeds(
            deviceLimitBytes: recommendedMaxWorkingSetSize,
            projectedBytes: projected,
            requestedContext: maxContext,
            maxContextFits: fits)
    }
}