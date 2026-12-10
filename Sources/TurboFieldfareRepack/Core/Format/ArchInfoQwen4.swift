import Foundation
import TurboFieldfareFormat

/// Qwen4-MoE reader for `config.json`, selected by `ArchInfo.load` when the
/// root `model_type` is `qwen4_moe` (S5). The Gemma and Qwen 3.5 readers are
/// untouched.
///
/// The reader is fail-closed: every key of the architecture table (3.2) that
/// feeds `arch` (D1) or the `qwen4` manifest block (C4) must equal the
/// constant pinned from those tables, or the config is rejected with an error
/// naming the key. A checkpoint that drifted from the pinned revision must
/// fail at repack time rather than write a manifest the runtime refuses at
/// load (D2).
extension ArchInfo {

    static func loadQwen4(root: [String: Any], configPath: String) throws -> ArchInfo {
        guard let tc = root["text_config"] as? [String: Any] else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "no text_config")
        }
        func fail(_ detail: String) -> RepackError {
            RepackError.configJsonInvalid(path: configPath, detail: detail)
        }
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw fail("missing \(k)")
            }
            return n
        }
        func d(_ k: String) throws -> Double {
            guard let n = (tc[k] as? Double) ?? (tc[k] as? NSNumber)?.doubleValue else {
                throw fail("missing \(k)")
            }
            return n
        }
        func b(_ k: String) throws -> Bool {
            guard let v = tc[k] as? Bool else { throw fail("missing \(k)") }
            return v
        }
        func s(_ k: String) throws -> String {
            guard let v = tc[k] as? String else { throw fail("missing \(k)") }
            return v
        }
        func intList(_ k: String) throws -> [Int] {
            guard let v = (tc[k] as? [Int]) ?? (tc[k] as? [NSNumber])?.map(\.intValue)
            else { throw fail("missing \(k)") }
            return v
        }
        func pin<T: Equatable>(_ actual: T, _ expected: T, _ k: String) throws {
            guard actual == expected else {
                throw fail("\(k) = \(actual), expected \(expected)")
            }
        }

        guard (tc["model_type"] as? String) == Qwen4Pinned.textModelType else {
            throw fail("text_config.model_type != \(Qwen4Pinned.textModelType)")
        }

        // Geometry that lands in `manifest.json -> arch` (D1).
        try pin(try i("hidden_size"), Qwen4Pinned.hiddenSize, "hidden_size")
        try pin(try i("vocab_size"), Qwen4Pinned.vocabSize, "vocab_size")
        try pin(try i("num_hidden_layers"), Qwen4Pinned.numLayers, "num_hidden_layers")
        try pin(try i("shared_expert_intermediate_size"),
                Qwen4Pinned.ffnIntermediate, "shared_expert_intermediate_size")
        try pin(try i("moe_intermediate_size"),
                Qwen4Pinned.moeIntermediateSize, "moe_intermediate_size")
        try pin(try i("num_attention_heads"), Qwen4Pinned.numHeads, "num_attention_heads")
        try pin(try i("num_key_value_heads"), Qwen4Pinned.numKVHeads, "num_key_value_heads")
        try pin(try i("head_dim"), Qwen4Pinned.headDim, "head_dim")
        try pin(try b("tie_word_embeddings"), false, "tie_word_embeddings")
        try pin(try i("num_experts"), Qwen4Pinned.numExperts, "num_experts")
        try pin(try i("num_experts_per_tok"), Qwen4Pinned.topKExperts, "num_experts_per_tok")
        try pin(try s("hidden_act"), Qwen4Pinned.hiddenActivation, "hidden_act")
        try pin(try i("full_attention_interval"),
                Qwen4Pinned.fullAttentionInterval, "full_attention_interval")
        try pin(try i("eos_token_id"), Qwen4Pinned.eosTokenID, "eos_token_id")

        let layerTypes = (tc["layer_types"] as? [String]) ?? []
        guard layerTypes.count == Qwen4Pinned.numLayers else {
            throw fail("layer_types has \(layerTypes.count) entries, expected \(Qwen4Pinned.numLayers)")
        }
        var mask: [UInt8] = []
        mask.reserveCapacity(layerTypes.count)
        for (index, kind) in layerTypes.enumerated() {
            let isFull = kind == "full_attention"
            guard isFull || kind == "linear_attention" else {
                throw fail("layer_types[\(index)] = \(kind)")
            }
            guard isFull == (index % Qwen4Pinned.fullAttentionInterval
                                == Qwen4Pinned.fullAttentionInterval - 1) else {
                throw fail("layer_types[\(index)] breaks the \(Qwen4Pinned.fullAttentionInterval)-layer attention interval")
            }
            mask.append(isFull ? 1 : 0)
        }

        // RoPE (3.2): one theta, partial rotation, interleaved mRoPE sections.
        let rope = (root["rope_parameters"] as? [String: Any])
            ?? (tc["rope_parameters"] as? [String: Any]) ?? [:]
        try pin((rope["rope_theta"] as? NSNumber)?.doubleValue ?? .nan,
                Qwen4Pinned.ropeTheta, "rope_parameters.rope_theta")
        try pin((rope["partial_rotary_factor"] as? NSNumber)?.doubleValue ?? .nan,
                Qwen4Pinned.partialRotaryFactor, "rope_parameters.partial_rotary_factor")
        guard let mropeSection = (rope["mrope_section"] as? [Int])
                ?? (rope["mrope_section"] as? [NSNumber])?.map(\.intValue) else {
            throw fail("missing rope_parameters.mrope_section")
        }
        try pin(mropeSection, Qwen4Pinned.mropeSection, "rope_parameters.mrope_section")
        try pin((rope["mrope_interleaved"] as? Bool) ?? false,
                Qwen4Pinned.mropeInterleaved, "rope_parameters.mrope_interleaved")

        // Gated DeltaNet linear block and its manifest keys (C4).
        try pin(try i("linear_num_key_heads"),
                Qwen4Pinned.linearNumKeyHeads, "linear_num_key_heads")
        try pin(try i("linear_num_value_heads"),
                Qwen4Pinned.linearNumValueHeads, "linear_num_value_heads")
        try pin(try i("linear_key_head_dim"),
                Qwen4Pinned.linearKeyHeadDim, "linear_key_head_dim")
        try pin(try i("linear_value_head_dim"),
                Qwen4Pinned.linearValueHeadDim, "linear_value_head_dim")
        try pin(try i("linear_conv_kernel_dim"),
                Qwen4Pinned.linearConvKernel, "linear_conv_kernel_dim")
        try pin(try s("mamba_ssm_dtype"), Qwen4Pinned.mambaSSMDType, "mamba_ssm_dtype")
        try pin(try s("output_gate_type"), Qwen4Pinned.deltaNetGate, "output_gate_type")
        try pin(try d("rms_norm_eps"), Qwen4Pinned.rmsNormEps, "rms_norm_eps")

        // Hyper-connections (D5).
        try pin(try i("hc_count"), Qwen4Pinned.hcCount, "hc_count")
        try pin(try i("hc_lowrank"), Qwen4Pinned.hcLowRank, "hc_lowrank")

        // QSA indexer (3.2); `indexer_kv_heads` is validated but has no C4
        // manifest key.
        try pin(try i("indexer_n_heads"), Qwen4Pinned.indexerHeads, "indexer_n_heads")
        try pin(try i("indexer_kv_heads"), Qwen4Pinned.indexerKVHeads, "indexer_kv_heads")
        try pin(try i("indexer_head_dim"), Qwen4Pinned.indexerHeadDim, "indexer_head_dim")
        try pin(try i("indexer_budget"), Qwen4Pinned.indexerBudget, "indexer_budget")
        try pin(try i("indexer_compress_ratio"),
                Qwen4Pinned.indexerCompressRatio, "indexer_compress_ratio")

        // n-gram store and PLE (D8). `ple_layer_ids` counts from 1, so the
        // pinned [2] is layer index 1 in the manifest block.
        try pin(try i("ngram_size"), Qwen4Pinned.ngramSize, "ngram_size")
        try pin(try i("heads_per_ngram"), Qwen4Pinned.headsPerNgram, "heads_per_ngram")
        try pin(try i("ngram_vocab_size_base"),
                Qwen4Pinned.ngramVocabSizeBase, "ngram_vocab_size_base")
        try pin(try i("ple_embed_dim"), Qwen4Pinned.pleEmbedDim, "ple_embed_dim")
        try pin(try intList("ple_layer_ids"), Qwen4Pinned.pleLayerIDs, "ple_layer_ids")
        try pin(try i("ple_conv_kernel_size"),
                Qwen4Pinned.pleConvKernel, "ple_conv_kernel_size")
        try pin(try i("max_position_embeddings"),
                Qwen4Pinned.maxPositionEmbeddings, "max_position_embeddings")

        return ArchInfo(
            hiddenSize: Qwen4Pinned.hiddenSize,
            intermediateSize: Qwen4Pinned.ffnIntermediate,
            moeIntermediateSize: Qwen4Pinned.moeIntermediateSize,
            numHeads: Qwen4Pinned.numHeads,
            numKVHeads: Qwen4Pinned.numKVHeads,
            numFullKVHeads: Qwen4Pinned.numFullKVHeads,
            headDim: Qwen4Pinned.headDim,
            fullHeadDim: Qwen4Pinned.fullHeadDim,
            vocabSize: Qwen4Pinned.vocabSize,
            slidingWindow: Qwen4Pinned.slidingWindow,
            finalLogitSoftcap: Qwen4Pinned.finalLogitSoftcap,
            ropeTheta: Qwen4Pinned.ropeTheta,
            fullRopeTheta: Qwen4Pinned.fullRopeTheta,
            partialRotaryFactor: Qwen4Pinned.partialRotaryFactor,
            numLayers: Qwen4Pinned.numLayers,
            numExperts: Qwen4Pinned.numExperts,
            topKExperts: Qwen4Pinned.topKExperts,
            tieWordEmbeddings: false,
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: Qwen4Pinned.hiddenActivation,
            modelFamily: GTurboModelFamily.qwen4Moe.rawValue,
            qwen4: qwen4ManifestBlock())
    }

    /// The C4 `qwen4` manifest block. Every value is a pinned constant
    /// (validated against the checkpoint by `loadQwen4`), so the block is a
    /// pure function of the family; the runtime matches it field-by-field
    /// against `Qwen4Config.qwen4_35B_A3B` at load time.
    static func qwen4ManifestBlock() -> GTurboManifestQwen4V1 {
        GTurboManifestQwen4V1(
            linearNumKeyHeads: Qwen4Pinned.linearNumKeyHeads,
            linearNumValueHeads: Qwen4Pinned.linearNumValueHeads,
            linearKeyHeadDim: Qwen4Pinned.linearKeyHeadDim,
            linearValueHeadDim: Qwen4Pinned.linearValueHeadDim,
            linearConvKernel: Qwen4Pinned.linearConvKernel,
            rmsNormEps: Qwen4Pinned.rmsNormEps,
            normWeightsShifted: Qwen4Pinned.normWeightsShifted,
            deltaNetGate: Qwen4Pinned.deltaNetGate,
            routerDType: Qwen4Pinned.routerDType,
            hcCount: Qwen4Pinned.hcCount,
            hcLowRank: Qwen4Pinned.hcLowRank,
            indexerHeads: Qwen4Pinned.indexerHeads,
            indexerHeadDim: Qwen4Pinned.indexerHeadDim,
            indexerBudget: Qwen4Pinned.indexerBudget,
            indexerCompressRatio: Qwen4Pinned.indexerCompressRatio,
            pleLayer: Qwen4Pinned.pleLayer,
            ngramSize: Qwen4Pinned.ngramSize,
            ngramHeads: Qwen4Pinned.ngramHeads,
            pleConvKernel: Qwen4Pinned.pleConvKernel,
            pleConvDilation: Qwen4Pinned.pleConvDilation,
            maxPositionEmbeddings: Qwen4Pinned.maxPositionEmbeddings)
    }
}

/// Values pinned from the plan (3.2, D1, C4) and the runtime's
/// `Qwen4Config.qwen4_35B_A3B`. A real `config.json` must agree with every
/// one of them.
private enum Qwen4Pinned {
    static let textModelType = "qwen4_moe_text"
    // `arch` (D1).
    static let hiddenSize = 2048
    static let vocabSize = 248_320
    static let numLayers = 40
    static let ffnIntermediate = 512
    static let moeIntermediateSize = 512
    static let numHeads = 16
    static let numKVHeads = 2
    static let numFullKVHeads = 2
    static let headDim = 256
    static let fullHeadDim = 256
    static let slidingWindow = 0
    static let finalLogitSoftcap = 0.0
    static let ropeTheta = 10_000_000.0
    static let fullRopeTheta = 10_000_000.0
    static let partialRotaryFactor = 0.25
    static let numExperts = 256
    static let topKExperts = 8
    static let hiddenActivation = "silu"
    static let fullAttentionInterval = 4
    // Tokens and RoPE shape (3.2).
    static let eosTokenID = 248_044
    static let mropeSection = [11, 11, 10]
    static let mropeInterleaved = true
    // `qwen4` block (C4). `normWeightsShifted` mirrors the Qwen3.6 measurement
    // and `Qwen4Config.qwen4_35B_A3B`: the MLX conversion already carries the
    // +1 offset. `routerDType` and `pleConvDilation` have no config key.
    static let linearNumKeyHeads = 16
    static let linearNumValueHeads = 32
    static let linearKeyHeadDim = 128
    static let linearValueHeadDim = 128
    static let linearConvKernel = 4
    static let mambaSSMDType = "float32"
    static let deltaNetGate = "sigmoid"
    static let rmsNormEps = 1e-6
    static let normWeightsShifted = true
    static let routerDType = "bf16"
    static let hcCount = 4
    static let hcLowRank = 256
    static let indexerHeads = 4
    static let indexerKVHeads = 1
    static let indexerHeadDim = 128
    static let indexerBudget = 2048
    static let indexerCompressRatio = 4
    static let ngramSize = 3
    static let headsPerNgram = 8
    static let ngramHeads = 16          // heads_per_ngram × 2 (3.2)
    static let ngramVocabSizeBase = 10_000_000
    static let pleEmbedDim = 2048
    static let pleLayerIDs = [2]        // counts from 1: layer index 1
    static let pleLayer = 1
    static let pleConvKernel = 4
    static let pleConvDilation = 3
    static let maxPositionEmbeddings = 1_048_576
}