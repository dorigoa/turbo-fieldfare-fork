import Foundation
import TurboFieldfareFormat

/// Qwen4-MoE tensor map (migration S6): classification and plan for the
/// pinned Qwen4 checkpoint (3.3), dispatched from `RepackPlanner.plan` when
/// `arch.modelFamily` is `qwen4_moe`. The Gemma and Qwen 3.5 paths are
/// untouched; this file owns every Qwen4 decision.
///
/// Three classes (S6 step 1):
/// - routed experts: `.mlp.switch_mlp.{gate,up,down}_proj.`, packed per layer
///   exactly like Qwen3.6 (256 experts, stride 1.769.472 B = 108 pages);
/// - n-gram tables: `.ple.ple_embedding.ngram_embedding.<H>.` — their own
///   class, excluded from the plan until S7 packs them (C5 `ngram/`);
/// - everything else resident in `model_weights.bin`, with the BF16 router
///   (`mlp.gate.weight`) left BF16 and the norms and BF16 tensors treated as
///   for Qwen3.6 (plain entries, no companions).
///
/// The Qwen4 checkpoint carries unprefixed names (`model.…`, `lm_head.…`),
/// unlike Qwen3.6's `language_model.…`, and has no final `model.norm`: the
/// hyper-connection mixer replaces it (3.3). The resident allowlist is
/// fail-closed like the Qwen3.6 one: anything outside 3.3 fails the plan
/// instead of landing in the resident file.
enum Qwen4RepackMap {

    // MARK: - Classification

    enum Bucket: Equatable {
        case resident
        case routedExpert(role: String, layer: Int)   // role = "gate"|"up"|"down"
        case ngramTable(head: Int)                    // H = 0...15 (C4 ngramHeads)
        case unknown
    }

    /// The n-gram tables are recognized and counted but not packed until S7.
    /// An install that gets this far must stop here, not write a model whose
    /// `ngram/` directory the manifest would have to list (C5).
    static var ngramTablesPackedByS7Error: RepackError {
        RepackError.configurationInvalid(detail: "n-gram tables are packed by S7")
    }

    static func classify(_ name: String, numLayers: Int) -> Bucket {
        if let head = ngramHead(in: name) {
            return .ngramTable(head: head)
        }
        if let role = routedExpertRole(in: name),
           let layer = layerIndex(in: name),
           layer >= 0 && layer < numLayers {
            return .routedExpert(role: role, layer: layer)
        }
        return isResidentTensorName(name, numLayers: numLayers) ? .resident : .unknown
    }

    /// `.ple.ple_embedding.ngram_embedding.<H>.<component>` (3.3): the head
    /// is the integer after the marker. Everything else with the marker is
    /// unknown, never resident.
    private static func ngramHead(in name: String) -> Int? {
        guard let range = name.range(of: ".ple.ple_embedding.ngram_embedding.") else {
            return nil
        }
        let tail = name[range.upperBound...]
        guard let dot = tail.firstIndex(of: ".") else { return nil }
        guard let head = Int(tail[tail.startIndex..<dot]), head >= 0 else { return nil }
        let component = String(tail[tail.index(after: dot)...])
        return qwenResidentCompanionComponents.contains(component) ? head : nil
    }

    /// Routed experts (3.3): `.mlp.switch_mlp.{gate,up,down}_proj.`, the same
    /// marker Qwen3.6 uses. The router `mlp.gate` and `mlp.shared_expert*`
    /// never carry the `.switch_mlp.` marker, so they stay resident.
    private static func routedExpertRole(in name: String) -> String? {
        guard name.contains(".mlp.switch_mlp.") else { return nil }
        if name.contains(".gate_proj.") { return "gate" }
        if name.contains(".up_proj.")   { return "up" }
        if name.contains(".down_proj.") { return "down" }
        return nil
    }

    static let qwenResidentCompanionComponents = ["weight", "scales", "biases"]

    /// The PLE block exists only on the pinned PLE layer (D8, C4 `pleLayer`).
    static let pleLayerIndex = 1

    static let qwen4TopLevelResidentNames: Set<String> = {
        var names: Set<String> = [
            "model.hyper_connection_mixer.hc_norm.weight",
        ]
        for component in qwenResidentCompanionComponents {
            names.insert("model.embed_tokens.\(component)")
            names.insert("lm_head.\(component)")
            for projection in ["input_mix_weight_down", "input_mix_weight_up"] {
                names.insert("model.hyper_connection_mixer.\(projection).\(component)")
            }
        }
        return names
    }()

    /// Suffixes after `model.layers.<N>.`. A full checkpoint holds the
    /// hyper-connection pairs on every layer, the DeltaNet block on the
    /// linear layers and the gated attention block (with its QSA indexer) on
    /// the full-attention layers; the planner does not re-check the layer
    /// type, the manifest mask records it. The `ple.` block is restricted to
    /// `pleLayerIndex`.
    static let qwen4LayerResidentSuffixes: Set<String> = {
        var suffixes: Set<String> = [
            "linear_attn.conv1d.weight",
            "linear_attn.A_log",
            "linear_attn.dt_bias",
            "linear_attn.norm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.indexer.q_layernorm.weight",
            "self_attn.indexer.k_layernorm.weight",
            "mlp.gate.weight",
        ]
        for component in qwenResidentCompanionComponents {
            for hyper in ["attn_hyper_connection", "mlp_hyper_connection"] {
                suffixes.insert("\(hyper).input_mix_weight_down.\(component)")
                suffixes.insert("\(hyper).input_mix_weight_up.\(component)")
            }
            for projection in ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"] {
                suffixes.insert("linear_attn.\(projection).\(component)")
            }
            for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                suffixes.insert("self_attn.\(projection).\(component)")
            }
            suffixes.insert("self_attn.indexer.index_qk_proj.\(component)")
            suffixes.insert("mlp.shared_expert_gate.\(component)")
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                suffixes.insert("mlp.shared_expert.\(projection).\(component)")
            }
        }
        for hyper in ["attn_hyper_connection", "mlp_hyper_connection"] {
            suffixes.insert("\(hyper).hc_norm.weight")
        }
        for component in qwenResidentCompanionComponents {
            for projection in ["key_proj", "value_proj"] {
                suffixes.insert("ple.\(projection).\(component)")
            }
        }
        suffixes.insert("ple.norm_key.weight")
        suffixes.insert("ple.norm_query.weight")
        suffixes.insert("ple.norm_conv.weight")
        suffixes.insert("ple.conv1d.weight")
        return suffixes
    }()

    private static func isResidentTensorName(_ name: String, numLayers: Int) -> Bool {
        if qwen4TopLevelResidentNames.contains(name) { return true }
        let layersPrefix = "model.layers."
        guard name.hasPrefix(layersPrefix) else { return false }
        let tail = name.dropFirst(layersPrefix.count)
        guard let dot = tail.firstIndex(of: ".") else { return false }
        guard let layer = Int(tail[tail.startIndex..<dot]),
              layer >= 0, layer < numLayers else { return false }
        let suffix = String(tail[tail.index(after: dot)...])
        if suffix.hasPrefix("ple.") {
            return layer == pleLayerIndex && qwen4LayerResidentSuffixes.contains(suffix)
        }
        return qwen4LayerResidentSuffixes.contains(suffix)
    }

    private static func layerIndex(in name: String) -> Int? {
        // matches "...layers.<N>...."
        guard let r = name.range(of: ".layers.") else { return nil }
        let tail = name[r.upperBound...]
        guard let dot = tail.firstIndex(of: ".") else { return nil }
        return Int(tail[tail.startIndex..<dot])
    }

    // MARK: - Planning

    /// Build the Qwen4 plan from parsed shard headers + source metadata.
    /// The n-gram tables are classified and validated but kept out of the
    /// plan; S7 turns them into `ngram/` files (C5).
    static func plan(meta: IndexLoader.SourceMetadata,
                     arch: ArchInfo,
                     shardHeaders: [Safetensors.Header],
                     outputDir: String) throws -> RepackPlan {
        guard arch.modelFamily == GTurboModelFamily.qwen4Moe.rawValue else {
            throw RepackError.configurationInvalid(
                detail: "Qwen4RepackMap requires model family \(GTurboModelFamily.qwen4Moe.rawValue)")
        }

        var registry: [String: SourceTensor] = [:]
        registry.reserveCapacity(meta.weightMap.count)
        for h in shardHeaders {
            for t in h.tensors { registry[t.name] = t }
        }

        let bitsOverrideCount = meta.bitsOverrides.count

        var lmResidentBases: [String] = []
        var routedByLayerAndRole: [Int: [String: String]] = [:]
        var ngramTensors: [String: Int] = [:]   // name -> head
        for (name, _) in registry {
            // Every name is classified, so the n-gram validation sees the
            // companions too; only base names feed the resident and expert
            // bundles (companions resolve through the registry).
            let isCompanion = name.hasSuffix(".scales") || name.hasSuffix(".biases")
            switch classify(name, numLayers: arch.numLayers) {
            case .resident:
                if !isCompanion { lmResidentBases.append(name) }
            case .routedExpert(let role, let layer):
                if isCompanion { continue }
                var byRole = routedByLayerAndRole[layer] ?? [:]
                if byRole[role] != nil {
                    throw RepackError.configurationInvalid(detail:
                        "two routed-expert tensors for layer \(layer) role \(role)")
                }
                byRole[role] = name
                routedByLayerAndRole[layer] = byRole
            case .ngramTable(let head):
                ngramTensors[name] = head
            case .unknown:
                throw RepackError.unknownTensorPrefix(name: name)
            }
        }

        try validateNgramTables(ngramTensors, registry: registry)

        lmResidentBases.sort(by: residentOrdering())

        let weightAlignment = residentQuantizedWeightAlignment(registry: registry,
                                                               meta: meta,
                                                               numLayers: arch.numLayers)
        let residentPath = (outputDir as NSString).appendingPathComponent("model_weights.bin")
        let resident = try planResidentFile(path: residentPath,
                                            baseNames: lmResidentBases,
                                            registry: registry, meta: meta,
                                            quantizedWeightAlignment: weightAlignment)

        let layersDir = (outputDir as NSString).appendingPathComponent("packed_experts")
        var layerPlans: [LayerFilePlan] = []
        layerPlans.reserveCapacity(arch.numLayers)
        for layer in 0..<arch.numLayers {
            let bundle = routedByLayerAndRole[layer] ?? [:]
            guard let gName = bundle["gate"], let uName = bundle["up"], let dName = bundle["down"] else {
                throw RepackError.configurationInvalid(detail:
                    "layer \(layer) routed-expert bundle incomplete: \(bundle)")
            }
            let path = (layersDir as NSString)
                .appendingPathComponent("layer_\(String(format: "%02d", layer)).bin")
            let lp = try planLayerFile(path: path, layer: layer,
                                       gateName: gName, upName: uName, downName: dName,
                                       registry: registry, meta: meta, arch: arch)
            layerPlans.append(lp)
        }

        let matched = SourceFingerprint.modelID(forIndexSha256: meta.indexSha256Hex)

        return RepackPlan(arch: arch,
                          baseMode: meta.baseMode,
                          baseGroupSize: meta.baseGroupSize,
                          bitsOverrideCount: bitsOverrideCount,
                          resident: resident,
                          layers: layerPlans,
                          matchedModelID: matched,
                          excludedMultimodalTensorNames: [],
                          residentQuantizedWeightAlignment: weightAlignment,
                          modelFamily: arch.modelFamily,
                          qwen35: nil,
                          qwen4: arch.qwen4)
    }

    /// The n-gram class must be complete before S7 can pack it (C5, D8):
    /// every head 0...15 with its `weight`, `scales` and `biases`, and
    /// nothing else carrying the marker.
    private static func validateNgramTables(_ ngramTensors: [String: Int],
                                            registry: [String: SourceTensor]) throws {
        var heads: [Int: Set<String>] = [:]
        for (name, head) in ngramTensors {
            heads[head, default: []].insert(name)
            guard let tensor = registry[name] else {
                throw RepackError.missingTensor(name: name)
            }
            let expected: SourceTensor.Dtype = name.hasSuffix(".weight") ? .u32 : .bf16
            guard tensor.dtype == expected else {
                throw RepackError.dtypeMismatch(name: name,
                    detail: "n-gram \(name.hasSuffix(".weight") ? "weight" : "companion") must be \(expected)")
            }
        }
        guard heads.count == 16 else {
            throw RepackError.configurationInvalid(
                detail: "expected 16 n-gram heads, found \(heads.count)")
        }
        for (head, names) in heads {
            guard names.count == 3 else {
                throw RepackError.configurationInvalid(
                    detail: "n-gram head \(head) has \(names.count) tensors, expected 3")
            }
        }
    }

    /// 16 when every quantized weight resolves to 8 bits; 1 otherwise. The
    /// pinned Qwen4 checkpoint is 4-bit affine, so its plan keeps the tightly
    /// packed layout (same rule as `RepackPlanner`).
    static func residentQuantizedWeightAlignment(registry: [String: SourceTensor],
                                                 meta: IndexLoader.SourceMetadata,
                                                 numLayers: Int) -> UInt64 {
        var sawQuantizedWeight = false
        for (name, tensor) in registry
        where tensor.dtype == .u32 && name.hasSuffix(".weight") {
            switch classify(name, numLayers: numLayers) {
            case .resident, .routedExpert:
                sawQuantizedWeight = true
                if IndexLoader.quantSpec(forTensor: name, meta: meta).bits != 8 {
                    return 1
                }
            case .ngramTable, .unknown:
                continue
            }
        }
        return sawQuantizedWeight ? RepackPlanner.affine8ResidentWeightAlignment : 1
    }

    // MARK: - Resident planning

    private static func planResidentFile(path: String,
                                         baseNames: [String],
                                         registry: [String: SourceTensor],
                                         meta: IndexLoader.SourceMetadata,
                                         quantizedWeightAlignment: UInt64) throws
                                        -> ResidentFilePlan {
        guard quantizedWeightAlignment > 0,
              quantizedWeightAlignment & (quantizedWeightAlignment - 1) == 0 else {
            throw RepackError.configurationInvalid(
                detail: "resident weight alignment \(quantizedWeightAlignment) is not a power of two")
        }
        let entryCount = baseNames.count

        var stringTable: [UInt8] = []
        var offsets: [UInt32] = []
        offsets.reserveCapacity(entryCount)
        for n in baseNames {
            offsets.append(UInt32(stringTable.count))
            stringTable.append(contentsOf: n.utf8)
        }

        let rawIdx = UInt64(GTurboBinary.indexHeaderBytes
            + entryCount * GTurboBinary.indexEntryBytes
            + stringTable.count)
        let indexSize = roundUpToPage(rawIdx)

        var fileCursor = indexSize
        var entries: [ResidentEntry] = []
        entries.reserveCapacity(entryCount)

        for name in baseNames {
            guard let weight = registry[name] else {
                throw RepackError.missingTensor(name: name)
            }
            let dtype = ietnyDtype(weight.dtype)
            let isQuantizedPacked = (weight.dtype == .u32) && name.hasSuffix(".weight")

            if isQuantizedPacked {
                let base = String(name.dropLast(".weight".count))
                guard let scales = registry[base + ".scales"] else {
                    throw RepackError.missingScalesCompanion(name: name)
                }
                guard let biases = registry[base + ".biases"] else {
                    throw RepackError.missingBiasesCompanion(name: name)
                }
                if scales.dtype != .bf16 || biases.dtype != .bf16 {
                    throw RepackError.dtypeMismatch(name: name,
                        detail: "expected BF16 scales/biases, got \(scales.dtype)/\(biases.dtype)")
                }
                let spec = IndexLoader.quantSpec(forTensor: name, meta: meta)
                let logical = logicalShape(forPackedSource: weight.shape, bits: spec.bits)

                let wOff = alignUp(fileCursor, to: quantizedWeightAlignment)
                let wSize = weight.sizeBytes
                let sOff = wOff + wSize
                let sSize = scales.sizeBytes
                let bOff = sOff + sSize
                let bSize = biases.sizeBytes
                fileCursor = bOff + bSize

                entries.append(ResidentEntry(
                    name: name, dtype: GTurboFormatV1.DType.u32.rawValue,
                    logicalShape4: padTo4(logical),
                    fileOffset: wOff, sizeBytes: wSize,
                    scaleOffset: sOff, scaleSize: sSize,
                    biasOffset: bOff, biasSize: bSize,
                    quantSpec: spec,
                    sourceWeight: weight, sourceScales: scales, sourceBiases: biases))
            } else {
                // Unquantized (BF16 norm / router / scalar) — no companions.
                let off = fileCursor
                let size = weight.sizeBytes
                fileCursor = off + size

                entries.append(ResidentEntry(
                    name: name, dtype: dtype,
                    logicalShape4: padTo4(weight.shape),
                    fileOffset: off, sizeBytes: size,
                    scaleOffset: 0, scaleSize: 0,
                    biasOffset: 0, biasSize: 0,
                    quantSpec: nil,
                    sourceWeight: weight, sourceScales: nil, sourceBiases: nil))
            }
        }

        let residentSize = fileCursor - indexSize

        return ResidentFilePlan(path: path,
                                entries: entries,
                                stringTable: stringTable,
                                stringTableOffsets: offsets,
                                indexSize: indexSize,
                                residentSize: residentSize)
    }

    // MARK: - Layer planning

    private static func planLayerFile(path: String, layer: Int,
                                      gateName: String, upName: String, downName: String,
                                      registry: [String: SourceTensor],
                                      meta: IndexLoader.SourceMetadata,
                                      arch: ArchInfo) throws -> LayerFilePlan {
        let expertCount = arch.numExperts
        let roles: [(role: String, name: String)] = [
            ("gate", gateName), ("up", upName), ("down", downName)
        ]
        var subs: [PerExpertTensorSlice] = []
        subs.reserveCapacity(9)
        var blobCursor: UInt64 = 0

        for (role, name) in roles {
            guard let w = registry[name] else { throw RepackError.missingTensor(name: name) }
            if w.dtype != .u32 || w.shape.count != 3 || Int(w.shape[0]) != expertCount {
                throw RepackError.shapeMismatch(name: name,
                    detail: "expected U32 rank-3 with leading \(expertCount), got \(w.dtype) \(w.shape)")
            }
            let base = name.hasSuffix(".weight") ? String(name.dropLast(".weight".count)) : name
            guard let s = registry[base + ".scales"] else { throw RepackError.missingScalesCompanion(name: name) }
            guard let b = registry[base + ".biases"] else { throw RepackError.missingBiasesCompanion(name: name) }
            if s.dtype != .bf16 || b.dtype != .bf16 {
                throw RepackError.dtypeMismatch(name: name,
                    detail: "expected BF16 scales/biases, got \(s.dtype)/\(b.dtype)")
            }

            let perExpertWeightSize = w.sizeBytes / UInt64(expertCount)
            let perExpertScaleSize  = s.sizeBytes / UInt64(expertCount)
            let perExpertBiasSize   = b.sizeBytes / UInt64(expertCount)
            if perExpertWeightSize * UInt64(expertCount) != w.sizeBytes ||
               perExpertScaleSize  * UInt64(expertCount) != s.sizeBytes ||
               perExpertBiasSize   * UInt64(expertCount) != b.sizeBytes {
                throw RepackError.shapeMismatch(name: name,
                    detail: "source bytes not evenly divisible by \(expertCount) experts")
            }

            let spec = IndexLoader.quantSpec(forTensor: name, meta: meta)
            let perExpertSourceShape = Array(w.shape.dropFirst())
            let logicalPerExpert = logicalShape(forPackedSource: perExpertSourceShape, bits: spec.bits)
            let scalesLogical = Array(s.shape.dropFirst())
            let biasesLogical = Array(b.shape.dropFirst())

            let wSlice = PerExpertTensorSlice(
                role: role, component: "weights", dtype: GTurboFormatV1.DType.u32.rawValue,
                logicalShape: logicalPerExpert,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertWeightSize,
                sourceOffsetPerExpert: perExpertWeightSize, sourceTensor: w,
                bitsForWeights: spec.bits)
            blobCursor += perExpertWeightSize
            let sSlice = PerExpertTensorSlice(
                role: role, component: "scales", dtype: GTurboFormatV1.DType.bf16.rawValue,
                logicalShape: scalesLogical,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertScaleSize,
                sourceOffsetPerExpert: perExpertScaleSize, sourceTensor: s,
                bitsForWeights: nil)
            blobCursor += perExpertScaleSize
            let bSlice = PerExpertTensorSlice(
                role: role, component: "biases", dtype: GTurboFormatV1.DType.bf16.rawValue,
                logicalShape: biasesLogical,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertBiasSize,
                sourceOffsetPerExpert: perExpertBiasSize, sourceTensor: b,
                bitsForWeights: nil)
            blobCursor += perExpertBiasSize

            subs.append(wSlice); subs.append(sSlice); subs.append(bSlice)
        }

        let expertStride = roundUpToPage(blobCursor)
        return LayerFilePlan(layerIndex: layer, path: path,
                             expertsPerLayer: expertCount,
                             expertStride: expertStride,
                             subTensors: subs)
    }

    // MARK: - Helpers

    private static func ietnyDtype(_ d: SourceTensor.Dtype) -> UInt8 {
        switch d { case .u32: 0; case .bf16: 1; case .fp16: 2; case .fp32: 3 }
    }

    private static func roundUpToPage(_ v: UInt64) -> UInt64 {
        let p = UInt64(Layout.pageBytes)
        return ((v + p - 1) / p) * p
    }

    private static func alignUp(_ v: UInt64, to alignment: UInt64) -> UInt64 {
        alignment <= 1 ? v : ((v + alignment - 1) / alignment) * alignment
    }

    private static func padTo4(_ s: [UInt64]) -> [UInt32] {
        var out: [UInt32] = []
        out.reserveCapacity(4)
        for v in s.prefix(4) { out.append(UInt32(v)) }
        while out.count < 4 { out.append(0) }
        return out
    }

    private static func logicalShape(forPackedSource source: [UInt64], bits: Int) -> [UInt64] {
        let factor = UInt64(32 / bits)
        guard !source.isEmpty else { return source }
        var out = source
        out[out.count - 1] = source[source.count - 1] * factor
        return out
    }

    /// Stable order for the Qwen4 resident list: the embedding first, then
    /// per-layer groups in layer index order, then the remaining top-level
    /// tensors (`lm_head`, hyper-connection mixer) alphabetically. Qwen4 has
    /// no final norm (3.3), so the template ends with the layer groups.
    private static func residentOrdering() -> (String, String) -> Bool {
        func key(_ n: String) -> (Int, Int, Int, String) {
            if n == "model.embed_tokens.weight" { return (0, 0, 0, n) }
            if let li = layerIndex(in: n), n.hasPrefix("model.layers.") {
                return (1, li, slotRank(in: n), n)
            }
            return (2, 0, 0, n)
        }
        return { a, b in
            let ka = key(a), kb = key(b)
            if ka.0 != kb.0 { return ka.0 < kb.0 }
            if ka.1 != kb.1 { return ka.1 < kb.1 }
            if ka.2 != kb.2 { return ka.2 < kb.2 }
            return ka.3 < kb.3
        }
    }

    /// Within-layer slot order for the Qwen4 resident list: hyper-connections
    /// first, then the DeltaNet block, the gated attention block with its
    /// indexer, the router, the shared expert, and finally the PLE block of
    /// the pinned PLE layer.
    private static func slotRank(in n: String) -> Int {
        if n.contains(".attn_hyper_connection.hc_norm.weight")          { return 0 }
        if n.contains(".attn_hyper_connection.input_mix_weight_down.weight") { return 1 }
        if n.contains(".attn_hyper_connection.input_mix_weight_up.weight")   { return 2 }
        if n.contains(".mlp_hyper_connection.hc_norm.weight")           { return 3 }
        if n.contains(".mlp_hyper_connection.input_mix_weight_down.weight")  { return 4 }
        if n.contains(".mlp_hyper_connection.input_mix_weight_up.weight")    { return 5 }
        if n.contains(".linear_attn.in_proj_qkv.weight")    { return 10 }
        if n.contains(".linear_attn.in_proj_z.weight")      { return 11 }
        if n.contains(".linear_attn.in_proj_a.weight")      { return 12 }
        if n.contains(".linear_attn.in_proj_b.weight")      { return 13 }
        if n.contains(".linear_attn.out_proj.weight")       { return 14 }
        if n.contains(".linear_attn.conv1d.weight")         { return 15 }
        if n.contains(".linear_attn.A_log")                 { return 16 }
        if n.contains(".linear_attn.dt_bias")               { return 17 }
        if n.contains(".linear_attn.norm.weight")           { return 18 }
        if n.contains(".self_attn.q_proj.weight")           { return 20 }
        if n.contains(".self_attn.k_proj.weight")           { return 21 }
        if n.contains(".self_attn.v_proj.weight")           { return 22 }
        if n.contains(".self_attn.o_proj.weight")           { return 23 }
        if n.contains(".self_attn.q_norm.weight")           { return 24 }
        if n.contains(".self_attn.k_norm.weight")           { return 25 }
        if n.contains(".self_attn.indexer.index_qk_proj.weight") { return 26 }
        if n.contains(".self_attn.indexer.q_layernorm.weight")   { return 27 }
        if n.contains(".self_attn.indexer.k_layernorm.weight")   { return 28 }
        if n.contains(".mlp.gate.weight")                   { return 30 }
        if n.contains(".mlp.shared_expert.gate_proj.weight") { return 31 }
        if n.contains(".mlp.shared_expert.up_proj.weight")  { return 32 }
        if n.contains(".mlp.shared_expert.down_proj.weight") { return 33 }
        if n.contains(".mlp.shared_expert_gate.weight")     { return 34 }
        if n.contains(".ple.key_proj.weight")               { return 40 }
        if n.contains(".ple.value_proj.weight")             { return 41 }
        if n.contains(".ple.norm_key.weight")               { return 42 }
        if n.contains(".ple.norm_query.weight")             { return 43 }
        if n.contains(".ple.norm_conv.weight")              { return 44 }
        if n.contains(".ple.conv1d.weight")                 { return 45 }
        return 100
    }
}