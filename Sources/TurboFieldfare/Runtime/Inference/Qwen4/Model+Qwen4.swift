import Foundation
import TurboFieldfareFormat

// Qwen4 runtime schema validation and resident accessors (S20, D2, 3.3).
// `Model.load` dispatches here when the manifest carries
// `modelFamily == "qwen4_moe"`. The manifest `arch`/`qwen4` blocks were
// already pinned against `ArchConfig.qwen4_35B_A3B` and
// `Qwen4Config.qwen4_35B_A3B` by `ManifestReader.validate`; this function
// validates the resident index against the same constants: every tensor of
// 3.3, with the Qwen4 names (no `language_model.` prefix) and the shapes of
// 3.4. The routed experts carry the same roles and uniformity as Qwen3.6.
// Gemma's and Qwen3.6's schema validators are untouched.
extension Model {

    /// The pinned Qwen4 block for a loaded Qwen4 model (C4/D2); `nil` for
    /// every other family. `ManifestReader.validate` already checked
    /// `manifest.qwen4` field-by-field against this constant at load time.
    public var qwen4BlockConfig: Qwen4Config? {
        guard family == .qwen4Moe else { return nil }
        return .qwen4_35B_A3B
    }

    // MARK: - Qwen4 resident accessors (3.3)

    /// Qwen4 does not tie the embeddings: the LM head is its own quantized
    /// tensor. Valid only for Qwen4 models.
    public var qwen4Embedding: TensorView {
        try! resident(name: "model.embed_tokens.weight")
    }
    public var qwen4LMHead: TensorView {
        try! resident(name: "lm_head.weight")
    }

    // Final hyper-connection mixer (top level, 3.3).
    public var qwen4MixerHCNorm: TensorView {
        try! resident(name: "model.hyper_connection_mixer.hc_norm.weight")
    }
    public var qwen4MixerInputMixDown: TensorView {
        try! resident(name: "model.hyper_connection_mixer.input_mix_weight_down.weight")
    }
    public var qwen4MixerInputMixUp: TensorView {
        try! resident(name: "model.hyper_connection_mixer.input_mix_weight_up.weight")
    }

    // MARK: Hyper-connections, every layer (3.3).

    public func qwen4AttnHCNorm(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).attn_hyper_connection.hc_norm.weight")
    }
    public func qwen4MLPHCNorm(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).mlp_hyper_connection.hc_norm.weight")
    }
    public func qwen4AttnInputMixDown(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).attn_hyper_connection.input_mix_weight_down.weight")
    }
    public func qwen4AttnInputMixUp(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).attn_hyper_connection.input_mix_weight_up.weight")
    }
    public func qwen4MLPInputMixDown(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).mlp_hyper_connection.input_mix_weight_down.weight")
    }
    public func qwen4MLPInputMixUp(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).mlp_hyper_connection.input_mix_weight_up.weight")
    }

    // MARK: Gated DeltaNet block, linear layers (3.3).

    public func qwen4InProjQKV(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.in_proj_qkv.weight")
    }
    public func qwen4InProjZ(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.in_proj_z.weight")
    }
    public func qwen4InProjA(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.in_proj_a.weight")
    }
    public func qwen4InProjB(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.in_proj_b.weight")
    }
    public func qwen4LinearConv1D(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.conv1d.weight")
    }
    public func qwen4ALog(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.A_log")
    }
    public func qwen4DtBias(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.dt_bias")
    }
    public func qwen4DeltaNetNorm(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.norm.weight")
    }
    public func qwen4OutProj(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).linear_attn.out_proj.weight")
    }

    // MARK: Attention block, full-attention layers (3.3).

    public func qwen4QProj(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.q_proj.weight")
    }
    public func qwen4KProj(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.k_proj.weight")
    }
    public func qwen4VProj(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.v_proj.weight")
    }
    public func qwen4OProj(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.o_proj.weight")
    }
    public func qwen4QNorm(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.q_norm.weight")
    }
    public func qwen4KNorm(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.k_norm.weight")
    }
    /// The QSA indexer query/key projection (3.3, S17).
    public func qwen4IndexerIndexQKProj(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.indexer.index_qk_proj.weight")
    }
    public func qwen4IndexerQLayerNorm(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.indexer.q_layernorm.weight")
    }
    public func qwen4IndexerKLayerNorm(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).self_attn.indexer.k_layernorm.weight")
    }

    // MARK: MoE block, every layer (3.3).

    /// The MoE router `mlp.gate`: BF16, never quantized in Qwen4 (C5), not
    /// to be confused with `qwen4SharedExpertGateScalar`.
    public func qwen4Router(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).mlp.gate.weight")
    }
    public func qwen4SharedExpertGate(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).mlp.shared_expert.gate_proj.weight")
    }
    public func qwen4SharedExpertUp(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).mlp.shared_expert.up_proj.weight")
    }
    public func qwen4SharedExpertDown(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).mlp.shared_expert.down_proj.weight")
    }
    /// The scalar shared-expert gate `mlp.shared_expert_gate` (1×hidden,
    /// 4-bit): the tensor the manifest `router` slot describes (C5).
    public func qwen4SharedExpertGateScalar(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).mlp.shared_expert_gate.weight")
    }

    // MARK: PLE block, layer `qwen4.pleLayer` only (3.3).

    public func qwen4PLEKeyProj(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).ple.key_proj.weight")
    }
    public func qwen4PLEValueProj(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).ple.value_proj.weight")
    }
    public func qwen4PLENormKey(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).ple.norm_key.weight")
    }
    public func qwen4PLENormQuery(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).ple.norm_query.weight")
    }
    public func qwen4PLENormConv(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).ple.norm_conv.weight")
    }
    public func qwen4PLEConv1D(layer L: Int) throws -> TensorView {
        try resident(name: "model.layers.\(L).ple.conv1d.weight")
    }

    // MARK: - N-gram store

    /// Opens the Qwen4 n-gram store on the `ngram/` directory of the install
    /// (S19, D8). `Model.load` opens it once for the fail-closed check and
    /// lets it deallocate; the Qwen4 runner (S21) calls this to keep a live
    /// store. Valid only for Qwen4 models.
    public func openQwen4NgramStore() throws -> Qwen4NgramStore {
        guard family == .qwen4Moe else {
            throw ModelError.indexCorrupt(
                detail: "openQwen4NgramStore requires a qwen4_moe model")
        }
        return try Model.openQwen4NgramStore(directoryURL: directoryURL)
    }

    /// The store opening behind `openQwen4NgramStore()`, callable from
    /// `Model.load` before the model instance exists.
    static func openQwen4NgramStore(directoryURL: URL) throws -> Qwen4NgramStore {
        try Qwen4NgramStore(ngramDirectory: directoryURL.appendingPathComponent("ngram"),
                            config: .qwen4_35B_A3B)
    }

    // MARK: - Runtime schema (S20)

    static func validateQwen4RuntimeSchema(residentIndex: ResidentIndex,
                                           layout: PackedExpertsLayout,
                                           manifest: Manifest,
                                           config: ArchConfig,
                                           qwen4: Qwen4Config) throws {
        guard let quant = manifest.quant else {
            throw ModelError.indexCorrupt(
                detail: "manifest.quant is required by the executable runtime schema")
        }
        // The Qwen4 schema is the all-4 profile (C5): BF16 router, 4-bit
        // shared-expert gate in the `router` slot. `affine4`/`affine8`
        // describe other families and are refused here.
        guard try QuantProfile(manifestQuant: quant) == .qwen4Affine4 else {
            throw ModelError.indexCorrupt(
                detail: "the Qwen4 runtime schema requires the qwen4Affine4 quantization profile")
        }
        guard config.fullAttentionLayerMask.count == config.numLayers else {
            throw ModelError.indexCorrupt(
                detail: "fullAttentionLayerMask does not cover every layer")
        }

        func checkedMultiply(_ lhs: UInt64, _ rhs: UInt64, field: String) throws -> UInt64 {
            let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
            guard !overflow else {
                throw ModelError.indexCorrupt(detail: "\(field) byte count overflows UInt64")
            }
            return value
        }

        func checkedIntMultiply(_ lhs: Int, _ rhs: Int, field: String) throws -> Int {
            let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
            guard !overflow else {
                throw ModelError.indexCorrupt(detail: "\(field) dimension overflows Int")
            }
            return value
        }

        func requireBF16(_ name: String, dims: [Int]) throws {
            guard let entry = residentIndex.entries[name] else {
                throw ModelError.indexCorrupt(detail: "missing required resident tensor \(name)")
            }
            guard !dims.isEmpty, dims.count <= 4, dims.allSatisfy({ $0 > 0 }) else {
                throw ModelError.indexCorrupt(detail: "\(name) has invalid dimensions")
            }
            var shape: [UInt32] = dims.compactMap { UInt32(exactly: $0) }
            guard shape.count == dims.count else {
                throw ModelError.indexCorrupt(detail: "\(name) has invalid dimensions")
            }
            var elementCount: UInt64 = 1
            for dimension in shape {
                elementCount = try checkedMultiply(elementCount, UInt64(dimension), field: name)
            }
            while shape.count < 4 { shape.append(0) }
            let expectedBytes = try checkedMultiply(
                elementCount, UInt64(MemoryLayout<UInt16>.size), field: name)
            guard entry.dtype == GTurboFormatV1.DType.bf16.rawValue,
                  entry.shape.0 == shape[0],
                  entry.shape.1 == shape[1],
                  entry.shape.2 == shape[2],
                  entry.shape.3 == shape[3],
                  entry.sizeBytes == expectedBytes,
                  entry.scaleOffset == 0, entry.scaleSize == 0,
                  entry.biasOffset == 0, entry.biasSize == 0,
                  entry.fileOffset % UInt64(MemoryLayout<UInt16>.alignment) == 0 else {
                throw ModelError.indexCorrupt(
                    detail: "\(name) does not match the required BF16 schema")
            }
        }

        // The Qwen4 quantized residents are 4-bit affine with group 64 on
        // every slot, tight-packed: the repack aligns them at 1 byte
        // (`Qwen4RepackMap.residentQuantizedWeightAlignment`), so unlike the
        // Qwen3.6 4-bit path this validator imposes no 2-byte alignment on
        // the weight, scale or bias offsets.
        let bits = 4
        let group = Quantization.groupSize

        func requireQuantized(_ name: String, rows: Int, columns: Int) throws {
            guard let entry = residentIndex.entries[name] else {
                throw ModelError.indexCorrupt(detail: "missing required resident tensor \(name)")
            }
            guard rows > 0, columns > 0, columns % group == 0,
                  let r = UInt32(exactly: rows), let c = UInt32(exactly: columns) else {
                throw ModelError.indexCorrupt(detail: "\(name) has invalid dimensions")
            }
            let elements = try checkedMultiply(UInt64(rows), UInt64(columns), field: name)
            let weightBytes = try checkedMultiply(elements, UInt64(bits), field: name) / 8
            let groups = UInt64(columns / group)
            let auxBytes = try checkedMultiply(
                try checkedMultiply(UInt64(rows), groups, field: name),
                UInt64(MemoryLayout<UInt16>.size), field: name)
            guard entry.dtype == GTurboFormatV1.DType.u32.rawValue,
                  entry.shape.0 == r,
                  entry.shape.1 == c,
                  entry.shape.2 == 0, entry.shape.3 == 0,
                  entry.sizeBytes == weightBytes,
                  entry.scaleSize == auxBytes,
                  entry.biasSize == auxBytes else {
                throw ModelError.indexCorrupt(
                    detail: "\(name) quantized metadata mismatch: dtype=\(entry.dtype), shape=[\(entry.shape.0),\(entry.shape.1),\(entry.shape.2),\(entry.shape.3)], bytes=\(entry.sizeBytes), scales=\(entry.scaleSize), biases=\(entry.biasSize), expected shape=[\(r),\(c),0,0], bytes=\(weightBytes), aux=\(auxBytes)")
            }
        }

        // Top level (3.3, 3.4): embeddings on the embedding slot, the final
        // hyper-connection mixer. Qwen4 has no final norm: the mixer replaces
        // it, and the hyper stream is `hcCount · hidden` wide.
        try requireQuantized("model.embed_tokens.weight",
                             rows: config.vocabSize, columns: config.hiddenSize)
        try requireQuantized("lm_head.weight",
                             rows: config.vocabSize, columns: config.hiddenSize)
        let streamWidth = try checkedIntMultiply(
            qwen4.hcCount, config.hiddenSize, field: "hyper stream width")
        let hcRows = try checkedIntAdd(
            qwen4.hcLowRank, qwen4.hcCount, field: "hyper inject rows")
        try requireBF16("model.hyper_connection_mixer.hc_norm.weight",
                        dims: [streamWidth])
        try requireQuantized("model.hyper_connection_mixer.input_mix_weight_down.weight",
                             rows: qwen4.hcLowRank, columns: streamWidth)
        try requireQuantized("model.hyper_connection_mixer.input_mix_weight_up.weight",
                             rows: streamWidth, columns: qwen4.hcLowRank)

        // DeltaNet and attention geometry (3.3).
        let linearKeyDim = try checkedIntMultiply(
            qwen4.linearNumKeyHeads, qwen4.linearKeyHeadDim, field: "linear key dim")
        let linearValueDim = try checkedIntMultiply(
            qwen4.linearNumValueHeads, qwen4.linearValueHeadDim, field: "linear value dim")
        let (qkvDoubled, qkvMulOverflow) = linearKeyDim.multipliedReportingOverflow(by: 2)
        let (qkvRows, qkvAddOverflow) = qkvDoubled.addingReportingOverflow(linearValueDim)
        guard !qkvMulOverflow, !qkvAddOverflow else {
            throw ModelError.indexCorrupt(detail: "linear qkv dimension overflows Int")
        }
        let queryDim = try checkedIntMultiply(
            config.numHeads, config.fullHeadDim, field: "attention query dim")
        let kvDim = try checkedIntMultiply(
            config.numKVHeads, config.fullHeadDim, field: "attention key/value dim")
        let indexerRows = try checkedIntAdd(
            qwen4.indexerHeads, 1, field: "indexer head count")
        let (indexerDim, indexerMulOverflow) = indexerRows.multipliedReportingOverflow(
            by: qwen4.indexerHeadDim)
        guard !indexerMulOverflow else {
            throw ModelError.indexCorrupt(detail: "indexer dimension overflows Int")
        }

        for layer in 0..<config.numLayers {
            let prefix = "model.layers.\(layer)"

            // Hyper-connections on every layer (3.3): the attention and MLP
            // mixes carry the `hcCount` inject rows; the norms are BF16.
            try requireBF16("\(prefix).attn_hyper_connection.hc_norm.weight",
                            dims: [streamWidth])
            try requireBF16("\(prefix).mlp_hyper_connection.hc_norm.weight",
                            dims: [streamWidth])
            try requireQuantized("\(prefix).attn_hyper_connection.input_mix_weight_down.weight",
                                 rows: hcRows, columns: streamWidth)
            try requireQuantized("\(prefix).attn_hyper_connection.input_mix_weight_up.weight",
                                 rows: streamWidth, columns: qwen4.hcLowRank)
            try requireQuantized("\(prefix).mlp_hyper_connection.input_mix_weight_down.weight",
                                 rows: hcRows, columns: streamWidth)
            try requireQuantized("\(prefix).mlp_hyper_connection.input_mix_weight_up.weight",
                                 rows: streamWidth, columns: qwen4.hcLowRank)

            if config.fullAttentionLayerMask[layer] != 0 {
                // Gated attention (3.3): `q_proj` carries the per-head gate,
                // so it has 2 · numHeads · fullHeadDim rows.
                try requireQuantized("\(prefix).self_attn.q_proj.weight",
                                     rows: queryDim * 2, columns: config.hiddenSize)
                try requireQuantized("\(prefix).self_attn.k_proj.weight",
                                     rows: kvDim, columns: config.hiddenSize)
                try requireQuantized("\(prefix).self_attn.v_proj.weight",
                                     rows: kvDim, columns: config.hiddenSize)
                try requireQuantized("\(prefix).self_attn.o_proj.weight",
                                     rows: config.hiddenSize, columns: queryDim)
                try requireBF16("\(prefix).self_attn.q_norm.weight",
                                dims: [config.fullHeadDim])
                try requireBF16("\(prefix).self_attn.k_norm.weight",
                                dims: [config.fullHeadDim])
                try requireQuantized("\(prefix).self_attn.indexer.index_qk_proj.weight",
                                     rows: indexerDim, columns: config.hiddenSize)
                try requireBF16("\(prefix).self_attn.indexer.q_layernorm.weight",
                                dims: [qwen4.indexerHeadDim])
                try requireBF16("\(prefix).self_attn.indexer.k_layernorm.weight",
                                dims: [qwen4.indexerHeadDim])
            } else {
                // Gated DeltaNet (3.3).
                try requireQuantized("\(prefix).linear_attn.in_proj_qkv.weight",
                                     rows: qkvRows, columns: config.hiddenSize)
                try requireQuantized("\(prefix).linear_attn.in_proj_z.weight",
                                     rows: linearValueDim, columns: config.hiddenSize)
                try requireQuantized("\(prefix).linear_attn.in_proj_a.weight",
                                     rows: qwen4.linearNumValueHeads,
                                     columns: config.hiddenSize)
                try requireQuantized("\(prefix).linear_attn.in_proj_b.weight",
                                     rows: qwen4.linearNumValueHeads,
                                     columns: config.hiddenSize)
                try requireBF16("\(prefix).linear_attn.conv1d.weight",
                                dims: [qkvRows, qwen4.linearConvKernel, 1])
                try requireBF16("\(prefix).linear_attn.A_log",
                                dims: [qwen4.linearNumValueHeads])
                try requireBF16("\(prefix).linear_attn.dt_bias",
                                dims: [qwen4.linearNumValueHeads])
                try requireBF16("\(prefix).linear_attn.norm.weight",
                                dims: [qwen4.linearValueHeadDim])
                try requireQuantized("\(prefix).linear_attn.out_proj.weight",
                                     rows: config.hiddenSize, columns: linearValueDim)
            }

            // MoE block, every layer (3.3). The router `mlp.gate` is BF16 and
            // unquantized (C5); the scalar shared-expert gate is the 4-bit
            // tensor the manifest `router` slot describes.
            try requireBF16("\(prefix).mlp.gate.weight",
                            dims: [config.numExperts, config.hiddenSize])
            try requireQuantized("\(prefix).mlp.shared_expert.gate_proj.weight",
                                 rows: config.intermediateSize, columns: config.hiddenSize)
            try requireQuantized("\(prefix).mlp.shared_expert.up_proj.weight",
                                 rows: config.intermediateSize, columns: config.hiddenSize)
            try requireQuantized("\(prefix).mlp.shared_expert.down_proj.weight",
                                 rows: config.hiddenSize, columns: config.intermediateSize)
            try requireQuantized("\(prefix).mlp.shared_expert_gate.weight",
                                 rows: 1, columns: config.hiddenSize)

            if layer == qwen4.pleLayer {
                // PLE, one layer only (3.3). The n-gram embedding tables are
                // not residents: they live in `ngram/` (D8) and
                // `Qwen4NgramStore` validates them separately.
                try requireQuantized("\(prefix).ple.key_proj.weight",
                                     rows: streamWidth, columns: config.hiddenSize)
                try requireQuantized("\(prefix).ple.value_proj.weight",
                                     rows: config.hiddenSize, columns: config.hiddenSize)
                try requireBF16("\(prefix).ple.norm_key.weight", dims: [streamWidth])
                try requireBF16("\(prefix).ple.norm_query.weight", dims: [streamWidth])
                try requireBF16("\(prefix).ple.norm_conv.weight", dims: [streamWidth])
                try requireBF16("\(prefix).ple.conv1d.weight",
                                dims: [streamWidth, qwen4.pleConvKernel, 1])
            }
        }

        // Routed experts: identical roles and uniformity to the Qwen3.6
        // schema (C5: one file per layer, one blob per expert).
        let routedShapes: [(String, Int, Int)] = [
            ("gate", config.moeIntermediateSize, config.hiddenSize),
            ("up", config.moeIntermediateSize, config.hiddenSize),
            ("down", config.hiddenSize, config.moeIntermediateSize),
        ]
        for layer in layout.layers {
            guard let reference = layer.experts.first else {
                throw ModelError.indexCorrupt(
                    detail: "routed layer \(layer.layer) has no experts")
            }
            for (role, rows, columns) in routedShapes {
                guard rows > 0, columns > 0,
                      columns % quant.routedExpert.groupSize == 0,
                      let r = UInt32(exactly: rows), let c = UInt32(exactly: columns) else {
                    throw ModelError.indexCorrupt(
                        detail: "routed layer \(layer.layer) \(role) has invalid dimensions")
                }
                let elements = try checkedMultiply(
                    UInt64(rows), UInt64(columns), field: "routed layer \(layer.layer) \(role)")
                let (bitCount, bitOverflow) = elements.multipliedReportingOverflow(
                    by: UInt64(quant.routedExpert.weightBits))
                guard !bitOverflow, bitCount % 8 == 0 else {
                    throw ModelError.indexCorrupt(
                        detail: "routed layer \(layer.layer) \(role) packed byte count overflows")
                }
                let weightBytes = bitCount / 8
                let auxBytes = try checkedMultiply(
                    try checkedMultiply(UInt64(rows),
                                        UInt64(columns / quant.routedExpert.groupSize),
                                        field: "routed layer \(layer.layer) \(role)"),
                    UInt64(MemoryLayout<UInt16>.size),
                    field: "routed layer \(layer.layer) \(role)")
                let expectedRoles: [(String, String, [UInt32], Int?, UInt64, UInt64)] = [
                    (role, "U32", [r, c],
                     quant.routedExpert.weightBits, weightBytes,
                     UInt64(MemoryLayout<UInt32>.alignment)),
                    ("\(role)_scales", "BF16",
                     [r, UInt32(columns / quant.routedExpert.groupSize)],
                     nil, auxBytes, UInt64(MemoryLayout<UInt16>.alignment)),
                    ("\(role)_biases", "BF16",
                     [r, UInt32(columns / quant.routedExpert.groupSize)],
                     nil, auxBytes, UInt64(MemoryLayout<UInt16>.alignment)),
                ]
                for (name, dtype, shape, expertBits, size, alignment) in expectedRoles {
                    guard let expected = reference.subTensors[name] else {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) is missing role \(name)")
                    }
                    let (end, overflow) = expected.offset.addingReportingOverflow(expected.size)
                    guard expected.dtype == dtype,
                          expected.shape == shape,
                          expected.bits == expertBits,
                          expected.size == size,
                          expected.offset % alignment == 0,
                          !overflow,
                          end <= reference.size,
                          end <= UInt64(UInt32.max) + 1 else {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) role \(name) does not match the required schema")
                    }
                    for expert in layer.experts.dropFirst()
                        where expert.subTensors[name] != expected {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) role \(name) metadata differs across experts")
                    }
                }
            }
        }
    }

    private static func checkedIntAdd(_ lhs: Int, _ rhs: Int, field: String) throws -> Int {
        let (value, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw ModelError.indexCorrupt(detail: "\(field) overflows Int")
        }
        return value
    }
}