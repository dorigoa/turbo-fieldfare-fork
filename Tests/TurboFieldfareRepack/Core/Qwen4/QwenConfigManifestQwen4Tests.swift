import Foundation
import Testing
import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// Migration S5: the pinned Qwen4 checkpoint `config.json` yields exactly the
/// D1 `arch` and the C4 `qwen4` block, mutated configs are rejected with an
/// error naming the key, and the Gemma and Qwen 3.5 reader paths are
/// untouched (their own suites keep covering them).
@Suite struct QwenConfigManifestQwen4Tests {

    /// `Tests/Qwen4Fixtures/checkpoint/config.json`, saved by S1 from the
    /// pinned checkpoint revision (C7).
    private static let fixtureConfigPath = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()   // Core/Qwen4
        .deletingLastPathComponent()   // Core
        .deletingLastPathComponent()   // TurboFieldfareRepack
        .deletingLastPathComponent()   // Tests
        .appendingPathComponent("Qwen4Fixtures/checkpoint/config.json")
        .path

    private func loadFixture() throws -> ArchInfo {
        try ArchInfo.load(configPath: Self.fixtureConfigPath)
    }

    // MARK: - D1: `arch` from the real config

    @Test func realConfigYieldsThePinnedD1Arch() throws {
        let arch = try loadFixture()
        #expect(arch.hiddenSize == 2048)
        #expect(arch.intermediateSize == 512)
        #expect(arch.moeIntermediateSize == 512)
        #expect(arch.numHeads == 16)
        #expect(arch.numKVHeads == 2)
        #expect(arch.numFullKVHeads == 2)
        #expect(arch.headDim == 256)
        #expect(arch.fullHeadDim == 256)
        #expect(arch.vocabSize == 248_320)
        #expect(arch.slidingWindow == 0)
        #expect(arch.finalLogitSoftcap == 0)
        #expect(arch.ropeTheta == 10_000_000)
        #expect(arch.fullRopeTheta == 10_000_000)
        #expect(arch.partialRotaryFactor == 0.25)
        #expect(arch.numLayers == 40)
        #expect(arch.numExperts == 256)
        #expect(arch.topKExperts == 8)
        #expect(arch.tieWordEmbeddings == false)
        #expect(arch.attentionKEqV == false)
        #expect(arch.hiddenActivation == "silu")
        // 1 in layers 3, 7, …, 39; 0 elsewhere (3.2, D1).
        #expect(arch.fullAttentionLayerMask.count == 40)
        #expect(arch.fullAttentionLayerMask == (0..<40).map { UInt8($0 % 4 == 3 ? 1 : 0) })
        #expect(arch.modelFamily == GTurboModelFamily.qwen4Moe.rawValue)
    }

    // MARK: - C4: the `qwen4` block

    @Test func realConfigYieldsTheC4Qwen4Block() throws {
        _ = try loadFixture()   // the config must pass validation first
        let expected = GTurboManifestQwen4V1(
            linearNumKeyHeads: 16, linearNumValueHeads: 32,
            linearKeyHeadDim: 128, linearValueHeadDim: 128,
            linearConvKernel: 4, rmsNormEps: 1e-6,
            normWeightsShifted: true, deltaNetGate: "sigmoid",
            routerDType: "bf16", hcCount: 4, hcLowRank: 256,
            indexerHeads: 4, indexerHeadDim: 128, indexerBudget: 2048,
            indexerCompressRatio: 4, pleLayer: 1, ngramSize: 3,
            ngramHeads: 16, pleConvKernel: 4, pleConvDilation: 3,
            maxPositionEmbeddings: 1_048_576)
        #expect(ArchInfo.qwen4ManifestBlock() == expected)
    }

    // MARK: - The manifest written for Qwen4 (D1 + C4)

    @Test func qwen4ManifestCarriesFamilyBlockAndArch() throws {
        let arch = try loadFixture()
        let data = try GTurboManifestCodec.encode(GTurboManifestV1(
            flags: ["streamingPresent": true],
            modelID: "fixture/qwen4",
            sourceSnapshotHash: String(repeating: "a", count: 64),
            arch: GTurboManifestArchV1(
                hiddenSize: arch.hiddenSize,
                ffnIntermediate: arch.intermediateSize,
                moeIntermediateSize: arch.moeIntermediateSize,
                numHeads: arch.numHeads,
                numKVHeads: arch.numKVHeads,
                numFullKVHeads: arch.numFullKVHeads,
                headDim: arch.headDim,
                fullHeadDim: arch.fullHeadDim,
                vocabSize: arch.vocabSize,
                slidingWindow: arch.slidingWindow,
                finalLogitSoftcap: arch.finalLogitSoftcap,
                ropeTheta: arch.ropeTheta,
                fullRopeTheta: arch.fullRopeTheta,
                partialRotaryFactor: arch.partialRotaryFactor,
                numLayers: arch.numLayers,
                numExperts: arch.numExperts,
                topKExperts: arch.topKExperts,
                tieWordEmbeddings: arch.tieWordEmbeddings,
                attentionKEqV: arch.attentionKEqV,
                hiddenActivation: arch.hiddenActivation,
                fullAttentionLayerMask: arch.fullAttentionLayerMask.map(Int.init)),
            quant: nil,
            files: [:],
            expertsPerLayer: arch.numExperts,
            numLayers: arch.numLayers,
            expertStride: GTurboFormatV1.alignmentBytes,
            bitWidthOverridesHonored: nil,
            modelFamily: arch.modelFamily,
            qwen4: ArchInfo.qwen4ManifestBlock()))
        // GTurboManifestCodec.decode validates (C4 cross-check included).
        let manifest = try GTurboManifestCodec.decode(data)
        #expect(manifest.modelFamily == "qwen4_moe")
        #expect(manifest.qwen4 == ArchInfo.qwen4ManifestBlock())
        #expect(manifest.qwen35 == nil)
        #expect(manifest.arch.hiddenSize == 2048)
        #expect(manifest.arch.vocabSize == 248_320)
        #expect(manifest.arch.numLayers == 40)
        #expect(manifest.arch.ffnIntermediate == 512)
        #expect(manifest.arch.moeIntermediateSize == 512)
        #expect(manifest.arch.numHeads == 16)
        #expect(manifest.arch.numKVHeads == 2)
        #expect(manifest.arch.numFullKVHeads == 2)
        #expect(manifest.arch.headDim == 256)
        #expect(manifest.arch.fullHeadDim == 256)
        #expect(manifest.arch.slidingWindow == 0)
        #expect(manifest.arch.finalLogitSoftcap == 0)
        #expect(manifest.arch.ropeTheta == 10_000_000)
        #expect(manifest.arch.fullRopeTheta == 10_000_000)
        #expect(manifest.arch.partialRotaryFactor == 0.25)
        #expect(manifest.arch.numExperts == 256)
        #expect(manifest.arch.topKExperts == 8)
        #expect(manifest.arch.hiddenActivation == "silu")
        #expect(manifest.arch.fullAttentionLayerMask
                == (0..<40).map { $0 % 4 == 3 ? 1 : 0 })
        let block = try #require(manifest.qwen4)
        #expect(block.linearNumKeyHeads == 16)
        #expect(block.linearNumValueHeads == 32)
        #expect(block.linearKeyHeadDim == 128)
        #expect(block.linearValueHeadDim == 128)
        #expect(block.linearConvKernel == 4)
        #expect(block.rmsNormEps == 1e-6)
        #expect(block.normWeightsShifted == true)
        #expect(block.deltaNetGate == "sigmoid")
        #expect(block.routerDType == "bf16")
        #expect(block.hcCount == 4)
        #expect(block.hcLowRank == 256)
        #expect(block.indexerHeads == 4)
        #expect(block.indexerHeadDim == 128)
        #expect(block.indexerBudget == 2048)
        #expect(block.indexerCompressRatio == 4)
        #expect(block.pleLayer == 1)
        #expect(block.ngramSize == 3)
        #expect(block.ngramHeads == 16)
        #expect(block.pleConvKernel == 4)
        #expect(block.pleConvDilation == 3)
        #expect(block.maxPositionEmbeddings == 1_048_576)
    }

    // MARK: - Fail-closed: mutated configs are rejected

    private func load(mutating mutate: (inout [String: Any]) -> Void) throws -> ArchInfo {
        let data = try Data(contentsOf: URL(fileURLWithPath: Self.fixtureConfigPath))
        var root = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        mutate(&root)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("S5-Qwen4Config-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let path = directory.appendingPathComponent("config.json").path
        defer { try? FileManager.default.removeItem(at: directory) }
        try JSONSerialization.data(withJSONObject: root).write(to: URL(fileURLWithPath: path))
        return try ArchInfo.load(configPath: path)
    }

    private static func mutateTextConfig(_ key: String, to value: Any) -> (inout [String: Any]) -> Void {
        { root in
            var tc = root["text_config"] as? [String: Any] ?? [:]
            tc[key] = value
            root["text_config"] = tc
        }
    }

    /// Sendable stand-in for JSON scalars in parameterized arguments.
    private enum ConfigValue: Sendable {
        case i(Int), d(Double), b(Bool), s(String), list([Int])
        var anyValue: Any {
            switch self {
            case .i(let v): return v
            case .d(let v): return v
            case .b(let v): return v
            case .s(let v): return v
            case .list(let v): return v
            }
        }
    }

    /// The pinned keys of 3.2: a mutated value is rejected and the error
    /// names the key (S5 requirement).
    @Test(arguments: [
        ("indexer_budget", ConfigValue.i(1024)),
        ("hc_count", ConfigValue.i(3)),
        ("ngram_size", ConfigValue.i(4)),
        ("output_gate_type", ConfigValue.s("tanh")),
        ("indexer_head_dim", ConfigValue.i(64)),
        ("max_position_embeddings", ConfigValue.i(262_144)),
        ("hc_lowrank", ConfigValue.i(128)),
        ("ple_layer_ids", ConfigValue.list([3])),
        ("linear_num_key_heads", ConfigValue.i(17)),
        ("head_dim", ConfigValue.i(128)),
        ("rms_norm_eps", ConfigValue.d(1e-5)),
        ("mamba_ssm_dtype", ConfigValue.s("bfloat16")),
    ])
    private func mutatedTextConfigFieldIsRejected(key: String, value: ConfigValue) throws {
        var threw = false
        do {
            _ = try load(mutating: Self.mutateTextConfig(key, to: value.anyValue))
        } catch let error as RepackError {
            threw = true
            if case .configJsonInvalid(_, let detail) = error {
                #expect(detail.contains(key),
                        "error for \(key) must name the key: \(detail)")
            } else {
                Issue.record("wrong RepackError case: \(error)")
            }
        }
        #expect(threw, "config with \(key) mutated must be rejected")
    }

    @Test(arguments: [
        "rope_theta", "partial_rotary_factor", "mrope_section",
    ])
    func mutatedRopeParameterIsRejected(key: String) throws {
        let value: Any
        switch key {
        case "rope_theta": value = 100_000_000.0
        case "partial_rotary_factor": value = 0.5
        default: value = [10, 11, 10]
        }
        #expect(throws: RepackError.self) {
            try load(mutating: { root in
                var tc = root["text_config"] as? [String: Any] ?? [:]
                var rope = tc["rope_parameters"] as? [String: Any] ?? [:]
                rope[key] = value
                tc["rope_parameters"] = rope
                root["text_config"] = tc
            })
        }
    }

    @Test func missingPinnedFieldIsRejected() throws {
        #expect(throws: RepackError.self) {
            try load(mutating: Self.mutateTextConfig("indexer_budget", to: NSNull()))
        }
    }

    @Test func brokenAttentionIntervalIsRejected() throws {
        // Flipping one layer breaks the three-linear/one-full pattern (3.2).
        var layerTypes = (0..<40).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }
        layerTypes[1] = "full_attention"
        #expect(throws: RepackError.self) {
            try load(mutating: Self.mutateTextConfig("layer_types", to: layerTypes))
        }
    }

    @Test func qwen4RootWithoutTextConfigIsRejected() throws {
        #expect(throws: RepackError.self) {
            try load(mutating: { root in root["text_config"] = nil })
        }
    }
}