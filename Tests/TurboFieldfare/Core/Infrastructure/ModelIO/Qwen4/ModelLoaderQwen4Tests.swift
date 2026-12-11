import Testing
import Foundation
import Metal
@testable import TurboFieldfare
@testable import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// S20 step 2: the Qwen4 family branch of `Model.load` validates the
/// resident index against the Qwen4 runtime schema (3.3). A synthetic
/// manifest whose resident index is missing a schema tensor is refused with
/// a clear error naming it — no crash, and never a load-as-Gemma.
@Suite struct ModelLoaderQwen4Tests {

    private static let zeroSHA = String(repeating: "0", count: 64)

    @Test func qwen4ModelLoadRefusesAMissingSchemaTensor() throws {
        let dir = try Self.writeQwen4ToyDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let device = try #require(MTLCreateSystemDefaultDevice())

        var caught: ModelError?
        do {
            _ = try Model.load(directoryURL: dir, device: device)
        } catch let error as ModelError {
            caught = error
        }
        let message = caught?.description ?? "<no error: the model loaded>"
        #expect(message.contains("missing required resident tensor model.embed_tokens.weight"),
                "message was: \(message)")
    }

    /// Builds a directory that passes every gate before the Qwen4 branch of
    /// `Model.load`: a manifest with the pinned Qwen4 values (D1) and the
    /// all-4 quant slots, a resident index that decodes but carries none of
    /// the Qwen4 schema tensors (the S20 branch refuses it by name), and a
    /// layout that cross-validates against the manifest. The 40 packed-layer
    /// files are declared but never opened — the loader verifies them lazily,
    /// on the first expert touch.
    private static func writeQwen4ToyDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-qwen4-toy-\(UUID().uuidString)")
        let exp = dir.appendingPathComponent("packed_experts")
        try FileManager.default.createDirectory(at: exp, withIntermediateDirectories: true)

        // 1. Resident index: one tiny entry, encoded by the repack writer.
        let source = SourceTensor(
            name: "fixture.weight", shardPath: "/dev/null", dtype: .u32,
            shape: [1, 1], absoluteOffset: 0, sizeBytes: 16)
        let indexSize = GTurboFormatV1.alignmentBytes
        let entry = ResidentEntry(
            name: "fixture.weight",
            dtype: GTurboFormatV1.DType.u32.rawValue,
            logicalShape4: [1, 1, 0, 0],
            fileOffset: indexSize, sizeBytes: 16,
            scaleOffset: indexSize + 16, scaleSize: 8,
            biasOffset: indexSize + 24, biasSize: 8,
            quantSpec: QuantSpec(bits: 4),
            sourceWeight: source, sourceScales: source, sourceBiases: source)
        let plan = ResidentFilePlan(
            path: "/fixture/model_weights.bin",
            entries: [entry],
            stringTable: Array(entry.name.utf8),
            stringTableOffsets: [0],
            indexSize: indexSize,
            residentSize: 32)
        let indexData = try ResidentWriter.encodeIndex(plan: plan)
        try indexData.write(to: dir.appendingPathComponent("model_weights.bin"))

        // 2. Layout: 40 layers × 256 experts, the shape the pinned manifest
        // forces (D1), with positional expert ids and one blob per expert.
        let stride: UInt64 = 16_384
        var layers: [GTurboLayerV1] = []
        for L in 0..<40 {
            let experts = (0..<256).map { e in
                GTurboExpertV1(expert: nil, physicalRank: e,
                               offset: UInt64(e) * stride, size: stride,
                               tensors: [:])
            }
            layers.append(GTurboLayerV1(layer: L,
                                        file: String(format: "layer_%02d.bin", L),
                                        experts: experts))
        }
        let layout = GTurboPackedExpertsLayoutV1(
            expertStride: stride, numLayers: 40, expertsPerLayer: 256,
            layers: layers)
        let layoutData = try GTurboPackedExpertsLayoutCodec.encode(layout)
        try layoutData.write(to: exp.appendingPathComponent("layout.json"))

        // 3. Manifest with the pinned Qwen4 values and the C4 block.
        var files: [String: [String: Any]] = [
            "model_weights.bin": [
                "size": indexData.count,
                "sha256": Sha256Verifier.hashData(indexData),
            ],
            "packed_experts/layout.json": [
                "size": layoutData.count,
                "sha256": Sha256Verifier.hashData(layoutData),
            ],
        ]
        let layerSize = 256 * 16_384
        for L in 0..<40 {
            files[String(format: "packed_experts/layer_%02d.bin", L)] = [
                "size": layerSize, "sha256": zeroSHA,
            ]
        }

        func slot(_ bits: Int) -> [String: Any] {
            ["weightBits": bits, "scheme": "affine", "scaleType": "BF16",
             "biasType": "BF16", "groupSize": 64]
        }

        let root: [String: Any] = [
            "magic": "GTURBO", "versionMajor": 1, "versionMinor": 0,
            "flags": ["streamingPresent": true, "turboQuantKV": false,
                      "aneSharedExpert": false],
            "modelID": "mlx-community/Qwen4-35B-A3B-4bit-text",
            "modelFamily": "qwen4_moe",
            "qwen4": [
                "linearNumKeyHeads": 16, "linearNumValueHeads": 32,
                "linearKeyHeadDim": 128, "linearValueHeadDim": 128,
                "linearConvKernel": 4, "rmsNormEps": 1e-6,
                "normWeightsShifted": true, "deltaNetGate": "sigmoid",
                "routerDType": "bf16", "hcCount": 4, "hcLowRank": 256,
                "indexerHeads": 4, "indexerHeadDim": 128, "indexerBudget": 2048,
                "indexerCompressRatio": 4, "pleLayer": 1, "ngramSize": 3,
                "ngramHeads": 16, "pleConvKernel": 4, "pleConvDilation": 3,
                "maxPositionEmbeddings": 1_048_576,
            ],
            "arch": [
                "hiddenSize": 2048, "ffnIntermediate": 512,
                "moeIntermediateSize": 512,
                "numHeads": 16, "numKVHeads": 2, "numFullKVHeads": 2,
                "headDim": 256, "fullHeadDim": 256, "vocabSize": 248_320,
                "slidingWindow": 0, "finalLogitSoftcap": 0,
                "ropeTheta": 10_000_000, "fullRopeTheta": 10_000_000,
                "partialRotaryFactor": 0.25, "numLayers": 40,
                "numExperts": 256, "topKExperts": 8,
                "tieWordEmbeddings": false, "attentionKEqV": false,
                "hiddenActivation": "silu",
                "fullAttentionLayerMask": (0..<40).map { $0 % 4 == 3 ? 1 : 0 },
            ],
            "quant": [
                // Router 4 like the real repack: the slot describes the
                // 4-bit shared-expert gate, Qwen4 keeps `mlp.gate.weight`
                // BF16 (S20, C5).
                "embedding": slot(4), "attention": slot(4), "router": slot(4),
                "sharedExpert": slot(4), "routedExpert": slot(4),
            ],
            "files": files,
            "expertsPerLayer": 256,
            "numLayers": 40,
            "expertStride": 16_384,
        ]
        let data = try JSONSerialization.data(
            withJSONObject: root, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: dir.appendingPathComponent("manifest.json"))
        return dir
    }
}