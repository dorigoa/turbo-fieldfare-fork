import Testing
import Foundation
@testable import TurboFieldfare

/// Reader-level contract for Qwen4 manifests (S3, D1, D2, C4): validation
/// runs against the pinned Qwen4 constants, mismatches name the field, a
/// manifest wearing another family's name is refused, and every other path
/// stays untouched.
@Suite struct ManifestReaderQwen4Tests {

    private static let zeroSHA = String(repeating: "0", count: 64)

    /// A manifest dictionary with the pinned Qwen4 values, written into a
    /// temp directory the reader can load.
    private static func writeQwen4Manifest(rootOverrides: [String: Any] = [:],
                                           archOverrides: [String: Any] = [:],
                                           qwen4Overrides: [String: Any] = [:]) throws
        -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-qwen4-manifest-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: dir.appendingPathComponent("packed_experts"),
            withIntermediateDirectories: true)

        var arch: [String: Any] = [
            "hiddenSize": 2048, "ffnIntermediate": 512, "moeIntermediateSize": 512,
            "numHeads": 16, "numKVHeads": 2, "numFullKVHeads": 2,
            "headDim": 256, "fullHeadDim": 256, "vocabSize": 248_320,
            "slidingWindow": 0, "finalLogitSoftcap": 0,
            "ropeTheta": 10_000_000, "fullRopeTheta": 10_000_000,
            "partialRotaryFactor": 0.25, "numLayers": 40,
            "numExperts": 256, "topKExperts": 8,
            "tieWordEmbeddings": false, "attentionKEqV": false,
            "hiddenActivation": "silu",
            "fullAttentionLayerMask": (0..<40).map { $0 % 4 == 3 ? 1 : 0 },
        ]
        for (k, v) in archOverrides { arch[k] = v }

        var qwen4: [String: Any] = [
            "linearNumKeyHeads": 16, "linearNumValueHeads": 32,
            "linearKeyHeadDim": 128, "linearValueHeadDim": 128,
            "linearConvKernel": 4, "rmsNormEps": 1e-6,
            "normWeightsShifted": true, "deltaNetGate": "sigmoid",
            "routerDType": "bf16", "hcCount": 4, "hcLowRank": 256,
            "indexerHeads": 4, "indexerHeadDim": 128, "indexerBudget": 2048,
            "indexerCompressRatio": 4, "pleLayer": 1, "ngramSize": 3,
            "ngramHeads": 16, "pleConvKernel": 4, "pleConvDilation": 3,
            "maxPositionEmbeddings": 1_048_576,
        ]
        for (k, v) in qwen4Overrides { qwen4[k] = v }

        func slot(_ bits: Int) -> [String: Any] {
            ["weightBits": bits, "scheme": "affine", "scaleType": "BF16",
             "biasType": "BF16", "groupSize": 64]
        }

        var root: [String: Any] = [
            "magic": "GTURBO", "versionMajor": 1, "versionMinor": 0,
            "flags": ["streamingPresent": true, "turboQuantKV": false,
                      "aneSharedExpert": false],
            "modelID": "mlx-community/Qwen4-35B-A3B-4bit-text",
            "modelFamily": "qwen4_moe",
            "qwen4": qwen4,
            "arch": arch,
            "quant": [
                // The router slot is the shared-expert gate at 4 bits: Qwen4
                // keeps `mlp.gate.weight` BF16, so the installed manifest —
                // and this fixture (S20) — record router 4, not 8.
                "embedding": slot(4), "attention": slot(4), "router": slot(4),
                "sharedExpert": slot(4), "routedExpert": slot(4),
            ],
            "files": [
                "model_weights.bin": ["size": 1024, "sha256": zeroSHA],
                "packed_experts/layout.json": ["size": 1024, "sha256": zeroSHA],
            ],
            "expertsPerLayer": 256,
            "numLayers": 40,
            "expertStride": 16_384,
        ]
        for (k, v) in rootOverrides { root[k] = v }

        let data = try JSONSerialization.data(
            withJSONObject: root, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: dir.appendingPathComponent("manifest.json"))
        return dir
    }

    @Test func qwen4ManifestValidatesAgainstThePinnedQwen4Constants() throws {
        // D2: `expecting` keeps the Gemma default and must be ignored.
        let dir = try Self.writeQwen4Manifest()
        defer { try? FileManager.default.removeItem(at: dir) }
        let manifest = try ManifestReader.load(directoryURL: dir,
                                               expecting: .gemma4_26B_A4B)
        #expect(manifest.modelFamily == "qwen4_moe")
        let block = try #require(manifest.qwen4)
        #expect(block == ManifestQwen4(
            linearNumKeyHeads: 16, linearNumValueHeads: 32,
            linearKeyHeadDim: 128, linearValueHeadDim: 128,
            linearConvKernel: 4, rmsNormEps: 1e-6,
            normWeightsShifted: true, deltaNetGate: "sigmoid",
            routerDType: "bf16", hcCount: 4, hcLowRank: 256,
            indexerHeads: 4, indexerHeadDim: 128, indexerBudget: 2048,
            indexerCompressRatio: 4, pleLayer: 1, ngramSize: 3,
            ngramHeads: 16, pleConvKernel: 4, pleConvDilation: 3,
            maxPositionEmbeddings: 1_048_576))
        #expect(manifest.arch.numLayers == 40)
        let quant = try #require(manifest.quant)
        #expect(try QuantProfile(manifestQuant: quant) == .qwen4Affine4)
    }

    /// A Qwen4 manifest with the 8-bit router slot of the Gemma and Qwen3.6
    /// packs matches no profile the family admits (S20): the family picks the
    /// profile, so the mismatch is refused naming both.
    @Test func qwen4ManifestWithAnEightBitRouterIsRejected() throws {
        func slot(_ bits: Int) -> [String: Any] {
            ["weightBits": bits, "scheme": "affine", "scaleType": "BF16",
             "biasType": "BF16", "groupSize": 64]
        }
        let dir = try Self.writeQwen4Manifest(rootOverrides: ["quant": [
            "embedding": slot(4), "attention": slot(4), "router": slot(8),
            "sharedExpert": slot(4), "routedExpert": slot(4),
        ]])
        defer { try? FileManager.default.removeItem(at: dir) }
        var caught: ModelError?
        do {
            _ = try ManifestReader.load(directoryURL: dir, expecting: .gemma4_26B_A4B)
        } catch let error as ModelError {
            caught = error
        }
        guard let caught, case ModelError.indexCorrupt(let detail) = caught else {
            #expect(caught != nil, "the Qwen4 manifest with router 8 loaded")
            return
        }
        #expect(detail.contains("qwen4_moe"), "message was: \(detail)")
        #expect(detail.contains("qwen4Affine4"), "message was: \(detail)")
    }

    @Test func qwen4MismatchReportsTheBlockFieldName() throws {
        let dir = try Self.writeQwen4Manifest(qwen4Overrides: ["indexerBudget": 2049])
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ModelError.archMismatch(
            field: "qwen4.indexerBudget", expected: "2048", actual: "2049")) {
            try ManifestReader.load(directoryURL: dir, expecting: .gemma4_26B_A4B)
        }
    }

    @Test func qwen4ArchMismatchReportsTheArchFieldName() throws {
        let dir = try Self.writeQwen4Manifest(archOverrides: ["numHeads": 32])
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ModelError.archMismatch(
            field: "numHeads", expected: "16", actual: "32")) {
            try ManifestReader.load(directoryURL: dir, expecting: .gemma4_26B_A4B)
        }
    }

    @Test func qwen4FamilyWithoutTheBlockIsRejected() throws {
        let dir = try Self.writeQwen4Manifest()
        defer { try? FileManager.default.removeItem(at: dir) }
        // Strip the block from the written JSON.
        let url = dir.appendingPathComponent("manifest.json")
        var root = try #require(JSONSerialization.jsonObject(
            with: try Data(contentsOf: url)) as? [String: Any])
        root.removeValue(forKey: "qwen4")
        try JSONSerialization.data(withJSONObject: root).write(to: url)
        var caught: ModelError?
        do {
            _ = try ManifestReader.load(directoryURL: dir, expecting: .gemma4_26B_A4B)
        } catch let error as ModelError {
            caught = error
        }
        let message = caught?.description ?? "<no error>"
        #expect(message.contains("qwen4"), "message was: \(message)")
    }

    @Test func qwen4ManifestWearingTheQwen35FamilyIsRejected() throws {
        // D1 fail-closed: a Qwen4 manifest with `modelFamily` `qwen3_5_moe`
        // is refused instead of being validated as Qwen3.6.
        let dir = try Self.writeQwen4Manifest(rootOverrides: ["modelFamily": "qwen3_5_moe"])
        defer { try? FileManager.default.removeItem(at: dir) }
        var caught: ModelError?
        do {
            _ = try ManifestReader.load(directoryURL: dir, expecting: .gemma4_26B_A4B)
        } catch let error as ModelError {
            caught = error
        }
        #expect(caught != nil, "the Qwen4 manifest loaded as Qwen3.6")
        let message = caught?.description ?? "<no error>"
        #expect(message.contains("qwen3_5_moe") || message.contains("qwen4"),
                "message was: \(message)")
    }

    @Test func unknownModelFamilyIsRejectedWithAClearMessage() throws {
        let dir = try Self.writeQwen4Manifest(rootOverrides: ["modelFamily": "qwen2_tiny"])
        defer { try? FileManager.default.removeItem(at: dir) }
        var caught: ModelError?
        do {
            _ = try ManifestReader.load(directoryURL: dir, expecting: .gemma4_26B_A4B)
        } catch let error as ModelError {
            caught = error
        }
        let message = caught?.description ?? "<no error>"
        #expect(message.contains("qwen2_tiny"), "message was: \(message)")
    }

    @Test func qwen4ManifestStillRequiresQuantMetadata() throws {
        let dir = try Self.writeQwen4Manifest()
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("manifest.json")
        var root = try #require(JSONSerialization.jsonObject(
            with: try Data(contentsOf: url)) as? [String: Any])
        root.removeValue(forKey: "quant")
        try JSONSerialization.data(withJSONObject: root).write(to: url)
        #expect(throws: ModelError.self) {
            try ManifestReader.load(directoryURL: dir, expecting: .gemma4_26B_A4B)
        }
    }
}