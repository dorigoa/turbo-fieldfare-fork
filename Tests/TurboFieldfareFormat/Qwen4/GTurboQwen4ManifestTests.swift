import Foundation
import Testing
@testable import TurboFieldfareFormat

/// Format-level contract for the optional Qwen4 manifest fields (S3, C4):
/// the `qwen4_moe` family, the optional `qwen4` block, and the rule that a
/// Gemma or Qwen3.6 manifest decodes and re-encodes exactly as before.
@Suite struct GTurboQwen4ManifestTests {

    private static let zeroSHA = String(repeating: "0", count: 64)

    /// The D1 "mapped" Qwen4 values at the smallest layer count a fixture
    /// needs; the codec checks shapes, not the pinned constants (that is the
    /// reader's job, S3 step 3).
    private static func qwen4ArchV1(numLayers: Int = 2) -> GTurboManifestArchV1 {
        GTurboManifestArchV1(
            hiddenSize: 2048, ffnIntermediate: 512, moeIntermediateSize: 512,
            numHeads: 16, numKVHeads: 2, numFullKVHeads: 2,
            headDim: 256, fullHeadDim: 256, vocabSize: 248_320,
            slidingWindow: 0, finalLogitSoftcap: 0,
            ropeTheta: 10_000_000, fullRopeTheta: 10_000_000,
            partialRotaryFactor: 0.25, numLayers: numLayers,
            numExperts: 256, topKExperts: 8,
            tieWordEmbeddings: false, attentionKEqV: false,
            hiddenActivation: "silu",
            fullAttentionLayerMask: (0..<numLayers).map { $0 % 4 == 3 ? 1 : 0 })
    }

    private static func qwen4Block() -> GTurboManifestQwen4V1 {
        GTurboManifestQwen4V1(
            linearNumKeyHeads: 16, linearNumValueHeads: 32,
            linearKeyHeadDim: 128, linearValueHeadDim: 128,
            linearConvKernel: 4, rmsNormEps: 1e-6,
            normWeightsShifted: true, deltaNetGate: "sigmoid",
            routerDType: "bf16", hcCount: 4, hcLowRank: 256,
            indexerHeads: 4, indexerHeadDim: 128, indexerBudget: 2048,
            indexerCompressRatio: 4, pleLayer: 1, ngramSize: 3,
            ngramHeads: 16, pleConvKernel: 4, pleConvDilation: 3,
            maxPositionEmbeddings: 1_048_576)
    }

    private static func qwen4Manifest() -> GTurboManifestV1 {
        let slot = GTurboManifestQuantSlotV1(
            weightBits: 4, scheme: "affine", scaleType: "BF16",
            biasType: "BF16", groupSize: 64)
        return GTurboManifestV1(
            flags: [
                "streamingPresent": true,
                "turboQuantKV": false,
                "aneSharedExpert": false,
            ],
            modelID: "fixture/qwen4",
            sourceSnapshotHash: "snapshot",
            arch: qwen4ArchV1(),
            quant: GTurboManifestQuantV1(
                embedding: slot, attention: slot, router: slot,
                sharedExpert: slot, routedExpert: slot),
            files: [
                "model_weights.bin": GTurboManifestFileV1(size: 16_448, sha256: zeroSHA),
                "packed_experts/layout.json": GTurboManifestFileV1(size: 1, sha256: zeroSHA),
            ],
            expertsPerLayer: 256,
            numLayers: 2,
            expertStride: GTurboFormatV1.alignmentBytes,
            bitWidthOverridesHonored: nil,
            modelFamily: GTurboModelFamily.qwen4Moe.rawValue,
            qwen4: qwen4Block())
    }

    @Test func qwen4ManifestRoundTripsThroughTheCodec() throws {
        let manifest = Self.qwen4Manifest()
        let data = try GTurboManifestCodec.encode(manifest)
        let decoded = try GTurboManifestCodec.decode(data)
        #expect(decoded == manifest)
        #expect(decoded.modelFamily == "qwen4_moe")
        let block = try #require(decoded.qwen4)
        #expect(block == Self.qwen4Block())
        #expect(decoded.qwen35 == nil)
        // A Qwen4 slidingWindow of 0 is legal only for its family (D1).
        #expect(decoded.arch.slidingWindow == 0)
    }

    @Test func gemmaManifestsNeverGainTheQwen4Key() throws {
        // The initializer default must leave existing construction sites and
        // Gemma wire data untouched: re-encoding adds no `qwen4` key.
        let root: [String: Any] = [
            "magic": "GTURBO", "versionMajor": 1, "versionMinor": 0,
            "flags": ["streamingPresent": true],
            "modelID": "fixture/gemma",
            "arch": [
                "hiddenSize": 64, "ffnIntermediate": 128, "moeIntermediateSize": 32,
                "numHeads": 4, "numKVHeads": 2, "numFullKVHeads": 1,
                "headDim": 16, "fullHeadDim": 32, "vocabSize": 1024,
                "slidingWindow": 128, "finalLogitSoftcap": 30,
                "ropeTheta": 10_000, "fullRopeTheta": 1_000_000,
                "partialRotaryFactor": 0.25, "numLayers": 1, "numExperts": 2,
                "topKExperts": 1, "tieWordEmbeddings": true, "attentionKEqV": true,
                "hiddenActivation": "gelu_pytorch_tanh", "fullAttentionLayerMask": [0],
            ],
            "files": [
                "model_weights.bin": ["size": 16_448, "sha256": Self.zeroSHA],
                "packed_experts/layout.json": ["size": 1, "sha256": Self.zeroSHA],
            ],
            "expertsPerLayer": 2, "numLayers": 1,
            "expertStride": GTurboFormatV1.alignmentBytes,
        ]
        let data = try JSONSerialization.data(withJSONObject: root)
        let manifest = try GTurboManifestCodec.decode(data)
        #expect(manifest.modelFamily == nil)
        #expect(manifest.qwen35 == nil)
        #expect(manifest.qwen4 == nil)

        let reencoded = String(decoding: try GTurboManifestCodec.encode(manifest), as: UTF8.self)
        #expect(!reencoded.contains("modelFamily"))
        #expect(!reencoded.contains("qwen35"))
        #expect(!reencoded.contains("qwen4"))
    }

    @Test func qwen4FamilyRequiresTheQwen4Block() throws {
        var root = try JSONSerialization.jsonObject(
            with: try GTurboManifestCodec.encode(Self.qwen4Manifest())) as? [String: Any]
        root?.removeValue(forKey: "qwen4")
        let stripped = try JSONSerialization.data(withJSONObject: root ?? [:])
        #expect(throws: GTurboFormatError.invalid(
            field: "manifest.qwen4",
            reason: "required for model family \"qwen4_moe\"")) {
            _ = try GTurboManifestCodec.decode(stripped)
        }
    }

    @Test func qwen4BlockWithoutFamilyIsRejected() throws {
        var root = try JSONSerialization.jsonObject(
            with: try GTurboManifestCodec.encode(Self.qwen4Manifest())) as? [String: Any]
        root?.removeValue(forKey: "modelFamily")
        let stripped = try JSONSerialization.data(withJSONObject: root ?? [:])
        #expect(throws: GTurboFormatError.invalid(
            field: "manifest.qwen4",
            reason: "present without manifest.modelFamily")) {
            _ = try GTurboManifestCodec.decode(stripped)
        }
    }

    @Test func qwen35FamilyRejectsTheQwen4Block() throws {
        // D1 fail-closed: a block from another family is never silently
        // ignored, so a Qwen3.6 manifest cannot carry a `qwen4` block.
        let data = try GTurboManifestCodec.encode(Self.qwen4Manifest())
        var root = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        root["modelFamily"] = GTurboModelFamily.qwen35Moe.rawValue
        let edited = try JSONSerialization.data(withJSONObject: root)
        #expect(throws: GTurboFormatError.self) {
            _ = try GTurboManifestCodec.decode(edited)
        }
    }

    @Test func invalidQwen4ValuesAreRejected() throws {
        let data = try GTurboManifestCodec.encode(Self.qwen4Manifest())
        var root = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        var block = try #require(root["qwen4"] as? [String: Any])
        block["indexerBudget"] = 0
        root["qwen4"] = block
        let edited = try JSONSerialization.data(withJSONObject: root)
        #expect(throws: GTurboFormatError.invalid(
            field: "manifest.qwen4", reason: "invalid Qwen4 values")) {
            _ = try GTurboManifestCodec.decode(edited)
        }
    }
}