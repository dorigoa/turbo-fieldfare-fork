import Testing
import Foundation
@testable import TurboFieldfare

/// S23: admission for Qwen4, the family whose per-token state does not stop
/// at the KV cache — the FP16 indexer block keys add 640 B per token on top
/// of the 20,480 B KV term (3.4). The non-KV, reserve and stride figures are
/// the plan's provisional ones; S30 replaces the non-KV with a measurement.
/// Gemma's and Qwen3.6's arithmetic is pinned by `ContextAdmissionTests` and
/// `ContextAdmissionQwenTests` and must not move.
@Suite struct ContextAdmissionQwen4Tests {

    private let config = ArchConfig.qwen4_35B_A3B
    private let footprint = ModelFootprint.qwen4Provisional

    /// The provisional figures the S23 card fixes, so a later edit moves them
    /// through a test failure and not through a menu caption.
    @Test func theProvisionalFootprintCarriesThePinnedFigures() {
        #expect(footprint.nonKVRuntimeBytes == 2 << 30)          // 2 GiB, provisional
        #expect(footprint.expertStrideBytes == 1_769_472)        // the Qwen expert, 3.4
        #expect(footprint.hostReserveBytes == 3 << 30)           // 3 GiB
        #expect(footprint.linearStateBytes == 64 << 20)          // 64 MiB, constant
        #expect(footprint.indexerBlockKeyBytesPerToken == 640)   // 10 × 128 × 2 B / 4, 3.4
    }

    /// The new per-token field defaults to zero, so the Gemma and Qwen3.6
    /// footprints — and with them every admission answer they produce — are
    /// byte-identical to before S23.
    @Test func theOtherFamiliesChargeNoPerTokenBlockKeys() {
        #expect(ModelFootprint.affine4Measured.indexerBlockKeyBytesPerToken == 0)
        #expect(ModelFootprint.affine8Measured.indexerBlockKeyBytesPerToken == 0)
        #expect(ModelFootprint.qwen36Measured.indexerBlockKeyBytesPerToken == 0)
    }

    /// The profile branch S20 left provisional now answers with Qwen4's own
    /// figures; the Gemma and Qwen3.6 profiles are unchanged.
    @Test func theQwen4ProfileAnswersWithTheQwen4Footprint() {
        #expect(ModelFootprint.forProfile(.qwen4Affine4) == .qwen4Provisional)
        #expect(ModelFootprint.forProfile(.affine4) == .affine4Measured)
        #expect(ModelFootprint.forProfile(.affine8) == .affine8Measured)
    }

    /// 10 × 2 × 2 × 256 × 2 B = 20,480 B per token (3.4), with no sliding
    /// ring: the linear layers hold DeltaNet state, not KV (D5).
    @Test func kvGrowsAtTwentyThousandFourHundredBytesPerToken() {
        for context in [32_768, 131_072, 1_048_576] {
            #expect(ContextAdmission.fp16KVBytes(config: config, maxContext: context)
                    == UInt64(context) * 20_480, "context \(context)")
        }
    }

    /// The 3.4 table: KV plus block keys at 21,120 B per token, the constant
    /// state and runtime at 2 GiB + 64 MiB, and the 3 GiB reserve, for the
    /// five contexts the plan lists.
    @Test(arguments: [(32_768, 5.7), (131_072, 7.6), (262_144, 10.2),
                      (524_288, 15.4), (1_048_576, 25.7)])
    func thePlanTableHoldsForEveryContext(context: Int, gib: Double) {
        let minimum = ContextAdmission.minimumHostMemoryBytes(config: config, maxContext: context,
                                                              footprint: footprint)
        #expect(minimum == UInt64(context) * 21_120 + (2 << 30) + (64 << 20) + (3 << 30),
                "context \(context)")
        let gigabytes = Double(minimum) / 1_073_741_824
        #expect(abs(gigabytes - gib) < 0.05, "context \(context): \(gigabytes) GiB")
        // The boundary is inclusive, exactly as for the other families.
        #expect(ContextAdmission.availability(config: config, maxContext: context,
                                              hostMemoryBytes: minimum - 1, footprint: footprint)
                == .needsMemory(minimumHostBytes: minimum))
        #expect(ContextAdmission.availability(config: config, maxContext: context,
                                              hostMemoryBytes: minimum, footprint: footprint)
                == .available)
    }

    // MARK: - From the installed manifest

    /// A Qwen4 manifest answers with the Qwen4 geometry and the provisional
    /// Qwen4 footprint; the Qwen3.6 and Gemma answers are unchanged.
    @Test func aQwen4ManifestAnswersWithTheQwen4Profile() throws {
        let directory = try writeQwen4Manifest()
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(try ModelFootprint.forModelDirectory(directory) == .qwen4Provisional)
        let (readConfig, readFootprint) = try ContextAdmission.admissionProfile(forModelDirectory: directory)
        #expect(readConfig == ArchConfig.qwen4_35B_A3B)
        #expect(readFootprint == .qwen4Provisional)
    }

    /// Just the manifest, with the pinned Qwen4 constants (D1, D2, C4): no
    /// weights, layout or receipt are needed to size the model.
    private func writeQwen4Manifest() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-qwen4-admission-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: dir.appendingPathComponent("packed_experts"), withIntermediateDirectories: true)
        func slot(_ bits: Int) -> [String: Any] {
            ["weightBits": bits, "scheme": "affine", "scaleType": "BF16",
             "biasType": "BF16", "groupSize": 64]
        }
        let zeroSHA = String(repeating: "0", count: 64)
        let manifest: [String: Any] = [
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
            ],
            "quant": [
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
        let data = try JSONSerialization.data(
            withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: dir.appendingPathComponent("manifest.json"))
        return dir
    }
}