import Testing
import Foundation
@testable import TurboFieldfare

/// S23: admission for Qwen4, the family whose per-token state does not stop
/// at the KV cache — the FP16 indexer block keys add 640 B per token on top
/// of the 20,480 B KV term (3.4). S30 replaced the provisional 2 GiB non-KV
/// estimate with the measured 2.5 GiB (the flat residual of `/usr/bin/time
/// -l` peaks at 4K, 32K and 128K, net of KV, block keys, linear state and
/// the per-token candidate buffers); the reserve and stride figures stay
/// provisional. Gemma's and Qwen3.6's arithmetic is pinned by
/// `ContextAdmissionTests` and `ContextAdmissionQwenTests` and must not
/// move.
@Suite struct ContextAdmissionQwen4Tests {

    private let config = ArchConfig.qwen4_35B_A3B
    private let footprint = ModelFootprint.qwen4Provisional

    /// The figures the cards fix, so a later edit moves them through a test
    /// failure and not through a menu caption. The non-KV is S30's measured
    /// 2.5 GiB (10% over the 2.27 GiB flat residual).
    @Test func theProvisionalFootprintCarriesThePinnedFigures() {
        #expect(footprint.nonKVRuntimeBytes == 5 << 29)          // 2.5 GiB, measured by S30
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

    /// The 3.4 table with S30's measured non-KV figure: KV plus block keys
    /// at 21,120 B per token, the constant state and runtime at 2.5 GiB +
    /// 64 MiB, and the 3 GiB reserve, for the five contexts the plan lists.
    /// The plan's table carries the old 2 GiB estimate, so every row sits
    /// 0.5 GiB above it.
    @Test(arguments: [(32_768, 6.21), (131_072, 8.14), (262_144, 10.72),
                      (524_288, 15.88), (1_048_576, 26.19)])
    func thePlanTableHoldsForEveryContext(context: Int, gib: Double) {
        let minimum = ContextAdmission.minimumHostMemoryBytes(config: config, maxContext: context,
                                                              footprint: footprint)
        #expect(minimum == UInt64(context) * 21_120 + (5 << 29) + (64 << 20) + (3 << 30),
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

    // MARK: - The GPU working set at load time (S23 step 2)

    private let qwen4 = Qwen4Config.qwen4_35B_A3B

    /// The Metal-heap projection sums the five terms of 3.4: resident
    /// weights, FP16 KV, indexer block keys, linear state and work buffers.
    @Test func theGPUProjectionSumsResidentKVKeysStateAndWorkBuffers() {
        let resident: UInt64 = 1 << 30
        let projected = ContextAdmission.gpuWorkingSetBytes(
            config: config, maxContext: 32_768, residentBytes: resident,
            footprint: footprint, workBufferBytes: 123)
        #expect(projected == 32_768 * 20_480 + 32_768 * 640
                        + resident + (64 << 20) + 123)
    }

    /// The largest-fitting-context arithmetic inverts the linear model, and
    /// a budget that cannot even carry the constant part answers 0.
    @Test func theLargestFittingContextInvertsTheLinearModel() {
        #expect(ContextAdmission.largestGPUFittingContext(
            fixedBytes: 1_000, bytesPerToken: 100, budgetBytes: 5_000) == 40)
        #expect(ContextAdmission.largestGPUFittingContext(
            fixedBytes: 1_000, bytesPerToken: 100, budgetBytes: 4_999) == 39)
        #expect(ContextAdmission.largestGPUFittingContext(
            fixedBytes: 1_000, bytesPerToken: 100, budgetBytes: 1_000) == 0)
        #expect(ContextAdmission.largestGPUFittingContext(
            fixedBytes: 1_000, bytesPerToken: 100, budgetBytes: 999) == 0)
        #expect(ContextAdmission.largestGPUFittingContext(
            fixedBytes: 0, bytesPerToken: 0, budgetBytes: 1 << 40) == 0)
    }

    /// At the pinned geometry the per-token GPU rate is the KV term
    /// (20,480) plus the block keys (640) plus the indexer candidate buffers
    /// (2048 rows × (8 × 512 + 4) B per 2048-token slice = 4,100).
    @Test func theGPUBytesPerContextTokenIsTwentyFiveThousandTwoHundredTwenty() {
        #expect(Qwen4GPUAdmission.gpuBytesPerContextToken(cfg: config, qwen4: qwen4)
                == 25_220)
    }

    /// The work-buffer estimate is constant except across slice boundaries:
    /// one more 2048-token slice of candidate buffers costs exactly
    /// 2048 × (8 × 512 + 4) = 8,396,800 B, and it never shrinks.
    @Test func theWorkBufferEstimateGrowsOnlyThroughTheCandidateSlices() {
        let oneSlice = Qwen4GPUAdmission.workBufferBytes(
            cfg: config, qwen4: qwen4, maxContext: 2_048)
        let twoSlices = Qwen4GPUAdmission.workBufferBytes(
            cfg: config, qwen4: qwen4, maxContext: 2_049)
        #expect(twoSlices - oneSlice == 8_396_800)
        var previous: UInt64 = 0
        for context in [0, 2_048, 32_768, 131_072, 262_144, 524_288, 1_048_576] {
            let bytes = Qwen4GPUAdmission.workBufferBytes(
                cfg: config, qwen4: qwen4, maxContext: context)
            #expect(bytes >= previous, "context \(context)")
            previous = bytes
        }
    }

    /// The load-time check with an injected device limit: the projection at
    /// the limit passes (the boundary is inclusive), one byte below it the
    /// refusal names the largest context that fits, and that context really
    /// does project under the budget.
    @Test func theLoadCheckRefusesWithTheLargestFittingContext() throws {
        let resident: UInt64 = 1 << 30
        let projectedAtOneMillion = ContextAdmission.gpuWorkingSetBytes(
            config: config, maxContext: 1_048_576, residentBytes: resident,
            footprint: footprint,
            workBufferBytes: Qwen4GPUAdmission.workBufferBytes(
                cfg: config, qwen4: qwen4, maxContext: 1_048_576))

        // The boundary is inclusive, exactly as for the host rule.
        try Qwen4GPUAdmission.admit(cfg: config, qwen4: qwen4, maxContext: 1_048_576,
                                    residentBytes: resident,
                                    recommendedMaxWorkingSetSize: projectedAtOneMillion)

        let budget = projectedAtOneMillion - 1
        do {
            try Qwen4GPUAdmission.admit(cfg: config, qwen4: qwen4, maxContext: 1_048_576,
                                        residentBytes: resident,
                                        recommendedMaxWorkingSetSize: budget)
            Issue.record("expected the one-byte-short budget to refuse")
        } catch let error as Qwen4RunnerError {
            guard case .gpuWorkingSetExceeds(let limit, let projected,
                                             let requested, let fits) = error else {
                Issue.record("wrong error: \(error)")
                return
            }
            #expect(limit == budget)
            #expect(projected == projectedAtOneMillion)
            #expect(requested == 1_048_576)
            let fixed = Qwen4GPUAdmission.fixedGPUBytes(
                cfg: config, qwen4: qwen4, residentBytes: resident)
            #expect(fits == Int((budget - fixed) / 25_220))
            // The named context must really fit: the linear model is
            // conservative, so its projection stays under the budget.
            let projectedAtFits = ContextAdmission.gpuWorkingSetBytes(
                config: config, maxContext: fits, residentBytes: resident,
                footprint: footprint,
                workBufferBytes: Qwen4GPUAdmission.workBufferBytes(
                    cfg: config, qwen4: qwen4, maxContext: fits))
            #expect(projectedAtFits <= budget)
        }

        // A budget below the constant part refuses with 0.
        #expect(throws: Qwen4RunnerError.self) {
            try Qwen4GPUAdmission.admit(cfg: config, qwen4: qwen4, maxContext: 32_768,
                                        residentBytes: resident,
                                        recommendedMaxWorkingSetSize: 1)
        }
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

    // MARK: - Position ceiling (D13)

    /// The ceiling every surface reads (D13): the family's own pinned
    /// `max_position_embeddings`. Gemma and Qwen3.6 keep 262,144, so the
    /// rungs above it — 524,288 and 1,048,576 — are Qwen4's alone.
    @Test func theCeilingIsTheFamiliesOwn() {
        #expect(ContextAdmission.maxPositionCeiling(forFamily: .gemma4) == 262_144)
        #expect(ContextAdmission.maxPositionCeiling(forFamily: .qwen35Moe) == 262_144)
        #expect(ContextAdmission.maxPositionCeiling(forFamily: .qwen4Moe) == 1_048_576)
    }

    /// The installed manifest names the ceiling; a directory that cannot
    /// answer it keeps the Gemma one every surface had before Qwen4 existed.
    @Test func theInstalledManifestNamesTheCeiling() throws {
        let directory = try writeQwen4Manifest()
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(ContextAdmission.maxPositionCeiling(modelDirectory: directory) == 1_048_576)
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-ceiling-missing-\(UUID().uuidString)")
        #expect(ContextAdmission.maxPositionCeiling(modelDirectory: missing) == 262_144)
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