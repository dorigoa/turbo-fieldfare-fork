import Foundation
import Testing
import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// S7 step 3, third test: `--verify-install` against a fake Qwen4 `.gturbo`
/// whose `ngram/` directory holds sixteen tiny head files and a layout. A
/// consistent install verifies; a truncated head file fails; a layout whose
/// row counts disagree with the manifest sizes fails closed.
@Suite struct Qwen4NgramVerifyTests {

    private static let fakeRowsPerHead: UInt64 = 2

    @Test func verifiesAnInstallWhoseNgramTablesMatchTheLayout() throws {
        let root = try makeInstall()
        defer { try? FileManager.default.removeItem(at: root) }
        let result = try VerifiedInstallTool.run(
            options: VerifyInstallOptions(inputGTurbo: root.path))
        #expect(result.fileCount > 0)
    }

    @Test func aTruncatedNgramFileFailsVerification() throws {
        let root = try makeInstall()
        defer { try? FileManager.default.removeItem(at: root) }
        let head = root.appendingPathComponent("ngram/head_05.bin")
        let handle = try FileHandle(forWritingTo: head)
        try handle.truncate(atOffset: 71)
        try handle.close()
        #expect(throws: RepackError.self) {
            try VerifiedInstallTool.run(
                options: VerifyInstallOptions(inputGTurbo: root.path))
        }
    }

    @Test func aLayoutDisagreeingWithTheManifestSizesFailsVerification() throws {
        let root = try makeInstall()
        defer { try? FileManager.default.removeItem(at: root) }
        // Claim three rows for head 3 while its file keeps two, and re-sign
        // the layout so only the structural check can catch it.
        let layoutPath = root.appendingPathComponent("ngram/layout.json")
        let layout = try Qwen4NgramLayoutV1.decode(Data(contentsOf: layoutPath))
        var heads = layout.heads
        heads[3] = Qwen4NgramLayoutHead(file: "head_03.bin", rows: 3)
        let tampered = Qwen4NgramLayoutV1(
            recordBytes: layout.recordBytes, rowDim: layout.rowDim,
            groupSize: layout.groupSize, eosToken: layout.eosToken,
            multipliers: layout.multipliers, heads: heads)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let tamperedData = try encoder.encode(tampered)
        try tamperedData.write(to: layoutPath)

        let manifestPath = root.appendingPathComponent("manifest.json")
        var manifest = try GTurboManifestCodec.decode(try Data(contentsOf: manifestPath))
        manifest = GTurboManifestV1(
            magic: manifest.magic, versionMajor: manifest.versionMajor,
            versionMinor: manifest.versionMinor, flags: manifest.flags,
            modelID: manifest.modelID,
            sourceSnapshotHash: manifest.sourceSnapshotHash,
            arch: manifest.arch, quant: manifest.quant,
            files: manifest.files.merging([
                "ngram/layout.json": GTurboManifestFileV1(
                    size: UInt64(tamperedData.count),
                    sha256: sha256(tamperedData)),
            ]) { _, new in new },
            expertsPerLayer: manifest.expertsPerLayer,
            numLayers: manifest.numLayers,
            expertStride: manifest.expertStride,
            bitWidthOverridesHonored: manifest.bitWidthOverridesHonored,
            modelFamily: manifest.modelFamily,
            qwen35: manifest.qwen35,
            qwen4: manifest.qwen4)
        try GTurboManifestCodec.encode(manifest).write(to: manifestPath)

        #expect(throws: RepackError.self) {
            try VerifiedInstallTool.run(
                options: VerifyInstallOptions(inputGTurbo: root.path))
        }
    }

    // MARK: - Fake install

    private func makeInstall() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-\(UUID().uuidString)-qwen4-ngram.gturbo")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("packed_experts"),
            withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("ngram"),
            withIntermediateDirectories: true)

        let modelData = Data([0])
        let stride = GTurboFormatV1.alignmentBytes
        let layerData = Data(repeating: 0, count: Int(stride))
        let layoutData = try GTurboPackedExpertsLayoutCodec.encode(
            GTurboPackedExpertsLayoutV1(
                expertStride: stride,
                numLayers: 1,
                expertsPerLayer: 1,
                layers: [GTurboLayerV1(
                    layer: 0,
                    file: "layer_00.bin",
                    experts: [GTurboExpertV1(
                        expert: 0,
                        physicalRank: nil,
                        offset: 0,
                        size: stride,
                        tensors: ["gate": GTurboSubTensorV1(
                            offset: 0,
                            size: 32,
                            dtype: "U32",
                            shape: [8, 8],
                            bits: 4)])])]))

        var headData: [Int: Data] = [:]
        for head in 0..<16 {
            headData[head] = Data(
                (0..<(Self.fakeRowsPerHead * 72)).map { UInt8($0 & 0xFF) })
            try headData[head]!.write(
                to: root.appendingPathComponent("ngram/head_\(String(format: "%02d", head)).bin"))
        }
        let ngramPlan = Qwen4NgramPlan(heads: (0..<16).map { head in
            Qwen4NgramHeadPlan(
                head: head,
                rows: Self.fakeRowsPerHead,
                fileName: String(format: "head_%02d.bin", head),
                weight: SourceTensor(name: "unused", shardPath: "unused",
                                     dtype: .u32, shape: [2, 16],
                                     absoluteOffset: 0, sizeBytes: 128),
                scales: SourceTensor(name: "unused", shardPath: "unused",
                                     dtype: .bf16, shape: [2, 2],
                                     absoluteOffset: 0, sizeBytes: 8),
                biases: SourceTensor(name: "unused", shardPath: "unused",
                                     dtype: .bf16, shape: [2, 2],
                                     absoluteOffset: 0, sizeBytes: 8))
        })
        let ngramLayoutData = try Qwen4NgramLayoutV1.encode(plan: ngramPlan)
        try ngramLayoutData.write(
            to: root.appendingPathComponent("ngram/layout.json"))

        try modelData.write(to: root.appendingPathComponent("model_weights.bin"))
        try layerData.write(
            to: root.appendingPathComponent("packed_experts/layer_00.bin"))
        try layoutData.write(
            to: root.appendingPathComponent("packed_experts/layout.json"))

        var files: [String: GTurboManifestFileV1] = [
            "model_weights.bin": GTurboManifestFileV1(
                size: UInt64(modelData.count), sha256: sha256(modelData)),
            "packed_experts/layout.json": GTurboManifestFileV1(
                size: UInt64(layoutData.count), sha256: sha256(layoutData)),
            "packed_experts/layer_00.bin": GTurboManifestFileV1(
                size: UInt64(layerData.count), sha256: sha256(layerData)),
            "ngram/layout.json": GTurboManifestFileV1(
                size: UInt64(ngramLayoutData.count), sha256: sha256(ngramLayoutData)),
        ]
        for (head, data) in headData {
            files["ngram/head_\(String(format: "%02d", head)).bin"] =
                GTurboManifestFileV1(size: UInt64(data.count), sha256: sha256(data))
        }
        let manifestData = try GTurboManifestCodec.encode(GTurboManifestV1(
            flags: [
                "streamingPresent": true,
                "turboQuantKV": false,
                "aneSharedExpert": false,
            ],
            modelID: "fixture/qwen4-ngram",
            sourceSnapshotHash: nil,
            arch: fixtureArch(),
            quant: nil,
            files: files,
            expertsPerLayer: 1,
            numLayers: 1,
            expertStride: stride,
            bitWidthOverridesHonored: nil,
            modelFamily: GTurboModelFamily.qwen4Moe.rawValue,
            qwen4: fixtureQwen4Block()))
        try manifestData.write(to: root.appendingPathComponent("manifest.json"))
        return root
    }

    private func fixtureArch() -> GTurboManifestArchV1 {
        GTurboManifestArchV1(
            hiddenSize: 64,
            ffnIntermediate: 128,
            moeIntermediateSize: 32,
            numHeads: 4,
            numKVHeads: 2,
            numFullKVHeads: 1,
            headDim: 16,
            fullHeadDim: 32,
            vocabSize: 1_024,
            slidingWindow: 128,
            finalLogitSoftcap: 30,
            ropeTheta: 10_000,
            fullRopeTheta: 1_000_000,
            partialRotaryFactor: 0.25,
            numLayers: 1,
            numExperts: 1,
            topKExperts: 1,
            tieWordEmbeddings: true,
            attentionKEqV: true,
            hiddenActivation: "gelu_pytorch_tanh",
            fullAttentionLayerMask: [0])
    }

    /// The C4 `qwen4` block values; the verifier does not read them, but the
    /// manifest codec refuses `qwen4_moe` without the block.
    private func fixtureQwen4Block() -> GTurboManifestQwen4V1 {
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

    private func sha256(_ data: Data) -> String {
        var stream = Sha256Stream()
        data.withUnsafeBytes { stream.update($0) }
        return stream.finalizeHexString()
    }
}

