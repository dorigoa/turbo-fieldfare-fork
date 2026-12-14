import Foundation
import Testing
import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// S6: the Qwen4 repack map offline, against the pinned checkpoint headers
/// (`Tests/Qwen4Fixtures/checkpoint/headers.json`, 2,271 names saved by S1)
/// and the pinned `config.json`. No payload is read: the planner consumes
/// names, dtypes, shapes and sizes only. Covers classification completeness
/// and exclusivity, the resident payload (1,621,875,968 B), the 40 expert
/// files (256 × 1,769,472 B), and the n-gram class (11,520,222,192 B over 16
/// tables) kept out of the plan until S7.
@Suite struct Qwen4RepackMapTests {

    private static let fixtureDir = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()   // Core/Qwen4
        .deletingLastPathComponent()   // Core
        .deletingLastPathComponent()   // TurboFieldfareRepack
        .deletingLastPathComponent()   // Tests
        .appendingPathComponent("Qwen4Fixtures/checkpoint")

    private static let numLayers = 40

    private struct HeaderEntry {
        let name: String
        let bytes: UInt64
        let dtype: SourceTensor.Dtype
        let shape: [UInt64]
        let shard: String
        let start: UInt64
    }

    private static func headerEntries() throws -> [HeaderEntry] {
        let path = fixtureDir.appendingPathComponent("headers.json").path
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { Issue.record("headers.json is not a JSON object"); return [] }
        var entries: [HeaderEntry] = []
        entries.reserveCapacity(object.count)
        for (name, value) in object {
            guard let dict = value as? [String: Any],
                  let bytes = (dict["bytes"] as? NSNumber)?.uint64Value,
                  let dtypeName = dict["dtype"] as? String,
                  let shape = dict["shape"] as? [Any],
                  let shard = dict["shard"] as? String,
                  let start = (dict["start"] as? NSNumber)?.uint64Value
            else {
                Issue.record("headers.json entry \(name) is malformed")
                continue
            }
            let dtype: SourceTensor.Dtype
            switch dtypeName {
            case "U32":  dtype = .u32
            case "BF16": dtype = .bf16
            case "F16":  dtype = .fp16
            case "F32":  dtype = .fp32
            default:     Issue.record("headers.json entry \(name) dtype \(dtypeName)"); continue
            }
            var shapeU64: [UInt64] = []
            shapeU64.reserveCapacity(shape.count)
            for element in shape {
                guard let number = element as? NSNumber else {
                    Issue.record("headers.json entry \(name) has a non-integer shape")
                    continue
                }
                shapeU64.append(number.uint64Value)
            }
            entries.append(HeaderEntry(name: name, bytes: bytes, dtype: dtype,
                                       shape: shapeU64,
                                       shard: shard, start: start))
        }
        return entries.sorted { $0.name < $1.name }
    }

    /// The pinned `config.json` through the S5 reader: full fail-closed
    /// validation plus the `qwen4_moe` family dispatch.
    private static func archInfo() throws -> ArchInfo {
        try ArchInfo.load(configPath: fixtureDir.appendingPathComponent("config.json").path)
    }

    private struct Fixture {
        let entries: [HeaderEntry]
        let arch: ArchInfo
        let meta: IndexLoader.SourceMetadata
        let header: Safetensors.Header
    }

    private static func fixture() throws -> Fixture {
        let entries = try headerEntries()
        let arch = try archInfo()
        let tensors = entries.map { entry in
            SourceTensor(name: entry.name, shardPath: "unused-shard-path",
                         dtype: entry.dtype, shape: entry.shape,
                         absoluteOffset: entry.start, sizeBytes: entry.bytes)
        }
        var weightMap: [String: String] = [:]
        var shards: [String] = []
        for entry in entries {
            weightMap[entry.name] = entry.shard
            if !shards.contains(entry.shard) { shards.append(entry.shard) }
        }
        let meta = IndexLoader.SourceMetadata(
            indexPath: "unused-index-path", configPath: "unused-config-path",
            indexSha256Hex: String(repeating: "0", count: 64),
            weightMap: weightMap,
            baseBits: 4, baseGroupSize: 64, baseMode: "affine",
            bitsOverrides: [:], shardFilenames: shards)
        let header = Safetensors.Header(path: "unused-shard-path",
                                        payloadBaseOffset: 0, tensors: tensors)
        return Fixture(entries: entries, arch: arch, meta: meta, header: header)
    }

    // MARK: - Classification

    @Test func everyRealCheckpointNameIsClassifiedExactlyOnce() throws {
        let fixture = try Self.fixture()
        #expect(fixture.entries.count == 2271)

        var unknown: [String] = []
        var resident = 0
        var ngram = 0
        var routed: [(role: String, layer: Int, name: String)] = []
        for entry in fixture.entries {
            switch Qwen4RepackMap.classify(entry.name, numLayers: Self.numLayers) {
            case .unknown:                       unknown.append(entry.name)
            case .resident:                      resident += 1
            case .ngramTable:                    ngram += 1
            case .routedExpert(let role, let layer):
                routed.append((role, layer, entry.name))
            }
        }
        // Fail-closed allowlist: nothing falls through, and the three classes
        // partition the checkpoint (each name is classified once).
        #expect(unknown.isEmpty, "unknown names: \(unknown.prefix(10))")
        #expect(resident == 1863)
        #expect(ngram == 48)
        #expect(routed.count == 360)
        #expect(resident + ngram + routed.count == fixture.entries.count)

        // Routed experts: 40 layers × 3 roles × {weight, scales, biases}.
        let bases = Set(routed.map { $0.name }
            .filter { $0.hasSuffix(".weight") }
            .map { String($0.dropLast(".weight".count)) })
        #expect(bases.count == 40 * 3)
        #expect(bases.allSatisfy { $0.contains(".mlp.switch_mlp.") })
        for layer in 0..<Self.numLayers {
            let roles = Set(routed.filter { $0.layer == layer }.map(\.role))
            #expect(roles == ["gate", "up", "down"], "layer \(layer) roles \(roles)")
        }

        // N-gram tables: 16 heads × {weight, scales, biases}.
        var heads: [Int: Set<String>] = [:]
        for entry in fixture.entries
        where entry.name.contains(".ple.ple_embedding.ngram_embedding.") {
            guard case .ngramTable(let head) =
                    Qwen4RepackMap.classify(entry.name, numLayers: Self.numLayers)
            else { Issue.record("n-gram name not in the n-gram class: \(entry.name)"); continue }
            heads[head, default: []].insert(entry.name)
        }
        #expect(heads.count == 16)
        #expect((0..<16).allSatisfy { heads[$0]?.count == 3 })
    }

    @Test func theRouterAndSharedExpertNeverLeakIntoTheExpertBucket() throws {
        // The trap from the sheet: `mlp.gate.weight` is the BF16 router, not
        // an expert; the shared expert stays resident too.
        for suffix in ["mlp.gate.weight", "mlp.shared_expert_gate.weight",
                       "mlp.shared_expert.gate_proj.weight",
                       "mlp.shared_expert.up_proj.weight",
                       "mlp.shared_expert.down_proj.weight"] {
            let bucket = Qwen4RepackMap.classify(
                "model.layers.7." + suffix, numLayers: Self.numLayers)
            #expect(bucket == .resident, "\(suffix)")
        }
        let expert = Qwen4RepackMap.classify(
            "model.layers.7.mlp.switch_mlp.gate_proj.weight", numLayers: Self.numLayers)
        #expect(expert == .routedExpert(role: "gate", layer: 7))
    }

    @Test func theNgramErrorNamesS7() {
        if case RepackError.configurationInvalid(let detail) =
                Qwen4RepackMap.ngramTablesPackedByS7Error {
            #expect(detail == "n-gram tables are packed by S7")
        } else {
            Issue.record("n-gram error is not configurationInvalid")
        }
    }

    // MARK: - Plan

    @Test func thePlanCarriesTheResidentAndExpertPayload() throws {
        let fixture = try Self.fixture()
        let plan = try RepackPlanner.plan(meta: fixture.meta, arch: fixture.arch,
                                          shardHeaders: [fixture.header],
                                          outputDir: "/tmp/S6-Qwen4-unused")

        // Resident payload: exactly the 3.4 resident bytes. The Qwen4 source
        // is 4-bit affine, so the quantized-weight alignment stays 1 and the
        // format adds no padding inside the payload; the only page alignment
        // is the index itself (`indexSize`).
        #expect(plan.residentQuantizedWeightAlignment == 1)
        #expect(plan.resident.residentSize == 1_621_875_968)
        // 526 quantized bases (weight + scales + biases) + 285 plain BF16.
        #expect(plan.resident.entries.count == 811)
        #expect(plan.modelFamily == GTurboModelFamily.qwen4Moe.rawValue)
        #expect(plan.bitsOverrideCount == 0)
        #expect(plan.excludedMultimodalTensorNames.isEmpty)

        let names = Set(plan.resident.entries.map(\.name))
        #expect(names.contains("model.embed_tokens.weight"))
        #expect(names.contains("lm_head.weight"))
        // Qwen4 has no final norm (3.3).
        #expect(!names.contains("model.norm.weight"))
        // The n-gram tables are not resident.
        #expect(!names.contains { $0.contains(".ple.ple_embedding.ngram_embedding.") })

        // The BF16 router stays BF16: plain entry, no quant spec.
        let router = plan.resident.entries.first { $0.name == "model.layers.0.mlp.gate.weight" }
        #expect(router?.dtype == GTurboFormatV1.DType.bf16.rawValue)
        #expect(router?.quantSpec == nil)

        // Expert files: 40 layers × 256 experts × 1,769,472 B (3.4).
        #expect(plan.layers.count == Self.numLayers)
        for layer in plan.layers {
            #expect(layer.expertsPerLayer == 256)
            #expect(layer.expertStride == 1_769_472)
            #expect(layer.fileSize == 256 * 1_769_472)
            #expect(layer.subTensors.count == 9)
            let payload = layer.subTensors.reduce(UInt64(0)) { $0 + $1.sizeInExpertBlob }
            #expect(payload == layer.expertStride,
                    "layer \(layer.layerIndex) payload \(payload) != stride")
            for slice in layer.subTensors where slice.component == "weights" {
                #expect(slice.bitsForWeights == 4)
            }
        }
        let expertBytes = plan.layers.reduce(UInt64(0)) { $0 + $1.fileSize }
        #expect(expertBytes == 256 * 40 * 1_769_472)   // 18,119,393,280 (3.4)
    }

    @Test func noTensorIsIgnoredByThePlan() throws {
        let fixture = try Self.fixture()
        let plan = try RepackPlanner.plan(meta: fixture.meta, arch: fixture.arch,
                                          shardHeaders: [fixture.header],
                                          outputDir: "/tmp/S6-Qwen4-unused")

        // Every checkpoint tensor lands in exactly one of: a resident entry
        // (with its companions), an expert slice source (with its
        // companions), or the n-gram class kept for S7.
        var accounted: Set<String> = []
        func account(_ name: String) {
            if !accounted.insert(name).inserted {
                Issue.record("tensor accounted twice: \(name)")
            }
        }
        for entry in plan.resident.entries {
            account(entry.name)
            if let scales = entry.sourceScales { account(scales.name) }
            if let biases = entry.sourceBiases { account(biases.name) }
        }
        for layer in plan.layers {
            // The 9 slices per layer carry the 9 source tensors directly
            // (weight, scales, biases for each role).
            for slice in layer.subTensors {
                account(slice.sourceTensor.name)
            }
        }
        for entry in fixture.entries
        where entry.name.contains(".ple.ple_embedding.ngram_embedding.") {
            account(entry.name)
        }
        #expect(accounted == Set(fixture.entries.map(\.name)))
    }

    @Test func theNgramClassHoldsThePinnedTableBytes() throws {
        let fixture = try Self.fixture()
        var ngramBytes: UInt64 = 0
        var heads = Set<Int>()
        for entry in fixture.entries {
            if case .ngramTable(let head) =
                    Qwen4RepackMap.classify(entry.name, numLayers: Self.numLayers) {
                ngramBytes += entry.bytes
                heads.insert(head)
            }
        }
        #expect(heads == Set(0..<16))
        #expect(ngramBytes == 11_520_222_192)   // 3.4: 160,003,086 rows × 72 B
    }

    /// S6 step 4: the manifest's five quantization slots resolve for Qwen4.
    /// Embedding (`embed_tokens`, `lm_head`, unprefixed), attention
    /// (`self_attn`, `linear_attn`, and the QSA `indexer`), the router (fed by
    /// `mlp.shared_expert_gate` because the BF16 `mlp.gate` supplies no
    /// quantized tensor), the shared expert, and the routed experts are all
    /// 4-bit. The hyper-connection and PLE projections are quantized but
    /// belong to no slot; `manifestQuantBitWidths` skips them for `qwen4_moe`
    /// instead of failing, so this call returning at all proves the skip.
    @Test func theManifestQuantSlotsResolveForQwen4() throws {
        let fixture = try Self.fixture()
        let plan = try RepackPlanner.plan(meta: fixture.meta, arch: fixture.arch,
                                          shardHeaders: [fixture.header],
                                          outputDir: "/tmp/S6-Qwen4-unused")
        let bits = try plan.manifestQuantBitWidths()
        #expect(bits.embedding == 4)
        #expect(bits.attention == 4)
        #expect(bits.router == 4)
        #expect(bits.sharedExpert == 4)
        #expect(bits.routedExpert == 4)
    }
}