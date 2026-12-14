import Foundation
import Testing
import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// S7: the n-gram packer offline. The record composition is checked against
/// the 64 pinned records of `Tests/Qwen4Fixtures/checkpoint/ngram_rows.json`
/// (split into the three source pieces and recomposed), the plan against the
/// pinned `headers.json`, and the writer against a fake byte source: a small
/// head written whole, the same head interrupted mid-way and resumed, and a
/// corrupted destination that forces a redo.
@Suite struct Qwen4NgramWriterTests {

    private static let fixtureDir = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()   // Core/Qwen4
        .deletingLastPathComponent()   // Core
        .deletingLastPathComponent()   // TurboFieldfareRepack
        .deletingLastPathComponent()   // Tests
        .appendingPathComponent("Qwen4Fixtures/checkpoint")

    /// The 16 table sizes of 3.5 "Hash n-gram": the first 16 primes after
    /// 9,999,999.
    private static let pinnedRows: [UInt64] = [
        10_000_019, 10_000_079, 10_000_103, 10_000_121,
        10_000_139, 10_000_141, 10_000_169, 10_000_189,
        10_000_223, 10_000_229, 10_000_247, 10_000_253,
        10_000_261, 10_000_271, 10_000_303, 10_000_339,
    ]

    // MARK: - Record composition (S7 step 3, first test)

    @Test func recordCompositionMatchesThePinnedFixture() throws {
        let path = Self.fixtureDir.appendingPathComponent("ngram_rows.json").path
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let object = try JSONSerialization.jsonObject(with: data)
        guard let entries = object as? [[String: Any]] else {
            Issue.record("ngram_rows.json is not a JSON array")
            return
        }
        #expect(entries.count == 64)
        for entry in entries {
            guard let head = entry["head"] as? Int,
                  let row = entry["row"] as? Int,
                  let hex = entry["record_hex"] as? String,
                  hex.count == 2 * Qwen4NgramRecord.recordBytes else {
                Issue.record("ngram_rows.json entry is malformed: \(entry)")
                continue
            }
            guard (0..<16).contains(head), row >= 0 else {
                Issue.record("ngram_rows.json entry out of range: \(entry)")
                continue
            }
            let record = try Data(hexString: hex)
            let pieces = try Qwen4NgramRecord.split([UInt8](record))
            #expect(pieces.weight.count == 64)
            #expect(pieces.scales.count == 4)
            #expect(pieces.biases.count == 4)
            let recomposed = try Qwen4NgramRecord.compose(weight: pieces.weight,
                                                          scales: pieces.scales,
                                                          biases: pieces.biases)
            #expect(recomposed == [UInt8](record),
                    "record of head \(head) row \(row) does not recompose")
        }
    }

    // MARK: - Plan from the pinned headers

    @Test func thePlanMatchesThePinnedCheckpointHeaders() throws {
        let header = try Self.pinnedHeader()
        let plan = try Qwen4NgramPlan.plan(shardHeaders: [header], numLayers: 40)
        #expect(plan.heads.count == 16)
        #expect(plan.heads.map(\.head) == Array(0..<16))
        for (index, head) in plan.heads.enumerated() {
            #expect(head.rows == Self.pinnedRows[index], "head \(index) rows")
            #expect(head.fileName == String(format: "head_%02d.bin", index))
            #expect(head.weight.dtype == .u32)
            #expect(head.scales.dtype == .bf16)
            #expect(head.biases.dtype == .bf16)
            #expect(head.fileSize == head.rows * 72)
        }
        // 3.4: 160,003,086 rows × 72 B.
        #expect(plan.totalBytes == 11_520_222_192)
    }

    @Test func aPlanMissingAHeadFailsClosed() throws {
        let header = try Self.pinnedHeader()
        let dropped = Safetensors.Header(
            path: header.path,
            payloadBaseOffset: header.payloadBaseOffset,
            tensors: header.tensors.filter {
                !$0.name.contains("ngram_embedding.7.")
            })
        #expect(throws: RepackError.self) {
            _ = try Qwen4NgramPlan.plan(shardHeaders: [dropped], numLayers: 40)
        }
    }

    // MARK: - ngram/layout.json (C5)

    @Test func theLayoutRoundTripsAndValidates() throws {
        let header = try Self.pinnedHeader()
        let plan = try Qwen4NgramPlan.plan(shardHeaders: [header], numLayers: 40)
        let data = try Qwen4NgramLayoutV1.encode(plan: plan)
        let layout = try Qwen4NgramLayoutV1.decode(data)
        try layout.validate()
        #expect(layout.recordBytes == 72)
        #expect(layout.rowDim == 128)
        #expect(layout.groupSize == 64)
        #expect(layout.eosToken == 248_044)
        #expect(layout.multipliers == Qwen4NgramConstants.multipliers)
        #expect(layout.heads.count == 16)
        #expect(layout.heads[0] == Qwen4NgramLayoutHead(file: "head_00.bin",
                                                        rows: 10_000_019))
        #expect(layout.heads[15] == Qwen4NgramLayoutHead(file: "head_15.bin",
                                                         rows: 10_000_339))

        // A layout with tampered constants fails closed.
        var tampered = layout
        tampered = Qwen4NgramLayoutV1(recordBytes: 72, rowDim: 128,
                                      groupSize: 64, eosToken: 0,
                                      multipliers: layout.multipliers,
                                      heads: layout.heads)
        #expect(throws: RepackError.self) { try tampered.validate() }
    }

    // MARK: - Writer against a fake source (S7 step 3, second test)

    private static let fakeRows: UInt64 = 1_000
    private static let fakeRowsPerRange: UInt64 = 250
    private static let fakeWeightBytes = 1_000 * 64
    private static let fakeCompanionBytes = 1_000 * 4

    @Test func anInterruptedHeadResumesToTheIdenticalFile() async throws {
        let shard = Self.fakeShardData()
        let plan = Qwen4NgramPlan(heads: [Self.fakeHeadPlan()])
        var options = Qwen4NgramWriterOptions()
        options.rowsPerRange = Self.fakeRowsPerRange
        options.tileRows = 100

        // Run A: written whole in one go.
        let directoryA = Self.temporaryDirectory("ngram-whole")
        defer { try? FileManager.default.removeItem(atPath: directoryA) }
        let sourceA = FakeNgramSource(shard: shard)
        try await Qwen4NgramWriter.writeAll(plan: plan, source: sourceA,
                                            partialDirectory: directoryA,
                                            options: options, audit: RepackAudit())
        let whole = try Data(contentsOf: URL(fileURLWithPath:
            (directoryA as NSString).appendingPathComponent("ngram/head_00.bin")))
        #expect(whole.count == Int(Self.fakeRows * 72))
        // The resume state committed all four ranges.
        let resumeA = try Qwen4NgramResumeState.load(from:
            (directoryA as NSString).appendingPathComponent("ngram/.resume.json"))
        #expect(resumeA.heads.first?.completed.count == 4)

        // Run B: interrupted after two committed weight ranges, then resumed.
        let directoryB = Self.temporaryDirectory("ngram-resume")
        defer { try? FileManager.default.removeItem(atPath: directoryB) }
        let interrupted = FakeNgramSource(shard: shard)
        interrupted.failWeightFetchNumber = 3
        await #expect(throws: FakeInterruptionError.self) {
            try await Qwen4NgramWriter.writeAll(plan: plan, source: interrupted,
                                                partialDirectory: directoryB,
                                                options: options,
                                                audit: RepackAudit())
        }
        let partial = try Data(contentsOf: URL(fileURLWithPath:
            (directoryB as NSString).appendingPathComponent("ngram/head_00.bin")))
        #expect(partial.count == whole.count)   // preallocated full size

        let resumed = FakeNgramSource(shard: shard)
        try await Qwen4NgramWriter.writeAll(plan: plan, source: resumed,
                                            partialDirectory: directoryB,
                                            options: options, audit: RepackAudit())
        let afterResume = try Data(contentsOf: URL(fileURLWithPath:
            (directoryB as NSString).appendingPathComponent("ngram/head_00.bin")))
        #expect(afterResume == whole)
        // The resume restarted at the first missing range (index 2).
        let weightOffsets = resumed.requests
            .filter { $0.offset < UInt64(Self.fakeWeightBytes) }
            .map { Int($0.offset) }
        #expect(weightOffsets == [2 * 250 * 64, 3 * 250 * 64])

        // Interleaving spot check: record 300 = weight row 300 ‖ scales row
        // 300 ‖ biases row 300 of the source.
        let row = 300
        let scaleBase = Self.fakeWeightBytes
        let biasBase = Self.fakeWeightBytes + Self.fakeCompanionBytes
        let expected = shard[(row * 64)..<(row * 64 + 64)]
            + shard[(scaleBase + row * 4)..<(scaleBase + row * 4 + 4)]
            + shard[(biasBase + row * 4)..<(biasBase + row * 4 + 4)]
        #expect(afterResume[(row * 72)..<(row * 72 + 72)] == expected)
    }

    @Test func aCorruptedRangeIsRewrittenFromTheFirstMismatch() async throws {
        let shard = Self.fakeShardData()
        let plan = Qwen4NgramPlan(heads: [Self.fakeHeadPlan()])
        var options = Qwen4NgramWriterOptions()
        options.rowsPerRange = Self.fakeRowsPerRange
        options.tileRows = 100

        let directory = Self.temporaryDirectory("ngram-corrupt")
        defer { try? FileManager.default.removeItem(atPath: directory) }
        let headPath = (directory as NSString)
            .appendingPathComponent("ngram/head_00.bin")

        let interrupted = FakeNgramSource(shard: shard)
        interrupted.failWeightFetchNumber = 3
        await #expect(throws: FakeInterruptionError.self) {
            try await Qwen4NgramWriter.writeAll(plan: plan, source: interrupted,
                                                partialDirectory: directory,
                                                options: options,
                                                audit: RepackAudit())
        }
        // Corrupt one committed byte of range 0 after its digest was stored:
        // flip every bit so the write can never be a no-op.
        let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: headPath))
        try handle.seek(toOffset: 10)
        let original = try Data(contentsOf: URL(fileURLWithPath: headPath),
                                options: .mappedIfSafe)
        try handle.write(contentsOf: Data([original[10] ^ 0xFF]))
        try handle.close()

        let resumed = FakeNgramSource(shard: shard)
        try await Qwen4NgramWriter.writeAll(plan: plan, source: resumed,
                                            partialDirectory: directory,
                                            options: options, audit: RepackAudit())
        let result = try Data(contentsOf: URL(fileURLWithPath: headPath))
        // Range 0 no longer matched its digest: the writer redid it (and with
        // it ranges 1..3), so the file is the clean one again.
        let clean = FakeNgramSource(shard: shard)
        let cleanDirectory = Self.temporaryDirectory("ngram-clean")
        defer { try? FileManager.default.removeItem(atPath: cleanDirectory) }
        try await Qwen4NgramWriter.writeAll(plan: plan, source: clean,
                                            partialDirectory: cleanDirectory,
                                            options: options, audit: RepackAudit())
        let cleanData = try Data(contentsOf: URL(fileURLWithPath:
            (cleanDirectory as NSString).appendingPathComponent("ngram/head_00.bin")))
        #expect(result == cleanData)
        let resumedOffsets = resumed.requests
            .filter { $0.offset < UInt64(Self.fakeWeightBytes) }
            .map { Int($0.offset) }
        #expect(resumedOffsets.first == 0)
    }

    // MARK: - Fake source and helpers

    struct FakeInterruptionError: Error {}

    /// Serves byte ranges from one deterministic in-memory "shard" laid out
    /// as weight ‖ scales ‖ biases, and records every request.
    final class FakeNgramSource: Qwen4NgramByteSource {
        let shard: Data
        var requests: [(shardID: String, offset: UInt64, length: Int)] = []
        /// Throws `FakeInterruptionError` on this 1-based weight-range fetch
        /// number instead of serving it.
        var failWeightFetchNumber: Int?

        init(shard: Data) {
            self.shard = shard
        }

        func fetchRange(shardID: String,
                        offset: UInt64,
                        length: Int,
                        targetPath: String,
                        progress: @escaping @Sendable (UInt64) -> Void) async throws {
            requests.append((shardID, offset, length))
            let weightBytes = UInt64(Qwen4NgramWriterTests.fakeWeightBytes)
            let isWeight = offset < weightBytes
            if isWeight, let limit = failWeightFetchNumber {
                let weightFetches = requests.filter {
                    $0.offset < weightBytes
                }.count
                if weightFetches >= limit {
                    throw FakeInterruptionError()
                }
            }
            guard offset + UInt64(length) <= UInt64(shard.count) else {
                throw FakeInterruptionError()
            }
            let slice = shard[Int(offset)..<Int(offset + UInt64(length))]
            try slice.write(to: URL(fileURLWithPath: targetPath))
            progress(UInt64(length))
        }
    }

    private static func fakeHeadPlan() -> Qwen4NgramHeadPlan {
        let name = "model.layers.1.ple.ple_embedding.ngram_embedding.0"
        return Qwen4NgramHeadPlan(
            head: 0,
            rows: fakeRows,
            fileName: "head_00.bin",
            weight: SourceTensor(name: name + ".weight", shardPath: "fake-shard.bin",
                                 dtype: .u32, shape: [fakeRows, 16],
                                 absoluteOffset: 0,
                                 sizeBytes: UInt64(fakeWeightBytes)),
            scales: SourceTensor(name: name + ".scales", shardPath: "fake-shard.bin",
                                 dtype: .bf16, shape: [fakeRows, 2],
                                 absoluteOffset: UInt64(fakeWeightBytes),
                                 sizeBytes: UInt64(fakeCompanionBytes)),
            biases: SourceTensor(name: name + ".biases", shardPath: "fake-shard.bin",
                                 dtype: .bf16, shape: [fakeRows, 2],
                                 absoluteOffset: UInt64(fakeWeightBytes + fakeCompanionBytes),
                                 sizeBytes: UInt64(fakeCompanionBytes)))
    }

    private static func fakeShardData() -> Data {
        var rng = SplitMix64(seed: 0x5EED_0007_0000_0001)
        var bytes = [UInt8]()
        bytes.reserveCapacity(fakeWeightBytes + 2 * fakeCompanionBytes)
        while bytes.count < fakeWeightBytes + 2 * fakeCompanionBytes {
            var word = rng.next().littleEndian
            withUnsafeBytes(of: &word) { bytes.append(contentsOf: $0) }
        }
        return Data(bytes)
    }

    private static func temporaryDirectory(_ tag: String) -> String {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("S7-\(tag)-\(UUID().uuidString)")
            .path
        try? FileManager.default.createDirectory(atPath: path,
                                                 withIntermediateDirectories: true)
        return path
    }

    /// Every tensor of the pinned `headers.json` as one safetensors header,
    /// like the S6 map tests.
    private static func pinnedHeader() throws -> Safetensors.Header {
        let path = fixtureDir.appendingPathComponent("headers.json").path
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            Issue.record("headers.json is not a JSON object")
            return Safetensors.Header(path: "unused", payloadBaseOffset: 0, tensors: [])
        }
        var tensors: [SourceTensor] = []
        tensors.reserveCapacity(object.count)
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
            for element in shape {
                guard let number = element as? NSNumber else {
                    Issue.record("headers.json entry \(name) has a non-integer shape")
                    continue
                }
                shapeU64.append(number.uint64Value)
            }
            tensors.append(SourceTensor(name: name, shardPath: shard, dtype: dtype,
                                        shape: shapeU64, absoluteOffset: start,
                                        sizeBytes: bytes))
        }
        return Safetensors.Header(path: "unused", payloadBaseOffset: 0, tensors: tensors)
    }
}

private extension Data {
    init(hexString: String) throws {
        guard hexString.count % 2 == 0 else {
            throw RepackError.configurationInvalid(detail: "odd hex string")
        }
        var bytes = [UInt8]()
        bytes.reserveCapacity(hexString.count / 2)
        var index = hexString.startIndex
        while index < hexString.endIndex {
            let next = hexString.index(index, offsetBy: 2)
            guard let byte = UInt8(hexString[index..<next], radix: 16) else {
                throw RepackError.configurationInvalid(detail: "invalid hex string")
            }
            bytes.append(byte)
            index = next
        }
        self.init(bytes)
    }
}