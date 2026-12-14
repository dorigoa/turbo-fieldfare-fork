import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// S19 step 3: the n-gram store against the installed model (C9) and the
/// golden fixtures (C7).
///
/// - the 64 `ngram_rows.json` records come back byte-identical (C8: rows
///   and indices are integers and identical);
/// - the p0 rows of `layer1_ple.json` produce its golden `e`: the FP16
///   `fetch` output within the half-ulp of the bf16 golden (the card's
///   "≤ 1e-3" is unreachable on the raw value because the golden carries
///   the model bf16 dtype — the same deviation S16 documents — so the
///   bound is 5e-3 absolute and the FP16-vs-FP32-reference relative bound
///   is 1e-3, C8's 1e-6 applies to the FP32 decode, not to FP16 storage);
/// - average times for 1.000 random single-token fetches and one 2.048-token
///   block fetch are measured and printed for the report;
/// - a synthetic folder with a truncated head file fails with the clear
///   `headSizeMismatch` error, without the model.
@Suite struct Qwen4NgramStoreTests {

    private struct FixtureFailure: Error {}

    // MARK: - Helpers

    private static func storeURL() throws -> URL {
        guard let model = Qwen4TestResources.modelURL else {
            Issue.record("scratch/qwen4.gturbo is missing")
            throw FixtureFailure()
        }
        return model.appendingPathComponent("ngram", isDirectory: true)
    }

    private static func byteValue(_ s: Unicode.Scalar) -> UInt8 {
        switch s {
        case Unicode.Scalar("0")...Unicode.Scalar("9"):
            return UInt8(s.value - 0x30)
        case Unicode.Scalar("a")...Unicode.Scalar("f"):
            return UInt8(s.value - 0x61 + 10)
        case Unicode.Scalar("A")...Unicode.Scalar("F"):
            return UInt8(s.value - 0x41 + 10)
        default:
            return 0
        }
    }

    private static func bytesFromHex(_ hex: String) -> [UInt8] {
        let scalars = Array(hex.unicodeScalars)
        precondition(scalars.count % 2 == 0)
        return stride(from: 0, to: scalars.count, by: 2).map {
            byteValue(scalars[$0]) << 4 | byteValue(scalars[$0 + 1])
        }
    }

    private static func f32FromEntry(_ entry: [String: Any]) throws -> [Float] {
        guard let b64 = entry["f32b64"] as? String,
              let shape = entry["shape"] as? [Int],
              let raw = Data(base64Encoded: b64)
        else {
            Issue.record("fixture entry without f32b64/shape")
            throw FixtureFailure()
        }
        let count = shape.reduce(1, *)
        guard raw.count == count * 4 else {
            Issue.record("fixture entry: \(raw.count) bytes for shape \(shape)")
            throw FixtureFailure()
        }
        return raw.withUnsafeBytes { buf in
            (0..<count).map {
                buf.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)
            }
        }
    }

    /// Deterministic 64-bit PRNG (splitmix64) for the random-row tests.
    private struct SplitMix {
        private var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state = state &+ 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func row(limits: [UInt64], heads: Int) -> [UInt64] {
            (0..<heads).map { next() % limits[$0] }
        }
    }

    private static func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            Issue.record("no Metal device")
            throw FixtureFailure()
        }
        return device
    }

    private static func fp16Values(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let values = buffer.contents()
            .bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(values[$0]) }
    }

    /// A synthetic `ngram/` folder with the pinned layout constants and
    /// `fileSizes` per head (missing heads: `nil`).
    private static func makeSyntheticFolder(recordBytesOverride: Int? = nil,
                                            fileSizes: [UInt64?]) throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("S19-synthetic-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: folder, withIntermediateDirectories: true)
        var heads = [Qwen4NgramLayout.Head]()
        for head in 0..<16 {
            heads.append(Qwen4NgramLayout.Head(
                file: String(format: "head_%02d.bin", head),
                rows: Qwen4NgramHasher.primes[head]))
            if let size = fileSizes[head] {
                try Data(count: Int(size)).write(
                    to: folder.appendingPathComponent(heads[head].file))
            }
        }
        let layout = Qwen4NgramLayout(
            recordBytes: recordBytesOverride ?? Qwen4NgramRecord.recordBytes,
            rowDim: Qwen4NgramRecord.rowDim,
            groupSize: 64,
            eosToken: Qwen4NgramHasher.eosToken,
            multipliers: Qwen4NgramHasher.multipliers,
            heads: heads)
        let data = try JSONEncoder().encode(layout)
        try data.write(to: folder.appendingPathComponent("layout.json"))
        return folder
    }

    // MARK: - Opening the installed model

    @Test(.enabled(if: Qwen4TestResources.hasModel))
    func opensTheInstalledTable() throws {
        let store = try Qwen4NgramStore(ngramDirectory: try Self.storeURL())
        #expect(store.layout.recordBytes == 72)
        #expect(store.rowLimits == Qwen4NgramHasher.primes)
        for (head, limit) in store.rowLimits.enumerated() {
            let stats = try FileManager.default.attributesOfItem(
                atPath: store.path(head: head))
            let size = (stats[.size] as? UInt64) ?? 0
            #expect(size == limit * 72, "head \(head) size")
        }
    }

    // MARK: - Golden records (C7/C8)

    @Test(.enabled(if: Qwen4TestResources.hasModel))
    func goldenRecordsAreIdentical() throws {
        let store = try Qwen4NgramStore(ngramDirectory: try Self.storeURL())
        let url = Qwen4TestResources.fixtures
            .appendingPathComponent("checkpoint/ngram_rows.json")
        let entries = try JSONSerialization.jsonObject(
            with: Data(contentsOf: url)) as? [[String: Any]]
        guard let entries, entries.count == 64 else {
            Issue.record("ngram_rows.json: expected 64 entries")
            return
        }
        for entry in entries {
            guard let head = entry["head"] as? Int,
                  let row = entry["row"] as? Int,
                  let hex = entry["record_hex"] as? String
            else {
                Issue.record("ngram_rows.json entry without head/row/record_hex")
                return
            }
            let record = try store.readRecord(head: head, row: UInt64(row))
            #expect(record == Self.bytesFromHex(hex),
                    "head \(head) row \(row): record bytes must be identical")
        }
    }

    // MARK: - p0 rows produce the golden e

    @Test(.enabled(if: Qwen4TestResources.hasModel))
    func p0RowsReproduceTheGoldenE() throws {
        let store = try Qwen4NgramStore(ngramDirectory: try Self.storeURL())
        let url = Qwen4TestResources.fixtures
            .appendingPathComponent("model/layer1_ple.json")
        guard let dict = try JSONSerialization.jsonObject(
                with: Data(contentsOf: url)) as? [String: Any],
              let rowsJSON = dict["rows"] as? [[Int]],
              let eEntry = dict["e"] as? [String: Any],
              let hex = dict["ngram_records_hex"] as? [[String]]
        else {
            Issue.record("layer1_ple.json: missing rows/e/ngram_records_hex")
            return
        }
        let rows: [[UInt64]] = rowsJSON.map { $0.map { UInt64($0) } }
        let flatE = try Self.f32FromEntry(eEntry)
        #expect(flatE.count == rows.count * 2048)

        let device = try Self.makeDevice()
        let buffer = device.makeBuffer(
            length: rows.count * 2048 * MemoryLayout<Float16>.size,
            options: .storageModeShared)
        try store.fetch(rows: rows, into: buffer!)
        let output = Self.fp16Values(buffer!, count: rows.count * 2048)

        var worstGolden: Float = 0
        var worstReference: Float = 0
        for (t, tokenRows) in rows.enumerated() {
            // The fetched records are the golden ones, byte-identical.
            for (h, row) in tokenRows.enumerated() {
                let record = try store.readRecord(head: h, row: row)
                #expect(record == Self.bytesFromHex(hex[t][h]),
                        "token \(t) head \(h): record must be identical")
            }
            // FP32 reference decode (S16) of the same rows.
            var reference = [Float]()
            reference.reserveCapacity(2048)
            for (h, row) in tokenRows.enumerated() {
                let record = try store.readRecord(head: h, row: row)
                reference.append(contentsOf: try Qwen4NgramRecord.decode(record))
            }
            for (i, value) in output[t * 2048..<(t + 1) * 2048].enumerated() {
                let golden = flatE[t * 2048 + i]
                worstGolden = max(worstGolden, abs(value - golden))
                // FP16 storage of the FP32 reference decode: C8's 1e-6
                // applies to the FP32 decode; FP16 rounding adds at most
                // half an FP16 ulp, so 1e-3 relative covers it.
                let ref = reference[i]
                let scale = max(abs(ref), 1e-6)
                worstReference = max(worstReference, abs(value - ref) / scale)
            }
        }
        // Card bound 1e-3 unreachable on the raw value: the golden e is
        // bf16 (S16 report). Half-ulp bf16 bound, as S16 measures.
        #expect(worstGolden <= 5e-3,
                "FP16 fetch vs bf16 golden: \(worstGolden)")
        #expect(worstReference <= 1e-3,
                "FP16 fetch vs FP32 reference decode: \(worstReference)")
        print("S19-MEASURE p0 fetch: max |FP16 − golden e| = \(worstGolden) (bf16 golden; card 1e-3 unreachable raw, see S16); max relative |FP16 − FP32 ref| = \(worstReference)")
    }

    // MARK: - Bad input

    @Test(.enabled(if: Qwen4TestResources.hasModel))
    func fetchRejectsBadInput() throws {
        let store = try Qwen4NgramStore(ngramDirectory: try Self.storeURL())
        let device = try Self.makeDevice()

        #expect(throws: Qwen4NgramStoreError.self) {
            _ = try store.fetch(rows: [[0]], into: device.makeBuffer(length: 4096)!)
        }
        #expect(throws: Qwen4NgramStoreError.self) {
            let outOfRange = (0..<16).map { head in
                head == 0 ? store.rowLimits[0] : 0
            }
            _ = try store.fetch(
                rows: [outOfRange],
                into: device.makeBuffer(length: 4096)!)
        }
        #expect(throws: Qwen4NgramStoreError.self) {
            _ = try store.fetch(
                rows: [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
                into: device.makeBuffer(length: 1024)!)
        }
    }

    // MARK: - Timing (report values)

    @Test(.enabled(if: Qwen4TestResources.hasModel))
    func timingSingleAndBlockFetches() throws {
        let store = try Qwen4NgramStore(ngramDirectory: try Self.storeURL())
        let device = try Self.makeDevice()
        let single = device.makeBuffer(length: 2048 * 2, options: .storageModeShared)!
        let block = device.makeBuffer(
            length: 2048 * 2048 * 2, options: .storageModeShared)!

        var rng = SplitMix(seed: 2026_12_11)
        store.resetIOCounters()

        // 1.000 random tokens, one fetch each (per-head fan-out).
        var singleStarted = Date()
        for _ in 0..<1_000 {
            let rows = [rng.row(limits: store.rowLimits, heads: 16)]
            try store.fetch(rows: rows, into: single)
        }
        let singleSeconds = Date().timeIntervalSince(singleStarted)

        // One block of 2.048 random tokens (per-pair fan-out).
        var blockRows = [[UInt64]]()
        blockRows.reserveCapacity(2_048)
        for _ in 0..<2_048 {
            blockRows.append(rng.row(limits: store.rowLimits, heads: 16))
        }
        var blockStarted = Date()
        try store.fetch(rows: blockRows, into: block)
        let blockSeconds = Date().timeIntervalSince(blockStarted)

        let counters = store.ioCounters
        #expect(counters.reads == 1_000 * 16 + 2_048 * 16)
        #expect(counters.bytes == counters.reads * 72)
        #expect(counters.nanoseconds > 0)

        print(String(format: "S19-MEASURE timing: 1.000 single-token fetches: %.3f ms/token (%.3f s total); 2.048-token block: %.3f ms total, %.4f ms/token",
                     singleSeconds * 1_000, singleSeconds,
                     blockSeconds * 1_000, blockSeconds * 1_000 / 2_048))
        print("S19-MEASURE counters: reads=\(counters.reads) bytes=\(counters.bytes) fetchNanos=\(counters.nanoseconds)")
    }

    // MARK: - Synthetic folders (no model)

    @Test func truncatedHeadFileFailsClearly() throws {
        let folder = try Self.makeSyntheticFolder(
            fileSizes: Array(repeating: UInt64(144), count: 16))
        do {
            _ = try Qwen4NgramStore(ngramDirectory: folder)
            Issue.record("a truncated head file must fail")
        } catch let error as Qwen4NgramStoreError {
            guard case .headSizeMismatch(let head, _, let expected, let actual) = error
            else {
                Issue.record("unexpected error: \(error)")
                return
            }
            #expect(head == 0)
            #expect(expected == 10_000_019 * 72)
            #expect(actual == 144)
            #expect(error.description.contains("truncated"))
        }
    }

    @Test func missingHeadFileFailsClearly() throws {
        let folder = try Self.makeSyntheticFolder(
            fileSizes: Array(repeating: nil, count: 16))
        do {
            _ = try Qwen4NgramStore(ngramDirectory: folder)
            Issue.record("a missing head file must fail")
        } catch let error as Qwen4NgramStoreError {
            guard case .headOpenFailed(let head, _, _) = error else {
                Issue.record("unexpected error: \(error)")
                return
            }
            #expect(head == 0)
        }
    }

    @Test func layoutConstantsAreEnforced() throws {
        let folder = try Self.makeSyntheticFolder(
            recordBytesOverride: 71,
            fileSizes: Array(repeating: nil, count: 16))
        do {
            _ = try Qwen4NgramStore(ngramDirectory: folder)
            Issue.record("a wrong recordBytes must fail")
        } catch let error as Qwen4NgramStoreError {
            guard case .layoutMismatch = error else {
                Issue.record("unexpected error: \(error)")
                return
            }
        }
    }
}