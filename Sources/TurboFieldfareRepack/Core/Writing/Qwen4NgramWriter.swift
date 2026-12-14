import Foundation
import Darwin

/// Qwen4 n-gram tables on SSD (migration S7, D8/C5): the repack packs the
/// sixteen `.ple.ple_embedding.ngram_embedding.<H>.` table triples into
/// `ngram/head_HH.bin` files of fixed 72-byte records plus
/// `ngram/layout.json`, with the same resume and verification discipline as
/// the rest of the install.
///
/// Record layout (D8): `[64 B packed weight (16 × U32) | 2 BF16 scales |
/// 2 BF16 biases]`; source row `r` of a head lives at `weight.start + r·64`,
/// `scales.start + r·4` and `biases.start + r·4` (Appendix A), and record `r`
/// lands at offset `r·72` of the head file.
///
/// Packing one head (S7 step 1): `scales` and `biases` are fetched whole
/// (~40 MB each for the pinned checkpoint) and held in memory, then `weight`
/// is fetched in row ranges (1.048.576 rows = 64 MiB by default) and each
/// range is interleaved into records and written in order. Every written
/// range is committed to a resume state file, so `--resume` restarts from the
/// first range whose destination bytes no longer match.

// MARK: - Record composition

/// The 72-byte D8 record, composed from its three source pieces.
enum Qwen4NgramRecord {
    static let recordBytes = 72
    static let weightBytes = 64
    static let scaleBytes = 4
    static let biasBytes = 4

    /// Appends `rows` records to `destination`, reading one contiguous row
    /// per source per record. The buffers must hold at least `rows` rows of
    /// each source.
    static func appendRecords(destination: UnsafeMutableRawBufferPointer,
                              rows: Int,
                              weight: UnsafeRawBufferPointer,
                              scales: UnsafeRawBufferPointer,
                              biases: UnsafeRawBufferPointer) throws {
        guard rows >= 0 else {
            throw RepackError.configurationInvalid(detail: "negative n-gram row count")
        }
        guard destination.count >= rows * recordBytes,
              weight.count >= rows * weightBytes,
              scales.count >= rows * scaleBytes,
              biases.count >= rows * biasBytes else {
            throw RepackError.configurationInvalid(
                detail: "n-gram record buffers are too small for \(rows) rows")
        }
        guard rows > 0 else { return }
        guard let destinationBase = destination.baseAddress,
              let weightBase = weight.baseAddress,
              let scalesBase = scales.baseAddress,
              let biasesBase = biases.baseAddress else {
            throw RepackError.configurationInvalid(
                detail: "n-gram record buffers have no base address")
        }
        for row in 0..<rows {
            let record = destinationBase.advanced(by: row * recordBytes)
            record.copyMemory(from: weightBase.advanced(by: row * weightBytes),
                              byteCount: weightBytes)
            record.advanced(by: weightBytes)
                .copyMemory(from: scalesBase.advanced(by: row * scaleBytes),
                            byteCount: scaleBytes)
            record.advanced(by: weightBytes + scaleBytes)
                .copyMemory(from: biasesBase.advanced(by: row * biasBytes),
                            byteCount: biasBytes)
        }
    }

    /// The canonical single-record composition: `weight ‖ scales ‖ biases`.
    static func compose(weight: [UInt8], scales: [UInt8], biases: [UInt8]) throws -> [UInt8] {
        guard weight.count == weightBytes,
              scales.count == scaleBytes,
              biases.count == biasBytes else {
            throw RepackError.configurationInvalid(
                detail: "n-gram record pieces must be \(weightBytes)/\(scaleBytes)/\(biasBytes) bytes")
        }
        var record = [UInt8](repeating: 0, count: recordBytes)
        try record.withUnsafeMutableBufferPointer { destination in
            try weight.withUnsafeBufferPointer { weightRows in
                try scales.withUnsafeBufferPointer { scaleRows in
                    try biases.withUnsafeBufferPointer { biasRows in
                        try appendRecords(destination: UnsafeMutableRawBufferPointer(destination),
                                          rows: 1,
                                          weight: UnsafeRawBufferPointer(weightRows),
                                          scales: UnsafeRawBufferPointer(scaleRows),
                                          biases: UnsafeRawBufferPointer(biasRows))
                    }
                }
            }
        }
        return record
    }

    /// Splits a record back into its three source pieces (the inverse of
    /// `compose`, used by the fixture tests and diagnostics).
    static func split(_ record: [UInt8]) throws -> (weight: [UInt8],
                                                    scales: [UInt8],
                                                    biases: [UInt8]) {
        guard record.count == recordBytes else {
            throw RepackError.configurationInvalid(
                detail: "n-gram record must be \(recordBytes) bytes, got \(record.count)")
        }
        return (Array(record[0..<weightBytes]),
                Array(record[weightBytes..<(weightBytes + scaleBytes)]),
                Array(record[(weightBytes + scaleBytes)..<recordBytes]))
    }
}

// MARK: - Constants (3.5 "Hash n-gram")

/// The hash and layout constants `ngram/layout.json` records (C5). S16
/// recomputes the multipliers; the install pins them here so a layout that
/// disagrees with 3.5 fails closed.
enum Qwen4NgramConstants {
    static let headCount = 16
    static let recordBytes = Qwen4NgramRecord.recordBytes
    static let rowDim = 128
    static let groupSize = 64
    static let eosToken = 248_044
    static let multipliers: [UInt64] = [23_703_573_157_769,
                                        20_109_073_645_365,
                                        8_052_911_324_071]
}

// MARK: - Plan

/// One head table: the three source tensors and the output file.
struct Qwen4NgramHeadPlan: Sendable {
    let head: Int
    /// `P_h`: the number of rows (hash table size) of this head.
    let rows: UInt64
    /// `head_HH.bin` (C5).
    let fileName: String
    let weight: SourceTensor     // [P_h, 16] U32
    let scales: SourceTensor     // [P_h, 2] BF16
    let biases: SourceTensor     // [P_h, 2] BF16

    var fileSize: UInt64 { rows * UInt64(Qwen4NgramConstants.recordBytes) }
    var relativePath: String { "\(Qwen4NgramPlan.directoryName)/\(fileName)" }
}

/// All sixteen head tables of a Qwen4 checkpoint (D8/C5).
struct Qwen4NgramPlan: Sendable {
    static let directoryName = "ngram"

    /// Sorted by head index, `head_00.bin` … `head_15.bin`.
    let heads: [Qwen4NgramHeadPlan]

    var totalBytes: UInt64 { heads.reduce(UInt64(0)) { $0 + $1.fileSize } }

    static func plan(shardHeaders: [Safetensors.Header],
                     numLayers: Int) throws -> Qwen4NgramPlan {
        var registry: [String: SourceTensor] = [:]
        for header in shardHeaders {
            for tensor in header.tensors { registry[tensor.name] = tensor }
        }

        var byHead: [Int: [String: SourceTensor]] = [:]
        for (name, tensor) in registry {
            if case .ngramTable(let head) =
                    Qwen4RepackMap.classify(name, numLayers: numLayers) {
                let component: String
                if name.hasSuffix(".weight") { component = "weight" }
                else if name.hasSuffix(".scales") { component = "scales" }
                else if name.hasSuffix(".biases") { component = "biases" }
                else {
                    throw RepackError.unknownTensorPrefix(name: name)
                }
                var components = byHead[head] ?? [:]
                guard components.updateValue(tensor, forKey: component) == nil else {
                    throw RepackError.configurationInvalid(
                        detail: "two n-gram \(component) tensors for head \(head)")
                }
                byHead[head] = components
            }
        }

        guard byHead.count == Qwen4NgramConstants.headCount,
              byHead.keys.sorted() == Array(0..<Qwen4NgramConstants.headCount) else {
            throw RepackError.configurationInvalid(
                detail: "expected \(Qwen4NgramConstants.headCount) n-gram heads, found \(byHead.count)")
        }

        var heads: [Qwen4NgramHeadPlan] = []
        heads.reserveCapacity(Qwen4NgramConstants.headCount)
        for head in 0..<Qwen4NgramConstants.headCount {
            guard let components = byHead[head],
                  let weight = components["weight"],
                  let scales = components["scales"],
                  let biases = components["biases"] else {
                throw RepackError.configurationInvalid(
                    detail: "n-gram head \(head) is missing weight, scales or biases")
            }
            heads.append(try headPlan(head: head, weight: weight,
                                      scales: scales, biases: biases))
        }
        return Qwen4NgramPlan(heads: heads)
    }

    private static func headPlan(head: Int,
                                 weight: SourceTensor,
                                 scales: SourceTensor,
                                 biases: SourceTensor) throws -> Qwen4NgramHeadPlan {
        // Fail closed on the 3.3 shapes: weight [P, 16] U32, companions
        // [P, 2] BF16, and every tensor the exact byte size of its rows.
        guard weight.dtype == .u32,
              weight.shape.count == 2,
              weight.shape[1] == 16 else {
            throw RepackError.shapeMismatch(
                name: weight.name, detail: "n-gram weight must be [P, 16] U32")
        }
        let rows = weight.shape[0]
        guard rows > 0, weight.sizeBytes == rows * 64 else {
            throw RepackError.shapeMismatch(
                name: weight.name, detail: "n-gram weight bytes must be rows × 64")
        }
        for companion in [scales, biases] {
            guard companion.dtype == .bf16,
                  companion.shape.count == 2,
                  companion.shape[0] == rows,
                  companion.shape[1] == 2,
                  companion.sizeBytes == rows * 4 else {
                throw RepackError.shapeMismatch(
                    name: companion.name, detail: "n-gram companion must be [P, 2] BF16")
            }
        }
        return Qwen4NgramHeadPlan(head: head,
                                  rows: rows,
                                  fileName: String(format: "head_%02d.bin", head),
                                  weight: weight,
                                  scales: scales,
                                  biases: biases)
    }
}

// MARK: - ngram/layout.json (C5)

struct Qwen4NgramLayoutHead: Codable, Equatable, Sendable {
    let file: String
    let rows: UInt64
}

/// `ngram/layout.json`: the D8 record constants, the 3.5 hash constants and
/// the row count of every head.
struct Qwen4NgramLayoutV1: Codable, Equatable, Sendable {
    let recordBytes: Int
    let rowDim: Int
    let groupSize: Int
    let eosToken: Int
    let multipliers: [UInt64]
    let heads: [Qwen4NgramLayoutHead]

    static func encode(plan: Qwen4NgramPlan) throws -> Data {
        let layout = Qwen4NgramLayoutV1(
            recordBytes: Qwen4NgramConstants.recordBytes,
            rowDim: Qwen4NgramConstants.rowDim,
            groupSize: Qwen4NgramConstants.groupSize,
            eosToken: Qwen4NgramConstants.eosToken,
            multipliers: Qwen4NgramConstants.multipliers,
            heads: plan.heads.map {
                Qwen4NgramLayoutHead(file: $0.fileName, rows: $0.rows)
            })
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(layout)
    }

    static func decode(_ data: Data) throws -> Qwen4NgramLayoutV1 {
        try JSONDecoder().decode(Qwen4NgramLayoutV1.self, from: data)
    }

    /// Fail-closed validation against the pinned 3.5/D8 constants: the
    /// verifier and the installer both run it before trusting the file.
    func validate() throws {
        guard recordBytes == Qwen4NgramConstants.recordBytes,
              rowDim == Qwen4NgramConstants.rowDim,
              groupSize == Qwen4NgramConstants.groupSize,
              eosToken == Qwen4NgramConstants.eosToken,
              multipliers == Qwen4NgramConstants.multipliers else {
            throw RepackError.configurationInvalid(
                detail: "ngram/layout.json constants do not match the pinned 3.5 values")
        }
        guard heads.count == Qwen4NgramConstants.headCount else {
            throw RepackError.configurationInvalid(
                detail: "ngram/layout.json lists \(heads.count) heads, expected \(Qwen4NgramConstants.headCount)")
        }
        for (index, head) in heads.enumerated() {
            let expectedName = String(format: "head_%02d.bin", index)
            guard head.file == expectedName, head.rows > 0 else {
                throw RepackError.configurationInvalid(
                    detail: "ngram/layout.json head \(index) is \(head.file) with \(head.rows) rows")
            }
        }
    }
}

// MARK: - Resume state

/// One committed weight range of a head: its index and the SHA-256 of the
/// destination bytes it wrote (re-read from the head file).
struct Qwen4NgramCompletedRange: Codable, Equatable, Sendable {
    let index: Int
    let digest: String
}

struct Qwen4NgramHeadProgress: Codable, Equatable, Sendable {
    let head: Int
    let rows: UInt64
    let rowsPerRange: UInt64
    var completed: [Qwen4NgramCompletedRange]
}

/// The n-gram resume state, kept inside the partial directory so a discarded
/// or mismatched partial takes the progress with it.
struct Qwen4NgramResumeState: Codable, Equatable, Sendable {
    static let schemaVersion = 1
    static let maximumBytes: UInt64 = 4 * 1024 * 1024

    var schema: Int
    var heads: [Qwen4NgramHeadProgress]

    init(schema: Int = Qwen4NgramResumeState.schemaVersion,
         heads: [Qwen4NgramHeadProgress] = []) {
        self.schema = schema
        self.heads = heads
    }

    static func load(from path: String) throws -> Qwen4NgramResumeState {
        let data = try Posix.readBoundedData(path, maximumBytes: maximumBytes)
        do {
            let state = try JSONDecoder().decode(Qwen4NgramResumeState.self, from: data)
            guard state.schema == schemaVersion else {
                throw RepackError.installStateCorrupt(
                    path: path, detail: "unexpected n-gram resume schema \(state.schema)")
            }
            return state
        } catch let error as RepackError {
            throw error
        } catch {
            throw RepackError.installStateCorrupt(path: path, detail: "\(error)")
        }
    }

    func write(to path: String, parentDirectory: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(self)
        guard data.count <= Qwen4NgramResumeState.maximumBytes else {
            throw RepackError.installStateCorrupt(
                path: path,
                detail: "n-gram resume state exceeds the "
                    + "\(Qwen4NgramResumeState.maximumBytes)-byte cap")
        }
        try Posix.atomicWrite(data, to: path, durableIn: parentDirectory)
    }

    func progress(for headPlan: Qwen4NgramHeadPlan,
                  rowsPerRange: UInt64) -> Qwen4NgramHeadProgress {
        if let existing = heads.first(where: { $0.head == headPlan.head }),
           existing.rows == headPlan.rows,
           existing.rowsPerRange == rowsPerRange {
            return existing
        }
        return Qwen4NgramHeadProgress(head: headPlan.head,
                                      rows: headPlan.rows,
                                      rowsPerRange: rowsPerRange,
                                      completed: [])
    }

    mutating func store(_ progress: Qwen4NgramHeadProgress) {
        if let index = heads.firstIndex(where: { $0.head == progress.head }) {
            heads[index] = progress
        } else {
            heads.append(progress)
        }
        heads.sort { $0.head < $1.head }
    }
}

// MARK: - Byte source

/// Fetches one byte range of a source shard into a fresh local file. The
/// production adapter streams from Hugging Face; the tests serve a synthetic
/// local shard.
protocol Qwen4NgramByteSource {
    func fetchRange(shardID: String,
                    offset: UInt64,
                    length: Int,
                    targetPath: String,
                    progress: @escaping @Sendable (UInt64) -> Void) async throws
}

/// Serves n-gram ranges from the pinned Hugging Face checkpoint with the same
/// retry, audit and range-request accounting as the payload copy.
struct Qwen4NgramHTTPByteSource: Qwen4NgramByteSource {
    let remote: HuggingFaceRemoteSource
    let files: [String: RemoteFileInfo]
    let audit: RepackAudit

    func fetchRange(shardID: String,
                    offset: UInt64,
                    length: Int,
                    targetPath: String,
                    progress: @escaping @Sendable (UInt64) -> Void) async throws {
        guard let info = files[shardID] else {
            throw RepackError.configurationInvalid(
                detail: "missing remote info for \(shardID)")
        }
        let temporary = try await remote.downloadRangeToTempFile(
            filename: shardID,
            info: info,
            offset: offset,
            length: length,
            targetPath: targetPath,
            progress: progress,
            audit: audit)
        audit.remoteRangeRequests += 1
        audit.remoteBytesDownloaded += temporary.byteCount
        audit.largestRemoteTransferBytes = max(
            audit.largestRemoteTransferBytes, Int(temporary.byteCount))
    }
}

// MARK: - Writer

struct Qwen4NgramWriterOptions: Sendable {
    /// Rows per weight range. The default 1.048.576 rows is 64 MiB of source
    /// weight per request (S7 step 1); tests shrink it.
    var rowsPerRange: UInt64 = 1_048_576
    /// Rows interleaved and written per pass: 2 MiB of weight and 2.25 MiB of
    /// records per tile.
    var tileRows: Int = 32_768
    /// Range scratch file inside the partial directory.
    var temporaryFileName: String = ".ngram-range.tmp"
    /// Resume state file inside `ngram/`; the install deletes it before the
    /// partial directory is promoted.
    var resumeFileName: String = ".resume.json"

    init() {}
}

/// Packs the Qwen4 n-gram tables (S7 step 1): whole `scales`/`biases` per
/// head, `weight` in row ranges, 72-byte records in order, every written
/// range committed to the resume state.
enum Qwen4NgramWriter {

    static func writeAll(plan: Qwen4NgramPlan,
                         source: Qwen4NgramByteSource,
                         partialDirectory: String,
                         options: Qwen4NgramWriterOptions = Qwen4NgramWriterOptions(),
                         audit: RepackAudit,
                         progress: @escaping @Sendable (UInt64) -> Void = { _ in }) async throws {
        guard options.rowsPerRange > 0, options.tileRows > 0 else {
            throw RepackError.configurationInvalid(
                detail: "n-gram writer needs positive rowsPerRange and tileRows")
        }
        let ngramDirectory = (partialDirectory as NSString)
            .appendingPathComponent(Qwen4NgramPlan.directoryName)
        try Posix.mkdirP(ngramDirectory)
        let resumePath = (ngramDirectory as NSString)
            .appendingPathComponent(options.resumeFileName)
        let temporaryPath = (partialDirectory as NSString)
            .appendingPathComponent(options.temporaryFileName)

        var state = (try? Qwen4NgramResumeState.load(from: resumePath))
            ?? Qwen4NgramResumeState()
        var writtenBytes: UInt64 = 0

        for head in plan.heads {
            try Task.checkCancellation()
            try await writeHead(head: head,
                                source: source,
                                ngramDirectory: ngramDirectory,
                                resumePath: resumePath,
                                temporaryPath: temporaryPath,
                                partialDirectory: partialDirectory,
                                state: &state,
                                writtenBytes: &writtenBytes,
                                options: options,
                                audit: audit,
                                progress: progress)
        }
    }

    private static func writeHead(head: Qwen4NgramHeadPlan,
                                  source: Qwen4NgramByteSource,
                                  ngramDirectory: String,
                                  resumePath: String,
                                  temporaryPath: String,
                                  partialDirectory: String,
                                  state: inout Qwen4NgramResumeState,
                                  writtenBytes: inout UInt64,
                                  options: Qwen4NgramWriterOptions,
                                  audit: RepackAudit,
                                  progress: @escaping @Sendable (UInt64) -> Void) async throws {
        let headPath = (ngramDirectory as NSString).appendingPathComponent(head.fileName)
        let descriptor = try ensureHeadFile(path: headPath, size: head.fileSize)
        defer {
            close(descriptor)
            try? FileManager.default.removeItem(atPath: temporaryPath)
        }

        // Resume: keep the leading committed ranges whose destination
        // bytes still match; anything after the first mismatch is redone.
        var headProgress = state.progress(for: head, rowsPerRange: options.rowsPerRange)
        headProgress.completed = try Self.validatedCompletedRanges(
            headProgress.completed,
            head: head,
            headPath: headPath,
            rowsPerRange: options.rowsPerRange)
        writtenBytes += UInt64(headProgress.completed.count)
            * options.rowsPerRange * UInt64(Qwen4NgramRecord.recordBytes)

        // Whole companions first: ~40 MB each for the pinned checkpoint,
        // held in memory while the weight ranges stream through tiles.
        let scales = try await fetchWholeTensor(head.scales, source: source,
                                                temporaryPath: temporaryPath)
        let biases = try await fetchWholeTensor(head.biases, source: source,
                                                temporaryPath: temporaryPath)

        let rangeCount = rangeCount(rows: head.rows, rowsPerRange: options.rowsPerRange)
        var index = headProgress.completed.count
        while UInt64(index) < rangeCount {
            try Task.checkCancellation()
            let firstRow = UInt64(index) * options.rowsPerRange
            let rowCount = min(options.rowsPerRange, head.rows - firstRow)
            try await fetchWeightRange(head: head,
                                       firstRow: firstRow,
                                       rowCount: rowCount,
                                       source: source,
                                       temporaryPath: temporaryPath)

            try writeRange(descriptor: descriptor,
                           headPath: headPath,
                           firstRow: firstRow,
                           rowCount: rowCount,
                           weightTemporaryPath: temporaryPath,
                           scales: scales,
                           biases: biases,
                           options: options,
                           audit: audit)

            let digest = try destinationDigest(head: head,
                                               rangeIndex: index,
                                               headPath: headPath,
                                               firstRow: firstRow,
                                               rowCount: rowCount)
            headProgress.completed.append(
                Qwen4NgramCompletedRange(index: index, digest: digest))
            state.store(headProgress)
            try state.write(to: resumePath, parentDirectory: partialDirectory)
            try? FileManager.default.removeItem(atPath: temporaryPath)
            index += 1
            writtenBytes += rowCount * UInt64(Qwen4NgramRecord.recordBytes)
            progress(writtenBytes)
        }
    }

    /// Removes the resume state once every head is written; the partial
    /// directory is promoted without it.
    static func removeResumeState(partialDirectory: String,
                                  options: Qwen4NgramWriterOptions = Qwen4NgramWriterOptions()) throws {
        let resumePath = ((partialDirectory as NSString)
            .appendingPathComponent(Qwen4NgramPlan.directoryName) as NSString)
            .appendingPathComponent(options.resumeFileName)
        try? FileManager.default.removeItem(atPath: resumePath)
    }

    // MARK: Range writing

    private static func writeRange(descriptor: Int32,
                                   headPath: String,
                                   firstRow: UInt64,
                                   rowCount: UInt64,
                                   weightTemporaryPath: String,
                                   scales: Data,
                                   biases: Data,
                                   options: Qwen4NgramWriterOptions,
                                   audit: RepackAudit) throws {
        let weightFD = try Posix.openReadNoFollow(weightTemporaryPath)
        defer { close(weightFD) }
        let tile = max(1, min(options.tileRows, Int(rowCount)))
        let weightTileBytes = tile * Qwen4NgramRecord.weightBytes
        let recordTileBytes = tile * Qwen4NgramRecord.recordBytes

        let weightBuffer = UnsafeMutableRawBufferPointer.allocate(byteCount: weightTileBytes,
                                                                  alignment: 16)
        defer { weightBuffer.deallocate() }
        let recordBuffer = UnsafeMutableRawBufferPointer.allocate(byteCount: recordTileBytes,
                                                                  alignment: 16)
        defer { recordBuffer.deallocate() }
        if recordTileBytes > audit.largestScratchBytes {
            audit.largestScratchBytes = recordTileBytes
        }

        var rowInRange = 0
        while rowInRange < Int(rowCount) {
            try Task.checkCancellation()
            let rows = min(tile, Int(rowCount) - rowInRange)
            try Posix.preadAll(fd: weightFD,
                               path: weightTemporaryPath,
                               buf: weightBuffer.baseAddress!,
                               count: rows * Qwen4NgramRecord.weightBytes,
                               offset: UInt64(rowInRange) * UInt64(Qwen4NgramRecord.weightBytes))
            try scales.withUnsafeBytes { (scalesRaw: UnsafeRawBufferPointer) in
                try biases.withUnsafeBytes { (biasesRaw: UnsafeRawBufferPointer) in
                    // The companions are whole-tensor buffers: their row for
                    // a global row is `firstRow + rowInRange`, not the
                    // in-range offset.
                    let globalRow = Int(firstRow) + rowInRange
                    let scaleStart = scalesRaw.baseAddress!
                        .advanced(by: globalRow * Qwen4NgramRecord.scaleBytes)
                    let biasStart = biasesRaw.baseAddress!
                        .advanced(by: globalRow * Qwen4NgramRecord.biasBytes)
                    try Qwen4NgramRecord.appendRecords(
                        destination: recordBuffer,
                        rows: rows,
                        weight: UnsafeRawBufferPointer(weightBuffer),
                        scales: UnsafeRawBufferPointer(start: scaleStart,
                                                       count: rows * Qwen4NgramRecord.scaleBytes),
                        biases: UnsafeRawBufferPointer(start: biasStart,
                                                       count: rows * Qwen4NgramRecord.biasBytes))
                }
            }
            let destinationOffset = (firstRow + UInt64(rowInRange))
                * UInt64(Qwen4NgramRecord.recordBytes)
            try Posix.pwriteAll(fd: descriptor,
                                path: headPath,
                                buf: recordBuffer.baseAddress!,
                                count: rows * Qwen4NgramRecord.recordBytes,
                                offset: destinationOffset)
            audit.recordTile(bytes: rows * Qwen4NgramRecord.recordBytes)
            audit.recordRead(bytes: rows * Qwen4NgramRecord.weightBytes)
            audit.recordWrite(bytes: rows * Qwen4NgramRecord.recordBytes)
            rowInRange += rows
        }
        try Posix.fsync(descriptor, path: headPath)
    }

    private static func fetchWholeTensor(_ tensor: SourceTensor,
                                         source: Qwen4NgramByteSource,
                                         temporaryPath: String) async throws -> Data {
        try? FileManager.default.removeItem(atPath: temporaryPath)
        try await source.fetchRange(shardID: tensor.shardPath,
                                    offset: tensor.absoluteOffset,
                                    length: Int(tensor.sizeBytes),
                                    targetPath: temporaryPath,
                                    progress: { _ in })
        defer { try? FileManager.default.removeItem(atPath: temporaryPath) }
        return try Posix.readBoundedData(temporaryPath,
                                         maximumBytes: tensor.sizeBytes)
    }

    private static func fetchWeightRange(head: Qwen4NgramHeadPlan,
                                         firstRow: UInt64,
                                         rowCount: UInt64,
                                         source: Qwen4NgramByteSource,
                                         temporaryPath: String) async throws {
        let length = Int(rowCount) * Qwen4NgramRecord.weightBytes
        let offset = head.weight.absoluteOffset
            + firstRow * UInt64(Qwen4NgramRecord.weightBytes)
        try? FileManager.default.removeItem(atPath: temporaryPath)
        try await source.fetchRange(shardID: head.weight.shardPath,
                                    offset: offset,
                                    length: length,
                                    targetPath: temporaryPath,
                                    progress: { _ in })
        let descriptor = try Posix.openRead(temporaryPath)
        let written = try Posix.fileSize(fd: descriptor, path: temporaryPath)
        close(descriptor)
        guard written == UInt64(length) else {
            throw RepackError.remoteBodyTruncated(
                path: temporaryPath, expected: UInt64(length), actual: written)
        }
    }

    // MARK: Resume validation

    /// Keeps the leading committed ranges whose recorded index is contiguous
    /// and whose destination bytes still hash to the recorded digest.
    static func validatedCompletedRanges(_ completed: [Qwen4NgramCompletedRange],
                                         head: Qwen4NgramHeadPlan,
                                         headPath: String,
                                         rowsPerRange: UInt64) throws -> [Qwen4NgramCompletedRange] {
        guard rowsPerRange > 0 else { return [] }
        guard (try? Posix.entryKind(headPath)) == .regular else { return [] }
        let descriptor = try Posix.openReadNoFollow(headPath)
        defer { close(descriptor) }
        guard (try Posix.fileSize(fd: descriptor, path: headPath)) == head.fileSize else {
            return []
        }
        var valid: [Qwen4NgramCompletedRange] = []
        for (position, range) in completed.enumerated() {
            guard range.index == position else { break }
            let firstRow = UInt64(range.index) * rowsPerRange
            guard firstRow < head.rows else { break }
            let rowCount = min(rowsPerRange, head.rows - firstRow)
            let digest = try rangeDigest(head: head,
                                         rangeIndex: range.index,
                                         path: headPath,
                                         fd: descriptor,
                                         firstRow: firstRow,
                                         rowCount: rowCount)
            guard digest == range.digest else { break }
            valid.append(range)
        }
        return valid
    }

    private static func destinationDigest(head: Qwen4NgramHeadPlan,
                                          rangeIndex: Int,
                                          headPath: String,
                                          firstRow: UInt64,
                                          rowCount: UInt64) throws -> String {
        let descriptor = try Posix.openReadNoFollow(headPath)
        defer { close(descriptor) }
        return try rangeDigest(head: head,
                               rangeIndex: rangeIndex,
                               path: headPath,
                               fd: descriptor,
                               firstRow: firstRow,
                               rowCount: rowCount)
    }

    private static func rangeDigest(head: Qwen4NgramHeadPlan,
                                    rangeIndex: Int,
                                    path: String,
                                    fd: Int32,
                                    firstRow: UInt64,
                                    rowCount: UInt64) throws -> String {
        var hasher = Sha256Stream()
        func append(_ value: UInt64) {
            var littleEndian = value.littleEndian
            withUnsafeBytes(of: &littleEndian) { hasher.update($0) }
        }
        func append(_ text: String) {
            let data = Data(text.utf8)
            append(UInt64(data.count))
            data.withUnsafeBytes { hasher.update($0) }
        }
        append("TurboFieldfare.Qwen4NgramRange.v1")
        append(UInt64(head.head))
        append(UInt64(rangeIndex))
        append(firstRow)
        append(rowCount)

        let tile = WriterCore.tileBytes
        let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: tile, alignment: 16)
        defer { buffer.deallocate() }
        var remaining = Int(rowCount) * Qwen4NgramRecord.recordBytes
        var offset = firstRow * UInt64(Qwen4NgramRecord.recordBytes)
        while remaining > 0 {
            let count = min(remaining, tile)
            try Posix.preadAll(fd: fd,
                               path: path,
                               buf: buffer.baseAddress!,
                               count: count,
                               offset: offset)
            hasher.update(UnsafeRawBufferPointer(start: buffer.baseAddress, count: count))
            remaining -= count
            offset += UInt64(count)
        }
        return hasher.finalizeHexString()
    }

    // MARK: Helpers

    static func rangeCount(rows: UInt64, rowsPerRange: UInt64) -> Int {
        guard rowsPerRange > 0, rows > 0 else { return 0 }
        return Int((rows + rowsPerRange - 1) / rowsPerRange)
    }

    private static func ensureHeadFile(path: String, size: UInt64) throws -> Int32 {
        switch try Posix.entryKind(path) {
        case .regular:
            let descriptor = try Posix.openExistingRW(path)
            if (try Posix.fileSize(fd: descriptor, path: path)) == size {
                return descriptor
            }
            close(descriptor)
            try FileManager.default.removeItem(atPath: path)
            return try createHeadFile(path: path, size: size)
        case .absent:
            return try createHeadFile(path: path, size: size)
        default:
            throw RepackError.installPathUnsafe(
                path: path, detail: "n-gram head file has the wrong entry type")
        }
    }

    private static func createHeadFile(path: String, size: UInt64) throws -> Int32 {
        let descriptor = try Posix.openCreateRW(path)
        do {
            try Posix.ftruncate(descriptor, path: path, size: size)
            try Posix.fsync(descriptor, path: path)
            return descriptor
        } catch {
            close(descriptor)
            throw error
        }
    }
}