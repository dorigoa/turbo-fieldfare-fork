import Darwin
import Foundation
import Metal

/// `ngram/layout.json` of a Qwen4 `.gturbo` (C5, D8): the D8 record
/// constants, the 3.5 hash constants and the row count of every head table.
///
/// The same shape the repack writes (`Qwen4NgramLayoutV1`); the runtime
/// keeps its own decoder because the repack type lives in another target.
public struct Qwen4NgramLayout: Codable, Equatable, Sendable {
    public struct Head: Codable, Equatable, Sendable {
        public let file: String
        public let rows: UInt64
    }

    public let recordBytes: Int
    public let rowDim: Int
    public let groupSize: Int
    public let eosToken: Int
    public let multipliers: [UInt64]
    public let heads: [Head]
}

/// Failures of the Qwen4 n-gram store (D8, S19): every case carries the
/// head, path, or bound that failed, so a missing or truncated table reads
/// as a clear message instead of a raw errno.
public enum Qwen4NgramStoreError: Error, CustomStringConvertible {
    case directoryNotFound(String)
    case layoutUnreadable(path: String, detail: String)
    case layoutMismatch(detail: String)
    case headOpenFailed(head: Int, path: String, errno: Int32)
    case headNotRegularFile(head: Int, path: String)
    case headSizeMismatch(head: Int, path: String, expected: UInt64, actual: UInt64)
    case readAheadDisableFailed(head: Int, path: String, errno: Int32)
    case tokenRowMismatch(token: Int, count: Int, expected: Int)
    case rowOutOfRange(head: Int, row: UInt64, limit: UInt64)
    case fetchBufferTooSmall(expectedBytes: Int, actualBytes: Int)
    case preadFailed(head: Int, row: UInt64, errno: Int32)
    case shortRead(head: Int, row: UInt64, filled: Int)
    case fetchScratchAllocFailed(bytes: Int, errno: Int32)

    public var description: String {
        switch self {
        case .directoryNotFound(let path):
            return "n-gram directory not found: \(path)"
        case .layoutUnreadable(let path, let detail):
            return "ngram/layout.json unreadable at \(path): \(detail)"
        case .layoutMismatch(let detail):
            return "ngram/layout.json does not match the pinned Qwen4 constants: \(detail)"
        case .headOpenFailed(let head, let path, let error):
            return "n-gram head \(head) cannot be opened at \(path): errno \(error)"
        case .headNotRegularFile(let head, let path):
            return "n-gram head \(head) at \(path) is not a regular file"
        case .headSizeMismatch(let head, let path, let expected, let actual):
            let state = actual < expected ? "truncated" : "too large"
            return "n-gram head \(head) at \(path) is \(state): expected \(expected) bytes (rows × 72), got \(actual)"
        case .readAheadDisableFailed(let head, let path, let error):
            return "n-gram head \(head) at \(path): F_RDAHEAD disable failed, errno \(error)"
        case .tokenRowMismatch(let token, let count, let expected):
            return "n-gram fetch token \(token) has \(count) rows, expected one per head (\(expected))"
        case .rowOutOfRange(let head, let row, let limit):
            return "n-gram row \(row) of head \(head) is out of range (limit \(limit))"
        case .fetchBufferTooSmall(let expectedBytes, let actualBytes):
            return "n-gram fetch buffer holds \(actualBytes) bytes, expected at least \(expectedBytes) (tokens × 2048 FP16)"
        case .preadFailed(let head, let row, let error):
            return "pread of n-gram head \(head) row \(row) failed: errno \(error)"
        case .shortRead(let head, let row, let filled):
            return "pread of n-gram head \(head) row \(row) returned \(filled) of 72 bytes (end of file?)"
        case .fetchScratchAllocFailed(let bytes, let error):
            return "posix_memalign of \(bytes) n-gram scratch bytes failed: errno \(error)"
        }
    }
}

/// Collects the first error thrown by a `fetch` pread task.
private final class FetchErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: (any Error)?

    func record(_ error: any Error) {
        lock.lock()
        if stored == nil { stored = error }
        lock.unlock()
    }

    var firstError: (any Error)? {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }
}

/// Read, byte, and time counters of a `Qwen4NgramStore` (D8: "Tempo e
/// conteggio delle letture nei contatori di I/O"). Same shape the expert
/// streamer reports (`ExpertIOAdviceResult`: calls/bytes/nanos); the runner
/// aggregates them into its own I/O totals (`totalIoNanos` and friends) the
/// way it does for routed-expert reads.
public struct Qwen4NgramIOCounters: Sendable, Equatable {
    /// Number of 72-byte records read.
    public private(set) var reads: UInt64 = 0
    /// Bytes read from the tables (always `reads × 72`).
    public private(set) var bytes: UInt64 = 0
    /// Wall nanoseconds spent inside `fetch`, pread and dequantize included.
    public private(set) var nanoseconds: UInt64 = 0

    mutating func record(reads: UInt64, bytes: UInt64, nanoseconds: UInt64) {
        self.reads &+= reads
        self.bytes &+= bytes
        self.nanoseconds &+= nanoseconds
    }
}

/// Reads the Qwen4 n-gram tables from the `.gturbo` `ngram/` directory
/// (D8, C5, S19): sixteen `head_HH.bin` files of 72-byte records, row `r`
/// of head `h` at offset `r · 72`.
///
/// Opening is fail-closed: `layout.json` must match the pinned 3.5/D8
/// constants (record size, row dimension, group size, eos token,
/// multipliers, head names, and the sixteen prime row counts) and
/// `Qwen4Config`, every head file must exist with exactly `rows × 72`
/// bytes, and read-ahead is disabled on every descriptor (`F_RDAHEAD`,
/// 0): the runtime reads single 72-byte rows and macOS speculation only
/// burns I/O bandwidth (U8: no store of its own beyond the OS page cache).
public final class Qwen4NgramStore: @unchecked Sendable {

    /// The parsed `ngram/layout.json` the store was opened with.
    public let layout: Qwen4NgramLayout

    /// Row limit per head: `layout.heads[h].rows`, equal to the 3.5 prime
    /// `P_h` after validation.
    public let rowLimits: [UInt64]

    private let fds: [Int32]
    private let paths: [String]

    /// Serializes `fetch` calls (the scratch buffers are store-owned) and
    /// guards them; the pread fan-out inside one fetch still runs in
    /// parallel over disjoint scratch ranges.
    private let fetchLock = NSLock()
    private var recordScratch: UnsafeMutableRawPointer?
    private var recordScratchBytes = 0
    private var valueScratch: UnsafeMutableRawPointer?
    private var valueScratchCount = 0

    /// Guards the I/O counters.
    private let lock = NSLock()
    private var counters = Qwen4NgramIOCounters()

    /// Opens and validates the sixteen head tables under `ngramDirectory`
    /// (the `ngram/` folder of a `.gturbo`). Throws
    /// `Qwen4NgramStoreError` with a head- and path-carrying message for
    /// anything missing, truncated, or inconsistent with the pinned
    /// constants and `config`.
    public init(ngramDirectory: URL,
                config: Qwen4Config = .qwen4_35B_A3B) throws {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(
                atPath: ngramDirectory.path, isDirectory: &isDirectory),
            isDirectory.boolValue else {
            throw Qwen4NgramStoreError.directoryNotFound(ngramDirectory.path)
        }

        let layoutURL = ngramDirectory.appendingPathComponent("layout.json")
        let layoutData: Data
        do {
            layoutData = try Data(contentsOf: layoutURL)
        } catch {
            throw Qwen4NgramStoreError.layoutUnreadable(
                path: layoutURL.path, detail: String(describing: error))
        }
        let parsed: Qwen4NgramLayout
        do {
            parsed = try JSONDecoder().decode(Qwen4NgramLayout.self, from: layoutData)
        } catch {
            throw Qwen4NgramStoreError.layoutUnreadable(
                path: layoutURL.path, detail: String(describing: error))
        }
        try Self.validate(parsed, config: config)

        self.layout = parsed
        self.rowLimits = parsed.heads.map { $0.rows }

        var opened: [Int32] = []
        opened.reserveCapacity(parsed.heads.count)
        var closeOnFailure = true
        defer { if closeOnFailure { opened.forEach { _ = close($0) } } }
        for (head, entry) in parsed.heads.enumerated() {
            let path = ngramDirectory.appendingPathComponent(entry.file).path
            let fd = open(path, O_RDONLY | O_CLOEXEC)
            guard fd >= 0 else {
                throw Qwen4NgramStoreError.headOpenFailed(
                    head: head, path: path, errno: errno)
            }
            opened.append(fd)
            var stats = stat()
            guard fstat(fd, &stats) == 0 else {
                throw Qwen4NgramStoreError.headOpenFailed(
                    head: head, path: path, errno: errno == 0 ? EINVAL : errno)
            }
            guard (stats.st_mode & S_IFMT) == S_IFREG else {
                throw Qwen4NgramStoreError.headNotRegularFile(head: head, path: path)
            }
            let expected = entry.rows * UInt64(Qwen4NgramRecord.recordBytes)
            guard UInt64(max(stats.st_size, 0)) == expected else {
                throw Qwen4NgramStoreError.headSizeMismatch(
                    head: head, path: path, expected: expected,
                    actual: UInt64(max(stats.st_size, 0)))
            }
            // Single-row 72 B reads: no read-ahead speculation.
            guard fcntl(fd, F_RDAHEAD, 0) == 0 else {
                throw Qwen4NgramStoreError.readAheadDisableFailed(
                    head: head, path: path, errno: errno)
            }
        }
        self.fds = opened
        self.paths = parsed.heads.map {
            ngramDirectory.appendingPathComponent($0.file).path
        }
        closeOnFailure = false
    }

    deinit {
        fds.forEach { _ = close($0) }
        free(recordScratch)
        free(valueScratch)
    }

    /// The path head `h` was opened from (diagnostics).
    public func path(head: Int) -> String {
        paths[head]
    }

    /// Cumulative read, byte, and time counters (D8); see
    /// `Qwen4NgramIOCounters`.
    public var ioCounters: Qwen4NgramIOCounters {
        lock.lock()
        defer { lock.unlock() }
        return counters
    }

    /// Resets the counters (a new generation, e.g. a new run).
    public func resetIOCounters() {
        lock.lock()
        defer { lock.unlock() }
        counters = Qwen4NgramIOCounters()
    }

    // MARK: - Reading (D8, S19 step 2)

    /// One 72-byte record: the packed bytes of row `row` of head `head`
    /// exactly as stored (D8: row `r` at offset `r · 72`). Sequential; the
    /// bulk path is `fetch(rows:into:)`.
    public func readRecord(head: Int, row: UInt64) throws -> [UInt8] {
        try validateRow(head: head, row: row)
        var record = [UInt8](repeating: 0, count: Qwen4NgramRecord.recordBytes)
        try record.withUnsafeMutableBufferPointer { buffer in
            try self.readRecord(head: head,
                                row: row,
                                into: buffer.baseAddress!,
                                count: buffer.count)
        }
        return record
    }

    /// Reads `T` tokens × 16 heads of n-gram rows, dequantizes them
    /// (S16 `Qwen4NgramRecord`), and writes the FP16 `e` rows of 3.5 "PLE"
    /// — `concat_h dequant(T_h)[r_h]`, 2048 FP16 per token, head `h` at
    /// `[h · 128, (h + 1) · 128)` — into `buffer` (`[T][2048]`, shared
    /// storage).
    ///
    /// `rows[t][h]` is the row of head `h` for token `t`, already hashed on
    /// the CPU (D8). The 72-byte `pread`s run in parallel: one task per head
    /// for small `T`, one task per (token, head) pair once `T` is large
    /// (`parallelPairThreshold` tokens). No cache of its own (U8): every
    /// call reads the tables; reads, bytes, and time land in `ioCounters`.
    public func fetch(rows: [[UInt64]], into buffer: MTLBuffer) throws {
        let tokenCount = rows.count
        let headCount = Qwen4NgramHasher.headCount
        for (token, tokenRows) in rows.enumerated() {
            guard tokenRows.count == headCount else {
                throw Qwen4NgramStoreError.tokenRowMismatch(
                    token: token, count: tokenRows.count, expected: headCount)
            }
            for (head, row) in tokenRows.enumerated() {
                try validateRow(head: head, row: row)
            }
        }
        guard tokenCount > 0 else { return }

        let recordBytes = Qwen4NgramRecord.recordBytes
        let rowDim = Qwen4NgramRecord.rowDim
        let rowBytesPerToken = headCount * rowDim * MemoryLayout<Float16>.size
        let expectedBytes = tokenCount * rowBytesPerToken
        guard buffer.length >= expectedBytes else {
            throw Qwen4NgramStoreError.fetchBufferTooSmall(
                expectedBytes: expectedBytes, actualBytes: buffer.length)
        }

        // Scratch: packed records then FP32 values, store-owned and grown
        // under `fetchLock`, so one fetch at a time owns them.
        fetchLock.lock()
        defer { fetchLock.unlock() }
        let neededRecordBytes = tokenCount * headCount * recordBytes
        let neededValueCount = tokenCount * headCount * rowDim
        if recordScratchBytes < neededRecordBytes {
            free(recordScratch)
            var raw: UnsafeMutableRawPointer?
            let result = posix_memalign(&raw, 64, neededRecordBytes)
            guard result == 0, let raw else {
                throw Qwen4NgramStoreError.fetchScratchAllocFailed(
                    bytes: neededRecordBytes, errno: result)
            }
            recordScratch = raw
            recordScratchBytes = neededRecordBytes
        }
        if valueScratchCount < neededValueCount {
            free(valueScratch)
            var raw: UnsafeMutableRawPointer?
            let result = posix_memalign(&raw, 64,
                                        neededValueCount * MemoryLayout<Float>.size)
            guard result == 0, let raw else {
                throw Qwen4NgramStoreError.fetchScratchAllocFailed(
                    bytes: neededValueCount * MemoryLayout<Float>.size,
                    errno: result)
            }
            valueScratch = raw
            valueScratchCount = neededValueCount
        }
        nonisolated(unsafe) let records = recordScratch!
            .assumingMemoryBound(to: UInt8.self)
        nonisolated(unsafe) let values = valueScratch!
            .assumingMemoryBound(to: Float.self)

        let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        // Parallel pread: per head when T is small, per (token, head) pair
        // when T is large enough that per-head tasks would serialize too
        // many 72 B reads each. Tasks write disjoint 72 B scratch ranges.
        let errorBox = FetchErrorBox()
        nonisolated(unsafe) let rowsCopy = rows
        if tokenCount >= Self.parallelPairThreshold {
            DispatchQueue.concurrentPerform(iterations: tokenCount * headCount) { pair in
                let token = pair / headCount
                let head = pair % headCount
                do {
                    try self.readRecord(head: head,
                                        row: rowsCopy[token][head],
                                        into: records + pair * recordBytes,
                                        count: recordBytes)
                } catch {
                    errorBox.record(error)
                }
            }
        } else {
            DispatchQueue.concurrentPerform(iterations: headCount) { head in
                for token in 0..<tokenCount {
                    let pair = token * headCount + head
                    do {
                        try self.readRecord(head: head,
                                            row: rowsCopy[token][head],
                                            into: records + pair * recordBytes,
                                            count: recordBytes)
                    } catch {
                        errorBox.record(error)
                    }
                }
            }
        }
        if let firstError = errorBox.firstError { throw firstError }

        // Dequantize the contiguous scratch (S16 reference decode) and
        // write FP16 in destination order: pair t · 16 + h is exactly
        // token t, head h of the [T][2048] layout.
        let valueBuffer = UnsafeMutableBufferPointer<Float>(
            start: values, count: neededValueCount)
        Qwen4NgramRecord.decode(
            records: UnsafeRawBufferPointer(start: records,
                                            count: neededRecordBytes),
            count: tokenCount * headCount,
            into: valueBuffer)
        let destination = buffer.contents()
            .assumingMemoryBound(to: UInt16.self)
        for pair in 0..<(tokenCount * headCount) {
            for j in 0..<rowDim {
                destination[pair * rowDim + j] =
                    Float16(values[pair * rowDim + j]).bitPattern
            }
        }

        let elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started
        let reads = UInt64(tokenCount) * UInt64(headCount)
        lock.lock()
        counters.record(reads: reads,
                        bytes: reads * UInt64(recordBytes),
                        nanoseconds: elapsed)
        lock.unlock()
    }

    /// Rows per fetch above which the pread fan-out switches from one task
    /// per head to one task per (token, head) pair (S19 step 2).
    static let parallelPairThreshold = 64

    private func validateRow(head: Int, row: UInt64) throws {
        guard head >= 0, head < rowLimits.count else {
            throw Qwen4NgramStoreError.rowOutOfRange(head: head, row: row, limit: 0)
        }
        guard row < rowLimits[head] else {
            throw Qwen4NgramStoreError.rowOutOfRange(
                head: head, row: row, limit: rowLimits[head])
        }
    }

    private func readRecord(head: Int,
                            row: UInt64,
                            into destination: UnsafeMutablePointer<UInt8>,
                            count: Int) throws {
        precondition(count == Qwen4NgramRecord.recordBytes)
        var filled = 0
        while filled < count {
            let readCount = pread(fds[head],
                                  destination.advanced(by: filled),
                                  count - filled,
                                  off_t(row) * off_t(Qwen4NgramRecord.recordBytes) + off_t(filled))
            if readCount < 0 {
                throw Qwen4NgramStoreError.preadFailed(
                    head: head, row: row, errno: errno)
            }
            if readCount == 0 {
                throw Qwen4NgramStoreError.shortRead(
                    head: head, row: row, filled: filled)
            }
            filled += readCount
        }
    }

    // MARK: - Validation against the pinned constants (3.5, D8, C5)

    private static func validate(_ layout: Qwen4NgramLayout,
                                 config: Qwen4Config) throws {
        func mismatch(_ detail: String) -> Qwen4NgramStoreError {
            .layoutMismatch(detail: detail)
        }
        guard layout.recordBytes == Qwen4NgramRecord.recordBytes else {
            throw mismatch("recordBytes is \(layout.recordBytes), expected \(Qwen4NgramRecord.recordBytes)")
        }
        guard layout.rowDim == Qwen4NgramRecord.rowDim else {
            throw mismatch("rowDim is \(layout.rowDim), expected \(Qwen4NgramRecord.rowDim)")
        }
        // C5 pins groupSize 64: two BF16 scale/bias groups per record.
        guard layout.groupSize == 64 else {
            throw mismatch("groupSize is \(layout.groupSize), expected 64")
        }
        guard layout.eosToken == Qwen4NgramHasher.eosToken else {
            throw mismatch("eosToken is \(layout.eosToken), expected \(Qwen4NgramHasher.eosToken)")
        }
        guard layout.multipliers == Qwen4NgramHasher.multipliers else {
            throw mismatch("multipliers do not match the pinned 3.5 values")
        }
        guard layout.heads.count == Qwen4NgramHasher.headCount else {
            throw mismatch("lists \(layout.heads.count) heads, expected \(Qwen4NgramHasher.headCount)")
        }
        guard config.ngramHeads == Qwen4NgramHasher.headCount,
              config.ngramSize == 3 else {
            throw mismatch("Qwen4Config (ngramHeads \(config.ngramHeads), ngramSize \(config.ngramSize)) disagrees with the 3-gram, 16-head recipe")
        }
        for (head, entry) in layout.heads.enumerated() {
            let expectedName = String(format: "head_%02d.bin", head)
            guard entry.file == expectedName else {
                throw mismatch("head \(head) is \(entry.file), expected \(expectedName)")
            }
            guard entry.rows == Qwen4NgramHasher.primes[head] else {
                throw mismatch("head \(head) has \(entry.rows) rows, expected the 3.5 prime \(Qwen4NgramHasher.primes[head])")
            }
        }
    }
}