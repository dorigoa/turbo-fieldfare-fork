import Darwin
import Foundation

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
        }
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
    }

    /// The path head `h` was opened from (diagnostics).
    public func path(head: Int) -> String {
        paths[head]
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