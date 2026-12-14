import Foundation

/// Thread-safe per-pretoken BPE result cache. Encoding is pure, so the cache
/// only ever repeats work.
///
/// Entries are keyed by the pretoken's **exact UTF-8 bytes**, not by the
/// `String`: Swift `String` equality and hashing use Unicode canonical
/// equivalence, so a decomposed "café" (e + U+0301) and a precomposed one
/// (U+00E9) would collide on a `String` key and serve each other's result.
/// The byte-level pipeline distinguishes them, so the cache must too.
final class Qwen4BPECache: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [[UInt8]: [Int32]] = [:]
    /// Entries kept before the cache is dropped; 1 MB of text produces on the
    /// order of 100k distinct pretokens, which stays well inside memory.
    private static let capacity = 300_000

    func value(for word: String, compute: () throws -> [Int32]) throws -> [Int32] {
        let key = Array(word.utf8)
        lock.lock()
        if let hit = entries[key] {
            lock.unlock()
            return hit
        }
        lock.unlock()
        let computed = try compute()
        lock.lock()
        if entries.count >= Self.capacity {
            entries.removeAll(keepingCapacity: true)
        }
        entries[key] = computed
        lock.unlock()
        return computed
    }
}

extension Qwen4Tokenizer {
    // MARK: - Pre-tokenizer

    /// Split `text` into pre-tokenizer matches, in order. Gaps between
    /// matches carry no tokens (the pinned Split is `Isolated`, `invert =
    /// false`), exactly like the reference pipeline.
    func pretokens(_ text: String, using regex: NSRegularExpression) -> [String] {
        let ns = text as NSString
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: ns.length))
        return matches.map { ns.substring(with: $0.range) }
    }

    /// The pinned pre-tokenizer regex, compiled once per tokenizer use.
    func makePretokenizer() throws -> NSRegularExpression {
        do {
            return try NSRegularExpression(pattern: Self.nsRegularExpressionPattern)
        } catch {
            // Unreachable for the pinned pattern (verified at load); a
            // foreign pattern that ICU rejects fails closed here.
            throw Qwen4TokenizerError.unsupportedPipeline(
                actual: "pre-tokenizer regex does not compile: \(error.localizedDescription)")
        }
    }

    // MARK: - BPE

    /// Byte-level BPE of one pretoken: UTF-8 bytes -> GPT-2 symbols ->
    /// repeated lowest-rank merge -> vocabulary IDs.
    ///
    /// Merges apply by rank alone (`ignore_merges = true` in the pinned
    /// model): a merge result need not exist in `model.vocab`; only the
    /// final symbols are looked up, and a final symbol outside the
    /// vocabulary is an error rather than a silent `<unk>` (the model
    /// declares none).
    func bpeIDs(forPretoken word: String) throws -> [Int32] {
        try bpeCache.value(for: word) {
            var symbols = Qwen4ByteLevel.symbols(for: word).map { String($0) }
            if symbols.count > 1 {
                symbols = mergeSymbols(symbols)
            }
            var ids: [Int32] = []
            ids.reserveCapacity(symbols.count)
            for symbol in symbols {
                guard let id = vocab[symbol] else {
                    // Defensive: the pinned pipeline never produces one.
                    throw Qwen4TokenizerError.unknownSymbol(symbol)
                }
                ids.append(id)
            }
            return ids
        }
    }

    /// The tiktoken/HF merge loop: find the lowest-rank adjacent pair,
    /// merge every non-overlapping occurrence of that pair left to right,
    /// repeat until no pair merges. A merged pair becomes one symbol whose
    /// text is the concatenation of the two, which is what the merge ranks
    /// and the vocabulary are keyed by.
    func mergeSymbols(_ symbols: [String]) -> [String] {
        var current = symbols
        // Merge ranks are keyed "first second" (a space-joined pair); the
        // byte-level alphabet contains no literal space, so the join is exact.
        while current.count > 1 {
            var bestRank: Int?
            var index = 0
            while index < current.count - 1 {
                let key = current[index] + " " + current[index + 1]
                if let rank = mergeRanks[key], bestRank == nil || rank < bestRank! {
                    bestRank = rank
                }
                index += 1
            }
            guard let rank = bestRank else { break }
            var merged: [String] = []
            merged.reserveCapacity(current.count)
            index = 0
            while index < current.count {
                if index < current.count - 1,
                   let pairRank = mergeRanks[current[index] + " " + current[index + 1]],
                   pairRank == rank {
                    merged.append(current[index] + current[index + 1])
                    index += 2
                } else {
                    merged.append(current[index])
                    index += 1
                }
            }
            current = merged
        }
        return current
    }

    // MARK: - Encode

    /// Encode text as pure data: no control token is ever recognized, so
    /// control-token text inside user data stays text (3.6).
    public func encodeData(_ text: String) throws -> [Int32] {
        let regex = try makePretokenizer()
        var ids: [Int32] = []
        for word in pretokens(text, using: regex) {
            ids.append(contentsOf: try bpeIDs(forPretoken: word))
        }
        return ids
    }

    /// Encode a control segment: the exact texts of the control IDs
    /// 248044...248319 are recognized first (longest match at each
    /// position); everything else goes through the data path. Tokens never
    /// fuse across a control match, matching the reference's segment model.
    public func encodeControl(_ text: String) throws -> [Int32] {
        if text.isEmpty { return [] }
        let regex = try makePretokenizer()
        // Control texts grouped by length, longest first: the greedy scan
        // only probes lengths that can actually match.
        let lengths = Set(controlTextToID.keys.map(\.count)).sorted(by: >)
        let characters = Array(text)
        var ids: [Int32] = []
        var pending = ""
        pending.reserveCapacity(text.count)
        var index = 0
        while index < characters.count {
            var matched: (text: String, id: Int32)?
            for length in lengths where length <= characters.count - index {
                let candidate = String(characters[index..<(index + length)])
                if let id = controlTextToID[candidate] {
                    matched = (candidate, id)
                    break
                }
            }
            if let matched {
                if !pending.isEmpty {
                    ids.append(contentsOf: try encodeDataPieces(pending, using: regex))
                    pending = ""
                }
                ids.append(matched.id)
                index += matched.text.count
            } else {
                pending.append(characters[index])
                index += 1
            }
        }
        if !pending.isEmpty {
            ids.append(contentsOf: try encodeDataPieces(pending, using: regex))
        }
        return ids
    }

    /// Data-path encoding of an already-isolated piece, sharing the
    /// compiled regex of the enclosing `encodeControl` call.
    private func encodeDataPieces(_ piece: String, using regex: NSRegularExpression) throws -> [Int32] {
        var ids: [Int32] = []
        for word in pretokens(piece, using: regex) {
            ids.append(contentsOf: try bpeIDs(forPretoken: word))
        }
        return ids
    }

    // MARK: - Decode

    /// Decode token IDs to text: the tokens' bytes read as UTF-8, as a
    /// push-loop over ``Qwen4Detokenizer`` so batch and streaming decode
    /// agree by construction.
    public func decode(_ ids: [Int32], skipControlTokens: Bool = false) -> String {
        var detokenizer = Qwen4Detokenizer(tokenizer: self, skipControlTokens: skipControlTokens)
        var output = ""
        for id in ids {
            output += detokenizer.push(id)
        }
        output += detokenizer.flush()
        return output
    }

    /// The token string an ID stands for: `model.vocab` first, then the
    /// control/reserved names. Unknown IDs are an error.
    public func tokenString(_ id: Int32) throws -> String {
        if let text = idToControlText[id] { return text }
        guard let text = vocabByToken[id] else {
            throw Qwen4TokenizerError.unknownTokenID(id: Int(id))
        }
        return text
    }
}