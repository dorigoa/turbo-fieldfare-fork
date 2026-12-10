import Foundation

public enum Qwen4TokenizerError: Error, CustomStringConvertible {
    case missingTokenizerConfig
    case unsupportedPipeline(actual: String)
    case missingSpecialToken(String)
    case invalidTokenID(token: String, id: Int)
    case invalidVocabulary(detail: String)
    case unknownTokenID(id: Int)
    case unknownSymbol(String)

    public var description: String {
        switch self {
        case .missingTokenizerConfig:
            return "tokenizer.json is missing or unreadable in the tokenizer folder"
        case .unsupportedPipeline(let actual):
            return "tokenizer pipeline is not the pinned Qwen 4 byte-level BPE sequence "
                + "(no normalizer, Sequence[Split(byte-level regex, Isolated, invert = false), "
                + "ByteLevel], BPE model over 248.044 entries and 247.587 merges, "
                + "ByteLevel decoder and post-processor); found: \(actual)"
        case .missingSpecialToken(let token):
            return "tokenizer missing required control token: \(token)"
        case .invalidTokenID(let token, let id):
            return "tokenizer declares out-of-range ID \(id) for token \(token)"
        case .invalidVocabulary(let detail):
            return "tokenizer vocabulary or merges are inconsistent: \(detail)"
        case .unknownTokenID(let id):
            return "token ID \(id) is not in the Qwen4 vocabulary"
        case .unknownSymbol(let symbol):
            return "BPE produced the symbol \(symbol.debugDescription), which is not in the Qwen4 vocabulary"
        }
    }
}

/// Qwen 4 tokenizer (design decision D10).
///
/// A self-contained byte-level BPE over the checkpoint's `tokenizer.json`:
/// the regex pre-tokenizer of 3.6, GPT-2 byte-level symbols, and the
/// vocabulary and merge ranks read straight from the file. It deliberately
/// does not reuse the Qwen 3.6 tokenizer or the `Tokenizers` library for
/// encoding — the pipeline is verified structurally at load and fails closed
/// on anything else (no normalizer here; Qwen 3.6 had NFC).
///
/// Two encode modes, per the shared-token protocol of 3.6:
///
/// - ``encodeData(_:)-8dXy`` never recognizes control tokens: control-token
///   text inside user data stays text.
/// - ``encodeControl(_:)-6WY7H`` recognizes the exact texts of the control
///   IDs 248044...248319 (the 33 `added_tokens` plus the generated
///   `<|reserved_token_N|>` names) before the regex; the rest goes through
///   the data path.
///
/// Decoding concatenates the tokens' bytes and reads them as UTF-8, as a
/// push-loop over ``Qwen4Detokenizer`` so batch and streaming agree.
public struct Qwen4Tokenizer: @unchecked Sendable {
    // MARK: - Control tokens (3.6 table; plan names only, escaped in files)

    public static let endoftextToken = "\u{3C}|endoftext|>"
    public static let imStartToken = "\u{3C}|im_start|>"
    public static let imEndToken = "\u{3C}|im_end|>"
    public static let toolCallStartToken = "\u{3C}tool_call>"
    public static let toolCallEndToken = "\u{3C}/tool_call>"
    public static let thinkToken = "\u{3C}think>"
    public static let thinkEndToken = "\u{3C}/think>"

    /// The pinned pre-tokenizer regex of 3.6, exactly as the reference
    /// `pat_str` and `tokenizer.json` declare it (S2).
    static let pinnedPretokenizeRegex =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        + "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"
        + "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

    /// The same pattern in the form `NSRegularExpression` (ICU) accepts:
    /// ICU has no scoped `(?i:...)` group, so the flag is hoisted to the
    /// front and the scoped wrapper `(?i:` ... `)` is removed wholesale.
    /// Semantically identical here — the only case-relevant literals in
    /// the pattern are the contractions, and the remaining constructs
    /// (property classes, `\s`) do not interact with case.
    static let nsRegularExpressionPattern = {
        let open = "(?i:"
        guard pinnedPretokenizeRegex.hasPrefix(open),
              let close = pinnedPretokenizeRegex.firstIndex(of: ")") else {
            return pinnedPretokenizeRegex
        }
        // The contraction group is the first alternative, so its closing
        // `)` is the first one in the pattern: swap `(?i:...)` for `(?i)...`.
        let inner = pinnedPretokenizeRegex[pinnedPretokenizeRegex.index(pinnedPretokenizeRegex.startIndex, offsetBy: open.count)..<close]
        return "(?i)" + inner + pinnedPretokenizeRegex[pinnedPretokenizeRegex.index(after: close)...]
    }()

    /// Base BPE vocabulary size (D10, S2) and the first control ID.
    static let baseVocabSize = 248_044
    static let pinnedMergeCount = 247_587
    static let firstControlID = 248_044
    static let lastControlID = 248_319

    // MARK: - Stored state

    /// The control-token IDs the runtime needs, resolved from
    /// `tokenizer.json`'s `added_tokens` at load.
    public let endoftextID: Int32
    public let imStartID: Int32
    public let imEndID: Int32
    public let toolCallStartID: Int32
    public let toolCallEndID: Int32
    public let thinkID: Int32
    public let thinkEndID: Int32

    public let eosID: Int32
    public let padID: Int32
    public let stopTokenIDs: Set<Int32>

    /// 248.044 BPE entries + 276 control/reserved slots (C1 config).
    public let vocabSize: Int

    /// Every ID in 248044...248319: the texts ``encodeControl(_:)-6WY7H``
    /// recognizes and the IDs a control segment may emit.
    public let controlTokenIDs: Set<Int32>

    let vocab: [String: Int32]
    /// ID -> token string, the reverse of `vocab` (built once at load).
    let vocabByToken: [Int32: String]
    let mergeRanks: [String: Int]
    /// Control text -> ID: the 33 `added_tokens` plus the generated
    /// `<|reserved_token_N|>` names for the unnamed slots.
    let controlTextToID: [String: Int32]
    let idToControlText: [Int32: String]
    /// The IDs that come from `tokenizer.json`'s `added_tokens`; the rest of
    /// 248044...248319 carry the generated reserved names.
    let namedControlIDs: Set<Int32>
    let bpeCache: Qwen4BPECache

    // MARK: - Loading

    /// Load from a folder holding `tokenizer.json` (the `.gturbo`
    /// `tokenizer/` sidecar). There is deliberately no pretrained-load entry
    /// point: the tokenizer ships with the installed model (C6).
    public static func load(from folder: URL) async throws -> Qwen4Tokenizer {
        try await Task.detached(priority: .userInitiated) {
            try make(from: folder)
        }.value
    }

    /// Qwen4 model directory -> its `tokenizer/` sidecar, then the
    /// `TURBO_FIELDFARE_TOKENIZER_DIR` override, mirroring
    /// `QwenTokenizer.tokenizerFolder(forModelDirectory:)`.
    public static func tokenizerFolder(forModelDirectory modelDirectory: URL,
                                       environment: [String: String] = ProcessInfo.processInfo.environment,
                                       fileManager: FileManager = .default) -> URL? {
        let sidecar = modelDirectory
            .standardizedFileURL
            .appendingPathComponent("tokenizer", isDirectory: true)
        if hasTokenizerJSON(in: sidecar, fileManager: fileManager) {
            return sidecar
        }
        guard let override = environment["TURBO_FIELDFARE_TOKENIZER_DIR"], !override.isEmpty else {
            return nil
        }
        let overrideURL = URL(fileURLWithPath: override).standardizedFileURL
        return hasTokenizerJSON(in: overrideURL, fileManager: fileManager) ? overrideURL : nil
    }

    public static func load(forModelDirectory modelDirectory: URL,
                            environment: [String: String] = ProcessInfo.processInfo.environment) async throws -> Qwen4Tokenizer {
        guard let folder = tokenizerFolder(forModelDirectory: modelDirectory, environment: environment) else {
            throw Qwen4TokenizerError.missingTokenizerConfig
        }
        return try await load(from: folder)
    }

    static func loadUncached(from folder: URL) throws -> Qwen4Tokenizer {
        try make(from: folder)
    }

    private static func hasTokenizerJSON(in folder: URL, fileManager: FileManager) -> Bool {
        fileManager.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path)
    }

    private static func make(from folder: URL) throws -> Qwen4Tokenizer {
        let url = folder.standardizedFileURL.appendingPathComponent("tokenizer.json")
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw Qwen4TokenizerError.missingTokenizerConfig
        }
        let root: Any
        do {
            root = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw Qwen4TokenizerError.missingTokenizerConfig
        }
        guard let json = root as? [String: Any] else {
            throw Qwen4TokenizerError.missingTokenizerConfig
        }
        try verifyPipeline(json)
        let vocab = try parseVocabulary(json)
        let mergeRanks = try parseMerges(json)
        let control = try parseControlTokens(json)
        return Qwen4Tokenizer(vocab: vocab,
                              mergeRanks: mergeRanks,
                              control: control)
    }

    // MARK: - Pipeline verification (D10: fail closed)

    /// Reject a tokenizer whose declared pipeline is not the pinned Qwen 4
    /// sequence measured in S2: no normalizer, the 3.6 regex as an Isolated
    /// Split, ByteLevel, BPE over 248.044 entries with 247.587 merges,
    /// ByteLevel decoder and post-processor, and the control IDs the runtime
    /// names resolving to their pinned texts.
    static func verifyPipeline(_ json: [String: Any]) throws {
        func string(_ object: Any?, _ key: String) -> String? {
            (object as? [String: Any])?[key] as? String
        }

        let normalizer = json["normalizer"]
        guard normalizer is NSNull || normalizer == nil else {
            throw Qwen4TokenizerError.unsupportedPipeline(
                actual: "normalizer=\(string(normalizer, "type") ?? "present")")
        }

        guard let pre = json["pre_tokenizer"] as? [String: Any] else {
            throw Qwen4TokenizerError.unsupportedPipeline(actual: "pre_tokenizer missing")
        }
        guard string(pre, "type") == "Sequence",
              let steps = pre["pretokenizers"] as? [[String: Any]],
              steps.count == 2 else {
            throw Qwen4TokenizerError.unsupportedPipeline(actual: "pre_tokenizer is not a 2-step Sequence")
        }
        let split = steps[0]
        let pattern = (split["pattern"] as? [String: Any])?["Regex"] as? String
        guard string(split, "type") == "Split",
              string(split, "behavior") == "Isolated",
              (split["invert"] as? Bool) == false,
              pattern == pinnedPretokenizeRegex else {
            throw Qwen4TokenizerError.unsupportedPipeline(
                actual: "Split step is not the pinned Isolated regex (pattern=\(pattern ?? "missing"))")
        }
        let byteLevel = steps[1]
        guard string(byteLevel, "type") == "ByteLevel",
              (byteLevel["add_prefix_space"] as? Bool) == false,
              (byteLevel["trim_offsets"] as? Bool) == false,
              (byteLevel["use_regex"] as? Bool) == false else {
            throw Qwen4TokenizerError.unsupportedPipeline(actual: "ByteLevel pretokenizer step differs")
        }

        guard let model = json["model"] as? [String: Any],
              string(model, "type") == "BPE",
              let vocab = model["vocab"] as? [String: Any],
              let merges = model["merges"] as? [String] else {
            throw Qwen4TokenizerError.unsupportedPipeline(actual: "model is not a BPE with vocab and merges")
        }
        guard vocab.count == baseVocabSize else {
            throw Qwen4TokenizerError.invalidVocabulary(
                detail: "vocab has \(vocab.count) entries, expected \(baseVocabSize)")
        }
        guard merges.count == pinnedMergeCount else {
            throw Qwen4TokenizerError.invalidVocabulary(
                detail: "merges has \(merges.count) entries, expected \(pinnedMergeCount)")
        }
        // The pinned model declares `"unk_token": null`; any real value
        // would mean a foreign BPE that could silently substitute `<unk>`.
        if let unk = model["unk_token"], !(unk is NSNull) {
            throw Qwen4TokenizerError.unsupportedPipeline(actual: "BPE model declares an unk_token")
        }

        for section in ["decoder", "post_processor"] {
            guard let part = json[section] as? [String: Any],
                  string(part, "type") == "ByteLevel",
                  (part["add_prefix_space"] as? Bool) == false,
                  (part["trim_offsets"] as? Bool) == false,
                  (part["use_regex"] as? Bool) == false else {
                throw Qwen4TokenizerError.unsupportedPipeline(actual: "\(section) is not the pinned ByteLevel")
            }
        }
    }

    // MARK: - Vocabulary, merges, control tokens

    private static func int32ID(_ token: String, _ id: Int) throws -> Int32 {
        guard let value = Int32(exactly: id) else {
            throw Qwen4TokenizerError.invalidTokenID(token: token, id: id)
        }
        return value
    }

    private static func parseVocabulary(_ json: [String: Any]) throws -> [String: Int32] {
        guard let raw = (json["model"] as? [String: Any])?["vocab"] as? [String: Any] else {
            throw Qwen4TokenizerError.invalidVocabulary(detail: "vocab missing")
        }
        var vocab: [String: Int32] = [:]
        vocab.reserveCapacity(raw.count)
        var seen = [Int32: String](minimumCapacity: raw.count)
        for (token, value) in raw {
            guard let number = value as? Int,
                  number >= 0, number < baseVocabSize else {
                throw Qwen4TokenizerError.invalidTokenID(token: token, id: (value as? Int) ?? -1)
            }
            let id = Int32(number)
            if let other = seen[id] {
                throw Qwen4TokenizerError.invalidVocabulary(
                    detail: "IDs \(id) and \(other) collide on \(token)")
            }
            seen[id] = token
            vocab[token] = id
        }
        guard seen.count == baseVocabSize else {
            throw Qwen4TokenizerError.invalidVocabulary(
                detail: "vocab covers \(seen.count) of \(baseVocabSize) IDs")
        }
        return vocab
    }

    private static func parseMerges(_ json: [String: Any]) throws -> [String: Int] {
        guard let merges = (json["model"] as? [String: Any])?["merges"] as? [String] else {
            throw Qwen4TokenizerError.invalidVocabulary(detail: "merges missing")
        }
        var ranks: [String: Int] = [:]
        ranks.reserveCapacity(merges.count)
        for (rank, merge) in merges.enumerated() {
            // Merge entries are "first second" over byte-level symbols; the
            // alphabet contains no literal space, so one split is exact.
            let parts = merge.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2 else {
                throw Qwen4TokenizerError.invalidVocabulary(
                    detail: "merge \(rank) is not a pair: \(merge)")
            }
            ranks["\(parts[0]) \(parts[1])"] = rank
        }
        guard ranks.count == merges.count else {
            throw Qwen4TokenizerError.invalidVocabulary(detail: "duplicate merge pair")
        }
        return ranks
    }

    private static func parseControlTokens(_ json: [String: Any]) throws
        -> (textToID: [String: Int32], idToText: [Int32: String], namedIDs: Set<Int32>,
            endoftextID: Int32, imStartID: Int32, imEndID: Int32,
            toolCallStartID: Int32, toolCallEndID: Int32,
            thinkID: Int32, thinkEndID: Int32) {
        var textToID: [String: Int32] = [:]
        var idToText: [Int32: String] = [:]
        var namedIDs: Set<Int32> = []
        guard let added = json["added_tokens"] as? [[String: Any]] else {
            throw Qwen4TokenizerError.missingTokenizerConfig
        }
        for entry in added {
            guard let content = entry["content"] as? String,
                  let number = entry["id"] as? Int else { continue }
            guard (firstControlID...lastControlID).contains(number) else {
                throw Qwen4TokenizerError.invalidTokenID(token: content, id: number)
            }
            let id = try int32ID(content, number)
            textToID[content] = id
            idToText[id] = content
            namedIDs.insert(id)
        }
        // The unnamed control slots (248077...248319) exist only in the
        // reference's generated names; `encodeControl` must recognize them
        // too (S2 golden uses `<|reserved_token_248100|>`).
        for id in Int(firstControlID)...Int(lastControlID) where idToText[Int32(id)] == nil {
            let name = reservedTokenName(id)
            let value = try int32ID(name, id)
            textToID[name] = value
            idToText[value] = name
        }
        guard idToText.count == lastControlID - firstControlID + 1 else {
            throw Qwen4TokenizerError.invalidVocabulary(
                detail: "control tokens cover \(idToText.count) of "
                    + "\(lastControlID - firstControlID + 1) IDs")
        }
        // Every named control text must resolve to its pinned ID.
        var resolved: [String: Int32] = [:]
        for name in [Self.endoftextToken, Self.imStartToken, Self.imEndToken,
                     Self.toolCallStartToken, Self.toolCallEndToken,
                     Self.thinkToken, Self.thinkEndToken] {
            guard let id = textToID[name] else {
                throw Qwen4TokenizerError.missingSpecialToken(name)
            }
            resolved[name] = id
        }
        return (textToID, idToText, namedIDs,
                resolved[Self.endoftextToken]!, resolved[Self.imStartToken]!,
                resolved[Self.imEndToken]!, resolved[Self.toolCallStartToken]!,
                resolved[Self.toolCallEndToken]!, resolved[Self.thinkToken]!,
                resolved[Self.thinkEndToken]!)
    }

    static func reservedTokenName(_ id: Int) -> String {
        "<|reserved_token_\(id)|>"
    }

    // MARK: - Init

    init(vocab: [String: Int32],
         mergeRanks: [String: Int],
         control: (textToID: [String: Int32], idToText: [Int32: String], namedIDs: Set<Int32>,
                   endoftextID: Int32, imStartID: Int32, imEndID: Int32,
                   toolCallStartID: Int32, toolCallEndID: Int32,
                   thinkID: Int32, thinkEndID: Int32)) {
        self.vocab = vocab
        self.vocabByToken = Dictionary(uniqueKeysWithValues: vocab.map { ($0.value, $0.key) })
        self.mergeRanks = mergeRanks
        self.controlTextToID = control.textToID
        self.idToControlText = control.idToText
        self.namedControlIDs = control.namedIDs
        self.endoftextID = control.endoftextID
        self.imStartID = control.imStartID
        self.imEndID = control.imEndID
        self.toolCallStartID = control.toolCallStartID
        self.toolCallEndID = control.toolCallEndID
        self.thinkID = control.thinkID
        self.thinkEndID = control.thinkEndID
        self.eosID = control.imEndID
        self.padID = control.endoftextID
        self.stopTokenIDs = [control.imEndID, control.endoftextID]
        self.vocabSize = Self.baseVocabSize + (Self.lastControlID - Self.firstControlID + 1)
        self.controlTokenIDs = Set(control.idToText.keys)
        self.bpeCache = Qwen4BPECache()
    }
}