import Foundation
import Testing
@testable import TurboFieldfare

/// S10 step 1: loading `tokenizer.json` and the D10 pipeline check.
///
/// Every pipeline deviation must fail closed at load with a clear error,
/// and the control IDs 248044...248319 must resolve to their pinned texts.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4TokenizerLoadTests {
    static var tokenizerFolder: URL { Qwen4TestResources.tokenizerFolder! }

    @Test("load resolves the pinned vocabulary, merges, and control IDs")
    func load() async throws {
        let tokenizer = try await Qwen4Tokenizer.load(from: Self.tokenizerFolder)
        #expect(tokenizer.vocabSize == 248_320)
        #expect(tokenizer.endoftextID == 248_044)
        #expect(tokenizer.imStartID == 248_045)
        #expect(tokenizer.imEndID == 248_046)
        #expect(tokenizer.toolCallStartID == 248_058)
        #expect(tokenizer.toolCallEndID == 248_059)
        #expect(tokenizer.thinkID == 248_068)
        #expect(tokenizer.thinkEndID == 248_069)
        #expect(tokenizer.eosID == tokenizer.imEndID)
        #expect(tokenizer.padID == tokenizer.endoftextID)
        #expect(tokenizer.stopTokenIDs == [tokenizer.imEndID, tokenizer.endoftextID])
        #expect(tokenizer.controlTokenIDs.count == 276)
        #expect(tokenizer.controlTokenIDs.contains(248_319))
    }

    @Test("control texts cover every ID from 248044 to 248319")
    func controlTexts() async throws {
        let tokenizer = try await Qwen4Tokenizer.load(from: Self.tokenizerFolder)
        #expect(tokenizer.namedControlIDs.count == 33)
        for id in Int32(248_044)...Int32(248_319) {
            let text = try tokenizer.tokenString(id)
            #expect(!text.isEmpty, "ID \(id) has no text")
            if !tokenizer.namedControlIDs.contains(id) {
                // Unnamed slots carry the reference's generated names.
                #expect(text == Qwen4Tokenizer.reservedTokenName(Int(id)),
                        "unexpected text for unnamed control ID \(id): \(text)")
            }
        }
        // The named markers keep their pinned spellings.
        #expect(try tokenizer.tokenString(248_044) == Qwen4Tokenizer.endoftextToken)
        #expect(try tokenizer.tokenString(248_045) == Qwen4Tokenizer.imStartToken)
        #expect(try tokenizer.tokenString(248_046) == Qwen4Tokenizer.imEndToken)
        #expect(try tokenizer.tokenString(248_058) == Qwen4Tokenizer.toolCallStartToken)
        #expect(try tokenizer.tokenString(248_059) == Qwen4Tokenizer.toolCallEndToken)
        #expect(try tokenizer.tokenString(248_068) == Qwen4Tokenizer.thinkToken)
        #expect(try tokenizer.tokenString(248_069) == Qwen4Tokenizer.thinkEndToken)
        #expect(try tokenizer.tokenString(248_100) == "<|reserved_token_248100|>")
        #expect(try tokenizer.tokenString(248_319) == "<|reserved_token_248319|>")
    }

    @Test("the pinned pre-tokenizer regex matches tokenizer.json exactly")
    func pinnedRegex() throws {
        let url = Self.tokenizerFolder.appendingPathComponent("tokenizer.json")
        let data = try Data(contentsOf: url)
        let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let pre = json?["pre_tokenizer"] as? [String: Any]
        let steps = pre?["pretokenizers"] as? [[String: Any]]
        let splitPattern = steps?.first?["pattern"] as? [String: Any]
        let pattern = splitPattern?["Regex"] as? String
        #expect(pattern == Qwen4Tokenizer.pinnedPretokenizeRegex)
    }

    @Test("a mutated pipeline fails closed at load")
    func pipelineFailsClosed() async throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-tokenizer-mutations-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let original = try Data(contentsOf: Self.tokenizerFolder.appendingPathComponent("tokenizer.json"))
        guard var json = try JSONSerialization.jsonObject(with: original) as? [String: Any] else {
            Issue.record("tokenizer.json did not parse")
            return
        }

        // A normalizer appears: Qwen4 has none.
        var withNormalizer = json
        withNormalizer["normalizer"] = ["type": "NFC"]
        try #expect(throws: Qwen4TokenizerError.self) {
            _ = try Qwen4Tokenizer.loadUncachedWriting(withNormalizer, to: folder)
        }

        // The regex changes.
        var withRegex = json
        var pre = withRegex["pre_tokenizer"] as! [String: Any]
        var steps = pre["pretokenizers"] as! [[String: Any]]
        steps[0]["pattern"] = ["Regex": "(?i:'s)|\\s+"]
        pre["pretokenizers"] = steps
        withRegex["pre_tokenizer"] = pre
        try #expect(throws: Qwen4TokenizerError.self) {
            _ = try Qwen4Tokenizer.loadUncachedWriting(withRegex, to: folder)
        }

        // A merge is dropped: the rank range changes.
        var withMerges = json
        var model = withMerges["model"] as! [String: Any]
        var merges = model["merges"] as! [String]
        merges.removeLast()
        model["merges"] = merges
        withMerges["model"] = model
        try #expect(throws: Qwen4TokenizerError.self) {
            _ = try Qwen4Tokenizer.loadUncachedWriting(withMerges, to: folder)
        }

        // A named control token is renamed.
        var withControl = json
        var added = withControl["added_tokens"] as! [[String: Any]]
        added[1]["content"] = "<|im_start|X>"
        withControl["added_tokens"] = added
        try #expect(throws: Qwen4TokenizerError.self) {
            _ = try Qwen4Tokenizer.loadUncachedWriting(withControl, to: folder)
        }
    }
}

extension Qwen4Tokenizer {
    /// Test hook: write a mutated `tokenizer.json` into `folder` and load it.
    static func loadUncachedWriting(_ json: [String: Any], to folder: URL) throws -> Qwen4Tokenizer {
        let data = try JSONSerialization.data(withJSONObject: json)
        try data.write(to: folder.appendingPathComponent("tokenizer.json"))
        return try loadUncached(from: folder)
    }
}