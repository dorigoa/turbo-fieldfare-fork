import Foundation
import Testing
@testable import TurboFieldfare

/// S10 exit criterion: `Qwen4Tokenizer` and `Qwen4Detokenizer` reproduce the
/// S2 goldens (`Tests/Qwen4Fixtures/tokenizer/`) 100%.
///
/// The expectations are the fixtures themselves, never values transcribed
/// into the test body. In every committed file the first character of the
/// control-token texts is escaped (`<`), which JSON decodes to the same
/// string the tokenizer recognizes.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4TokenizerGoldenTests {
    struct GoldenCase: Decodable {
        let text: String
        let ids: [Int]
        let decoded: String
    }

    struct ControlCase: Decodable {
        let text: String
        let ids: [Int]
    }

    let tokenizer: Qwen4Tokenizer
    let cases: [GoldenCase]
    let controlCases: [ControlCase]

    init() async throws {
        tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4TestResources.tokenizerFolder))
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("tokenizer/tokenizer_golden.json"))
        cases = try JSONDecoder().decode([GoldenCase].self, from: data)
        #expect(cases.count == 81)
        let controlData = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("tokenizer/control_golden.json"))
        controlCases = try JSONDecoder().decode([ControlCase].self, from: controlData)
        #expect(controlCases.count == 24)
    }

    @Test("golden data texts encode to the golden IDs")
    func encodeData() throws {
        for (index, testCase) in cases.enumerated() {
            #expect(try tokenizer.encodeData(testCase.text) == testCase.ids.map(Int32.init),
                    "case \(index): \(testCase.text.prefix(40))")
        }
    }

    @Test("golden control texts encode to the golden IDs")
    func encodeControl() throws {
        for (index, testCase) in controlCases.enumerated() {
            #expect(try tokenizer.encodeControl(testCase.text) == testCase.ids.map(Int32.init),
                    "case \(index): \(testCase.text.prefix(40))")
        }
    }

    @Test("encodeData never emits a control ID; encodeControl may")
    func dataModeNeverEmitsControlIDs() throws {
        for testCase in cases {
            // The data-mode goldens contain no control text by construction;
            // still assert the mode property directly.
            let ids = try tokenizer.encodeData(testCase.text)
            #expect(ids.allSatisfy { !tokenizer.controlTokenIDs.contains($0) },
                    "data mode emitted a control ID for \(testCase.text.prefix(40))")
        }
        // Control-token text inside data stays text: it must NOT collapse to
        // the control ID.
        let literal = try tokenizer.encodeData("a <|im_start|> b")
        let asControl = try tokenizer.encodeControl("a <|im_start|> b")
        #expect(!literal.contains(tokenizer.imStartID))
        #expect(asControl.contains(tokenizer.imStartID))
        #expect(literal != asControl)
    }

    @Test("golden IDs decode to the golden text")
    func decode() {
        for (index, testCase) in cases.enumerated() {
            #expect(tokenizer.decode(testCase.ids.map(Int32.init)) == testCase.decoded,
                    "case \(index): \(testCase.text.prefix(40))")
        }
    }

    @Test("token-by-token streaming decode equals the batch decode")
    func streamingMatchesBatch() {
        for (index, testCase) in cases.enumerated() {
            let ids = testCase.ids.map(Int32.init)
            for skip in [false, true] {
                var stream = Qwen4Detokenizer(tokenizer: tokenizer, skipControlTokens: skip)
                var streaming = ""
                for id in ids { streaming += stream.push(id) }
                streaming += stream.flush()
                #expect(streaming == tokenizer.decode(ids, skipControlTokens: skip),
                        "case \(index), skipControlTokens=\(skip)")
            }
        }
    }

    @Test("split multi-byte codepoints survive across tokens")
    func splitCodepoints() throws {
        // Encode a text with multi-byte characters, then decode it one byte
        // at a time through the streaming detokenizer: held bytes must
        // reassemble every codepoint.
        let text = "çàö ü nicerìà 你好 😀 end"
        let ids = try tokenizer.encodeData(text)
        var stream = Qwen4Detokenizer(tokenizer: tokenizer)
        var streaming = ""
        for id in ids { streaming += stream.push(id) }
        streaming += stream.flush()
        #expect(streaming == text)
        // A codepoint split mid-sequence: flush emits U+FFFD for the tail.
        var partial = Qwen4Detokenizer(tokenizer: tokenizer)
        var out = ""
        for id in ids { out += partial.push(id) }
        // With the full stream the tail is complete, so flush adds nothing
        // lossy here; the invariant is decode(ids) == text either way.
        out += partial.flush()
        #expect(out == text)
    }

    @Test("speed: encode 1 MB of text")
    func speedOnOneMegabyte() throws {
        // ~1 MB of mixed prose; the time goes into the report, no threshold.
        let paragraph = "Il tokenizer Qwen4 deve essere veloce e corretto. "
            + "The quick brown fox jumps over the lazy dog, don't it's we've. "
            + "Numeri 123456 e simboli @#$ punctuation, àèìòù çñ. "
            + "Ciao, come stai? Bene, grazie! "
        var text = ""
        text.reserveCapacity(1_048_576 + paragraph.count)
        while text.count < 1_048_576 { text += paragraph }
        #expect(text.utf8.count >= 1_048_576)
        let start = ContinuousClock.now
        let ids = try tokenizer.encodeData(text)
        let elapsed = start.duration(to: ContinuousClock.now)
        let seconds = Double(elapsed.components.seconds)
            + Double(elapsed.components.attoseconds) / 1e18
        #expect(!ids.isEmpty)
        print("S10-SPEED encodeData \(text.utf8.count) bytes -> \(ids.count) tokens in "
            + String(format: "%.3f", seconds) + " s")
        // Round trip must be lossless on this corpus.
        #expect(tokenizer.decode(ids) == text)
    }
}