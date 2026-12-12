import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// S24 step 2: the family-agnostic generation loop driven by the Qwen4
/// `ChatTokenizer` conformance — the loop stops on `im_end`, reports
/// `.endOfTurn`, and streams only the visible text. The real-model proof
/// through the factory arrives with step 4.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4ChatTokenizerGenerationTests {
    let tokenizer: Qwen4Tokenizer

    init() async throws {
        tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4TestResources.tokenizerFolder))
    }

    /// The single-token ID of a printable ASCII character (the byte-level
    /// alphabet maps printable bytes to themselves).
    private func byteID(_ character: Character) throws -> Int32 {
        let ids = try tokenizer.encodeData(String(character))
        #expect(ids.count == 1, "\(character) did not encode as one token: \(ids)")
        return try #require(ids.first,
                            "the pinned vocab did not encode \(character) as one token")
    }

    @Test("the raw completion loop stops on im_end and reports endOfTurn")
    func stopsOnImEnd() async throws {
        let seq: [Int32] = [try byteID("h"), try byteID("i"), try byteID("d")]
        let end = tokenizer.imEndID
        let next: [Int32: Int32] = {
            var n: [Int32: Int32] = [:]
            for (i, id) in seq.enumerated() { n[id] = (i + 1 < seq.count) ? seq[i + 1] : end }
            return n
        }()
        let first = try #require(seq.first)
        let producer = ScriptedLogitProducer(vocabSize: tokenizer.vocabSize) { input, _ in
            .argmax(next[input] ?? first)
        }
        // Through the existential: the call must resolve to the
        // `any ChatTokenizer` overload.
        let chatTokenizer: any ChatTokenizer = tokenizer
        let promptIds = chatTokenizer.encode("go", addBOS: false)
        let ctx = try MetalContext()
        let scratch = try RawCompletionScratch(context: ctx, vocab: tokenizer.vocabSize)
        var tokenIDs: [Int32] = []
        var deltas: [String] = []
        var tails: [String] = []
        let result = try await runRawCompletion(producer: producer, tokenizer: chatTokenizer,
                                                promptIds: promptIds,
                                                config: GenerationConfig(maxNewTokens: 8, temperature: 0),
                                                context: ctx, scratch: scratch,
                                                prefillConfig: .off) { progress in
            switch progress {
            case .token(_, let id, let delta):
                tokenIDs.append(id)
                deltas.append(delta)
            case .tail(let text): tails.append(text)
            case .prefill: break
            }
        }
        #expect(result.reason == .endOfTurn)
        #expect(result.newTokens == seq.count + 1)
        // The stop token itself is consumed at the boundary and never
        // surfaces as a `.token` event: only the three visible tokens do.
        #expect(tokenIDs == seq)
        // The visible text is the three byte tokens; the skipped `im_end`
        // contributes nothing, and nothing is held back at the stop.
        #expect(deltas.joined() == "hid")
        #expect(tails.joined().isEmpty)
    }
}