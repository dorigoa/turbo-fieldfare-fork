import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// S24 step 4: the real-model proof through the shared generation API. The
/// factory builds the Qwen4 runner and tokenizer, `runRawCompletion` decodes
/// the chat prompt, and the S12 decoder separates the reasoning from the
/// content.
///
/// Decoding is greedy so the expectations stay deterministic; the U4 default
/// sampling values themselves are step 3's unit-tested contract, and the
/// user-chosen values winning over them is the caller's job (S25, S26).
@Suite(.enabled(if: Qwen4TestResources.hasModel))
struct Qwen4FactoryGenerationTests {
    let model: Model
    let context: MetalContext
    let modelDirectory: URL
    let tokenizer: Qwen4Tokenizer

    init() async throws {
        let directory = try #require(Qwen4TestResources.modelURL)
        let device = try #require(MTLCreateSystemDefaultDevice())
        model = try Model.load(directoryURL: directory, device: device)
        context = try MetalContext()
        modelDirectory = directory
        tokenizer = try await Qwen4Tokenizer.load(forModelDirectory: directory)
    }

    /// The synchronous reasoning sink the decoder's `onReasoning` calls back
    /// into (the callback fires from `consume`, so there is no real race).
    private final class ReasoningBox: @unchecked Sendable {
        var text = ""
    }

    private static let prompt = "What is 17 * 23? Answer with the number only."

    /// The chat prompt for one effort, through the S11 format: the user turn
    /// plus the generation prompt (THINK, and /THINK when the effort is
    /// `off`).
    private func promptIDs(effort: Qwen4ReasoningEffort) throws -> [Int32] {
        try Qwen4ChatFormat(tokenizer: tokenizer).encode(
            messages: [Qwen4ChatMessage(role: .user, content: .text(Self.prompt))],
            options: Qwen4ChatOptions(addGenerationPrompt: true,
                                      reasoningEffort: effort))
    }

    /// One greedy generation through the factory-built runner and tokenizer,
    /// with the per-token events the S12 decoder consumes. The decoder starts
    /// inside the think block when the effort reasons, because the generation
    /// prompt's THINK token was prefilled, not generated.
    private func generate(effort: Qwen4ReasoningEffort,
                          maxNewTokens: Int) async throws
                          -> (reasoning: String, content: String,
                              result: RawDecodeResult, tokenIDs: [Int32]) {
        let runner = try LanguageModelRunnerFactory.make(
            model: model, context: context, maxContext: 2048)
        #expect(runner is Qwen4ForwardRunner)
        let chatTokenizer: any ChatTokenizer = try await LanguageModelRunnerFactory.loadTokenizer(
            family: .qwen4Moe, forModelDirectory: modelDirectory)
        #expect(chatTokenizer is Qwen4Tokenizer)

        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)
        let decoder = Qwen4AssistantDecoder(tokenizer: tokenizer)
        let reasoning = ReasoningBox()
        decoder.onReasoning = { reasoning.text += $0 }
        if effort != .off {
            // The runtime prefill ends on the THINK control: the decoder's
            // documented "body may start with the THINK control" entry.
            _ = try decoder.consume(tokenID: tokenizer.thinkID, delta: "")
        }
        var content = ""
        var tokenIDs: [Int32] = []
        // The progress closure cannot throw, so a decoder error parks here
        // and the test asserts on it afterwards.
        var decoderError: (any Error)?
        let result = try await runRawCompletion(
            producer: runner, tokenizer: chatTokenizer,
            promptIds: try promptIDs(effort: effort),
            config: GenerationConfig(maxNewTokens: maxNewTokens, temperature: 0),
            context: context, scratch: scratch) { progress in
                if case .token(_, let id, let delta) = progress {
                    tokenIDs.append(id)
                    do {
                        for event in try decoder.consume(tokenID: id, delta: delta) {
                            if case .content(let text) = event { content += text }
                        }
                    } catch {
                        decoderError = error
                    }
                }
        }
        #expect(decoderError == nil,
                "the S12 decoder failed: \(String(describing: decoderError))")
        _ = try decoder.finish()
        return (reasoning.text, content, result, tokenIDs)
    }

    @Test("effort off answers the multiplication with the number only")
    func effortOffAnswersWithTheNumberOnly() async throws {
        let outcome = try await generate(effort: .off, maxNewTokens: 64)
        #expect(outcome.result.reason == .endOfTurn)
        // No reasoning: the generation prompt closed the think block, so the
        // decoder routes everything to the content.
        #expect(outcome.reasoning.isEmpty)
        #expect(outcome.content.contains("391"),
                "effort off content lacks 391: \(outcome.content)")
        print("S24 step 4 effort off: \(outcome.result.newTokens) tokens, "
            + "content \(outcome.content.prefix(80).debugDescription)")
    }

    @Test("effort low separates the reasoning and the content answers 391")
    func effortLowSeparatesReasoning() async throws {
        let outcome = try await generate(effort: .low, maxNewTokens: 1024)
        #expect(outcome.result.reason == .endOfTurn)
        // The reasoning stays out of the visible content and the content
        // carries the number.
        #expect(!outcome.reasoning.isEmpty, "effort low produced no reasoning")
        #expect(outcome.content.contains("391"),
                "effort low content lacks 391: \(outcome.content)")
        print("S24 step 4 effort low: \(outcome.result.newTokens) tokens, "
            + "reasoning \(outcome.reasoning.count) chars, "
            + "content \(outcome.content.prefix(80).debugDescription)")
    }
}