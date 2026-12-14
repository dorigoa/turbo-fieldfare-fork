import Foundation
import Testing
@testable import TurboFieldfare

/// S28 step 2: the Qwen4 conversation renderer renders through
/// `Qwen4ChatFormat` at the renderer's effort (the S11 first-turn and
/// continuation calls), and its decoder adapter seeds the prefill frame and
/// splits reasoning from content by token ID (D11) — the boundaries the
/// string fragments alone cannot carry, because the streaming detokenizer
/// skips the control tokens. The thinking-stream wiring reports the
/// thinking-block state and fails a tool call closed, like every other
/// family's conversation path.
///
/// Control-token texts are referenced through the tokenizer's own escaped
/// constants, never written with a raw `<`.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4ConversationRendererTests {
    let tokenizer: Qwen4Tokenizer

    init() async throws {
        tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4TestResources.tokenizerFolder))
    }

    /// Any ID that is not one of the five control IDs the decoder keys on:
    /// the detokenizer skips control tokens, data tokens carry the text.
    private let dataTokenID: Int32 = 1_000

    /// The synchronous collector the decoder's and the stream's `@Sendable`
    /// callbacks fire into (the callbacks run from `consume`, so there is no
    /// real race — the box only satisfies the closure's Sendable capture).
    private final class Box<Value>: @unchecked Sendable {
        var value: Value
        init(_ value: Value) { self.value = value }
    }

    @Test("the first turn is the chat format with the effort's generation prompt")
    func firstTurn() throws {
        let format = Qwen4ChatFormat(tokenizer: tokenizer)
        let messages = [Qwen4ChatMessage(role: .user, content: .text("Hi"))]

        // The default effort is `high` (D11): the frame ends on THINK.
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer)
        #expect(renderer.reasoningEffort == .high)
        let on = try format.encode(
            messages: messages,
            options: Qwen4ChatOptions(addGenerationPrompt: true,
                                      reasoningEffort: .high))
        #expect(try renderer.firstTurnTokens(text: "Hi") == on)
        #expect(on.last == tokenizer.thinkID)

        // Effort `off`: the prompt pre-fills /THINK right after THINK.
        let off = Qwen4ConversationPromptRenderer(tokenizer: tokenizer,
                                                  reasoningEffort: .off)
        let offExpected = try format.encode(
            messages: messages,
            options: Qwen4ChatOptions(addGenerationPrompt: true,
                                      reasoningEffort: .off))
        #expect(try off.firstTurnTokens(text: "Hi") == offExpected)
        #expect(Array(offExpected.suffix(2))
                == [tokenizer.thinkID, tokenizer.thinkEndID])
    }

    @Test("the continuation is the S11 text continuation at the render effort")
    func continuation() throws {
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer,
                                                       reasoningEffort: .low)
        let expected = try Qwen4ChatFormat(tokenizer: tokenizer)
            .encodeTextContinuation(
                userContent: "Again",
                options: Qwen4ChatOptions(reasoningEffort: .low))
        #expect(try renderer.continuationTokens(userText: "Again") == expected)
        // The continuation re-emits the IM_END the runtime dropped and ends
        // on the generation prompt's open THINK.
        #expect(expected.first == tokenizer.imEndID)
        #expect(expected.last == tokenizer.thinkID)
    }

    @Test("the adapter seeds the prefilled frame and splits reasoning from content")
    func adapterSeedsAndSplits() throws {
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer)
        let decoder = try #require(renderer.makeAssistantDecoder())
        let reasoning = Box("")
        decoder.onReasoning = { reasoning.value += $0 }

        // Reasoning runs to the first /THINK; none of it surfaces as events.
        #expect(try decoder.consume(tokenID: dataTokenID, delta: "Hmm") == [])
        #expect(reasoning.value == "Hmm")
        #expect(try decoder.consume(tokenID: tokenizer.thinkEndID, delta: "") == [])
        // Content is everything between /THINK and the end.
        #expect(try decoder.consume(tokenID: dataTokenID, delta: "Paris")
                == [.content("Paris")])
        #expect(try decoder.finish() == [])
    }

    @Test("at effort off the adapter starts in content, never thinking")
    func adapterOffStartsInContent() throws {
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer,
                                                       reasoningEffort: .off)
        let decoder = try #require(renderer.makeAssistantDecoder())
        let reasoning = Box("")
        decoder.onReasoning = { reasoning.value += $0 }

        #expect(try decoder.consume(tokenID: dataTokenID, delta: "Hi")
                == [.content("Hi")])
        #expect(reasoning.value == "")
        #expect(try decoder.finish() == [])
    }

    @Test("a reasoning block left open at the flush fails the turn")
    func adapterFinishThrowsOnOpenReasoning() throws {
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer)
        let decoder = try #require(renderer.makeAssistantDecoder())
        _ = try decoder.consume(tokenID: dataTokenID, delta: "Hmm")
        #expect(throws: Qwen4ResponseParserError.self) {
            _ = try decoder.finish()
        }
    }

    @Test("the ID-less tail flush routes under the state in effect")
    func adapterTailRoutesUnderState() throws {
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer)
        let decoder = try #require(renderer.makeAssistantDecoder())
        let reasoning = Box("")
        decoder.onReasoning = { reasoning.value += $0 }

        // Inside reasoning the tail is more reasoning: no control ID is
        // negative, so the sentinel cannot flip the state.
        _ = try decoder.consume(tokenID: dataTokenID, delta: "Hmm")
        #expect(try decoder.consume(" more") == [])
        #expect(reasoning.value == "Hmm more")
        _ = try decoder.consume(tokenID: tokenizer.thinkEndID, delta: "")
        // In content the tail is visible text.
        #expect(try decoder.consume(" tail") == [.content(" tail")])
        #expect(try decoder.finish() == [])
    }

    @Test("a tool call the conversation never asked for fails the turn closed")
    func toolCallFailsClosed() throws {
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer)
        let stream = ConversationThinkingStream(renderer: renderer)
        // The envelope the reference fullmatches: newline, function tag,
        // empty body, close, newline (S12's regex).
        let body = "\n\u{3C}function=get_capital>\n\u{3C}/function>\n"
        _ = try stream.consume(tokenID: tokenizer.toolCallStartID, delta: "")
        _ = try stream.consume(tokenID: dataTokenID, delta: body)
        #expect(throws: QwenToolCallParserError.self) {
            _ = try stream.consume(tokenID: tokenizer.toolCallEndID, delta: "")
        }
    }

    @Test("the stream reports the thinking-block state to the app")
    func streamReportsThinkingState() throws {
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer)
        let states = Box([Bool]())
        let stream = ConversationThinkingStream(renderer: renderer,
                                                onThinking: { states.value.append($0) })
        #expect(stream.isFiltering)
        // Reasoning opens the indicator; the first visible content closes it.
        #expect(try stream.consume(tokenID: dataTokenID, delta: "Hmm") == "")
        #expect(states.value == [true])
        #expect(try stream.consume(tokenID: tokenizer.thinkEndID, delta: "") == "")
        #expect(try stream.consume(tokenID: dataTokenID, delta: "Paris") == "Paris")
        #expect(states.value == [true, false])
        #expect(try stream.finish() == "")
    }

    @Test("at effort off the stream never opens the indicator")
    func streamOffNeverOpensIndicator() throws {
        let renderer = Qwen4ConversationPromptRenderer(tokenizer: tokenizer,
                                                       reasoningEffort: .off)
        let states = Box([Bool]())
        let stream = ConversationThinkingStream(renderer: renderer,
                                                onThinking: { states.value.append($0) })
        #expect(try stream.consume(tokenID: dataTokenID, delta: "Paris") == "Paris")
        #expect(try stream.finish() == "")
        #expect(states.value.isEmpty)
    }
}