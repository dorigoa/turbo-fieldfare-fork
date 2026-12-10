import Foundation
import Testing
@testable import TurboFieldfare

/// S11 step 4: continuations appended to the cached tokens, with the Qwen3.6
/// stop-token convention (IM_END never enters the KV, so the continuation
/// starts with it). The exit criterion is the card's: a full render of
/// (history + new turn) equals the cached tokens plus the continuation, for
/// assistant turns whose content has no outer spaces to trim. Needs the
/// tokenizer, so the suite gates on the S10 fixture.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4ChatContinuationTests {
    let format: Qwen4ChatFormat
    let newlineIDs: [Int32]

    init() async throws {
        let tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4TestResources.tokenizerFolder))
        format = Qwen4ChatFormat(tokenizer: tokenizer)
        newlineIDs = try tokenizer.encodeControl("\n")
    }

    /// The IDs the runtime keeps in the KV after an assistant turn: the full
    /// render without the trailing IM_END (the dropped stop token) and the
    /// template newline that generation never reached.
    func cachedIDs(_ messages: [Qwen4ChatMessage],
                   tools: [QwenChatValue]? = nil) throws -> [Int32] {
        let rendered = try format.encode(messages: messages, tools: tools)
        #expect(rendered.suffix(1 + newlineIDs.count) == [format.tokenizer.imEndID] + newlineIDs)
        return Array(rendered.dropLast(1 + newlineIDs.count))
    }

    @Test("a new user turn continues exactly at the cache boundary")
    func userTurnContinuation() throws {
        let history: [Qwen4ChatMessage] = [
            .init(role: .user, content: .text("Ciao, come stai?")),
            .init(role: .assistant, content: .text("Tutto bene, grazie!")),
        ]
        let newTurn = Qwen4ChatMessage(role: .user, content: .text("E tu?"))
        let cached = try cachedIDs(history)
        let continuation = try format.encodeTextContinuation(userContent: "E tu?")
        let full = try format.encode(
            messages: history + [newTurn],
            options: Qwen4ChatOptions(addGenerationPrompt: true))
        #expect(continuation.first == format.tokenizer.imEndID)
        #expect(cached + continuation == full)
    }

    @Test("the continuation ends with the generation prompt, pre-filled when effort is off")
    func generationPromptTail() throws {
        let on = try format.encodeTextContinuation(
            userContent: "Ancora?",
            options: Qwen4ChatOptions(reasoningEffort: .high))
        #expect(on.suffix(1) == [format.tokenizer.thinkID])

        let off = try format.encodeTextContinuation(
            userContent: "Ancora?",
            options: Qwen4ChatOptions(reasoningEffort: .off))
        #expect(off.suffix(2) == [format.tokenizer.thinkID, format.tokenizer.thinkEndID])
    }

    @Test("tool results continue exactly at the cache boundary")
    func toolResultContinuation() throws {
        let tools = [try QwenChatValue.parseJSON(
            #"{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"citta": {"type": "string"}}}}}"#)]
        let user = Qwen4ChatMessage(role: .user, content: .text("Meteo a Roma e Milano?"))
        let assistant = Qwen4ChatMessage(role: .assistant, toolCalls: [
            .init(id: "call_a", name: "get_weather", arguments: .json(#"{"citta": "Roma"}"#)),
            .init(id: "call_b", name: "get_weather", arguments: .json(#"{"citta": "Milano"}"#)),
        ])
        // Results arrive in the wrong order; both renders normalize them the
        // same way, so the boundary still lines up.
        let results: [Qwen4ChatMessage] = [
            .init(role: .tool, content: .text("Milano: 18°C."), toolCallID: "call_b"),
            .init(role: .tool, content: .text("Roma: 24°C."), toolCallID: "call_a"),
        ]
        // The original prompt carried the tools block, so the cache does too.
        let cached = try cachedIDs([user, assistant], tools: tools)
        let incoming: [Qwen4ChatMessage] = [user, assistant] + results
        let continuation = try format.encodeToolResultContinuation(
            cachedMessages: [user], assistant: assistant,
            incomingMessages: incoming, tools: tools)
        let full = try format.encode(
            messages: incoming, tools: tools,
            options: Qwen4ChatOptions(addGenerationPrompt: true))
        #expect(continuation.first == format.tokenizer.imEndID)
        #expect(cached + continuation == full)
    }
}
