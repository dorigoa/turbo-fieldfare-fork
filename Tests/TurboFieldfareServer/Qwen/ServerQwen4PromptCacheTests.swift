import Foundation
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

/// S26 step 5: the Qwen4 prompt cache. D7 reuse stays "a continuation at the
/// exact end of the cached prefix, or a full re-prefill": the Qwen4 bridge
/// (`Qwen4PromptCacheBridge`) renders the continuation through
/// `Qwen4ChatFormat` with the request's native effort and `preserve_thinking`
/// pinned, converting the server's message and tool shapes the same way the
/// request render does. The format-level boundary invariants themselves are
/// pinned by `Qwen4ChatContinuationTests` in the runtime module; these cases
/// pin the server wiring: the bridge conversion, the boundary check, and the
/// hit shape.
@Suite("Server Qwen4 prompt cache",
       .enabled(if: Qwen4ServerTestResources.hasTokenizer))
struct ServerQwen4PromptCacheTests {

    private let tokenizer: Qwen4Tokenizer

    init() async throws {
        tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4ServerTestResources.tokenizerFolder))
    }

    private let domain = ServerPromptCacheDomain(
        modelID: "model",
        sourceSnapshotHash: "snapshot",
        runtimeProfileHash: "profile",
        maximumContext: 16_384,
        kvStorage: "fp16",
        fp16RingEnabled: false,
        templateSHA256: "template")

    private func request(
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition] = []
    ) -> ValidatedChatRequest {
        ValidatedChatRequest(
            messages: messages,
            imageIdentities: [],
            tools: tools,
            stream: false,
            includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
            maximumCompletionTokens: 16,
            qwen4ReasoningEffort: .high,
            preserveThinking: true)
    }

    private func rawResult(
        kvBacked: [Int32],
        boundary: Int32,
        reason: StopReason
    ) -> RawDecodeResult {
        RawDecodeResult(
            prefillTokens: kvBacked.count,
            cachedPromptTokens: 0,
            computedPrefillTokens: kvBacked.count,
            prefillSeconds: 0,
            newTokens: 1,
            decodeSeconds: 0,
            reason: reason,
            kvPosition: kvBacked.count,
            kvBackedTokenIDs: kvBacked,
            uncommittedBoundaryTokenIDs: [boundary])
    }

    // MARK: - Text continuation

    @Test func textContinuationResumesWithTheRequestsEffortFrame() async throws {
        let initial = request(messages: [GFTokenizer.Message(role: .user, content: "first")])
        var cache = ServerPromptCache()
        #expect(cache.publish(
            domain: domain, request: initial, content: "answer", calls: [],
            result: rawResult(kvBacked: [1, 2], boundary: tokenizer.imEndID,
                              reason: .endOfTurn)) == .published)

        let continuation = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        let bridge = Qwen4PromptCacheBridge(tokenizer: tokenizer,
                                            reasoningEffort: .high,
                                            preserveThinking: true)
        guard case .hit(let effective, let cached) = cache.match(
            domain: domain, request: continuation, renderedPromptIDs: nil,
            bridge: bridge, family: .qwen4Moe
        ) else {
            Issue.record("expected a Qwen4 text continuation hit")
            return
        }
        // The Qwen4 turn closed on `im_end`, which never entered the KV, so
        // the bridge re-emits it and the boundary check holds; only the
        // suffix after the cached position is prefilled (D7).
        let expectedBridge = try bridge.encodeTextContinuation(userContent: "second")
        #expect(cached == 2)
        #expect(effective == [1, 2] + expectedBridge)
        #expect(expectedBridge.first == tokenizer.imEndID)
        // The effort frame follows the pinned request: at `high` the
        // generation prompt ends on THINK, open.
        #expect(expectedBridge.last == tokenizer.thinkID)
    }

    @Test func effortOffContinuationPrefillsTheThinkClose() async throws {
        // The same cache, but the request asked for `off`: the resumed
        // generation prompt carries the pre-filled /THINK the format renders
        // at that effort (D11).
        let bridge = Qwen4PromptCacheBridge(tokenizer: tokenizer,
                                            reasoningEffort: .off,
                                            preserveThinking: true)
        let continuation = try bridge.encodeTextContinuation(userContent: "second")
        #expect(continuation.suffix(2) == [tokenizer.thinkID, tokenizer.thinkEndID])
    }

    // MARK: - Tool-result continuation

    @Test func toolResultContinuationResumesOnQwenEndOfTurn() async throws {
        let tools = [GFTokenizer.FunctionDefinition(
            name: "read", description: "Read a file.",
            parameters: .object(["type": .string("object")]))]
        let historical = GFTokenizer.HistoricalToolCall(
            id: "call_1", name: "read",
            arguments: .object(["path": .string("/tmp/x")]))
        let call = ParsedToolCall(id: "call_1", name: "read",
                                  arguments: historical.arguments,
                                  argumentsJSON: #"{"path":"/tmp/x"}"#)
        let initial = request(
            messages: [GFTokenizer.Message(role: .user, content: "first")], tools: tools)
        var cache = ServerPromptCache()
        // A Qwen tool turn ends `.endOfTurn` (no tool-result wait token),
        // and its uncommitted boundary is `im_end`.
        #expect(cache.publish(
            domain: domain, request: initial, content: "", calls: [call],
            result: rawResult(kvBacked: [1, 2, 3], boundary: tokenizer.imEndID,
                              reason: .endOfTurn)) == .published)

        let continuation = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
            GFTokenizer.Message(role: .assistant, content: nil, toolCalls: [historical]),
            GFTokenizer.Message(role: .tool, content: "file text", toolCallID: "call_1"),
        ], tools: tools)
        let bridge = Qwen4PromptCacheBridge(tokenizer: tokenizer,
                                            reasoningEffort: .high,
                                            preserveThinking: true)
        guard case .hit(let effective, let cached) = cache.match(
            domain: domain, request: continuation, renderedPromptIDs: nil,
            bridge: bridge, family: .qwen4Moe
        ) else {
            Issue.record("expected a Qwen4 tool-result continuation hit")
            return
        }
        // The bridge starts right at the dropped `im_end` and carries the
        // tool results in the Qwen4 form.
        let expectedBridge = try bridge.encodeToolResultContinuation(
            cachedMessages: initial.messages,
            assistant: GFTokenizer.Message(role: .assistant, content: nil,
                                           toolCalls: [historical]),
            incomingMessages: continuation.messages,
            tools: tools)
        #expect(cached == 3)
        #expect(effective == [1, 2, 3] + expectedBridge)
        #expect(expectedBridge.first == tokenizer.imEndID)

        // The conversion is faithful: the bridge's IDs are exactly the ones
        // a direct Qwen4-shape render produces with the same options.
        let direct = try Qwen4ChatFormat(tokenizer: tokenizer)
            .encodeToolResultContinuation(
                cachedMessages: [Qwen4ChatMessage(role: .user,
                                                  content: .text("first"))],
                assistant: Qwen4ChatMessage(
                    role: .assistant,
                    toolCalls: [Qwen4ToolCall(
                        id: "call_1", name: "read",
                        arguments: .json(#"{"path":"/tmp/x"}"#))]),
                incomingMessages: [
                    Qwen4ChatMessage(role: .user, content: .text("first")),
                    Qwen4ChatMessage(
                        role: .assistant,
                        toolCalls: [Qwen4ToolCall(
                            id: "call_1", name: "read",
                            arguments: .json(#"{"path":"/tmp/x"}"#))]),
                    Qwen4ChatMessage(role: .tool, content: .text("file text"),
                                     toolCallID: "call_1"),
                ],
                tools: tools.map(ServerQwen4Chat.toolSpec),
                options: Qwen4ChatOptions(enableThinking: nil,
                                          reasoningEffort: .high,
                                          preserveThinking: true))
        #expect(expectedBridge == direct)
    }
}