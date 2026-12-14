import Foundation
import TurboFieldfare

public enum ServerPromptCacheMode: String, Sendable, Equatable {
    case off
    case singlePrefix = "single-prefix"
}

/// What the cache needs from a tokenizer to extend a cached prefix: the two
/// continuation bridges. Local to the server module (S23) because the cache
/// must not name a family's tokenizer type: Gemma's tokenizer already hands
/// both methods with these exact signatures and conforms directly; Qwen's
/// carries an extra `enableThinking` on each, which the caller pins to the
/// incoming request (D11) - the cached turns are never re-rendered, only
/// the continuation's generation prompt follows the new setting. Qwen4's
/// (S26) pins the native effort and `preserve_thinking` the same way; its
/// text encoder can throw on options that never reach it, so the requirement
/// is throwing and the cache turns a failure into a diagnosable miss.
protocol ServerPromptContinuationBridge: Sendable {
    func encodeTextContinuation(userContent: String) throws -> [Int32]
    func encodeToolResultContinuation(
        cachedMessages: [GFTokenizer.Message],
        assistant: GFTokenizer.Message,
        incomingMessages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition]
    ) throws -> [Int32]
}

extension GFTokenizer: ServerPromptContinuationBridge {}

struct QwenPromptCacheBridge: ServerPromptContinuationBridge {
    let tokenizer: QwenTokenizer
    let enableThinking: Bool

    func encodeTextContinuation(userContent: String) -> [Int32] {
        tokenizer.encodeTextContinuation(userContent: userContent,
                                         enableThinking: enableThinking)
    }

    func encodeToolResultContinuation(
        cachedMessages: [GFTokenizer.Message],
        assistant: GFTokenizer.Message,
        incomingMessages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition]
    ) throws -> [Int32] {
        try tokenizer.encodeToolResultContinuation(
            cachedMessages: cachedMessages,
            assistant: assistant,
            incomingMessages: incomingMessages,
            tools: tools,
            enableThinking: enableThinking)
    }
}

/// Qwen4's cache bridge (S26, step 5): the counterpart of
/// `QwenPromptCacheBridge` on `Qwen4ChatFormat`. The options pin the
/// incoming request's native effort and `preserve_thinking` (D11), so a
/// resumed continuation opens the generation prompt the caller asked for;
/// the messages convert through the same shapes the request render uses
/// (`ServerQwen4Chat`), which keeps the continuation on the cached prefix's
/// exact token stream.
struct Qwen4PromptCacheBridge: ServerPromptContinuationBridge {
    let tokenizer: Qwen4Tokenizer
    let reasoningEffort: Qwen4ReasoningEffort
    let preserveThinking: Bool

    private var options: Qwen4ChatOptions {
        Qwen4ChatOptions(enableThinking: nil,
                         reasoningEffort: reasoningEffort,
                         preserveThinking: preserveThinking)
    }

    func encodeTextContinuation(userContent: String) throws -> [Int32] {
        try Qwen4ChatFormat(tokenizer: tokenizer).encodeTextContinuation(
            userContent: userContent, options: options)
    }

    func encodeToolResultContinuation(
        cachedMessages: [GFTokenizer.Message],
        assistant: GFTokenizer.Message,
        incomingMessages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition]
    ) throws -> [Int32] {
        try Qwen4ChatFormat(tokenizer: tokenizer).encodeToolResultContinuation(
            cachedMessages: try ServerQwen4Chat.messages(cachedMessages),
            assistant: try ServerQwen4Chat.message(assistant),
            incomingMessages: try ServerQwen4Chat.messages(incomingMessages),
            tools: tools.map(ServerQwen4Chat.toolSpec),
            options: options)
    }
}

struct ServerPromptCacheDomain: Sendable, Equatable {
    let modelID: String
    let sourceSnapshotHash: String?
    let runtimeProfileHash: String
    let maximumContext: Int
    let kvStorage: String
    let fp16RingEnabled: Bool
    let templateSHA256: String
}

struct CachedAssistantTurn: Sendable, Equatable {
    let message: GFTokenizer.Message
    let rawStopReason: StopReason
}

struct ServerPromptCacheEntry: Sendable, Equatable {
    let domain: ServerPromptCacheDomain
    let inputMessages: [GFTokenizer.Message]
    /// Per-message image content hashes for `inputMessages`. Plain message
    /// equality cannot see images - image parts contribute nothing to a
    /// message's flattened text - so two prompts differing only in their image
    /// would compare equal without this.
    let inputImageIdentities: [[String]]
    let tools: [GFTokenizer.FunctionDefinition]
    let assistantTurn: CachedAssistantTurn
    let kvBackedTokenIDs: [Int32]
    let uncommittedBoundaryTokenIDs: [Int32]
    let kvPosition: Int
}

/// Why a prefix could not be reused. Carried so a miss is diagnosable rather
/// than indistinguishable from every other miss: a bridge that fails to render
/// is a defect worth seeing, and a history that simply diverged is not.
enum ServerPromptCacheMissReason: String, Sendable, Equatable, CaseIterable {
    case noEntry = "no-entry"
    case domainChanged = "domain-changed"
    case toolsChanged = "tools-changed"
    case unusableEntry = "unusable-entry"
    case historyDiverged = "history-diverged"
    case unsupportedContinuation = "unsupported-continuation"
    case boundaryMismatch = "boundary-mismatch"
    case bridgeRenderFailed = "bridge-render-failed"
    case missingImageIdentity = "missing-image-identity"
    case imagesDiverged = "images-diverged"
    case continuationBridgeUnavailable = "continuation-bridge-unavailable"
}

enum ServerPromptCachePublishRejection: String, Sendable, Equatable, CaseIterable {
    case invalidKVPosition = "invalid-kv-position"
    case emptyKV = "empty-kv"
    case invalidBoundaryCount = "invalid-boundary-count"
    case stopStringFiltered = "stop-string-filtered"
    case unsupportedStopReason = "unsupported-stop-reason"
    case missingImageIdentity = "missing-image-identity"
}

enum ServerPromptCachePublishResult: Sendable, Equatable {
    case published
    case rejected(ServerPromptCachePublishRejection)
}

enum ServerPromptCacheMatch: Sendable, Equatable {
    case miss(ServerPromptCacheMissReason)
    case hit(effectivePromptIDs: [Int32], cachedPromptTokens: Int)
    /// The history and its images match, but the new turn carries its own
    /// image, so the effective prompt can only be produced by rendering. The
    /// caller renders just that turn as a continuation on the cached tokens;
    /// history is never re-rendered, because the KV holds tokens the model
    /// generated and a fresh render re-tokenises that assistant text.
    case renderThenResume(cachedPromptTokens: Int)

    static let miss: ServerPromptCacheMatch = .miss(.noEntry)

    var missReason: ServerPromptCacheMissReason? {
        if case .miss(let reason) = self { return reason }
        return nil
    }
}

struct ServerPromptCache: Sendable {
    private(set) var entry: ServerPromptCacheEntry?

    var kvBackedTokenIDs: [Int32]? { entry?.kvBackedTokenIDs }
    var inputMessageCount: Int? { entry?.inputMessages.count }

    mutating func invalidate() {
        entry = nil
    }

    /// Per-message image identity, or nil when a multimodal request did not
    /// carry one entry per message. Nil is fail-closed: without identity an
    /// image-bearing prompt would be indistinguishable from one carrying a
    /// different image, so it must neither publish nor match.
    static func identities(for request: ValidatedChatRequest) -> [[String]]? {
        let count = request.messages.count
        if request.multimodalMessages == nil, request.imageIdentities.isEmpty {
            return Array(repeating: [], count: count)
        }
        guard request.imageIdentities.count == count else { return nil }
        return request.imageIdentities
    }

    @discardableResult
    mutating func publish(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        content: String,
        calls: [ParsedToolCall],
        result: RawDecodeResult,
        stopStringFiltered: Bool = false
    ) -> ServerPromptCachePublishResult {
        // First-failure order is diagnostic policy. The old prefix must also
        // go: its KV no longer belongs to us after this generation.
        entry = nil
        guard result.kvPosition == result.kvBackedTokenIDs.count else {
            return .rejected(.invalidKVPosition)
        }
        guard !result.kvBackedTokenIDs.isEmpty else { return .rejected(.emptyKV) }
        guard result.uncommittedBoundaryTokenIDs.count == 1 else {
            return .rejected(.invalidBoundaryCount)
        }
        guard !stopStringFiltered else { return .rejected(.stopStringFiltered) }
        guard result.reason == .endOfTurn || result.reason == .toolCalls || result.reason == .maxTokens else {
            return .rejected(.unsupportedStopReason)
        }
        let historicalCalls = calls.map {
            GFTokenizer.HistoricalToolCall(
                id: $0.id,
                name: $0.name,
                arguments: $0.arguments)
        }
        let assistant = GFTokenizer.Message(
            role: .assistant,
            content: calls.isEmpty ? content : nil,
            toolCalls: historicalCalls)
        guard let identities = Self.identities(for: request) else {
            return .rejected(.missingImageIdentity)
        }
        entry = ServerPromptCacheEntry(
            domain: domain,
            inputMessages: request.messages,
            inputImageIdentities: identities,
            tools: request.tools,
            assistantTurn: CachedAssistantTurn(
                message: assistant,
                rawStopReason: result.reason),
            kvBackedTokenIDs: result.kvBackedTokenIDs,
            uncommittedBoundaryTokenIDs: result.uncommittedBoundaryTokenIDs,
            kvPosition: result.kvPosition)
        return .published
    }

    /// `renderedPromptIDs` is nil for multimodal requests, where the rendered
    /// ids cannot establish identity: image placeholder tokens are the same
    /// token repeated whichever image they stand for.
    func match(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        renderedPromptIDs: [Int32]?,
        bridge: any ServerPromptContinuationBridge,
        family: ModelFamily = .gemma4
    ) -> ServerPromptCacheMatch {
        guard let entry else { return .miss(.noEntry) }
        guard entry.domain == domain else { return .miss(.domainChanged) }
        guard entry.tools == request.tools else { return .miss(.toolsChanged) }
        guard entry.kvPosition == entry.kvBackedTokenIDs.count,
              entry.kvPosition > 0,
              entry.uncommittedBoundaryTokenIDs.count == 1 else {
            return .miss(.unusableEntry)
        }

        guard let requestIdentities = Self.identities(for: request) else {
            return .miss(.missingImageIdentity)
        }

        // Rendered ids cannot identify an image, so the cheap prefix path is
        // refused whenever either side carries one. Keeping that decision here
        // rather than in the caller means the invariant holds for every caller.
        if let renderedPromptIDs,
           requestIdentities.allSatisfy(\.isEmpty),
           entry.inputImageIdentities.allSatisfy(\.isEmpty),
           renderedPromptIDs.count > entry.kvPosition,
           renderedPromptIDs.prefix(entry.kvPosition)
            .elementsEqual(entry.kvBackedTokenIDs) {
            return .hit(
                effectivePromptIDs: renderedPromptIDs,
                cachedPromptTokens: entry.kvPosition)
        }

        let inputCount = entry.inputMessages.count
        guard request.messages.count > inputCount + 1,
              request.messages.prefix(inputCount)
                .elementsEqual(entry.inputMessages),
              assistantMatches(
                request.messages[inputCount],
                entry.assistantTurn.message) else {
            return .miss(.historyDiverged)
        }
        guard requestIdentities.prefix(inputCount)
            .elementsEqual(entry.inputImageIdentities) else {
            return .miss(.imagesDiverged)
        }
        // The text bridge encoders cannot render an image, so a continuation
        // carrying one resumes by rendering just that turn - but only after a
        // clean end of turn. A `.maxTokens` entry holds a generated token
        // outside the KV that the bridge does not replay, and a `.toolCalls`
        // entry's boundary is a tool-response marker it does not emit; both
        // would resume onto a prompt the client never sent.
        if !requestIdentities.dropFirst(inputCount).allSatisfy(\.isEmpty) {
            guard entry.assistantTurn.rawStopReason == .endOfTurn else {
                return .miss(.unsupportedContinuation)
            }
            return .renderThenResume(cachedPromptTokens: entry.kvPosition)
        }
        let continuation = Array(request.messages.dropFirst(inputCount + 1))

        if entry.assistantTurn.message.toolCalls.isEmpty {
            return matchTextContinuation(
                entry: entry,
                continuation: continuation,
                bridge: bridge)
        }
        return matchToolContinuation(
            entry: entry,
            request: request,
            continuation: continuation,
            bridge: bridge,
            family: family)
    }

    private func assistantMatches(
        _ incoming: GFTokenizer.Message,
        _ cached: GFTokenizer.Message
    ) -> Bool {
        guard incoming.role == .assistant,
              cached.role == .assistant,
              incoming.toolCalls == cached.toolCalls,
              incoming.toolCallID == cached.toolCallID,
              incoming.name == cached.name else {
            return false
        }
        if !cached.toolCalls.isEmpty {
            return (incoming.content ?? "").isEmpty
                && (cached.content ?? "").isEmpty
        }
        return incoming.content == cached.content
    }

    private func matchTextContinuation(
        entry: ServerPromptCacheEntry,
        continuation: [GFTokenizer.Message],
        bridge: any ServerPromptContinuationBridge
    ) -> ServerPromptCacheMatch {
        guard continuation.count == 1,
              continuation[0].role == .user,
              let content = continuation[0].content,
              continuation[0].toolCalls.isEmpty,
              continuation[0].toolCallID == nil,
              entry.assistantTurn.rawStopReason == .endOfTurn
                || entry.assistantTurn.rawStopReason == .maxTokens else {
            return .miss(.unsupportedContinuation)
        }
        // Not `try?` discarded: as on the tool path, a bridge that fails to
        // render is a distinct and diagnosable condition, not the same as a
        // history that simply diverged.
        var bridgeIDs: [Int32]
        do {
            bridgeIDs = try bridge.encodeTextContinuation(userContent: content)
        } catch {
            return .miss(.bridgeRenderFailed)
        }
        if entry.assistantTurn.rawStopReason == .maxTokens {
            bridgeIDs = entry.uncommittedBoundaryTokenIDs + bridgeIDs
        } else if bridgeIDs.first != entry.uncommittedBoundaryTokenIDs.first {
            return .miss(.boundaryMismatch)
        }
        return .hit(
            effectivePromptIDs: entry.kvBackedTokenIDs + bridgeIDs,
            cachedPromptTokens: entry.kvPosition)
    }

    private func matchToolContinuation(
        entry: ServerPromptCacheEntry,
        request: ValidatedChatRequest,
        continuation: [GFTokenizer.Message],
        bridge: any ServerPromptContinuationBridge,
        family: ModelFamily
    ) -> ServerPromptCacheMatch {
        let calls = entry.assistantTurn.message.toolCalls
        // Which raw stop closes a cached tool turn is a family fact: Gemma's
        // tool template parks the stream on the tool-response marker, so its
        // tool turn ends `.toolCalls`; Qwen has no tool-result wait token and
        // closes every turn - tool calls included - on `im_end`, `.endOfTurn`.
        // The bridge-first check below still pins the family's boundary, so
        // accepting `.endOfTurn` here cannot resume onto another family's
        // prompt.
        let closesToolTurn: Bool
        switch family {
        case .gemma4: closesToolTurn = entry.assistantTurn.rawStopReason == .toolCalls
        case .qwen35Moe, .qwen4Moe:
            // S26: Qwen4 closes its turns on `im_end` like Qwen3.6 — no
            // tool-result wait token — so both Qwen families accept the
            // same closure here.
            closesToolTurn = entry.assistantTurn.rawStopReason == .endOfTurn
        }
        guard closesToolTurn,
              continuation.count == calls.count,
              zip(continuation, calls).allSatisfy({ message, call in
                  message.role == .tool
                    && message.toolCallID == call.id
                    && (message.name == nil || message.name == call.name)
                    && message.content != nil
                    && message.toolCalls.isEmpty
              }) else {
            return .miss(.unsupportedContinuation)
        }
        // Not `try?` discarded: a bridge that fails to render is a distinct and
        // diagnosable condition, not the same as a history that simply
        // diverged, and both would otherwise arrive as one anonymous miss.
        let bridgeIDs: [Int32]
        do {
            bridgeIDs = try bridge.encodeToolResultContinuation(
                cachedMessages: entry.inputMessages,
                assistant: entry.assistantTurn.message,
                incomingMessages: request.messages,
                tools: request.tools)
        } catch {
            return .miss(.bridgeRenderFailed)
        }
        guard bridgeIDs.first == entry.uncommittedBoundaryTokenIDs.first else {
            return .miss(.boundaryMismatch)
        }
        return .hit(
            effectivePromptIDs: entry.kvBackedTokenIDs + bridgeIDs,
            cachedPromptTokens: entry.kvPosition)
    }
}
