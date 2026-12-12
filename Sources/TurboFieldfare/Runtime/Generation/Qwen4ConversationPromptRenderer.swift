import Foundation

/// Qwen4: the same shape as `QwenConversationPromptRenderer`, with the
/// family's native reasoning effort (D11) instead of a Bool, and renders
/// through `Qwen4ChatFormat` (S11) instead of the tokenizer's template.
///
/// The effort is baked into both render calls and the assistant decoder's
/// seed, so a conversation's think frame, its continuations, and its stream
/// filter all agree on one setting — the invariant the Qwen3.6 renderer
/// keeps with `enableThinking`.
public struct Qwen4ConversationPromptRenderer: ConversationPromptRenderer {
    private let format: Qwen4ChatFormat
    /// The effort both render calls append to the generation prompt.
    public let reasoningEffort: Qwen4ReasoningEffort

    public init(tokenizer: Qwen4Tokenizer,
                reasoningEffort: Qwen4ReasoningEffort = .high) {
        self.format = Qwen4ChatFormat(tokenizer: tokenizer)
        self.reasoningEffort = reasoningEffort
    }

    public func firstTurnTokens(text: String) throws -> [Int32] {
        try format.encode(
            messages: [Qwen4ChatMessage(role: .user, content: .text(text))],
            options: Qwen4ChatOptions(addGenerationPrompt: true,
                                      reasoningEffort: reasoningEffort))
    }

    public func continuationTokens(userText: String) throws -> [Int32] {
        // The S11 continuation: it re-emits the IM_END the runtime dropped,
        // opens the user turn the way `segments` renders one, and ends with
        // the generation prompt for this renderer's effort.
        try format.encodeTextContinuation(
            userContent: userText,
            options: Qwen4ChatOptions(reasoningEffort: reasoningEffort))
    }

    /// The S12 decoder behind the string-shaped conversation protocol
    /// (S28 step 2). Qwen4's control tokens are IDs the streaming
    /// detokenizer skips, so the fragments alone cannot split reasoning
    /// from content: the adapter exposes the ID-driven feed and seeds the
    /// decoder with the generation prompt's THINK — and the pre-filled
    /// /THINK at effort `off` — the way the CLI (S25) and the server
    /// (S26) do. The app's conversation grants no tools, so a tool-call
    /// block the model emits anyway fails the turn through the thinking
    /// stream's closed error, like every other family's path here.
    public func makeAssistantDecoder() -> (any ConversationAssistantDecoder)? {
        Qwen4ConversationDecoderAdapter(tokenizer: format.tokenizer,
                                        effort: reasoningEffort)
    }
}

/// The string-protocol face of `Qwen4AssistantDecoder` for conversations.
///
/// `ConversationAssistantDecoder` feeds fragments, but Qwen4's boundaries
/// (THINK, /THINK, TOOL_CALL, /TOOL_CALL, IM_END) are control token IDs
/// that never surface as text, so a fragment alone cannot route a delta to
/// the right channel (D11). The adapter answers the protocol's
/// `consume(tokenID:delta:)` with the decoder's ID-driven feed — the
/// conversation loop forwards the progress event's ID — and routes the
/// ID-less tail flush through a non-control sentinel: no control ID is
/// negative, so the tail travels under the channel state in effect without
/// touching it (the CLI's and the server's sentinel, S25/S26).
final class Qwen4ConversationDecoderAdapter: ConversationAssistantDecoder,
                                              @unchecked Sendable {
    /// Routes an ID-less fragment under the state in effect: it matches no
    /// control token, so it only contributes its delta to that channel.
    static let tailSentinelTokenID: Int32 = -1

    private let inner: Qwen4AssistantDecoder

    var onReasoning: (@Sendable (String) -> Void)? {
        get { inner.onReasoning }
        set { inner.onReasoning = newValue }
    }

    init(tokenizer: Qwen4Tokenizer, effort: Qwen4ReasoningEffort) {
        let decoder = Qwen4AssistantDecoder(tokenizer: tokenizer)
        // The generation prompt's THINK — and the pre-filled /THINK at
        // effort `off` — were emitted by the prefill, not by the generation:
        // seed the decoder with them so it starts in the state the frame
        // left it in (the CLI's seed, S25). A fresh decoder throws only
        // from a poisoned state, so these seeds cannot fail.
        try! decoder.consume(tokenID: tokenizer.thinkID, delta: "")
        if effort == .off {
            try! decoder.consume(tokenID: tokenizer.thinkEndID, delta: "")
        }
        inner = decoder
    }

    /// The tail flush: the detokenizer's held remainder is the last fragment
    /// of the stream and no token carries it, so the sentinel routes it by
    /// the state in effect (S25).
    func consume(_ fragment: String) throws -> [StructuredAssistantEvent] {
        guard !fragment.isEmpty else { return [] }
        return try inner.consume(tokenID: Self.tailSentinelTokenID, delta: fragment)
    }

    func consume(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        try inner.consume(tokenID: tokenID, delta: delta)
    }

    /// The flush after the tail: throws when reasoning or a tool call is
    /// still open, like every other family's decoder at a stop boundary.
    func finish() throws -> [StructuredAssistantEvent] {
        try inner.finish()
    }
}