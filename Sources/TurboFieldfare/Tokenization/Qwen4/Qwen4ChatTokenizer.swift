import Foundation

// MARK: - Streaming

/// The Qwen4 detokenizer already has the streaming shape, so — like the
/// other family detokenizers — it adopts `StreamingDetokenizer` with an
/// empty conformance (D13).
extension Qwen4Detokenizer: StreamingDetokenizer {}

// MARK: - ChatTokenizer

/// The Qwen4 conformance of the family-agnostic generation surface (D13,
/// S24): the shared completion loop, the server, and the conversations ask
/// only this of the family.
///
/// Generation stops on `<|im_end|>` (248046) and `<|endoftext|>` (248044),
/// the pair Qwen3.6 stops on, and a turn closes on `im_end`, so — like
/// Qwen3.6 — there is no tool-result wait ID. Streaming skips control
/// tokens and treats the structural markers as barriers, so held text never
/// crosses a marker.
extension Qwen4Tokenizer: ChatTokenizer {
    /// A turn closes on `<|im_end|>`, the Qwen EOS (3.6 table).
    public var endOfTurnID: Int32 { imEndID }

    /// `nil` like Qwen3.6: the family waits for a tool result on the turn
    /// boundary, not on a response marker (D13).
    public var toolResultWaitID: Int32? { nil }

    /// The markers that structure assistant output: the chat turns, the
    /// think block, and the tool blocks. Qwen4 has no tool-response
    /// markers, so this is the Qwen3.6 set minus those two.
    public var structuralMarkerIDs: Set<Int32> {
        [imStartID, imEndID, toolCallStartID, toolCallEndID,
         thinkID, thinkEndID]
    }

    /// Qwen has no BOS (D10): `addBOS` is ignored — the parameter exists
    /// only to keep one encode signature across families (D13). Text takes
    /// the data path, so control-token text inside user data stays text.
    public func encode(_ text: String, addBOS: Bool) -> [Int32] {
        _ = addBOS
        // The pinned pre-tokenizer pattern is verified at load (D10); a
        // compile failure here is a pinned-pattern bug, and the runtime
        // fails closed rather than encoding the text wrong.
        return try! encodeData(text)
    }

    /// `skipSpecialTokens` maps onto the control-token filter: the Qwen4
    /// counterpart of the library's `decode(skipSpecialTokens: true)`.
    public func decode(_ ids: [Int32], skipSpecialTokens: Bool) -> String {
        decode(ids, skipControlTokens: skipSpecialTokens)
    }

    /// Qwen4 generation must drop the control tokens, so the detokenizer
    /// runs in skip mode even though `decode` keeps them by default; the
    /// barrier flush keeps held bytes from crossing a marker (the Qwen3.6
    /// choice, adopted here).
    public func makeStreamingDetokenizer(barrierTokenIDs: Set<Int32>) -> any StreamingDetokenizer {
        Qwen4Detokenizer(tokenizer: self, skipControlTokens: true,
                         barrierTokenIDs: barrierTokenIDs)
    }
}