import TurboFieldfare

/// The family facts the request and session branches ask about (S26).
///
/// The checks that read `family == .qwen35Moe` before Qwen4 existed asked
/// whether the loaded model speaks the Qwen chat surface; Qwen4 does, so
/// the answer is a family property, not a single-family comparison. Gemma
/// is the only family that is not.
extension ModelFamily {
    /// The family speaks the Qwen chat surface: ChatML-style turns with a
    /// thinking frame, tool calls the stream parser closes, and every turn
    /// — tool calls included — closes on `im_end` (`.endOfTurn`), with no
    /// tool-result wait token. Qwen3.6 and Qwen4 answer true; Gemma answers
    /// false: its tool template parks the stream on the tool-response
    /// marker (`.toolCalls`) and it has no thinking frame.
    var hasQwenChatFormat: Bool { self == .qwen35Moe || self == .qwen4Moe }

    /// D12: the family is served text-only — no image tower and no
    /// companion vision pack — so an image request is refused with a clear
    /// 400 instead of being accepted and then ignored. Today the same
    /// families as ``hasQwenChatFormat``; the fact is kept separate
    /// because vision is a Gemma capability, not a chat-format one.
    var servesTextOnly: Bool { self != .gemma4 }
}