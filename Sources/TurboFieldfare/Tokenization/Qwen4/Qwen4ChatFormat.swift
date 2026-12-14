import Foundation

/// The Qwen4 chat format (plan 3.6): renders OpenAI-compatible conversations
/// into the reference's segment list, then tokenizes each segment on its own —
/// control segments recognize the control-token texts (248044...248319), data
/// segments never do — so tokens never fuse across a segment boundary and
/// control-token text inside user data stays text.
public struct Qwen4ChatFormat: Sendable {
    public let tokenizer: Qwen4Tokenizer

    public init(tokenizer: Qwen4Tokenizer) {
        self.tokenizer = tokenizer
    }

    // MARK: - Rendering

    /// The reference's `encode`: messages, tools, and options -> the segment
    /// list. Every effort has an instruction, so a `system` turn carrying
    /// "Reasoning effort is set to <effort>." always comes first, and the tool
    /// block (when present) is appended to that turn. Pure: no tokenizer
    /// needed until ``tokenIDs(for:)``.
    public static func segments(messages: [Qwen4ChatMessage],
                         tools: [QwenChatValue]? = nil,
                         options: Qwen4ChatOptions = Qwen4ChatOptions()) throws -> [Qwen4ChatSegment] {
        let effort = try options.resolvedEffort()
        var msgs = try Self.normalizeMessages(messages, preserveThinking: options.preserveThinking)
        let toolsNorm = try Self.normalizeTools(tools)

        // Reasoning-effort instructions in system messages (always present:
        // the normalization never yields a nil effort).
        msgs.insert(Qwen4ChatMessage(role: .system,
                                     content: .text("Reasoning effort is set to \(effort.rawValue).")),
                    at: 0)

        // Decide where tools go, synthesising a leading system turn if needed.
        // The effort turn is always a system turn, so the target is index 0;
        // the check mirrors the reference.
        var toolsTarget: Int?
        if !toolsNorm.isEmpty {
            if let first = msgs.first, first.role == .system {
                toolsTarget = 0
            } else {
                msgs.insert(Qwen4ChatMessage(role: .system, content: .text("")), at: 0)
                toolsTarget = 0
            }
        }

        var segs: [Qwen4ChatSegment] = []
        for (index, message) in msgs.enumerated() {
            switch message.role {
            case .system, .developer:
                try Self.renderSystem(&segs, message,
                                      toolsNorm: index == toolsTarget ? toolsNorm : nil)
            case .user:
                Self.renderUser(&segs, message)
            case .assistant:
                try Self.renderAssistant(&segs, message)
            case .tool:
                Self.renderTool(&segs, message)
            }
        }

        if options.addGenerationPrompt {
            Self.appendGenerationPrompt(&segs, effort: effort)
        }
        return segs
    }

    /// Messages, tools, and options -> token IDs (the reference's
    /// `render_tokens`).
    public func encode(messages: [Qwen4ChatMessage],
                       tools: [QwenChatValue]? = nil,
                       options: Qwen4ChatOptions = Qwen4ChatOptions()) throws -> [Int32] {
        try tokenIDs(for: try Self.segments(messages: messages, tools: tools, options: options))
    }

    /// The segment list -> token IDs (the reference's `to_tokens`).
    public func tokenIDs(for segments: [Qwen4ChatSegment]) throws -> [Int32] {
        var ids: [Int32] = []
        for segment in segments {
            ids.append(contentsOf: try segment.isSpecial
                ? tokenizer.encodeControl(segment.text)
                : tokenizer.encodeData(segment.text))
        }
        return ids
    }

    /// The reference's `render_string`, for debugging: the segment texts
    /// concatenated.
    public static func renderString(messages: [Qwen4ChatMessage],
                                    tools: [QwenChatValue]? = nil,
                                    options: Qwen4ChatOptions = Qwen4ChatOptions()) throws -> String {
        try segments(messages: messages, tools: tools, options: options)
            .map(\.text).joined()
    }

    // MARK: - Normalization

    /// The reference's `normalize_messages`: fold `developer` into `system`,
    /// drop assistant reasoning before the last user turn when
    /// ``Qwen4ChatOptions/preserveThinking`` is false, and align tool results
    /// with their calls. The input is not mutated.
    static func normalizeMessages(_ messages: [Qwen4ChatMessage],
                                  preserveThinking: Bool) throws -> [Qwen4ChatMessage] {
        var msgs = messages
        for index in msgs.indices where msgs[index].role == .developer {
            msgs[index].role = .system
        }
        if !preserveThinking {
            // A tool or system message does not begin a new user task. With no
            // user turn, retain all reasoning rather than guessing a history
            // boundary.
            let lastUser = msgs.indices.reversed().first { msgs[$0].role == .user } ?? -1
            for index in msgs.indices where index < lastUser && msgs[index].role == .assistant {
                msgs[index].reasoning = .none
            }
        }
        return reorderToolResults(msgs)
    }

    /// The reference's `_reorder_tool_results`: each run of consecutive tool
    /// messages is reordered to match the preceding assistant's `tool_calls`
    /// order when every result carries a matching `tool_call_id`; a run that
    /// cannot be fully matched (missing or unknown ids) is left untouched, and
    /// the result is idempotent. The reference also copies the matched call
    /// name into the result's `tool`/`name` metadata; that metadata is not
    /// rendered, so this port does not carry it.
    static func reorderToolResults(_ messages: [Qwen4ChatMessage]) -> [Qwen4ChatMessage] {
        var out: [Qwen4ChatMessage] = []
        var idIndex: [String: (position: Int, name: String)] = [:]
        var index = 0
        while index < messages.count {
            let message = messages[index]
            guard message.role == .tool else {
                if message.role == .assistant {
                    idIndex = toolCallIDIndex(message.toolCalls)
                }
                out.append(message)
                index += 1
                continue
            }
            var run: [(position: Int?, offset: Int, message: Qwen4ChatMessage)] = []
            var unresolved = false
            var offset = 0
            while index < messages.count, messages[index].role == .tool {
                let toolMessage = messages[index]
                let matched = toolMessage.toolCallID.flatMap { idIndex[$0] }
                if let matched {
                    run.append((matched.position, offset, toolMessage))
                } else {
                    unresolved = true
                    run.append((nil, offset, toolMessage))
                }
                offset += 1
                index += 1
            }
            if unresolved {
                out.append(contentsOf: run.map(\.message))
            } else {
                run.sort { lhs, rhs in
                    if lhs.position != rhs.position { return lhs.position! < rhs.position! }
                    return lhs.offset < rhs.offset
                }
                out.append(contentsOf: run.map(\.message))
            }
        }
        return out
    }

    /// The reference's `_tool_call_id_index`: call ids map to their rendered
    /// 1-based position; id-less entries are skipped and duplicate ids keep
    /// their first occurrence.
    static func toolCallIDIndex(_ toolCalls: [Qwen4ToolCall]) -> [String: (position: Int, name: String)] {
        var index: [String: (position: Int, name: String)] = [:]
        for (offset, call) in toolCalls.enumerated() {
            guard let callID = call.id, index[callID] == nil else { continue }
            index[callID] = (offset + 1, call.name)
        }
        return index
    }

    /// The reference's `_normalize_tools`: every tool becomes
    /// `{"type": "function", "function": ...}` with `type` first. A tool that
    /// already has that shape is kept as-is (key order included); one with
    /// only `function` or a bare schema is wrapped.
    static func normalizeTools(_ tools: [QwenChatValue]?) throws -> [QwenChatValue] {
        guard let tools, !tools.isEmpty else { return [] }
        var out: [QwenChatValue] = []
        for tool in tools {
            guard case .object(let pairs) = tool else {
                throw Qwen4ChatFormatError.unsupportedToolSpec(Qwen4ChatJSON.repr(tool))
            }
            let functionValue = pairs.first { $0.key == "function" }?.value
            let typeValue = pairs.first { $0.key == "type" }?.value
            if typeValue == .string("function"), functionValue != nil {
                out.append(tool)
            } else if let functionValue {
                out.append(.object([(key: "type", value: .string("function")),
                                    (key: "function", value: functionValue)]))
            } else {
                out.append(.object([(key: "type", value: .string("function")),
                                    (key: "function", value: tool)]))
            }
        }
        return out
    }

    // MARK: - Per-role rendering

    private static func renderSystem(_ segs: inout [Qwen4ChatSegment],
                                     _ message: Qwen4ChatMessage,
                                     toolsNorm: [QwenChatValue]?) throws {
        special(&segs, "\(Qwen4Tokenizer.imStartToken)system\n")
        var contentSegs: [Qwen4ChatSegment] = []
        renderContent(&contentSegs, message.content)
        segs.append(contentsOf: contentSegs)
        if let toolsNorm, !toolsNorm.isEmpty {
            // Zero-text cache anchors must not introduce a separator.
            if contentSegs.contains(where: { !$0.text.isEmpty }) {
                special(&segs, "\n\n")
            }
            renderToolsBlock(&segs, toolsNorm)
        }
        special(&segs, "\(Qwen4Tokenizer.imEndToken)\n")
    }

    private static func renderUser(_ segs: inout [Qwen4ChatSegment], _ message: Qwen4ChatMessage) {
        special(&segs, "\(Qwen4Tokenizer.imStartToken)user\n")
        renderContent(&segs, message.content)
        special(&segs, "\(Qwen4Tokenizer.imEndToken)\n")
    }

    private static func renderTool(_ segs: inout [Qwen4ChatSegment], _ message: Qwen4ChatMessage) {
        special(&segs, "\(Qwen4Tokenizer.imStartToken)tool\n")
        renderContent(&segs, message.content)
        // Association IDs and legacy tool-response wrappers are not rendered.
        special(&segs, "\n\(Qwen4Tokenizer.imEndToken)\n")
    }

    private static func renderAssistant(_ segs: inout [Qwen4ChatSegment],
                                        _ message: Qwen4ChatMessage) throws {
        special(&segs, "\(Qwen4Tokenizer.imStartToken)assistant\n")

        // Render the content into its own segment list, then canonicalize only
        // the outer data-text boundaries: generation-time leading or trailing
        // whitespace on a historical turn would otherwise re-encode to a
        // different token run and drift the prefix the cache keyed on. Internal
        // whitespace and tool arguments are untouched. The reference keeps
        // emptied segments for cache boundary flags; this port's data helper
        // never emits empty segments, so there is nothing to keep.
        var contentBlock: [Qwen4ChatSegment] = []
        renderContent(&contentBlock, message.content)
        contentBlock = Self.trimOuterDataText(contentBlock)

        // Every historical assistant turn has exactly one tight think block.
        // Empty reasoning is an empty block. The reference's `thinking_off`
        // flag only marks the closing tag untrainable; segments are identical.
        let reasoningText = pythonTrimmed(reasoningToText(message.reasoning))
        special(&segs, Qwen4Tokenizer.thinkToken)
        data(&segs, reasoningText)
        special(&segs, Qwen4Tokenizer.thinkEndToken)

        // Append calls directly after the normalized content.
        segs.append(contentsOf: contentBlock)
        for call in message.toolCalls {
            try appendToolCall(&segs, call)
        }

        special(&segs, Qwen4Tokenizer.imEndToken)
        special(&segs, "\n")
    }

    /// The reference's `_tool_call_segments`: TOOL_CALL is a real control
    /// token and a hard tokenizer boundary; everything between the two is one
    /// data segment, so its token IDs are exactly those obtained by
    /// continuously tokenizing the rendered text.
    private static func appendToolCall(_ segs: inout [Qwen4ChatSegment], _ call: Qwen4ToolCall) throws {
        let pairs = try normalizedArgumentPairs(call.arguments)
        var body = "\u{3C}function=" + call.name + ">\n"
        for (key, value) in pairs {
            // Keys are always strings; the reference's `_as_text` is the
            // identity on them.
            body += "\u{3C}parameter=" + key + ">\n"
            body += asText(value) + "\n\u{3C}/parameter>\n"
        }
        body += "\u{3C}/function>\n"
        special(&segs, "\(Qwen4Tokenizer.toolCallStartToken)\n")
        data(&segs, body)
        special(&segs, Qwen4Tokenizer.toolCallEndToken)
    }

    private static func renderToolsBlock(_ segs: inout [Qwen4ChatSegment],
                                         _ toolsNorm: [QwenChatValue]) {
        special(&segs,
                "# Tools\n\n"
                + "You may call one or more functions to assist with the user query.\n\n"
                + "You are provided with function signatures within \u{3C}tools>\u{3C}/tools> XML tags:\n"
                + "\u{3C}tools>\n")
        for tool in toolsNorm {
            data(&segs, Qwen4ChatJSON.dumps(tool))
            special(&segs, "\n")
        }
        special(&segs,
                "\u{3C}/tools>\n\nIf you choose to call a function, use exactly this format:\n")
        // Only TOOL_CALL has dedicated boundary tokens. Dynamic function and
        // parameter names intentionally follow Qwen's plaintext XML-ish form.
        special(&segs, "\(Qwen4Tokenizer.toolCallStartToken)\n")
        data(&segs,
             "\u{3C}function={function-name}>\n"
             + "\u{3C}parameter={parameter-name}>\n"
             + "{parameter-value}\n"
             + "\u{3C}/parameter>\n"
             + "\u{3C}/function>\n")
        special(&segs, Qwen4Tokenizer.toolCallEndToken)
    }

    /// The generation prompt (3.6): IM_START assistant + THINK, and the
    /// pre-filled /THINK when the effort is `off`. There is deliberately no
    /// padding newline.
    static func appendGenerationPrompt(_ segs: inout [Qwen4ChatSegment],
                                       effort: Qwen4ReasoningEffort) {
        special(&segs, "\(Qwen4Tokenizer.imStartToken)assistant\n")
        special(&segs, Qwen4Tokenizer.thinkToken)
        if effort == .off {
            special(&segs, Qwen4Tokenizer.thinkEndToken)
        }
    }

    /// The reference's `_render_content` for the text-only Qwen4 protocol
    /// (D12: images and other media are unavailable; the fixture converter
    /// rejects them earlier).
    private static func renderContent(_ segs: inout [Qwen4ChatSegment],
                                      _ content: Qwen4ChatMessage.Content) {
        switch content {
        case .none:
            return
        case .text(let text):
            data(&segs, text)
        case .parts(let parts):
            // Parts stay separate data segments; they are not fused.
            for part in parts { data(&segs, part) }
        }
    }

    // MARK: - Continuations

    /// Tokens to append after a completed assistant turn to start a new user
    /// turn — the Qwen4 counterpart of `QwenTokenizer.encodeTextContinuation`.
    ///
    /// The cached assistant turn ended on the model's IM_END stop token, which
    /// the runtime does not keep in the KV cache (nor the template's newline
    /// after it, which generation never reached), so the continuation re-emits
    /// IM_END, opens the user turn exactly the way ``segments`` renders one,
    /// and ends with the generation prompt for the requested effort. Every
    /// piece sits on a special-token boundary, so an encode of the joined
    /// history yields exactly the cached IDs plus this continuation.
    public func encodeTextContinuation(userContent: String,
                                       options: Qwen4ChatOptions = Qwen4ChatOptions()) throws -> [Int32] {
        let effort = try options.resolvedEffort()
        var segs: [Qwen4ChatSegment] = []
        Self.special(&segs, "\n")
        Self.renderUser(&segs, Qwen4ChatMessage(role: .user, content: .text(userContent)))
        Self.appendGenerationPrompt(&segs, effort: effort)
        let ids = try tokenIDs(for: segs)
        return [tokenizer.imEndID] + ids
    }

    /// Tokens to append after a cached assistant turn that ended in tool
    /// calls, once the tool results arrive — the Qwen4 counterpart of
    /// `QwenTokenizer.encodeToolResultContinuation`, with the same algorithm.
    ///
    /// Render the conversation with and without the incoming tool turns; the
    /// continuation is the suffix of the second render that follows the last
    /// tool-call block of the assistant turn. The Qwen4 assistant turn closes
    /// with IM_END (the stop token the runtime dropped) before the tool turns
    /// open, so the suffix starts at that IM_END. Uniqueness fallback as in
    /// Qwen3.6: when the two renders disagree before the call block, only a
    /// unique match of the exact block tokens is trusted.
    public func encodeToolResultContinuation(
        cachedMessages: [Qwen4ChatMessage],
        assistant: Qwen4ChatMessage,
        incomingMessages: [Qwen4ChatMessage],
        tools: [QwenChatValue]? = nil,
        options: Qwen4ChatOptions = Qwen4ChatOptions()
    ) throws -> [Int32] {
        var promptOptions = options
        promptOptions.addGenerationPrompt = true
        let prefix = try encode(messages: cachedMessages + [assistant],
                                tools: tools, options: promptOptions)
        let full = try encode(messages: incomingMessages, tools: tools, options: promptOptions)
        let callCount = assistant.toolCalls.count
        let starts = prefix.indices.filter { prefix[$0] == tokenizer.toolCallStartID }
        guard callCount > 0, starts.count >= callCount,
              let callEnd = prefix.lastIndex(of: tokenizer.toolCallEndID) else {
            throw Qwen4ChatFormatError.continuationBoundary(
                reason: "cached assistant tool-call boundary is missing")
        }
        let callStart = starts[starts.count - callCount]
        let callSequence = Array(prefix[callStart...callEnd])
        // A verbatim-repeated call renders an identical token sequence, so
        // requiring a unique match would drop the cache; the boundary is
        // positional when both renders agree through the call block.
        let suffixStart: Int
        if full.count > callEnd, full[...callEnd] == prefix[...callEnd] {
            suffixStart = callEnd + 1
        } else {
            let matches = full.subsequenceStartIndices(matching: callSequence)
            guard matches.count == 1 else {
                throw Qwen4ChatFormatError.continuationBoundary(
                    reason: "cached assistant tool-call boundary is ambiguous")
            }
            suffixStart = matches[0] + callSequence.count
        }
        let suffix = Array(full[suffixStart...])
        guard suffix.first == tokenizer.imEndID else {
            throw Qwen4ChatFormatError.continuationBoundary(
                reason: "tool-result continuation does not begin at the KV boundary")
        }
        return suffix
    }

    // MARK: - Helpers

    /// Scaffolding (control tokens recognized); empty text emits no segment.
    private static func special(_ segs: inout [Qwen4ChatSegment], _ text: String) {
        if !text.isEmpty { segs.append(Qwen4ChatSegment(text: text, isSpecial: true)) }
    }

    /// Data (control tokens never recognized -> anti-injection); empty text
    /// emits no segment.
    private static func data(_ segs: inout [Qwen4ChatSegment], _ text: String) {
        if !text.isEmpty { segs.append(Qwen4ChatSegment(text: text, isSpecial: false)) }
    }

    /// Canonicalize the outer data-text boundaries of a content block,
    /// stopping at the first control segment: strip the leading whitespace of
    /// the first non-empty data segment and the trailing whitespace of the
    /// last (reference `_render_assistant`).
    private static func trimOuterDataText(_ segs: [Qwen4ChatSegment]) -> [Qwen4ChatSegment] {
        var out = segs
        for index in out.indices {
            if out[index].text.isEmpty { continue }
            if out[index].isSpecial { break }
            out[index] = Qwen4ChatSegment(
                text: String(out[index].text.drop(while: isPythonWhitespace)),
                isSpecial: out[index].isSpecial)
            if !out[index].text.isEmpty { break }
        }
        for index in out.indices.reversed() {
            if out[index].text.isEmpty { continue }
            if out[index].isSpecial { break }
            out[index] = Qwen4ChatSegment(
                text: String(out[index].text.reversed().drop(while: isPythonWhitespace).reversed()),
                isSpecial: out[index].isSpecial)
            if !out[index].text.isEmpty { break }
        }
        return out
    }

    /// The reference's `_reasoning_to_text`: reasoning collapses to plain
    /// text; parts concatenate.
    private static func reasoningToText(_ reasoning: Qwen4ChatMessage.Reasoning) -> String {
        switch reasoning {
        case .none:
            return ""
        case .text(let text):
            return text
        case .parts(let parts):
            return parts.joined()
        }
    }

    /// The reference's `_normalize_arguments`: ordered `(key, value)` pairs
    /// from raw JSON text (OpenAI style), an object, or a list of objects
    /// (Hugging Face style).
    private static func normalizedArgumentPairs(
        _ arguments: Qwen4ToolArguments
    ) throws -> [(key: String, value: QwenChatValue)] {
        switch arguments {
        case .none:
            return []
        case .json(let raw):
            let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if text.isEmpty { return [] }
            let value: QwenChatValue
            do {
                value = try QwenChatValue.parseJSON(text)
            } catch {
                throw Qwen4ChatFormatError.invalidToolArguments(raw)
            }
            return try argumentPairs(fromParsed: value)
        case .value(let value):
            return try argumentPairs(fromParsed: value)
        }
    }

    private static func argumentPairs(
        fromParsed value: QwenChatValue
    ) throws -> [(key: String, value: QwenChatValue)] {
        switch value {
        case .object(let pairs):
            return pairs
        case .array(let items):
            // Each dict's items expand in order; duplicate keys are kept.
            var expanded: [(key: String, value: QwenChatValue)] = []
            for item in items {
                guard case .object(let objectPairs) = item else {
                    throw Qwen4ChatFormatError.unsupportedArgumentsElement(Qwen4ChatJSON.repr(item))
                }
                expanded.append(contentsOf: objectPairs)
            }
            return expanded
        default:
            throw Qwen4ChatFormatError.unsupportedArgumentsType(Qwen4ChatJSON.typeName(value))
        }
    }

    /// The reference's `_as_text`: strings stay text; every other value
    /// serializes as `json.dumps(ensure_ascii=False)`.
    private static func asText(_ value: QwenChatValue) -> String {
        if case .string(let text) = value { return text }
        return Qwen4ChatJSON.dumps(value)
    }

    private static func isPythonWhitespace(_ character: Character) -> Bool {
        character.unicodeScalars.allSatisfy { CharacterSet.whitespacesAndNewlines.contains($0) }
    }

    /// Python's `str.strip()`: whitespace from both ends.
    static func pythonTrimmed(_ text: String) -> String {
        String(text.drop(while: isPythonWhitespace)
            .reversed().drop(while: isPythonWhitespace).reversed())
    }
}

private extension Array where Element: Equatable {
    /// Start indices of every occurrence of `needle` (the Qwen3.6 continuation
    /// helper, spelled again here because the existing ones are private).
    func subsequenceStartIndices(matching needle: [Element]) -> [Int] {
        guard !needle.isEmpty, needle.count <= count else { return [] }
        return indices.dropLast(needle.count - 1).filter { start in
            self[start..<(start + needle.count)].elementsEqual(needle)
        }
    }
}
