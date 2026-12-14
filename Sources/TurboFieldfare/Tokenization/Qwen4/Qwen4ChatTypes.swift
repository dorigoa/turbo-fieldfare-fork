import Foundation

// MARK: - Errors

/// Errors thrown while normalizing or rendering a Qwen4 chat conversation.
///
/// The messages mirror the reference encoder's `ValueError` texts (plan 3.6),
/// including Python's `repr` spellings, so a caller sees the same complaint
/// the reference produces for the same input.
public enum Qwen4ChatFormatError: Error, CustomStringConvertible {
    /// A message role outside `system`, `developer`, `user`, `assistant`, `tool`.
    case unsupportedRole(String)
    /// A reasoning-effort name outside `off`, `low`, `high`, `xhigh`.
    case unsupportedReasoningEffort(String)
    /// An `(enableThinking, reasoningEffort)` pair outside the 3.6 mapping.
    case conflictingThinking(enableThinking: Bool, reasoningEffort: Qwen4ReasoningEffort)
    /// Tool-call argument text that is not valid JSON.
    case invalidToolArguments(String)
    /// A non-dict element of a list-of-dicts tool arguments.
    case unsupportedArgumentsElement(String)
    /// Tool arguments of a type the reference rejects (Python type spelling).
    case unsupportedArgumentsType(String)
    /// A tool spec that is neither a dict nor a function wrapper.
    case unsupportedToolSpec(String)
    /// A content part the Qwen4 text protocol does not render (D12: no images).
    case unsupportedContentPart(String)
    /// A continuation boundary the cached turn does not expose.
    case continuationBoundary(reason: String)

    public var description: String {
        switch self {
        case .unsupportedRole(let role):
            return "unsupported message role: \(Qwen4PythonRepr.string(role)), "
                + "expected ('system', 'user', 'assistant', 'tool')"
        case .unsupportedReasoningEffort(let effort):
            return "unsupported reasoning_effort value: \(Qwen4PythonRepr.string(effort)), "
                + "expected one of ('xhigh', 'high', 'low', 'off')"
        case .conflictingThinking(let enableThinking, let reasoningEffort):
            // The reference formats this with an f-string `{enable_thinking=}
            // {reasoning_effort=} `: Python bool spellings and a trailing space.
            let flag = enableThinking ? "True" : "False"
            return "conflict thinking settings: enable_thinking=\(flag) "
                + "reasoning_effort='\(reasoningEffort.rawValue)' "
        case .invalidToolArguments(let raw):
            return "tool arguments not valid JSON: \(Qwen4PythonRepr.string(raw))"
        case .unsupportedArgumentsElement(let item):
            return "list argument element must be dict, got \(item)"
        case .unsupportedArgumentsType(let typeName):
            return "unsupported arguments type: \(typeName)"
        case .unsupportedToolSpec(let spec):
            return "unsupported tool spec: \(spec)"
        case .unsupportedContentPart(let partType):
            return "unsupported content part type: \(Qwen4PythonRepr.string(partType))"
        case .continuationBoundary(let reason):
            return reason
        }
    }
}

/// Python's `repr` for a string, as it appears in the reference's error texts:
/// single quotes (double when the text holds `'` but no `"`), `\\`, `\'`,
/// `\n`, `\r`, `\t` escapes, `\xNN` for other C0/DEL characters, and printable
/// non-ASCII characters verbatim.
enum Qwen4PythonRepr {
    static func string(_ text: String) -> String {
        let quote: Character = text.contains("'") && !text.contains("\"") ? "\"" : "'"
        var out = String(quote)
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"":
                if quote == "\"" { out += "\\\"" } else { out.unicodeScalars.append(scalar) }
            case "'":
                if quote == "'" { out += "\\'" } else { out.unicodeScalars.append(scalar) }
            case "\\":
                out += "\\\\"
            case "\n":
                out += "\\n"
            case "\r":
                out += "\\r"
            case "\t":
                out += "\\t"
            default:
                if scalar.value < 0x20 || scalar.value == 0x7F {
                    out += String(format: "\\x%02x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out + String(quote)
    }
}

// MARK: - Reasoning effort

/// The native Qwen4 reasoning effort (D11), with the reference's supported
/// order kept for the error texts.
public enum Qwen4ReasoningEffort: String, Sendable, CaseIterable, Equatable {
    case off
    case low
    case high
    case xhigh

    /// The reference's `SUPPORTED_REASONING_EFFORTS` order.
    static let supportedOrder: [Qwen4ReasoningEffort] = [.xhigh, .high, .low, .off]

    /// Parse a raw effort name (CLI, server, template kwargs), throwing the
    /// reference's `ValueError` text for unknown names.
    public init(rawName: String) throws {
        guard let effort = Qwen4ReasoningEffort(rawValue: rawName) else {
            throw Qwen4ChatFormatError.unsupportedReasoningEffort(rawName)
        }
        self = effort
    }
}

// MARK: - Options

/// The knobs of one `Qwen4ChatFormat` render: whether to append the generation
/// prompt, the thinking controls, and whether historical assistant reasoning
/// survives normalization.
public struct Qwen4ChatOptions: Sendable, Equatable {
    /// Append `IM_START assistant` + `THINK` (and `/THINK` when the effort is
    /// `off`) after the last message, priming generation.
    public var addGenerationPrompt: Bool
    /// `chat_template_kwargs.enable_thinking` of the reference.
    public var enableThinking: Bool?
    /// The native effort request; `nil` leaves the decision to
    /// ``resolvedEffort()``.
    public var reasoningEffort: Qwen4ReasoningEffort?
    /// When false, assistant reasoning before the last user turn is dropped
    /// (3.6, `preserve_thinking`).
    public var preserveThinking: Bool

    public init(addGenerationPrompt: Bool = false,
                enableThinking: Bool? = nil,
                reasoningEffort: Qwen4ReasoningEffort? = nil,
                preserveThinking: Bool = true) {
        self.addGenerationPrompt = addGenerationPrompt
        self.enableThinking = enableThinking
        self.reasoningEffort = reasoningEffort
        self.preserveThinking = preserveThinking
    }

    /// The reference's `normalize_thinking_controls`: the
    /// `(enableThinking, reasoningEffort)` mapping of 3.6, throwing
    /// ``Qwen4ChatFormatError/conflictingThinking(enableThinking:reasoningEffort:)``
    /// on invalid combinations.
    public func resolvedEffort() throws -> Qwen4ReasoningEffort {
        switch (enableThinking, reasoningEffort) {
        case (nil, nil):
            return .high
        case (nil, .some(let effort)):
            return effort
        case (.some(false), nil), (.some(false), .some(.off)):
            return .off
        case (.some(false), .some(let effort)):
            throw Qwen4ChatFormatError.conflictingThinking(
                enableThinking: false, reasoningEffort: effort)
        case (.some(true), nil):
            return .high
        case (.some(true), .some(.off)):
            throw Qwen4ChatFormatError.conflictingThinking(
                enableThinking: true, reasoningEffort: .off)
        case (.some(true), .some(let effort)):
            return effort
        }
    }
}

// MARK: - Messages

/// One chat message in the shape the Qwen4 reference accepts: a role, text
/// content (a string or text parts; images are unavailable, D12), assistant
/// reasoning, tool calls, and the `tool_call_id` that associates a tool result
/// with its call.
public struct Qwen4ChatMessage: Sendable {
    public enum Role: String, Sendable {
        case system
        /// Rendered as a `system` turn (3.6).
        case developer
        case user
        case assistant
        case tool

        /// Parse a raw role name, throwing the reference's `ValueError` text
        /// for unknown roles.
        public init(rawName: String) throws {
            guard let role = Role(rawValue: rawName) else {
                throw Qwen4ChatFormatError.unsupportedRole(rawName)
            }
            self = role
        }
    }

    /// Text content: absent, a plain string, or text parts rendered one data
    /// segment each (they are not fused, as in the reference).
    public enum Content: Sendable, Equatable {
        case none
        case text(String)
        case parts([String])
    }

    /// The assistant reasoning inside the think block. `.none` and `.text("")`
    /// render the same empty think block. Parts concatenate like the
    /// reference's text-part reasoning.
    public enum Reasoning: Sendable, Equatable {
        case none
        case text(String)
        case parts([String])
    }

    public var role: Role
    public var content: Content
    public var reasoning: Reasoning
    public var toolCalls: [Qwen4ToolCall]
    public var toolCallID: String?

    public init(role: Role,
                content: Content = .none,
                reasoning: Reasoning = .none,
                toolCalls: [Qwen4ToolCall] = [],
                toolCallID: String? = nil) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
    }
}

/// One assistant tool call: the opaque id used to associate the result, the
/// function name, and the arguments in any accepted shape.
public struct Qwen4ToolCall: Sendable {
    public var id: String?
    public var name: String
    public var arguments: Qwen4ToolArguments

    public init(id: String? = nil,
                name: String,
                arguments: Qwen4ToolArguments = .none) {
        self.id = id
        self.name = name
        self.arguments = arguments
    }
}

/// Tool-call arguments in any of the shapes the reference accepts.
public enum Qwen4ToolArguments: Sendable {
    /// Absent or null: an empty parameter list.
    case none
    /// Raw JSON text (OpenAI style), parsed with object key order preserved
    /// when the call renders.
    case json(String)
    /// An already parsed value (Hugging Face style): an object renders its
    /// ordered pairs; an array of objects expands in order.
    case value(QwenChatValue)
}

// MARK: - Segments

/// One piece of the rendered conversation. A control segment (`isSpecial`)
/// recognizes the control-token texts 248044...248319; a data segment never
/// does, so control-token text inside user data stays text (3.6).
public struct Qwen4ChatSegment: Sendable, Equatable {
    public let text: String
    public let isSpecial: Bool

    public init(text: String, isSpecial: Bool) {
        self.text = text
        self.isSpecial = isSpecial
    }
}
