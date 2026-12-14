import Foundation

/// Errors of the Qwen4 assistant response parser. The messages match the
/// reference `parse_assistant_response_ids` (plan 3.6, "Risposta del
/// modello"): an incomplete think or tool block names the control ID that
/// never arrived, and a tool block whose IDs are complete but whose inner
/// markup does not fit the reference regexes is invalid.
public enum Qwen4ResponseParserError: Error, Equatable {
    /// The block opened but its closing control token ID never appeared.
    /// The payload is the closing control-token text (THINK end or the
    /// tool-call end), with its first character escaped as in plan 2.1.
    case incompleteBlock(String)
    /// The IDs between a tool-call start and its end are complete, but the
    /// inner function/parameter markup does not fullmatch the reference
    /// regexes.
    case invalidToolCallMarkup

    public static func == (lhs: Qwen4ResponseParserError,
                           rhs: Qwen4ResponseParserError) -> Bool {
        switch (lhs, rhs) {
        case (.incompleteBlock(let a), .incompleteBlock(let b)): return a == b
        case (.invalidToolCallMarkup, .invalidToolCallMarkup): return true
        default: return false
        }
    }
}

extension Qwen4ResponseParserError: CustomStringConvertible {
    public var description: String {
        switch self {
        case .incompleteBlock(let tag):
            return "incomplete assistant block: missing \(tag) control ID"
        case .invalidToolCallMarkup:
            return "invalid tool-call function/parameter markup"
        }
    }
}

/// One parsed tool call: the function name and its arguments in document
/// order. Values follow plan 3.6: with the tool schema, conversion like
/// `_decode_value` of the reference detector (`string` stays text,
/// `integer` converts, ...); without it, `json.loads` when the text is valid
/// JSON, otherwise the raw text.
public struct Qwen4ParsedToolCall: Sendable {
    public let name: String
    /// Ordered key/value pairs; a repeated key keeps the first position and
    /// the last value, like a Python dict built by assignment.
    public let arguments: [(key: String, value: QwenChatValue)]

    public init(name: String, arguments: [(key: String, value: QwenChatValue)]) {
        self.name = name
        self.arguments = arguments
    }
}

extension Qwen4ParsedToolCall: Equatable {
    public static func == (lhs: Qwen4ParsedToolCall,
                           rhs: Qwen4ParsedToolCall) -> Bool {
        guard lhs.name == rhs.name, lhs.arguments.count == rhs.arguments.count
        else { return false }
        for (left, right) in zip(lhs.arguments, rhs.arguments)
        where left.key != right.key || left.value != right.value { return false }
        return true
    }
}

/// The parsed fields of one generated assistant body, the Swift shape of
/// `parse_assistant_response_ids`: `reasoningContent` is `nil` when the body
/// does not start with the THINK control, `content` is `nil` when there is no
/// text outside the tool blocks, and `toolCalls` keeps generation order.
public struct Qwen4ParsedResponse: Sendable, Equatable {
    public let reasoningContent: String?
    public let content: String?
    public let toolCalls: [Qwen4ParsedToolCall]

    public init(reasoningContent: String?,
                content: String?,
                toolCalls: [Qwen4ParsedToolCall]) {
        self.reasoningContent = reasoningContent
        self.content = content
        self.toolCalls = toolCalls
    }
}

/// Parses a generated assistant body whose boundaries are control token IDs
/// (THINK, /THINK, TOOL_CALL, /TOOL_CALL, IM_END; plan 3.6). The IDs
/// delimit the call; the inner function/parameter markup is XML-ish and is
/// parsed with the reference regexes. Terminal IM_END is optional; text
/// after the first IM_END is ignored. Mirrors `parse_assistant_response_ids`
/// of `encoding_qwen4.py`.
public struct Qwen4ResponseParser: Sendable {
    public init() {}

    /// - Parameters:
    ///   - ids: the generated body IDs, starting where the runtime prefill
    ///     left off (the body may start with the THINK control itself).
    ///   - tokenizer: source of the control token IDs.
    ///   - decode: decodes an ID slice to text, control tokens included
    ///     (the reference `tokenizer.decode` is lossless).
    ///   - tools: tool schemas for typed argument conversion; `nil` parses
    ///     every value with `json.loads`-or-text.
    public func parse(_ ids: [Int32],
                      tokenizer: Qwen4Tokenizer,
                      decode: ([Int32]) -> String,
                      tools: [QwenChatValue]? = nil) throws -> Qwen4ParsedResponse {
        // The terminal IM_END is optional and truncates the body.
        var body = ids
        if let end = body.firstIndex(of: tokenizer.imEndID) {
            body = Array(body[..<end])
        }

        var reasoning: String?
        var start = 0
        if body.first == tokenizer.thinkID {
            let close = try Self.close(of: tokenizer.thinkEndID,
                                       tag: Self.thinkEndTag, in: body, from: 1)
            reasoning = decode(Array(body[1..<close]))
            start = close + 1
        }

        let firstCall = body[start...].firstIndex(of: tokenizer.toolCallStartID)
        let prefix = decode(Array(body[start..<(firstCall ?? body.endIndex)]))
        var calls: [Qwen4ParsedToolCall] = []
        guard let opening = firstCall else {
            return Qwen4ParsedResponse(reasoningContent: reasoning,
                                       content: prefix.isEmpty ? nil : prefix,
                                       toolCalls: calls)
        }

        var position = opening
        while position < body.count {
            let close = try Self.close(of: tokenizer.toolCallEndID,
                                       tag: Self.toolCallEndTag, in: body,
                                       from: position + 1)
            // The IDs delimit the call; the inner markup must fullmatch the
            // reference regex over TOOL_CALL + text + /TOOL_CALL.
            let envelope = Self.toolCallStartTag
                + decode(Array(body[(position + 1)..<close]))
                + Self.toolCallEndTag
            let (name, argumentTexts) = try Self.matchToolCall(envelope)
            calls.append(Qwen4ParsedToolCall(name: name,
                                             arguments: Self.arguments(
                                                argumentTexts,
                                                name: name, tools: tools)))
            position = body[(close + 1)...]
                .firstIndex(of: tokenizer.toolCallStartID) ?? body.endIndex
        }
        return Qwen4ParsedResponse(reasoningContent: reasoning,
                                   content: prefix.isEmpty ? nil : prefix,
                                   toolCalls: calls)
    }

    // MARK: - Reference regexes

    /// Control-token texts with the first character escaped (plan 2.1). The
    /// error messages and the tool-call envelope use these verbatim.
    static let thinkEndTag = "\u{3C}/think>"
    static let toolCallStartTag = "\u{3C}tool_call>"
    static let toolCallEndTag = "\u{3C}/tool_call>"

    /// The two reference regexes, compiled once. `NSRegularExpression` is
    /// immutable after init, so the box is safe to share.
    private final class Regexes: @unchecked Sendable {
        /// The tool-call envelope (TOOL_CALL marker, newline, function tag,
        /// body, function close, newline, /TOOL_CALL marker), fullmatch, dot
        /// matches newlines: groups 1 (name) and 2 (body), in that order.
        let toolCall: NSRegularExpression
        /// One parameter tag, every match in order, dot matches newlines:
        /// groups 1 (key) and 2 (value), in that order.
        let parameter: NSRegularExpression

        init() throws {
            toolCall = try NSRegularExpression(
                pattern: "\u{3C}tool_call>\r?\n<function=(?<name>.*?)>\r?\n"
                    + "(?<body>.*?)</function>\r?\n"
                    + "\u{3C}/tool_call>",
                options: [.dotMatchesLineSeparators])
            parameter = try NSRegularExpression(
                pattern: "(?:^|\r?\n)<parameter=(?<key>.*?)>\r?\n"
                    + "(?<value>.*?)\r?\n</parameter>",
                options: [.dotMatchesLineSeparators])
        }
    }

    private static let regexes = try! Regexes()

    /// The function name and the raw argument texts of one tool-call
    /// envelope, in document order. Throws `.invalidToolCallMarkup` when
    /// the envelope does not fullmatch.
    static func matchToolCall(_ text: String) throws -> (String, [(String, String)]) {
        let range = NSRange(text.startIndex..., in: text)
        guard let match = regexes.toolCall.firstMatch(in: text, range: range),
              match.range.location == 0,
              match.range.length == range.length,
              let nameRange = Range(match.range(at: 1), in: text),
              let bodyRange = Range(match.range(at: 2), in: text)
        else { throw Qwen4ResponseParserError.invalidToolCallMarkup }
        let name = String(text[nameRange])
        let body = String(text[bodyRange])
        var arguments: [(String, String)] = []
        regexes.parameter.enumerateMatches(
            in: body, range: NSRange(body.startIndex..., in: body)
        ) { result, _, _ in
            guard let result,
                  let keyRange = Range(result.range(at: 1), in: body),
                  let valueRange = Range(result.range(at: 2), in: body)
            else { return }
            arguments.append((String(body[keyRange]), String(body[valueRange])))
        }
        return (name, arguments)
    }

    // MARK: - Values (plan 3.6)

    /// Argument values: with the tool schema, `_decode_value` conversion;
    /// without it, strict JSON when the text parses, otherwise the text.
    static func arguments(_ pairs: [(String, String)],
                          name: String,
                          tools: [QwenChatValue]?) -> [(key: String, value: QwenChatValue)] {
        let properties = tools.flatMap { Self.properties(ofFunction: name, in: $0) } ?? [:]
        var ordered: [(key: String, value: QwenChatValue)] = []
        for (key, raw) in pairs {
            let value = Self.decodeValue(raw, schema: properties[key])
            if let index = ordered.firstIndex(where: { $0.key == key }) {
                ordered[index] = (key, value)
            } else {
                ordered.append((key, value))
            }
        }
        return ordered
    }

    /// `_decode_value`: `string` keeps the raw text; the other kinds accept
    /// only the matching JSON shape and fall back to the raw text.
    static func decodeValue(_ raw: String, schema: QwenChatValue?) -> QwenChatValue {
        let kind = schemaType(schema)
        if kind == "string" { return .string(raw) }
        guard let parsed = try? QwenChatValue.parseJSON(raw) else { return .string(raw) }
        switch kind {
        case "integer":
            switch parsed {
            case .int: return parsed
            case .double(let value) where value.isFinite && value.rounded() == value:
                return .int(Int64(value))
            default: return .string(raw)
            }
        case "number":
            switch parsed {
            case .int, .double: return parsed
            default: return .string(raw)
            }
        case "boolean":
            return parsed.isBool ? parsed : .string(raw)
        case "object":
            return parsed.isObject ? parsed : .string(raw)
        case "array":
            return parsed.isArray ? parsed : .string(raw)
        case "null":
            return parsed == .null ? parsed : .string(raw)
        default:
            return parsed
        }
    }

    /// `_schema_type`: small JSON-Schema type inference, enough for OpenAI
    /// tool parameters.
    static func schemaType(_ schema: QwenChatValue?) -> String? {
        guard case .object(let fields)? = schema else { return nil }
        func field(_ key: String) -> QwenChatValue? {
            fields.first { $0.key == key }?.value
        }
        if case .string(let direct)? = field("type") {
            return direct.lowercased()
        }
        if case .array(let types)? = field("type") {
            for item in types {
                if case .string(let name) = item, name.lowercased() != "null" {
                    return name.lowercased()
                }
            }
            return "null"
        }
        for unionKey in ["anyOf", "oneOf"] {
            if case .array(let choices)? = field(unionKey) {
                for choice in choices {
                    if let type = schemaType(choice), type != "null" { return type }
                }
                return nil
            }
        }
        if field("properties") != nil { return "object" }
        if field("items") != nil { return "array" }
        if case .array(let values)? = field("enum") {
            let present = values.filter { $0 != .null }
            if present.isEmpty { return "null" }
            if present.allSatisfy({ if case .string = $0 { return true }; return false }) {
                return "string"
            }
            if present.allSatisfy({ if case .bool = $0 { return true }; return false }) {
                return "boolean"
            }
            if present.allSatisfy({ if case .int = $0 { return true }; return false }) {
                return "integer"
            }
            if present.allSatisfy({
                switch $0 {
                case .int, .double: return true
                default: return false
                }
            }) { return "number" }
        }
        return nil
    }

    /// `_properties`: the `parameters.properties` object of the tool with
    /// this function name, empty when there is no matching schema.
    static func properties(ofFunction name: String,
                           in tools: [QwenChatValue]) -> [String: QwenChatValue] {
        for tool in tools {
            guard case .object(let fields) = tool,
                  case .string(let type)? = fields.first(where: { $0.key == "type" })?.value,
                  type == "function",
                  case .object(let functionFields)? = fields.first(where: { $0.key == "function" })?.value,
                  case .string(let functionName)? = functionFields.first(where: { $0.key == "name" })?.value,
                  functionName == name,
                  let parameters = functionFields.first(where: { $0.key == "parameters" })?.value,
                  case .object(let parameterFields) = parameters,
                  let properties = parameterFields.first(where: { $0.key == "properties" })?.value,
                  case .object(let pairs) = properties
            else { continue }
            var result: [String: QwenChatValue] = [:]
            for pair in pairs { result[pair.key] = pair.value }
            return result
        }
        return [:]
    }

    // MARK: - Helpers

    /// The first occurrence of `id` at or after `start`, or the reference
    /// "incomplete assistant block" error naming `tag`.
    static func close(of id: Int32, tag: String, in body: [Int32],
                      from start: Int) throws -> Int {
        guard let found = body[start...].firstIndex(of: id) else {
            throw Qwen4ResponseParserError.incompleteBlock(tag)
        }
        return found
    }
}

extension QwenChatValue {
    /// Shape tests for `_decode_value`, spelled out because the enum cases
    /// carry different payloads.
    var isBool: Bool { if case .bool = self { return true }; return false }
    var isObject: Bool { if case .object = self { return true }; return false }
    var isArray: Bool { if case .array = self { return true }; return false }
}