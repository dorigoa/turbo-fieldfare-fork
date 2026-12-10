import Foundation

/// Turns a streamed Qwen4 assistant generation into the same events the
/// Gemma decoder produces (`StructuredAssistantEvent.content` / `.toolCall`),
/// with the Qwen3.6 decoder's surface (`onReasoning`, `finish`,
/// `hasToolCalls`) but token-ID driven boundaries (plan 3.6): THINK, /THINK,
/// TOOL_CALL, /TOOL_CALL and IM_END are control token IDs, never text, so
/// control-token texts inside data never confuse the stream.
///
/// The state machine mirrors `parse_assistant_response_ids` of
/// `encoding_qwen4.py`:
/// - the body may start with the THINK control (the runtime prefill); then
///   reasoning runs to the first /THINK — a TOOL_CALL ID inside reasoning is
///   text for the reference and stays ignored here;
/// - reasoning never enters the event list (plan D11 and the S11 card forbid
///   new cases on the public enum): it surfaces through `onReasoning`;
/// - content is everything between /THINK and the first TOOL_CALL; text
///   between two tool calls is skipped, like the reference;
/// - a tool call closes on /TOOL_CALL: the accumulated body must fullmatch
///   the reference envelope regex, else `invalidToolCallMarkup`;
/// - IM_END stops the stream (text after it is ignored); an IM_END inside
///   reasoning or inside a tool call is the reference "incomplete assistant
///   block" error;
/// - `finish()` throws the same error when reasoning or a tool call is still
///   open.
///
/// `delta` follows the `StructuredAssistantDecoder` contract: the text the
/// detokenizer attributes to this token position; a control token normally
/// carries `""`, and a non-empty delta on a control token is text held back
/// from before the token, routed in the channel state in effect before the
/// token changes it. Like both decoders, once an error is raised the decoder
/// is poisoned: every further call throws again.
public final class Qwen4AssistantDecoder: @unchecked Sendable {
    private enum State {
        /// Waiting for the first token: THINK opens reasoning, anything else
        /// goes to content (or opens a tool call / stops).
        case beforeThink
        case reasoning
        case content
        /// Inside a tool call; `body` holds the text between the TOOL_CALL
        /// and /TOOL_CALL IDs.
        case toolBody(body: String)
        /// After a closed call: the reference skips text until the next
        /// TOOL_CALL, IM_END, or the end.
        case betweenCalls
        /// Past the first IM_END: everything is ignored.
        case stopped
    }

    private let tokenizer: Qwen4Tokenizer
    private let idGenerator: @Sendable () -> String
    private var state: State = .beforeThink
    private var emittedCalls = 0
    private var failed = false

    /// Reasoning text, streamed through here instead of the event list.
    public var onReasoning: (@Sendable (String) -> Void)?

    public init(tokenizer: Qwen4Tokenizer,
                idGenerator: @escaping @Sendable () -> String = {
                    "call_" + (0..<24).map { _ in String(format: "%x", UInt8.random(in: 0...15)) }.joined()
                }) {
        self.tokenizer = tokenizer
        self.idGenerator = idGenerator
    }

    /// Feed one streamed token; returns the events it completed.
    public func consume(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        guard !failed else { throw Qwen4ResponseParserError.invalidToolCallMarkup }

        // The first token decides the channel: THINK opens reasoning;
        // anything else follows the reference, which treats everything
        // before the first TOOL_CALL as content when there is no think
        // prefill.
        if case .beforeThink = state {
            state = tokenID == tokenizer.thinkID ? .reasoning : .content
        }

        // A non-empty delta on a control token is text the detokenizer held
        // back from BEFORE the token, so it belongs to the channel state in
        // effect now — route it before the token changes that state. Inside a
        // tool call the held bytes are part of the payload.
        var events: [StructuredAssistantEvent] = []
        switch state {
        case .content:
            if !delta.isEmpty { events.append(.content(delta)) }
        case .reasoning:
            if !delta.isEmpty { onReasoning?(delta) }
        case .toolBody(var body):
            body += delta
            state = .toolBody(body: body)
        case .beforeThink, .betweenCalls, .stopped:
            break
        }

        switch tokenID {
        case tokenizer.thinkEndID:
            // Reasoning ends at the first /THINK, wherever it lands; a
            // /THINK elsewhere is reference-visible text with no delta here.
            if case .reasoning = state { state = .content }
        case tokenizer.toolCallStartID:
            // A nested open inside a call is reference-visible text: the
            // stream contract gives control tokens no delta, so nothing to
            // route, and the envelope regex rejects the call at its close.
            if case .toolBody = state { break }
            if case .stopped = state { break }
            state = .toolBody(body: "")
        case tokenizer.toolCallEndID:
            // The reference only ever looks for a close after an open, so a
            // stray close is reference-visible text; with no delta contract
            // for control tokens it is ignored, except that closing a call
            // must find its body.
            if case .toolBody(let body) = state {
                state = .betweenCalls
                events.append(try finishToolCall(body))
            }
        case tokenizer.imEndID:
            switch state {
            case .reasoning:
                failed = true
                throw Qwen4ResponseParserError.incompleteBlock(
                    Qwen4ResponseParser.thinkEndTag)
            case .toolBody:
                failed = true
                throw Qwen4ResponseParserError.incompleteBlock(
                    Qwen4ResponseParser.toolCallEndTag)
            default:
                state = .stopped
            }
        default:
            break
        }
        return events
    }

    /// Flush at a stop boundary: throws when reasoning or a tool call is
    /// still open, like the reference on truncated IDs. Returns no events:
    /// every text delta was already routed when it arrived.
    public func finish() throws -> [StructuredAssistantEvent] {
        guard !failed else { throw Qwen4ResponseParserError.invalidToolCallMarkup }
        switch state {
        case .reasoning:
            failed = true
            throw Qwen4ResponseParserError.incompleteBlock(
                Qwen4ResponseParser.thinkEndTag)
        case .toolBody:
            failed = true
            throw Qwen4ResponseParserError.incompleteBlock(
                Qwen4ResponseParser.toolCallEndTag)
        case .beforeThink, .content, .betweenCalls, .stopped:
            return []
        }
    }

    public var hasToolCalls: Bool { emittedCalls > 0 }

    /// Close one tool call: the reference fullmatches the envelope regex over
    /// TOOL_CALL + body + /TOOL_CALL and parses the values without a schema
    /// (`json.loads`-or-text, plan 3.6).
    private func finishToolCall(_ body: String) throws -> StructuredAssistantEvent {
        let envelope = Qwen4ResponseParser.toolCallStartTag
            + body
            + Qwen4ResponseParser.toolCallEndTag
        let (name, argumentTexts) = try Qwen4ResponseParser.matchToolCall(envelope)
        let arguments = Qwen4ResponseParser.arguments(argumentTexts,
                                                      name: name, tools: nil)
        let object = JSONValue.object(Dictionary(
            uniqueKeysWithValues: arguments.map { ($0.key, Self.jsonValue($0.value)) }))
        emittedCalls += 1
        return .toolCall(ParsedToolCall(id: idGenerator(),
                                        name: name,
                                        arguments: object,
                                        argumentsJSON: try object.encoded()))
    }

    /// The event-level argument shape of a parsed value.
    private static func jsonValue(_ value: QwenChatValue) -> JSONValue {
        switch value {
        case .null: return .null
        case .bool(let flag): return .bool(flag)
        case .int(let integer): return .integer(integer)
        case .double(let double): return .number(double)
        case .string(let text): return .string(text)
        case .array(let items): return .array(items.map(jsonValue))
        case .object(let pairs):
            return .object(Dictionary(uniqueKeysWithValues:
                pairs.map { ($0.key, jsonValue($0.value)) }))
        }
    }
}