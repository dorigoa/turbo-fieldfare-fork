import Foundation
import TurboFieldfare

/// The conversions between the server's request surface and the Qwen4 chat
/// format (S26, step 4).
///
/// The validator speaks in `GFTokenizer.Message` and
/// `GFTokenizer.FunctionDefinition` for every family; `Qwen4ChatFormat`
/// renders its own message and tool shapes. The conversions mirror the
/// Qwen3.6 tokenizer's private mapping (`QwenTokenizer.chatMessage` /
/// `toolSpec`): roles pass through by name, historical tool calls carry
/// their id, name and JSON arguments, and a tool schema becomes
/// `{"type": "function", "function": ...}` with `type` first.
enum ServerQwen4Chat {

    /// The validated request's messages in the Qwen4 chat shape. A message
    /// keeps its text content, its historical tool calls, and the
    /// `tool_call_id` that associates a tool result; the role sets are
    /// identical across the two types.
    static func messages(_ messages: [GFTokenizer.Message]) throws -> [Qwen4ChatMessage] {
        try messages.map(message)
    }

    /// One message in the Qwen4 chat shape (the prompt cache's bridge
    /// converts its cached assistant turn one message at a time).
    static func message(_ message: GFTokenizer.Message) throws -> Qwen4ChatMessage {
        guard let role = Qwen4ChatMessage.Role(rawValue: message.role.rawValue) else {
            throw ServerRequestError.invalid(
                message: "unknown message role: \(message.role.rawValue)",
                param: "messages", code: "invalid_value")
        }
        return Qwen4ChatMessage(
            role: role,
            content: message.content.map { .text($0) } ?? .none,
            toolCalls: try message.toolCalls.map { call in
                Qwen4ToolCall(
                    id: call.id,
                    name: call.name,
                    arguments: .json(try call.arguments.encoded()))
            },
            toolCallID: message.toolCallID)
    }

    /// The token ID that routes a stream tail through the Qwen4 decoder
    /// without touching its state: no control ID is negative, so the
    /// decoder treats the sentinel as "carry on in the state in effect"
    /// (the CLI's `qwen4TailSentinelTokenID`, S25).
    static let tailSentinelTokenID: Int32 = -1

    /// One tool schema in the shape the chat format consumes, with the key
    /// order the Qwen3.6 template goldens render (`type` first, then
    /// `function`).
    static func toolSpec(_ tool: GFTokenizer.FunctionDefinition) -> QwenChatValue {
        .object([
            (key: "type", value: .string("function")),
            (key: "function", value: .object([
                (key: "name", value: .string(tool.name)),
                (key: "description", value: .string(tool.description)),
                (key: "parameters", value: QwenChatValue(tool.parameters)),
            ])),
        ])
    }
}