import Foundation
import Testing
@testable import TurboFieldfare

/// S11 exit criterion: `Qwen4ChatFormat` reproduces the S2 chat goldens
/// (`Tests/Qwen4Fixtures/chat/chat_golden.json`) 100% — segments and IDs —
/// and raises the expected errors.
///
/// The expectations are the fixture itself, never values transcribed into the
/// test body. The fixture is parsed with `QwenChatValue.parseJSON` (not
/// `JSONDecoder`) so tool schemas and argument objects keep their document
/// key order; in the committed file the first character of every control
/// marker is escaped (`<`), which JSON decodes to the same string the
/// format renders.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4ChatGoldenTests {
    /// Conversion problems inside the test itself; never the behavior under
    /// test.
    struct FixtureError: Error, CustomStringConvertible {
        let description: String
    }

    struct Case {
        let name: String
        let messages: [Qwen4ChatMessage]
        let tools: [QwenChatValue]?
        let options: Qwen4ChatOptions
        let segments: [(text: String, special: Bool)]?
        let ids: [Int32]?
        /// The raw fixture object, so the error cases can replay the
        /// conversion the way the reference encoder would.
        let raw: QwenChatValue
        let error: String?
    }

    let format: Qwen4ChatFormat
    let cases: [Case]

    init() async throws {
        let tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4TestResources.tokenizerFolder))
        format = Qwen4ChatFormat(tokenizer: tokenizer)
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("chat/chat_golden.json"))
        let fixture = try QwenChatValue.parseJSON(String(decoding: data, as: UTF8.self))
        guard let entries = fixture.arrayItems else {
            cases = []
            Issue.record("fixture is not an array")
            return
        }
        var converted: [Case] = []
        for entry in entries {
            converted.append(try Self.testCase(entry))
        }
        cases = converted
        #expect(cases.count == 39)
    }

    @Test("golden segments match the fixture exactly")
    func segments() throws {
        for testCase in cases {
            guard testCase.error == nil else { continue }
            let rendered = try Qwen4ChatFormat.segments(
                messages: testCase.messages, tools: testCase.tools, options: testCase.options)
            let expected = (testCase.segments ?? []).map {
                Qwen4ChatSegment(text: $0.text, isSpecial: $0.special)
            }
            #expect(rendered == expected, "case \(testCase.name)")
        }
    }

    @Test("golden IDs match the fixture exactly")
    func ids() throws {
        for testCase in cases {
            guard testCase.error == nil else { continue }
            let rendered = try format.encode(
                messages: testCase.messages, tools: testCase.tools, options: testCase.options)
            #expect(rendered == testCase.ids, "case \(testCase.name)")
        }
    }

    @Test("error cases raise the reference error")
    func errors() throws {
        for testCase in cases {
            guard testCase.error == "ValueError" else { continue }
            do {
                // Replay the reference pipeline: conversion (unknown role or
                // effort names) then encode (conflicting controls, invalid
                // tool arguments). The typed port raises with the same
                // `Qwen4ChatFormatError` texts the golden records.
                let fields = try Self.objectFields(testCase.raw)
                let messages = try fields.array("messages").map { try Self.message($0) }
                let options = try Self.caseOptions(fields)
                let tools = try fields.array("tools")
                _ = try format.encode(messages: messages,
                                      tools: tools.isEmpty ? nil : tools,
                                      options: options)
                Issue.record("case \(testCase.name) did not raise")
            } catch is Qwen4ChatFormatError {
                // Expected: the golden records the error type, and
                // `errorMessages` checks the exact text.
            }
        }
    }

    @Test("the recorded error messages match the reference texts")
    func errorMessages() throws {
        for testCase in cases {
            guard testCase.error == "ValueError" else { continue }
            // `raw` is the fixture object itself; no re-lookup needed.
            let fields = try Self.objectFields(testCase.raw)
            let expected = try fields.string("error_message")
            do {
                let messages = try fields.array("messages").map { try Self.message($0) }
                let options = try Self.caseOptions(fields)
                let tools = try fields.array("tools")
                _ = try format.encode(messages: messages,
                                      tools: tools.isEmpty ? nil : tools,
                                      options: options)
                Issue.record("case \(testCase.name) did not raise")
            } catch let error as Qwen4ChatFormatError {
                #expect(error.description == expected, "case \(testCase.name)")
            }
        }
    }

    // MARK: - Fixture conversion

    static func testCase(_ value: QwenChatValue) throws -> Case {
        let fields = try objectFields(value)
        let name = try fields.string("name") ?? ""
        let tools = try fields.array("tools")
        // Error cases keep their raw form: the conversion itself is part of
        // what the test replays.
        guard try fields.optionalString("error") == nil else {
            return Case(name: name, messages: [], tools: nil,
                        options: Qwen4ChatOptions(), segments: nil, ids: nil,
                        raw: value, error: try fields.string("error"))
        }
        let messages = try fields.array("messages").map { try message($0) }
        let options = try caseOptions(fields)
        var segments: [(text: String, special: Bool)]?
        if let segmentValues = try fields.optionalArray("segments") {
            segments = try segmentValues.map { segmentValue in
                let segFields = try objectFields(segmentValue)
                return (text: try segFields.string("text") ?? "",
                        special: try segFields.bool("special") ?? false)
            }
        }
        var ids: [Int32]?
        if let idValues = try fields.optionalArray("ids") {
            ids = try idValues.map {
                guard case .int(let integer) = $0 else {
                    throw FixtureError(description: "expected an integer id")
                }
                return Int32(integer)
            }
        }
        return Case(name: name, messages: messages,
                    tools: tools.isEmpty ? nil : tools, options: options,
                    segments: segments, ids: ids, raw: value, error: nil)
    }

    static func message(_ value: QwenChatValue) throws -> Qwen4ChatMessage {
        let fields = try objectFields(value)
        let role = try Qwen4ChatMessage.Role(rawName: fields.string("role") ?? "")
        var content: Qwen4ChatMessage.Content = .none
        if let contentValue = try fields.optional("content") {
            content = try textContent(contentValue)
        }
        var reasoning: Qwen4ChatMessage.Reasoning = .none
        if let reasoningValue = try fields.optional("reasoning_content") {
            reasoning = try textReasoning(reasoningValue)
        }
        var toolCalls: [Qwen4ToolCall] = []
        if let callValues = try fields.optionalArray("tool_calls") {
            for callValue in callValues {
                toolCalls.append(try toolCall(callValue))
            }
        }
        return Qwen4ChatMessage(role: role, content: content, reasoning: reasoning,
                                toolCalls: toolCalls,
                                toolCallID: try fields.optionalString("tool_call_id"))
    }

    static func textContent(_ value: QwenChatValue) throws -> Qwen4ChatMessage.Content {
        switch value {
        case .null:
            return .none
        case .string(let text):
            return .text(text)
        case .array(let parts):
            var texts: [String] = []
            for part in parts {
                switch part {
                case .string(let text):
                    texts.append(text)
                case .object:
                    let partFields = try objectFields(part)
                    let type = try partFields.optionalString("type") ?? "text"
                    guard type == "text" else {
                        // D12: Qwen4 has no vision or audio parts.
                        throw Qwen4ChatFormatError.unsupportedContentPart(type)
                    }
                    texts.append(try partFields.string("text") ?? "")
                default:
                    texts.append(Qwen4ChatJSON.dumps(part))
                }
            }
            return .parts(texts)
        default:
            return .text(Qwen4ChatJSON.dumps(value))
        }
    }

    static func textReasoning(_ value: QwenChatValue) throws -> Qwen4ChatMessage.Reasoning {
        switch value {
        case .string(let text):
            return .text(text)
        case .array(let parts):
            var texts: [String] = []
            for part in parts {
                switch part {
                case .string(let text):
                    texts.append(text)
                case .object:
                    let partFields = try objectFields(part)
                    let type = try partFields.optionalString("type") ?? "text"
                    if type == "text" {
                        texts.append(try partFields.string("text") ?? "")
                    } else {
                        texts.append(Qwen4ChatJSON.repr(part))
                    }
                default:
                    texts.append(Qwen4ChatJSON.repr(part))
                }
            }
            return .text(texts.joined())
        case .null:
            return .none
        default:
            return .text(Qwen4ChatJSON.repr(value))
        }
    }

    static func toolCall(_ value: QwenChatValue) throws -> Qwen4ToolCall {
        let fields = try objectFields(value)
        let id = try fields.optionalString("id")
        var name = ""
        var arguments: QwenChatValue?
        if let functionValue = try fields.optional("function"),
           functionValue.objectPairs != nil {
            let functionFields = try objectFields(functionValue)
            name = try functionFields.string("name") ?? ""
            arguments = try functionFields.optional("arguments")
        } else {
            name = try fields.string("name") ?? ""
            arguments = try fields.optional("arguments")
        }
        return Qwen4ToolCall(id: id, name: name, arguments: try toolArguments(arguments))
    }

    static func toolArguments(_ value: QwenChatValue?) throws -> Qwen4ToolArguments {
        guard let value else { return .none }
        switch value {
        case .null:
            return .none
        case .string(let text):
            return .json(text)
        default:
            return .value(value)
        }
    }

    /// The fixture nests the knobs under the case's `options` key.
    static func caseOptions(_ fields: Fields) throws -> Qwen4ChatOptions {
        guard let optionsValue = try fields.optional("options") else {
            return Qwen4ChatOptions()
        }
        return try options(objectFields(optionsValue))
    }

    static func options(_ fields: Fields) throws -> Qwen4ChatOptions {
        Qwen4ChatOptions(
            addGenerationPrompt: try fields.bool("add_generation_prompt") ?? false,
            enableThinking: try fields.optionalBool("enable_thinking"),
            reasoningEffort: try fields.optionalString("reasoning_effort")
                .map { try Qwen4ReasoningEffort(rawName: $0) },
            preserveThinking: try fields.bool("preserve_thinking") ?? true)
    }

    // MARK: - Small ordered-object helpers

    struct Fields {
        private let pairs: [(key: String, value: QwenChatValue)]

        init(_ pairs: [(key: String, value: QwenChatValue)]) { self.pairs = pairs }

        func optional(_ key: String) throws -> QwenChatValue? {
            pairs.first { $0.key == key }?.value
        }

        func optionalString(_ key: String) throws -> String? {
            switch try optional(key) {
            case .none, .some(.null): return nil
            case .some(.string(let text)): return text
            default: throw FixtureError(description: "field \(key) is not a string")
            }
        }

        func string(_ key: String) throws -> String? { try optionalString(key) }

        func optionalBool(_ key: String) throws -> Bool? {
            switch try optional(key) {
            case .none, .some(.null): return nil
            case .some(.bool(let flag)): return flag
            default: throw FixtureError(description: "field \(key) is not a bool")
            }
        }

        func bool(_ key: String) throws -> Bool? { try optionalBool(key) }

        func optionalArray(_ key: String) throws -> [QwenChatValue]? {
            switch try optional(key) {
            case .none, .some(.null): return nil
            case .some(.array(let items)): return items
            default: throw FixtureError(description: "field \(key) is not an array")
            }
        }

        func array(_ key: String) throws -> [QwenChatValue] { try optionalArray(key) ?? [] }
    }

    static func objectFields(_ value: QwenChatValue) throws -> Fields {
        guard let pairs = value.objectPairs else {
            throw FixtureError(description: "expected an object")
        }
        return Fields(pairs)
    }
}

private extension QwenChatValue {
    var arrayItems: [QwenChatValue]? {
        if case .array(let items) = self { return items }
        return nil
    }

    var objectPairs: [(key: String, value: QwenChatValue)]? {
        if case .object(let pairs) = self { return pairs }
        return nil
    }
}
