import Foundation
import Testing
@testable import TurboFieldfare

/// S12 exit criterion: `Qwen4ResponseParser` and `Qwen4AssistantDecoder`
/// reproduce the S2 parser goldens (`Tests/Qwen4Fixtures/chat/parse_golden.json`)
/// — the raw results of `parse_assistant_response_ids` on the generated body
/// IDs, the schema-converted values of the typed cases, the expected errors —
/// both in one shot and streamed one token at a time.
///
/// The expectations are the fixture itself, never values transcribed into the
/// test body. The fixture is parsed with `QwenChatValue.parseJSON` (not
/// `JSONDecoder`) so tool schemas and argument objects keep their document
/// key order; in the committed file the first character of every control
/// marker is escaped (`<`), which JSON decodes to the same string.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4ResponseParseTests {
    /// Conversion problems inside the test itself; never the behavior under
    /// test.
    struct FixtureError: Error, CustomStringConvertible {
        let description: String
    }

    struct ExpectedCall {
        let name: String
        let arguments: [(key: String, value: QwenChatValue)]
    }

    struct Expected {
        let reasoning: String?
        let content: String?
        let calls: [ExpectedCall]
    }

    struct Case {
        let name: String
        let ids: [Int32]
        let tools: [QwenChatValue]?
        let expected: Expected?
        let typedCalls: [ExpectedCall]?
        let errorMessage: String?
    }

    let tokenizer: Qwen4Tokenizer
    let parser = Qwen4ResponseParser()
    let cases: [Case]

    init() async throws {
        tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4TestResources.tokenizerFolder))
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("chat/parse_golden.json"))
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
        #expect(cases.count == 16)
    }

    /// The batch parser reproduces the golden `raw` results.
    @Test("golden raw parse matches the fixture")
    func goldenRaw() throws {
        for testCase in cases {
            guard let expected = testCase.expected else { continue }
            let parsed = try parser.parse(testCase.ids,
                                          tokenizer: tokenizer,
                                          decode: { tokenizer.decode($0) })
            #expect(parsed.reasoningContent == expected.reasoning,
                    "\(testCase.name): reasoning")
            #expect(parsed.content == expected.content,
                    "\(testCase.name): content")
            #expect(parsed.toolCalls.count == expected.calls.count,
                    "\(testCase.name): call count")
            for (call, want) in zip(parsed.toolCalls, expected.calls) {
                #expect(call.name == want.name, "\(testCase.name): call name")
                #expect(Self.pairsEqual(call.arguments, want.arguments),
                        "\(testCase.name): call \(want.name) arguments")
            }
        }
    }

    /// With the tool schemas, values convert like `_decode_value`: the typed
    /// goldens come from `tokenizer-compat`'s `parse_response`, whose OpenAI
    /// shape wraps the same name/arguments; the comparison is on the
    /// converted argument values, in document order.
    @Test("golden typed conversion matches the fixture")
    func goldenTyped() throws {
        for testCase in cases {
            guard let typedCalls = testCase.typedCalls else { continue }
            let parsed = try parser.parse(testCase.ids,
                                          tokenizer: tokenizer,
                                          decode: { tokenizer.decode($0) },
                                          tools: testCase.tools)
            #expect(parsed.toolCalls.count == typedCalls.count,
                    "\(testCase.name): typed call count")
            for (call, want) in zip(parsed.toolCalls, typedCalls) {
                #expect(call.name == want.name,
                        "\(testCase.name): typed call name")
                #expect(Self.pairsEqual(call.arguments, want.arguments),
                        "\(testCase.name): typed call \(want.name) arguments")
            }
        }
    }

    /// The batch parser raises the golden errors with the reference messages.
    @Test("golden error cases raise the fixture messages")
    func goldenErrors() throws {
        for testCase in cases {
            guard let errorMessage = testCase.errorMessage else { continue }
            var thrown: (any Error)?
            do {
                _ = try parser.parse(testCase.ids,
                                     tokenizer: tokenizer,
                                     decode: { tokenizer.decode($0) })
            } catch {
                thrown = error
            }
            let description = (thrown as? Qwen4ResponseParserError)?.description
            #expect(description == errorMessage, "\(testCase.name): error message")
        }
    }

    /// Streaming one token at a time — deltas from the streaming detokenizer,
    /// control tokens contributing nothing — reproduces the same results,
    /// with reasoning deltas through `onReasoning` and each tool call at its
    /// close.
    @Test("streaming token by token matches the golden")
    func streaming() throws {
        for testCase in cases {
            guard let expected = testCase.expected else { continue }
            let decoder = Qwen4AssistantDecoder(tokenizer: tokenizer)
            // The reasoning callback is `@Sendable`; the accumulation box is
            // only touched from this synchronous loop.
            final class Text: @unchecked Sendable { var text = "" }
            let reasoningText = Text()
            var content = ""
            var calls: [ParsedToolCall] = []
            decoder.onReasoning = { reasoningText.text += $0 }
            var detokenizer = Qwen4Detokenizer(tokenizer: tokenizer,
                                               skipControlTokens: true)
            for id in testCase.ids {
                let events = try decoder.consume(tokenID: id,
                                                 delta: detokenizer.push(id))
                for event in events {
                    switch event {
                    case .content(let text): content += text
                    case .toolCall(let call): calls.append(call)
                    }
                }
            }
            _ = try decoder.finish()
            #expect(decoder.hasToolCalls == !expected.calls.isEmpty,
                    "\(testCase.name): hasToolCalls")
            #expect(reasoningText.text == (expected.reasoning ?? ""),
                    "\(testCase.name): streamed reasoning")
            #expect(content == (expected.content ?? ""),
                    "\(testCase.name): streamed content")
            #expect(calls.count == expected.calls.count,
                    "\(testCase.name): streamed call count")
            for (call, want) in zip(calls, expected.calls) {
                #expect(call.name == want.name,
                        "\(testCase.name): streamed call name")
                let object = JSONValue.object(Dictionary(uniqueKeysWithValues:
                    want.arguments.map { ($0.key, Self.jsonValue($0.value)) }))
                let encoded = try object.encoded()
                #expect(call.arguments == object,
                        "\(testCase.name): streamed call \(want.name) arguments")
                #expect(call.argumentsJSON == encoded,
                        "\(testCase.name): streamed call \(want.name) argumentsJSON")
            }
        }
    }

    /// The decoder raises the same errors mid-stream: an IM_END inside
    /// reasoning or a tool call, a stream that ends inside a tool call, or a
    /// tool call whose markup does not fullmatch.
    @Test("streaming raises the golden error messages")
    func streamingErrors() throws {
        for testCase in cases {
            guard let errorMessage = testCase.errorMessage else { continue }
            let decoder = Qwen4AssistantDecoder(tokenizer: tokenizer)
            var detokenizer = Qwen4Detokenizer(tokenizer: tokenizer,
                                               skipControlTokens: true)
            var thrown: (any Error)?
            do {
                for id in testCase.ids {
                    _ = try decoder.consume(tokenID: id,
                                            delta: detokenizer.push(id))
                }
                _ = try decoder.finish()
            } catch {
                thrown = error
            }
            let description = (thrown as? Qwen4ResponseParserError)?.description
            #expect(thrown != nil, "\(testCase.name): expected an error")
            #expect(description == errorMessage,
                    "\(testCase.name): streamed error message")
        }
    }

    // MARK: - Fixture conversion

    static func testCase(_ value: QwenChatValue) throws -> Case {
        func field(_ key: String) -> QwenChatValue? { value.field(key) }
        func optional(_ key: String) -> QwenChatValue? {
            guard let found = field(key), found != .null else { return nil }
            return found
        }
        guard let idsValue = field("ids")?.arrayItems else {
            throw FixtureError(description: "case without ids")
        }
        var ids: [Int32] = []
        for item in idsValue {
            guard case .int(let integer) = item, let id = Int32(exactly: integer) else {
                throw FixtureError(description: "non-integer id")
            }
            ids.append(id)
        }
        guard let name = field("name")?.stringItem else {
            throw FixtureError(description: "case without name")
        }

        var expected: Expected?
        if let raw = optional("raw") {
            let reasoning: String?
            switch raw.field("reasoning_content") {
            case .some(.string(let text)): reasoning = text
            default: reasoning = nil
            }
            let content: String?
            switch raw.field("content") {
            case .some(.string(let text)): content = text
            default: content = nil
            }
            var calls: [ExpectedCall] = []
            for item in raw.field("tool_calls")?.arrayItems ?? [] {
                guard let callName = item.field("name")?.stringItem else {
                    throw FixtureError(description: "tool call without name")
                }
                calls.append(ExpectedCall(name: callName,
                                          arguments: Self.objectPairs(
                                            item.field("arguments"))))
            }
            expected = Expected(reasoning: reasoning, content: content, calls: calls)
        }

        var typedCalls: [ExpectedCall]?
        if let typed = optional("typed"),
           let entries = typed.field("tool_calls")?.arrayItems {
            var converted: [ExpectedCall] = []
            for entry in entries {
                guard let function = entry.field("function"),
                      let callName = function.field("name")?.stringItem else {
                    throw FixtureError(description: "typed call without function")
                }
                converted.append(ExpectedCall(name: callName,
                                              arguments: Self.objectPairs(
                                                function.field("arguments"))))
            }
            typedCalls = converted
        }

        return Case(name: name,
                    ids: ids,
                    tools: field("tools")?.arrayItems,
                    expected: expected,
                    typedCalls: typedCalls,
                    errorMessage: optional("error_message")?.stringItem)
    }

    static func objectPairs(_ value: QwenChatValue?) -> [(key: String, value: QwenChatValue)] {
        guard case .object(let pairs)? = value else { return [] }
        return pairs
    }

    static func pairsEqual(_ left: [(key: String, value: QwenChatValue)],
                           _ right: [(key: String, value: QwenChatValue)]) -> Bool {
        guard left.count == right.count else { return false }
        for (a, b) in zip(left, right) where a.key != b.key || a.value != b.value {
            return false
        }
        return true
    }

    /// The event-level argument shape of a golden value; the decoder maps
    /// `QwenChatValue` the same way.
    static func jsonValue(_ value: QwenChatValue) -> JSONValue {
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

private extension QwenChatValue {
    var arrayItems: [QwenChatValue]? {
        if case .array(let items) = self { return items }
        return nil
    }

    var stringItem: String? {
        if case .string(let text) = self { return text }
        return nil
    }

    func field(_ key: String) -> QwenChatValue? {
        guard case .object(let pairs) = self else { return nil }
        return pairs.first { $0.key == key }?.value
    }
}