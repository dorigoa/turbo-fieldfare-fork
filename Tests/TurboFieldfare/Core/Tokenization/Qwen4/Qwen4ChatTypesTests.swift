import Foundation
import Testing
@testable import TurboFieldfare

/// S11 step 1: the chat types and the 3.6 thinking-control normalization,
/// including the errors for invalid combinations and unknown names. No
/// tokenizer needed.
@Suite
struct Qwen4ChatTypesTests {
    @Test("the 3.6 mapping covers every valid pair")
    func mapping() throws {
        // (enableThinking, effort) -> effective effort, from the reference's
        // THINKING_MAPPING; nil means "not given".
        let cases: [(Bool?, Qwen4ReasoningEffort?, Qwen4ReasoningEffort)] = [
            (nil, nil, .high),
            (nil, .off, .off),
            (nil, .low, .low),
            (nil, .high, .high),
            (nil, .xhigh, .xhigh),
            (false, nil, .off),
            (false, .off, .off),
            (true, nil, .high),
            (true, .low, .low),
            (true, .high, .high),
            (true, .xhigh, .xhigh),
        ]
        for (enableThinking, effort, expected) in cases {
            let options = Qwen4ChatOptions(enableThinking: enableThinking,
                                           reasoningEffort: effort)
            #expect(try options.resolvedEffort() == expected,
                    "enableThinking=\(String(describing: enableThinking)) effort=\(String(describing: effort))")
        }
    }

    @Test("invalid combinations throw the reference conflict text")
    func conflicts() {
        let invalid: [(Bool, Qwen4ReasoningEffort, String)] = [
            (false, .low, "conflict thinking settings: enable_thinking=False reasoning_effort='low' "),
            (false, .high, "conflict thinking settings: enable_thinking=False reasoning_effort='high' "),
            (false, .xhigh, "conflict thinking settings: enable_thinking=False reasoning_effort='xhigh' "),
            (true, .off, "conflict thinking settings: enable_thinking=True reasoning_effort='off' "),
        ]
        for (enableThinking, effort, expected) in invalid {
            let options = Qwen4ChatOptions(enableThinking: enableThinking,
                                           reasoningEffort: effort)
            #expect(throws: Qwen4ChatFormatError.self) {
                _ = try options.resolvedEffort()
            }
            // Golden case `error-conflicting-effort` proves the False/low text.
            if enableThinking == false, effort == .low {
                #expect(Qwen4ChatFormatError
                    .conflictingThinking(enableThinking: false, reasoningEffort: .low).description
                    == expected)
            }
        }
    }

    @Test("unknown effort and role names throw the reference texts")
    func unknownNames() {
        #expect(throws: Qwen4ChatFormatError.self) {
            _ = try Qwen4ReasoningEffort(rawName: "medium")
        }
        #expect(throws: Qwen4ChatFormatError.self) {
            _ = try Qwen4ChatMessage.Role(rawName: "moderator")
        }
        // Golden cases `error-unknown-effort` and `error-unknown-role`.
        #expect(Qwen4ChatFormatError.unsupportedReasoningEffort("medium").description
                == "unsupported reasoning_effort value: 'medium', expected one of ('xhigh', 'high', 'low', 'off')")
        #expect(Qwen4ChatFormatError.unsupportedRole("moderator").description
                == "unsupported message role: 'moderator', expected ('system', 'user', 'assistant', 'tool')")
    }

    @Test("known effort and role names parse")
    func knownNames() throws {
        for name in ["off", "low", "high", "xhigh"] {
            #expect(try Qwen4ReasoningEffort(rawName: name).rawValue == name)
        }
        for name in ["system", "developer", "user", "assistant", "tool"] {
            #expect(try Qwen4ChatMessage.Role(rawName: name).rawValue == name)
        }
    }

    @Test("the Python string repr matches the golden error texts")
    func repr() {
        #expect(Qwen4PythonRepr.string("moderator") == "'moderator'")
        #expect(Qwen4PythonRepr.string("questo non è json {[") == "'questo non è json {['")
        #expect(Qwen4PythonRepr.string("it's") == "\"it's\"")
        #expect(Qwen4PythonRepr.string("a\nb\tc\\d") == "'a\\nb\\tc\\\\d'")
        #expect(Qwen4PythonRepr.string("\u{1}") == "'\\x01'")
    }
}
