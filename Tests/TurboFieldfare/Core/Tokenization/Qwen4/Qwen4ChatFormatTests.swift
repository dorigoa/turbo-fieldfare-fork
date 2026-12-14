import Foundation
import Testing
@testable import TurboFieldfare

/// S11 step 3: segment rendering (3.6), tool-result reordering, and
/// `preserve_thinking`, on hand-written expectations. The golden cases in
/// `chat_golden.json` are the exit criterion and live in
/// `Qwen4ChatGoldenTests`. No tokenizer needed: `segments` is pure.
@Suite
struct Qwen4ChatFormatTests {
    private let imStart = "\u{3C}|im_start|>"
    private let imEnd = "\u{3C}|im_end|>"
    private let toolCallOpen = "\u{3C}tool_call>"
    private let toolCallClose = "\u{3C}/tool_call>"
    private let thinkOpen = "\u{3C}think>"
    private let thinkClose = "\u{3C}/think>"

    private func segment(_ text: String, _ special: Bool) -> Qwen4ChatSegment {
        Qwen4ChatSegment(text: text, isSpecial: special)
    }

    @Test("a bare user turn renders the system effort turn plus the user turn")
    func bareUserTurn() throws {
        let segs = try Qwen4ChatFormat.segments(
            messages: [.init(role: .user, content: .text("Hello, world!"))])
        #expect(segs == [
            segment("\(imStart)system\n", true),
            segment("Reasoning effort is set to high.", false),
            segment("\(imEnd)\n", true),
            segment("\(imStart)user\n", true),
            segment("Hello, world!", false),
            segment("\(imEnd)\n", true),
        ])
    }

    @Test("the generation prompt primes THINK, pre-filled when effort is off")
    func generationPrompt() throws {
        let messages: [Qwen4ChatMessage] = [.init(role: .user, content: .text("Hi"))]
        let on = try Qwen4ChatFormat.segments(
            messages: messages,
            options: Qwen4ChatOptions(addGenerationPrompt: true))
        #expect(on.suffix(2).map(\.text) == ["\(imStart)assistant\n", thinkOpen])

        let off = try Qwen4ChatFormat.segments(
            messages: messages,
            options: Qwen4ChatOptions(addGenerationPrompt: true, reasoningEffort: .off))
        // The off prompt is THINK + /THINK, and the effort turn says "off".
        #expect(Array(off.suffix(2).map(\.text)) == [thinkOpen, thinkClose])
        #expect(off.contains { $0.text == "Reasoning effort is set to off." })
    }

    @Test("a wrapped tool block follows the effort instruction with a separator")
    func toolBlock() throws {
        let tool = try QwenChatValue.parseJSON(
            #"{"function": {"name": "get_weather", "parameters": {"type": "object"}}}"#)
        let segs = try Qwen4ChatFormat.segments(
            messages: [.init(role: .user, content: .text("Meteo?"))], tools: [tool])
        let texts = segs.map(\.text)
        // The tool is wrapped with "type" first and serialized Python-style.
        #expect(texts.contains(
            #"{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}"#))
        #expect(texts.contains("\n\n"))
        #expect(texts.contains(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            + "You are provided with function signatures within \u{3C}tools>\u{3C}/tools> XML tags:\n"
            + "\u{3C}tools>\n"))
        #expect(texts.contains(
            "\u{3C}/tools>\n\nIf you choose to call a function, use exactly this format:\n"))
        #expect(texts.contains("\(toolCallOpen)\n"))
        #expect(texts.last == "\(imEnd)\n")
    }

    @Test("tool results reorder to the call order, unmatched runs stay put")
    func reorderToolResults() throws {
        func call(_ id: String) -> Qwen4ToolCall {
            .init(id: id, name: "get_weather", arguments: .json(#"{"citta": "Roma"}"#))
        }
        let messages: [Qwen4ChatMessage] = [
            .init(role: .user, content: .text("Meteo?")),
            .init(role: .assistant, toolCalls: [call("a"), call("b")]),
            .init(role: .tool, content: .text("b result"), toolCallID: "b"),
            .init(role: .tool, content: .text("a result"), toolCallID: "a"),
        ]
        let normalized = try Qwen4ChatFormat.normalizeMessages(messages, preserveThinking: true)
        #expect(normalized[2].toolCallID == "a")
        #expect(normalized[3].toolCallID == "b")

        let unmatched: [Qwen4ChatMessage] = [
            .init(role: .user, content: .text("Meteo?")),
            .init(role: .assistant, toolCalls: [call("a")]),
            .init(role: .tool, content: .text("z"), toolCallID: "z"),
            .init(role: .tool, content: .text("b"), toolCallID: "b"),
        ]
        let untouched = try Qwen4ChatFormat.normalizeMessages(unmatched, preserveThinking: true)
        #expect(untouched[2].toolCallID == "z")
        #expect(untouched[3].toolCallID == "b")
    }

    @Test("preserve_thinking drops reasoning only before the last user turn")
    func preserveThinking() throws {
        let messages: [Qwen4ChatMessage] = [
            .init(role: .user, content: .text("uno")),
            .init(role: .assistant, content: .text("a"), reasoning: .text("ragiono")),
            .init(role: .user, content: .text("due")),
            .init(role: .assistant, content: .text("b"), reasoning: .text("anco")),
        ]
        let dropped = try Qwen4ChatFormat.normalizeMessages(messages, preserveThinking: false)
        #expect(dropped[1].reasoning == .none)
        #expect(dropped[3].reasoning == .text("anco"))

        let kept = try Qwen4ChatFormat.normalizeMessages(messages, preserveThinking: true)
        #expect(kept[1].reasoning == .text("ragiono"))
    }

    @Test("the assistant turn trims outer content whitespace and closes with IM_END")
    func assistantTurn() throws {
        let messages: [Qwen4ChatMessage] = [
            .init(role: .assistant,
                  content: .text("  \n  Ciao a tutti  \n "),
                  reasoning: .parts(["Saluto ", "in due parti."])),
        ]
        let segs = try Qwen4ChatFormat.segments(messages: messages)
        #expect(segs == [
            segment("\(imStart)system\n", true),
            segment("Reasoning effort is set to high.", false),
            segment("\(imEnd)\n", true),
            segment("\(imStart)assistant\n", true),
            segment(thinkOpen, true),
            segment("Saluto in due parti.", false),
            segment(thinkClose, true),
            segment("Ciao a tutti", false),
            segment(imEnd, true),
            segment("\n", true),
        ])
    }

    @Test("control-token texts inside user data stay data segments")
    func antiInjection() throws {
        let messages: [Qwen4ChatMessage] = [
            .init(role: .user, content: .text("usa \(imStart) e \(imEnd)")),
        ]
        let segs = try Qwen4ChatFormat.segments(messages: messages)
        let dataSeg = segs[segs.count - 2]
        #expect(dataSeg.text == "usa \(imStart) e \(imEnd)")
        #expect(!dataSeg.isSpecial)
    }

    @Test("tool call arguments render as one body data segment")
    func toolCallBody() throws {
        let messages: [Qwen4ChatMessage] = [
            .init(role: .assistant, toolCalls: [
                .init(id: "x", name: "get_weather",
                      arguments: .json(#"{"citta": "Milano", "unita": "c"}"#)),
                .init(id: "y", name: "send", arguments: .value(
                    try QwenChatValue.parseJSON(#"{"a": 1, "b": [2, "x"]}"#))),
            ]),
        ]
        let segs = try Qwen4ChatFormat.segments(messages: messages)
        #expect(segs.contains(segment("\(toolCallOpen)\n", true)))
        #expect(segs.contains(segment(
            "\u{3C}function=get_weather>\n"
            + "\u{3C}parameter=citta>\nMilano\n\u{3C}/parameter>\n"
            + "\u{3C}parameter=unita>\nc\n\u{3C}/parameter>\n"
            + "\u{3C}/function>\n", false)))
        #expect(segs.contains(segment(
            "\u{3C}function=send>\n"
            + "\u{3C}parameter=a>\n1\n\u{3C}/parameter>\n"
            + "\u{3C}parameter=b>\n[2, \"x\"]\n\u{3C}/parameter>\n"
            + "\u{3C}/function>\n", false)))
        #expect(segs.contains(segment(toolCallClose, true)))
    }

    @Test("invalid tool arguments throw the reference text")
    func invalidArguments() {
        let messages: [Qwen4ChatMessage] = [
            .init(role: .assistant, toolCalls: [
                .init(id: "bad", name: "f", arguments: .json("questo non è json {[")),
            ]),
        ]
        #expect(throws: Qwen4ChatFormatError.self) {
            _ = try Qwen4ChatFormat.segments(messages: messages)
        }
    }

    @Test("the developer role renders as a system turn")
    func developerRole() throws {
        let messages: [Qwen4ChatMessage] = [
            .init(role: .developer, content: .text("Sii breve.")),
            .init(role: .user, content: .text("Che ore sono?")),
        ]
        let segs = try Qwen4ChatFormat.segments(messages: messages)
        #expect(segs.contains(segment("\(imStart)system\n", true)))
        #expect(segs.contains(segment("Sii breve.", false)))
        #expect(!segs.contains { $0.text == "developer" })
    }
}
