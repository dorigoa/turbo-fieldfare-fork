import Foundation
import Metal
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

/// Contract C9, re-declared file-locally for the server test target (it
/// cannot see `Qwen4TestResources`, another test module): the Qwen4
/// tokenizer locator, the `.gturbo` sidecar first (its manifest must read
/// as JSON), then the plan's pinned local reference copy.
enum Qwen4ServerTestResources {
    /// Repository root, derived from this file's location:
    /// `Tests/TurboFieldfareServer/Qwen/ServerQwen4ToolTests.swift`.
    static var repoRoot: URL {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<4 { url.deleteLastPathComponent() }
        return url
    }

    static var tokenizerFolder: URL? {
        let model = repoRoot.appendingPathComponent("scratch/qwen4.gturbo", isDirectory: true)
        let manifest = model.appendingPathComponent("manifest.json")
        var modelReadsAsJSON = false
        if let handle = try? FileHandle(forReadingFrom: manifest) {
            defer { try? handle.close() }
            modelReadsAsJSON = (try? handle.read(upToCount: 1)) == Data([0x7B])
        }
        let candidates = [
            modelReadsAsJSON ? model.appendingPathComponent("tokenizer", isDirectory: true) : nil,
            repoRoot.appendingPathComponent("scratch/qwen4-reference/tokenizer-compat",
                                                 isDirectory: true),
        ]
        for folder in candidates.compactMap({ $0 })
        where FileManager.default.fileExists(
            atPath: folder.appendingPathComponent("tokenizer.json").path) {
            return folder
        }
        return nil
    }

    static var hasTokenizer: Bool { tokenizerFolder != nil }
}

/// S26 step 4: the Qwen4 tool surface of the server branch. The request's
/// messages and tool schemas convert into the Qwen4 chat shape
/// (`ServerQwen4Chat`), the S12 decoder turns the streamed IDs into
/// `ParsedToolCall`s with the session's declared-tool enforcement, the
/// finish reason rule reports `tool_calls`, and a call to an undeclared
/// tool fails the request (the Qwen3.6 decoder's `allowedTools`, at the
/// session level). The decode is scripted through the real tokenizer, the
/// way `ServerQwenScriptedGenerationTests` scripts Qwen3.6.
@Suite("Server Qwen4 tools",
       .enabled(if: Qwen4ServerTestResources.hasTokenizer))
struct ServerQwen4ToolTests {
    private let tokenizer: Qwen4Tokenizer

    init() async throws {
        tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4ServerTestResources.tokenizerFolder))
    }

    private static let weatherTool =
        #"[{"type":"function","function":{"name":"get_weather","description":"Current weather","#
        + #""parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#

    // MARK: - The request conversions

    @Test func historicalCallsAndToolResultsConvert() throws {
        let messages: [GFTokenizer.Message] = [
            GFTokenizer.Message(role: .system, content: "You are terse."),
            GFTokenizer.Message(role: .user, content: "Weather in Paris?"),
            GFTokenizer.Message(role: .assistant, content: nil, toolCalls: [
                GFTokenizer.HistoricalToolCall(
                    id: "call_1", name: "get_weather",
                    arguments: .object(["city": .string("Paris")])),
            ]),
            GFTokenizer.Message(role: .tool, content: "Sunny, 21C.", toolCallID: "call_1"),
        ]
        let converted = try ServerQwen4Chat.messages(messages)
        #expect(converted.map(\.role) == [.system, .user, .assistant, .tool])
        #expect(converted[1].content == .text("Weather in Paris?"))
        let call = try #require(converted[2].toolCalls.first)
        #expect(call.id == "call_1")
        #expect(call.name == "get_weather")
        guard case .json(let text) = call.arguments else {
            Issue.record("the historical call did not convert to JSON arguments")
            return
        }
        let reparsed = try QwenChatValue.parseJSON(text)
        #expect(reparsed == .object([(key: "city", value: .string("Paris"))]))
        #expect(converted[3].toolCallID == "call_1")
    }

    @Test func toolSpecPutsTypeBeforeFunction() throws {
        let spec = ServerQwen4Chat.toolSpec(GFTokenizer.FunctionDefinition(
            name: "get_weather",
            description: "Current weather",
            parameters: .object(["type": .string("object")])))
        guard case .object(let pairs) = spec else {
            Issue.record("the tool schema did not convert to an object")
            return
        }
        #expect(pairs.map(\.key) == ["type", "function"])
        let functionValue = try #require(pairs.last?.value)
        guard case .object(let function) = functionValue else {
            Issue.record("the function payload is not an object")
            return
        }
        #expect(function.map(\.key) == ["name", "description", "parameters"])
    }

    @Test func toolSchemasAndResultsRenderInTheQwen4Prompt() throws {
        let messages: [GFTokenizer.Message] = [
            GFTokenizer.Message(role: .user, content: "Weather in Paris?"),
            GFTokenizer.Message(role: .assistant, content: nil, toolCalls: [
                GFTokenizer.HistoricalToolCall(
                    id: "call_1", name: "get_weather",
                    arguments: .object(["city": .string("Paris")])),
            ]),
            GFTokenizer.Message(role: .tool, content: "Sunny, 21C.", toolCallID: "call_1"),
        ]
        let tools: [GFTokenizer.FunctionDefinition] = [
            GFTokenizer.FunctionDefinition(
                name: "get_weather", description: "Current weather",
                parameters: .object([
                    "type": .string("object"),
                    "properties": .object([
                        "city": .object(["type": .string("string")]),
                    ]),
                ])),
        ]
        let rendered = try Qwen4ChatFormat.renderString(
            messages: try ServerQwen4Chat.messages(messages),
            tools: tools.map(ServerQwen4Chat.toolSpec),
            options: Qwen4ChatOptions(addGenerationPrompt: true,
                                      reasoningEffort: .high,
                                      preserveThinking: true))
        #expect(rendered.contains("get_weather"))
        #expect(rendered.contains("Sunny, 21C."))
        // The generation prompt is appended: the server generates, and the
        // effort frame follows the validated request (D11). At effort
        // `high` the frame opens reasoning and does not close it.
        #expect(rendered.hasSuffix("\u{3C}|im_start|>assistant\n\u{3C}think>"))
    }

    // MARK: - The scripted decode through the session's Qwen4 branch

    private struct Outcome {
        var content = ""
        var calls: [ParsedToolCall] = []
        var rawReason: StopReason?
        var finishReason = ""
    }

    private func validated(_ fields: String = "") throws -> ValidatedChatRequest {
        let extra = fields.isEmpty ? "" : "," + fields
        let body = #"{"model":"m","messages":[{"role":"user","content":"x"}]"# + extra + "}"
        let decoder = JSONDecoder()
        decoder.userInfo[OpenAIChatRequest.modelFamilyUserInfoKey] = ModelFamily.qwen4Moe
        return try OpenAIRequestValidator.validate(
            decoder.decode(OpenAIChatRequest.self, from: Data(body.utf8)),
            modelID: "m",
            family: .qwen4Moe)
    }

    /// The Qwen4 branch of `ServerModelSession.generate`, from the decoder
    /// seed to the finish reason: the session seeds the S12 decoder with
    /// the pre-filled frame, enforces the declared tools in the event
    /// handler, routes the tail through the sentinel, and applies the
    /// finish reason rule. The decode emits `script`.
    private func run(_ request: ValidatedChatRequest,
                     script: [Int32]) async throws -> Outcome {
        let chatTokenizer: any ChatTokenizer = tokenizer
        let promptIds = chatTokenizer.encode("go", addBOS: false)
        let producer = ScriptedQwen4Producer(vocabSize: tokenizer.vocabSize,
                                             promptCount: promptIds.count,
                                             script: script + [tokenizer.imEndID],
                                             fallback: tokenizer.imEndID)
        // The session's decoder setup: the generation prompt's THINK — and
        // the pre-filled /THINK at effort `off` — were emitted by the
        // prefill, so the decoder starts in the state the frame left it in.
        let decoder = Qwen4AssistantDecoder(tokenizer: tokenizer)
        _ = try decoder.consume(tokenID: tokenizer.thinkID, delta: "")
        if request.qwen4ReasoningEffort == .off {
            _ = try decoder.consume(tokenID: tokenizer.thinkEndID, delta: "")
        }
        let declaredToolNames = Set(request.tools.map(\.name))
        var outcome = Outcome()
        var decodingError: Error?
        var shouldStop = false
        var config = request.generationConfig
        config.maxNewTokens = script.count + 4
        config.stopStrings = []
        let context = try MetalContext()
        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)
        let result = try await runRawCompletion(
            producer: producer, tokenizer: chatTokenizer, promptIds: promptIds,
            config: config, context: context, scratch: scratch,
            prefillConfig: .off, shouldStop: { shouldStop }) { progress in
                guard decodingError == nil else { return }
                do {
                    let events: [StructuredAssistantEvent]
                    switch progress {
                    case .prefill:
                        events = []
                    case .token(_, let tokenID, let delta):
                        // No `!delta.isEmpty` guard: the decoder is
                        // token-ID driven and a control token normally
                        // carries an empty delta.
                        events = try decoder.consume(tokenID: tokenID, delta: delta)
                    case .tail(let text):
                        events = text.isEmpty ? []
                            : try decoder.consume(
                                tokenID: ServerQwen4Chat.tailSentinelTokenID,
                                delta: text)
                    }
                    for event in events {
                        switch event {
                        case .content(let text):
                            outcome.content += text
                        case .toolCall(let call):
                            // The session's declared-tool enforcement: a
                            // call outside `request.tools` fails the
                            // request instead of reaching the client.
                            if !declaredToolNames.contains(call.name) {
                                decodingError = Qwen4UndeclaredToolCall(name: call.name)
                                shouldStop = true
                                return
                            }
                            outcome.calls.append(call)
                        }
                    }
                } catch {
                    decodingError = error
                    shouldStop = true
                }
            }
        if let decodingError { throw decodingError }
        _ = try decoder.finish()
        outcome.rawReason = result.reason
        // The finish reason rule of `generate`.
        if !outcome.calls.isEmpty {
            outcome.finishReason = "tool_calls"
        } else if result.reason == .maxTokens {
            outcome.finishReason = "length"
        } else {
            outcome.finishReason = "stop"
        }
        return outcome
    }

    /// The token IDs of one data text (printable ASCII maps to single-byte
    /// tokens, so this is exact for the scripted payloads).
    private func dataIDs(_ text: String) throws -> [Int32] {
        try tokenizer.encodeData(text)
    }

    /// The tool-call body the S12 envelope regex fullmatches between the
    /// TOOL_CALL and /TOOL_CALL control IDs.
    private func toolBody(name: String, parameter: String, value: String) throws -> [Int32] {
        try dataIDs("\n<function=\(name)>\n<parameter=\(parameter)>\n\(value)\n"
            + "</parameter>\n</function>\n")
    }

    @Test func toolCallBecomesAnOpenAIToolCall() async throws {
        let request = try validated(#""tools":"# + Self.weatherTool)
        let script =
            try dataIDs("The user wants the weather.")
            + [tokenizer.thinkEndID]
            + dataIDs("Calling the tool.")
            + [tokenizer.toolCallStartID]
            + toolBody(name: "get_weather", parameter: "city", value: "Paris")
            + [tokenizer.toolCallEndID]
        let outcome = try await run(request, script: script)
        #expect(outcome.calls.count == 1)
        let call = try #require(outcome.calls.first)
        #expect(call.name == "get_weather")
        #expect(call.arguments == .object(["city": .string("Paris")]))
        let arguments = try JSONSerialization.jsonObject(with: Data(call.argumentsJSON.utf8))
        #expect((arguments as? [String: String]) == ["city": "Paris"])
        // Reasoning never reaches the content channel (D11), and the call
        // closes on im_end like every Qwen turn (no tool-result wait).
        #expect(!outcome.content.contains("wants the weather"))
        #expect(outcome.content.contains("Calling the tool."))
        #expect(outcome.rawReason == .endOfTurn)
        #expect(outcome.finishReason == "tool_calls")
    }

    @Test func toolCallWithReasoningOffDecodesDirectly() async throws {
        let request = try validated(#""reasoning_effort":"none","tools":"# + Self.weatherTool)
        #expect(request.qwen4ReasoningEffort == .off)
        let script =
            try dataIDs("Sure.")
            + [tokenizer.toolCallStartID]
            + toolBody(name: "get_weather", parameter: "city", value: "Paris")
            + [tokenizer.toolCallEndID]
        let outcome = try await run(request, script: script)
        #expect(outcome.calls.count == 1)
        #expect(outcome.content.contains("Sure."))
        #expect(outcome.finishReason == "tool_calls")
    }

    @Test func undeclaredToolFailsClosed() async throws {
        let request = try validated(#""tools":"# + Self.weatherTool)
        let script =
            try dataIDs("Calling.")
            + [tokenizer.toolCallStartID]
            + toolBody(name: "delete_files", parameter: "path", value: "/")
            + [tokenizer.toolCallEndID]
        await #expect(throws: Qwen4UndeclaredToolCall.self) {
            _ = try await run(request, script: script)
        }
    }

    @Test func malformedToolCallMarkupFailsClosed() async throws {
        let request = try validated(#""tools":"# + Self.weatherTool)
        // The envelope regex fullmatches: a body without the closing
        // function tag fails at the /TOOL_CALL close.
        let script =
            try dataIDs("Calling.")
            + [tokenizer.toolCallStartID]
            + dataIDs("\n<function=get_weather>\n<parameter=city>\nParis\n")
            + [tokenizer.toolCallEndID]
        await #expect(throws: (any Error).self) {
            _ = try await run(request, script: script)
        }
    }
}

/// Logits that make the decode emit `script`: the call after the last
/// prompt token picks `script[0]`, each later call the next entry, then
/// `fallback`. Prefill runs token by token (`prefillConfig: .off`), so the
/// call count lines up with the prompt length. Local to this file: the
/// server test target cannot see `TurboFieldfareValidationSupport`.
private final class ScriptedQwen4Producer: LogitProducer, @unchecked Sendable {
    private let vocabSize: Int
    private let promptCount: Int
    private let script: [Int32]
    private let fallback: Int32
    private var calls = 0

    init(vocabSize: Int, promptCount: Int, script: [Int32], fallback: Int32) {
        self.vocabSize = vocabSize
        self.promptCount = promptCount
        self.script = script
        self.fallback = fallback
    }

    func reset() { calls = 0 }

    func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        let step = calls - (promptCount - 1)
        calls += 1
        let next = step >= 0 && step < script.count ? script[step] : fallback
        let values = logits.contents().bindMemory(to: Float16.self, capacity: vocabSize)
        for index in 0..<vocabSize { values[index] = Float16(-30.0) }
        values[Int(next)] = Float16(30.0)
    }
}