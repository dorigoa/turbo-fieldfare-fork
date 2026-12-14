import Foundation
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

/// S26 step 3 (D11): the Qwen4 reasoning surface. The OpenAI `reasoning_effort`
/// is the native effort (`none`→off, `minimal`/`low`→low, `medium`/`high`→high,
/// `xhigh`→xhigh), `chat_template_kwargs` carries `enable_thinking`,
/// `reasoning_effort` and `preserve_thinking`, conflicting combinations answer
/// a clear 400, and the Anthropic thinking budget maps onto the effort. The
/// Qwen3.6 budget path and the Gemma refusals stay byte for byte the same.
@Suite("Server Qwen4 reasoning")
struct ServerQwen4ReasoningTests {

    private typealias Rejection = (message: String, param: String?, code: String)

    private static func decoder(family: ModelFamily) -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.userInfo[OpenAIChatRequest.modelFamilyUserInfoKey] = family
        return decoder
    }

    private static let baseBody =
        #"{"model":"m","messages":[{"role":"user","content":"x"}]}"#

    private static func body(_ fields: String) -> String {
        fields.isEmpty ? baseBody
            : #"{"model":"m","messages":[{"role":"user","content":"x"}],\#(fields)}"#
    }

    private func validate(
        _ body: String,
        family: ModelFamily = .qwen4Moe
    ) throws -> ValidatedChatRequest {
        let request = try Self.decoder(family: family).decode(
            OpenAIChatRequest.self, from: Data(body.utf8))
        return try OpenAIRequestValidator.validate(request, modelID: "m", family: family)
    }

    private func rejection(
        _ body: String,
        family: ModelFamily = .qwen4Moe
    ) -> Rejection? {
        do {
            _ = try validate(body, family: family)
            Issue.record("request validated instead of failing")
            return nil
        } catch ServerRequestError.invalid(let message, let param, let code) {
            return (message, param, code)
        } catch {
            Issue.record("validation threw \(error) rather than a ServerRequestError")
            return nil
        }
    }

    // MARK: - The native effort

    @Test(arguments: [
        ("none", Qwen4ReasoningEffort.off),
        ("minimal", .low),
        ("low", .low),
        ("medium", .high),
        ("high", .high),
        ("xhigh", .xhigh),
    ])
    func nativeEffortMapsToTheQwen4Effort(value: String, expected: Qwen4ReasoningEffort) throws {
        let request = try validate(Self.body(#""reasoning_effort":"\#(value)""#))
        #expect(request.qwen4ReasoningEffort == expected)
        #expect(request.enableThinking == (expected != .off))
        // D11: the ReasoningDepth budgets never apply to Qwen4.
        #expect(request.reasoningBudgetTokens == nil)
    }

    @Test func unknownNativeEffortIsRefused() throws {
        let failure = try rejection(Self.body(#""reasoning_effort":"ultra""#))
        #expect(failure?.code == "unsupported_value")
        #expect(failure?.param == "reasoning_effort")
        #expect(failure?.message.contains("none, minimal, low, medium, high, xhigh") == true)
    }

    @Test func defaultEffortIsHigh() throws {
        let request = try validate(Self.body(""))
        #expect(request.qwen4ReasoningEffort == .high)
        #expect(request.enableThinking)
    }

    // MARK: - chat_template_kwargs

    @Test func templateKwargsCarryTheThreeQwen4Knobs() throws {
        let request = try validate(
            Self.body(#""chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low","preserve_thinking":false}"#))
        #expect(request.qwen4ReasoningEffort == .low)
        #expect(request.enableThinking)
        #expect(!request.preserveThinking)
    }

    @Test func enableThinkingFalseAloneTurnsReasoningOff() throws {
        let request = try validate(
            Self.body(#""chat_template_kwargs":{"enable_thinking":false}"#))
        #expect(request.qwen4ReasoningEffort == .off)
        #expect(!request.enableThinking)
    }

    @Test(arguments: [
        #"{"reasoning_effort":5}"#,
        #"{"preserve_thinking":"yes"}"#,
        #"{"enable_thinking":1}"#,
    ])
    func wrongKnobTypesAreRefused(json: String) throws {
        let failure = try rejection(Self.body(#""chat_template_kwargs":\#(json)"#))
        #expect(failure?.code == "invalid_value")
        #expect(failure?.param == "chat_template_kwargs")
    }

    @Test func unknownKwargsKeyIsRefused() throws {
        let failure = try rejection(
            Self.body(#""chat_template_kwargs":{"temperature":0.5}"#))
        #expect(failure?.code == "unsupported_value")
        #expect(failure?.param == "chat_template_kwargs")
        #expect(failure?.message.contains("temperature") == true)
    }

    @Test func unknownKwargsEffortIsRefused() throws {
        let failure = try rejection(
            Self.body(#""chat_template_kwargs":{"reasoning_effort":"ultra"}"#))
        #expect(failure?.code == "unsupported_value")
        #expect(failure?.message.contains("off, low, high, xhigh") == true)
    }

    // MARK: - Conflicts answer a clear 400

    @Test func thinkingOffWithAnEffortConflicts() throws {
        let failure = try rejection(
            Self.body(#""chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"low""#))
        #expect(failure?.code == "invalid_value")
        #expect(failure?.param == "reasoning_effort")
        #expect(failure?.message.contains("conflict") == true)
    }

    @Test func thinkingTrueWithOffConflicts() throws {
        let failure = try rejection(
            Self.body(#""chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"none""#))
        #expect(failure?.code == "invalid_value")
        #expect(failure?.message.contains("conflict") == true)
    }

    @Test func twoEffortSourcesMustAgree() throws {
        let conflicting = try rejection(
            Self.body(#""chat_template_kwargs":{"reasoning_effort":"high"},"reasoning_effort":"low""#))
        #expect(conflicting?.code == "invalid_value")
        #expect(conflicting?.param == "reasoning_effort")
        #expect(conflicting?.message.contains("conflicts") == true)

        // The same effort from both sources is one request, not a conflict.
        let same = try validate(
            Self.body(#""chat_template_kwargs":{"reasoning_effort":"low"},"reasoning_effort":"minimal""#))
        #expect(same.qwen4ReasoningEffort == .low)
    }

    // MARK: - The other families keep their answers

    @Test func qwen36KeepsTheBudgetPath() throws {
        let request = try validate(
            Self.body(#""reasoning_effort":"low""#), family: .qwen35Moe)
        #expect(request.qwen4ReasoningEffort == nil)
        #expect(request.reasoningBudgetTokens == ReasoningDepth.low.budgetTokens)
    }

    @Test func qwen36RefusesThinkingOffWithADepth() throws {
        let failure = try rejection(
            Self.body(#""chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"low""#),
            family: .qwen35Moe)
        #expect(failure?.code == "invalid_value")
    }

    @Test func gemmaRefusesBothFields() throws {
        let effort = try rejection(Self.body(#""reasoning_effort":"low""#), family: .gemma4)
        #expect(effort?.code == "unsupported_value")
        #expect(effort?.param == "reasoning_effort")
        let kwargs = try rejection(
            Self.body(#""chat_template_kwargs":{"enable_thinking":false}"#), family: .gemma4)
        #expect(kwargs?.code == "unknown_parameter")
        #expect(kwargs?.param == "chat_template_kwargs")
    }

    // MARK: - Sampling defaults follow the effort (U4/D14)

    @Test func samplingDefaultsFollowTheResolvedEffort() throws {
        let reasoning = try validate(Self.body(""))
        #expect(reasoning.generationConfig.temperature == 1.0)
        #expect(reasoning.generationConfig.topK == 20)
        #expect(reasoning.generationConfig.topP == 0.95)

        let off = try validate(
            Self.body(#""chat_template_kwargs":{"enable_thinking":false}"#))
        #expect(off.generationConfig.temperature == 0.7)
        #expect(off.generationConfig.topK == 20)
        #expect(off.generationConfig.topP == 0.80)

        // A knob the request sets always wins.
        let chosen = try validate(
            Self.body(#""temperature":0.1,"top_k":5,"top_p":0.5,"reasoning_effort":"none""#))
        #expect(chosen.generationConfig.temperature == 0.1)
        #expect(chosen.generationConfig.topK == 5)
        #expect(chosen.generationConfig.topP == 0.5)
    }

    // MARK: - Anthropic thinking maps onto the effort (D11)

    private static func translate(
        _ body: String,
        family: ModelFamily
    ) throws -> OpenAIChatRequest {
        let json = try AnthropicMessages.chatRequestJSON(from: Data(body.utf8), family: family)
        return try OpenAIChatRequest.decodeRequest(from: json, family: family, acceptAnyModel: true)
    }

    private static func validatedAnthropic(
        _ thinking: String,
        family: ModelFamily = .qwen4Moe
    ) throws -> ValidatedChatRequest {
        let request = try translate(
            #"{"max_tokens":5,"messages":[{"role":"user","content":"x"}],"thinking":\#(thinking)}"#,
            family: family)
        return try OpenAIRequestValidator.validate(request, modelID: "m", family: family,
                                                   acceptAnyModel: true)
    }

    @Test(arguments: [
        (#"{"type":"disabled"}"#, Qwen4ReasoningEffort.off),
        (#"{"type":"enabled","budget_tokens":0}"#, .off),
        (#"{"type":"enabled","budget_tokens":2047}"#, .low),
        (#"{"type":"enabled","budget_tokens":2048}"#, .high),
        (#"{"type":"enabled","budget_tokens":16383}"#, .high),
        (#"{"type":"enabled","budget_tokens":16384}"#, .xhigh),
        (#"{"type":"enabled","budget_tokens":32000}"#, .xhigh),
        (#"{"type":"enabled"}"#, .high),
        (#"{"type":"adaptive"}"#, .high),
    ])
    func anthropicThinkingMapsToTheQwen4Effort(thinking: String, expected: Qwen4ReasoningEffort) throws {
        let request = try Self.validatedAnthropic(thinking)
        #expect(request.qwen4ReasoningEffort == expected)
        #expect(request.enableThinking == (expected != .off))
    }

    @Test func anthropicThinkingIsIgnoredForGemma() throws {
        // The translation leaves the fields out instead of failing; Gemma's
        // validator never sees them.
        let request = try Self.validatedAnthropic(
            #"{"type":"enabled","budget_tokens":2000}"#, family: .gemma4)
        #expect(request.qwen4ReasoningEffort == nil)
        #expect(request.enableThinking)
    }
}