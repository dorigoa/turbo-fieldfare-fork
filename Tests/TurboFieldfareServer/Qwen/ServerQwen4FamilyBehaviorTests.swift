import Foundation
import NIOCore
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

/// S26 step 2: the family facts the request and session branches ask about.
/// Qwen4 speaks the Qwen chat surface and is served text-only, so the
/// checks that used to compare against `.qwen35Moe` alone now ask the
/// family helper; Gemma keeps its own answers, byte for byte.
@Suite("Server Qwen4 family behavior")
struct ServerQwen4FamilyBehaviorTests {

    // MARK: - The helper itself

    @Test func familyHelperAnswersPerFamily() {
        #expect(ModelFamily.gemma4.hasQwenChatFormat == false)
        #expect(ModelFamily.qwen35Moe.hasQwenChatFormat == true)
        #expect(ModelFamily.qwen4Moe.hasQwenChatFormat == true)
        #expect(ModelFamily.gemma4.servesTextOnly == false)
        #expect(ModelFamily.qwen35Moe.servesTextOnly == true)
        #expect(ModelFamily.qwen4Moe.servesTextOnly == true)
    }

    // MARK: - D12: text-only serving

    /// The startup refusal runs on the manifest family alone, before the
    /// tokenizer or the weights open: an explicit `--vision-pack` for a
    /// Qwen4 pack is refused with the path that caused it.
    @Test func explicitVisionPackWithQwen4RefusesStartup() async throws {
        let directory = try ServerQwen4ModelIdentityTests.writeQwen4ManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let ghostPack = directory.appendingPathComponent("ghost.vision.gturbo")
        do {
            _ = try await ServerModelSession.load(
                modelDirectory: directory,
                maxContext: 4096,
                visionPackURL: ghostPack,
                runtimeConfiguration: .production)
            Issue.record("a Qwen4 pack accepted an explicit vision pack")
        } catch let error as ServerModelSessionError {
            guard case .visionUnsupportedForQwen(let path) = error else {
                Issue.record("expected visionUnsupportedForQwen, got \(error)")
                return
            }
            #expect(path == ghostPack.path)
            #expect(error.description.contains("vision is not available for this model"))
        }
    }

    /// A real image reaches the streaming body parser first, which refuses
    /// images before staging any byte. Under Qwen4 it answers with the D12
    /// body, not the companion-pack message of Gemma.
    @Test func streamedImageIsRefusedWithTheD12Body() throws {
        let parser = StreamingChatRequestBody(visionCapability: "missing",
                                              family: .qwen4Moe)
        var buffer = ByteBuffer(bytes: Data(
            #"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,YWJj"}}]}]}"#.utf8))
        #expect(throws: ServerRequestError.invalid(
            message: "image input is not available for this model",
            param: "messages", code: "image_not_supported")) {
            try parser.feed(&buffer)
        }
    }

    // MARK: - The prompt cache closes tool turns like Qwen3.6

    private let domain = ServerPromptCacheDomain(
        modelID: "model",
        sourceSnapshotHash: "snapshot",
        runtimeProfileHash: "profile",
        maximumContext: 16_384,
        kvStorage: "fp16",
        fp16RingEnabled: false,
        templateSHA256: "template")

    private func request(
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition] = []
    ) -> ValidatedChatRequest {
        ValidatedChatRequest(
            messages: messages,
            imageIdentities: [],
            tools: tools,
            stream: false,
            includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
            maximumCompletionTokens: 16)
    }

    private func rawResult(
        kvBacked: [Int32],
        boundary: Int32,
        reason: StopReason
    ) -> RawDecodeResult {
        RawDecodeResult(
            prefillTokens: kvBacked.count,
            cachedPromptTokens: 0,
            computedPrefillTokens: kvBacked.count,
            prefillSeconds: 0,
            newTokens: 1,
            decodeSeconds: 0,
            reason: reason,
            kvPosition: kvBacked.count,
            kvBackedTokenIDs: kvBacked,
            uncommittedBoundaryTokenIDs: [boundary])
    }

    /// Qwen4 closes every turn — tool calls included — on `im_end`, so a
    /// cached tool turn that stopped `.endOfTurn` resumes through the
    /// bridge, and one that stopped `.toolCalls` (Gemma's closure) misses.
    /// The bridge is a stub: this step proves the family decision, the
    /// Qwen4 bridge itself arrives with the cache step.
    @Test(arguments: [
        (StopReason.endOfTurn, true),
        (StopReason.toolCalls, false),
    ])
    func qwen4ToolTurnClosureResumesOnlyOnEndOfTurn(
        reason: StopReason,
        expectHit: Bool
    ) throws {
        let tools = [GFTokenizer.FunctionDefinition(
            name: "read", description: "Read a file.",
            parameters: .object(["type": .string("object")]))]
        let historical = GFTokenizer.HistoricalToolCall(
            id: "call_1", name: "read",
            arguments: .object(["path": .string("/tmp/x")]))
        let call = ParsedToolCall(id: "call_1", name: "read",
                                  arguments: historical.arguments,
                                  argumentsJSON: #"{"path":"/tmp/x"}"#)
        let initial = request(
            messages: [GFTokenizer.Message(role: .user, content: "first")], tools: tools)
        var cache = ServerPromptCache()
        #expect(cache.publish(
            domain: domain, request: initial, content: "", calls: [call],
            result: rawResult(kvBacked: [1, 2, 3], boundary: 248_046,
                              reason: reason)) == .published)

        let continuation = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
            GFTokenizer.Message(role: .assistant, content: nil, toolCalls: [historical]),
            GFTokenizer.Message(role: .tool, content: "file text", toolCallID: "call_1"),
        ], tools: tools)
        let bridge = StubContinuationBridge(suffix: [248_046, 7])
        let match = cache.match(domain: domain, request: continuation,
                                renderedPromptIDs: nil,
                                bridge: bridge, family: .qwen4Moe)
        if expectHit {
            guard case .hit(let effective, let cached) = match else {
                Issue.record("expected a Qwen4 tool-result continuation hit")
                return
            }
            #expect(cached == 3)
            #expect(effective == [1, 2, 3, 248_046, 7])
        } else {
            #expect(match.missReason == .unsupportedContinuation)
        }
    }
}

/// A bridge that answers with a fixed suffix: the family decision is what
/// this suite pins, not the rendering.
private struct StubContinuationBridge: ServerPromptContinuationBridge {
    let suffix: [Int32]

    func encodeTextContinuation(userContent: String) -> [Int32] { suffix }

    func encodeToolResultContinuation(
        cachedMessages: [GFTokenizer.Message],
        assistant: GFTokenizer.Message,
        incomingMessages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition]
    ) throws -> [Int32] { suffix }
}