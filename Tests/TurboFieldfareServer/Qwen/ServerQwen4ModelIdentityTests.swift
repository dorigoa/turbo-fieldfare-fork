import Foundation
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

/// S26 step 1: a Qwen4 pack selects the Qwen4 serving identity before any
/// model work. The manifest family decides the tokenizer and the runner,
/// the API model ID is the manifest's own (D9), the Qwen4-only context
/// rungs are admitted for it (D13), and a client naming any other model is
/// refused (`model_not_found`) rather than served Qwen4.
@Suite("Server Qwen4 model identity")
struct ServerQwen4ModelIdentityTests {

    private static let zeroSHA = String(repeating: "0", count: 64)
    static let qwen4ManifestModelID = "mlx-community/Qwen4-35B-A3B-4bit-text"

    /// A manifest-only directory carrying the pinned Qwen4 values (C4),
    /// valid for `ManifestReader.load` and therefore for
    /// `ServerModelVariant.read`. No weights are written: the identity
    /// comes from the manifest alone.
    static func writeQwen4ManifestDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("server-qwen4-identity-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: dir.appendingPathComponent("packed_experts"),
            withIntermediateDirectories: true)

        let arch: [String: Any] = [
            "hiddenSize": 2048, "ffnIntermediate": 512, "moeIntermediateSize": 512,
            "numHeads": 16, "numKVHeads": 2, "numFullKVHeads": 2,
            "headDim": 256, "fullHeadDim": 256, "vocabSize": 248_320,
            "slidingWindow": 0, "finalLogitSoftcap": 0,
            "ropeTheta": 10_000_000, "fullRopeTheta": 10_000_000,
            "partialRotaryFactor": 0.25, "numLayers": 40,
            "numExperts": 256, "topKExperts": 8,
            "tieWordEmbeddings": false, "attentionKEqV": false,
            "hiddenActivation": "silu",
            "fullAttentionLayerMask": (0..<40).map { $0 % 4 == 3 ? 1 : 0 },
        ]
        let qwen4: [String: Any] = [
            "linearNumKeyHeads": 16, "linearNumValueHeads": 32,
            "linearKeyHeadDim": 128, "linearValueHeadDim": 128,
            "linearConvKernel": 4, "rmsNormEps": 1e-6,
            "normWeightsShifted": true, "deltaNetGate": "sigmoid",
            "routerDType": "bf16", "hcCount": 4, "hcLowRank": 256,
            "indexerHeads": 4, "indexerHeadDim": 128, "indexerBudget": 2048,
            "indexerCompressRatio": 4, "pleLayer": 1, "ngramSize": 3,
            "ngramHeads": 16, "pleConvKernel": 4, "pleConvDilation": 3,
            "maxPositionEmbeddings": 1_048_576,
        ]
        // The `qwen4Affine4` profile: every slot 4-bit, the Qwen4 router
        // included (QwenProfile pins the pair family/profile).
        func slot(_ bits: Int) -> [String: Any] {
            ["weightBits": bits, "scheme": "affine", "scaleType": "BF16",
             "biasType": "BF16", "groupSize": 64]
        }
        let root: [String: Any] = [
            "magic": "GTURBO", "versionMajor": 1, "versionMinor": 0,
            "flags": ["streamingPresent": true, "turboQuantKV": false,
                      "aneSharedExpert": false],
            "modelID": qwen4ManifestModelID,
            "modelFamily": "qwen4_moe",
            "qwen4": qwen4,
            "arch": arch,
            "quant": [
                "embedding": slot(4), "attention": slot(4), "router": slot(4),
                "sharedExpert": slot(4), "routedExpert": slot(4),
            ],
            "files": [
                "model_weights.bin": ["size": 1024, "sha256": zeroSHA],
                "packed_experts/layout.json": ["size": 1024, "sha256": zeroSHA],
            ],
            "expertsPerLayer": 256,
            "numLayers": 40,
            "expertStride": 16_384,
        ]

        let data = try JSONSerialization.data(
            withJSONObject: root, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: dir.appendingPathComponent("manifest.json"))
        return dir
    }

    /// The read that gates the whole session: the manifest names the Qwen4
    /// family and the 4-bit profile, and the pack answers to its manifest
    /// ID, never to a Gemma or Qwen3.6 name.
    @Test func qwen4ManifestReadsWithItsFamilyAndServesItsOwnID() throws {
        let directory = try Self.writeQwen4ManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let variant = try #require(try ServerModelVariant.read(modelDirectory: directory))
        #expect(variant.family == .qwen4Moe)
        #expect(variant.profile == .qwen4Affine4)
        #expect(variant.manifestModelID == Self.qwen4ManifestModelID)
        #expect(variant.defaultAPIModelID == Self.qwen4ManifestModelID)
    }

    /// The default `--model-id` from the manifest, and the Qwen4-only
    /// context rungs (D13) admitted for the Qwen4 profile.
    @Test func qwen4ManifestDecidesTheDefaultModelIDAndContextRungs() throws {
        let directory = try Self.writeQwen4ManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let arguments = try ServerArguments.parse(
            ["--model", directory.path, "--max-context", "4096"],
            hostMemoryBytes: 32 << 30, environment: [:])
        #expect(arguments.modelVariant?.family == .qwen4Moe)
        #expect(arguments.modelID == Self.qwen4ManifestModelID)

        let wide = try ServerArguments.parse(
            ["--model", directory.path, "--max-context", "1048576"],
            hostMemoryBytes: 32 << 30, environment: [:])
        #expect(wide.maxContext == 1_048_576)
    }

    /// The ready-time log line names the Qwen4 family; the fields scripts
    /// read before are unchanged.
    @Test func modelOpenedLogNamesTheQwen4Family() {
        let variant = ServerModelVariant(
            profile: .qwen4Affine4,
            manifestModelID: Self.qwen4ManifestModelID,
            family: .qwen4Moe)
        #expect(ServerLog.modelOpenedMessage(variant)
            == "model opened variant=4-bit "
            + "manifest_model_id=\(Self.qwen4ManifestModelID) family=qwen4_moe")
    }

    /// The listing names the Qwen4 ID; requests naming any other model —
    /// including the Gemma and Qwen3.6 names — get `model_not_found`.
    @Test func qwen4ModelIDIsListedAndOtherIDsAreRefused() async throws {
        let modelID = ServerModelVariant(
            profile: .qwen4Affine4,
            manifestModelID: Self.qwen4ManifestModelID,
            family: .qwen4Moe).defaultAPIModelID
        #expect(modelID == Self.qwen4ManifestModelID)
        let server = TurboFieldfareHTTPServer(
            modelID: modelID,
            queueLimit: 1,
            backend: Qwen4IdentityStubBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let models = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!).0
        let listing = try #require(
            JSONSerialization.jsonObject(with: models) as? [String: Any])
        let entries = try #require(listing["data"] as? [[String: Any]])
        #expect(entries.map { $0["id"] as? String } == [modelID])

        func complete(model: String) async throws -> (Int?, String) {
            var request = URLRequest(
                url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.httpBody = try JSONSerialization.data(withJSONObject: [
                "model": model,
                "messages": [["role": "user", "content": "hi"]],
            ])
            let (data, response) = try await URLSession.shared.data(for: request)
            return ((response as? HTTPURLResponse)?.statusCode,
                    String(decoding: data, as: UTF8.self))
        }
        let served = try await complete(model: modelID)
        #expect(served.0 == 200)
        for foreign in [ServerModelVariant.legacyAPIModelID,
                        "mlx-community/Qwen3.6-35B-A3B-4bit", "some-other-model"] {
            let refused = try await complete(model: foreign)
            #expect(refused.0 == 404, "model \(foreign) must be refused")
            #expect(refused.1.contains("model_not_found"))
        }

        try await server.shutdown()
    }
}

private actor Qwen4IdentityStubBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        onEvent(.content("hello"))
        return ServerCompletion(
            content: "hello",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 1, totalTokens: 4))
    }
}