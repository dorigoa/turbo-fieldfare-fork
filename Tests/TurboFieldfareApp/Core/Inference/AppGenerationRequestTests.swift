import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

@Suite struct AppGenerationRequestTests {
    private let existingDirectory = FileManager.default.temporaryDirectory

    @Test func defaultRequestUsesDocumentedSamplingPolicy() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory, prompt: "hello")
        #expect(request.maxNewTokens == 4_096)
        #expect(request.temperature == 0.2)
        #expect(request.topK == 64)
        #expect(request.topP == 0.95)
        #expect(request.repetitionPenalty == 1)
        #expect(!request.isPureGreedy)
    }

    @Test func temperatureZeroRemainsPureGreedyWithTruncationDefaults() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory,
                                           prompt: "hello",
                                           temperature: 0)
        #expect(request.topK == 64)
        #expect(request.topP == 0.95)
        #expect(request.isPureGreedy)
    }

    @Test func emptyPromptRejected() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory, prompt: "   ")
        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
    }

    @Test func invalidMaxTokensRejected() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory,
                                           prompt: "hello", maxNewTokens: 0)
        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
    }

    @Test func invalidSlotCountRejected() {
        var options = AppRuntimeOptions()
        options.expertCacheSlots = 7
        let request = AppGenerationRequest(modelDirectory: existingDirectory,
                                           prompt: "hello", runtimeOptions: options)
        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
    }

    @Test func repetitionPenaltyBelowOneRejected() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory,
                                           prompt: "hello", repetitionPenalty: 0.9)
        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
    }

    @Test func invalidTopKRejected() {
        for topK in [0, 257] {
            let request = AppGenerationRequest(modelDirectory: existingDirectory,
                                               prompt: "hello", topK: topK)
            #expect(throws: AppInferenceError.self) {
                try request.validate()
            }
        }
    }

    @Test func invalidTopPRejected() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory,
                                           prompt: "hello", topP: 1.1)
        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
    }

    @Test func stochasticTopPRequiresTopK() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory,
                                           prompt: "hello", topK: nil, topP: 0.95)
        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
    }

    @Test func missingModelDirectoryRejected() {
        let request = AppGenerationRequest(
            modelDirectory: URL(fileURLWithPath: "/nonexistent/model.gturbo"),
            prompt: "hello")
        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
    }

    @Test func imageOnlyRequestIsValid() throws {
        let attachment = StagedImage(
            fileURL: URL(fileURLWithPath: "/tmp/image.png"),
            displayName: "image.png",
            encodedBytes: 4,
            sha256: String(repeating: "a", count: 64))
        let request = AppGenerationRequest(
            modelDirectory: existingDirectory,
            prompt: "",
            imageAttachments: [attachment])
        try request.validate()
    }

    private func image(_ name: String) -> StagedImage {
        StagedImage(
            fileURL: URL(fileURLWithPath: "/tmp/\(name)"),
            displayName: name, encodedBytes: 4,
            sha256: String(repeating: "a", count: 64))
    }

    @Test func imageCapacityShrinksAsTheConversationFills() throws {
        // An empty conversation still keeps the reply's reserve free.
        let capacity = VisionImageTokenBudget.capacity(
            maxContext: 8_192, reservedTextTokens: ConversationGenerationReserve.tokens)
        #expect(capacity >= 2, "the fixture needs room for more than one image")
        let attachments = (0..<capacity).map { image("image-\($0).png") }

        try AppGenerationRequest(
            modelDirectory: existingDirectory, prompt: "describe these",
            imageAttachments: attachments, maxContextTokens: 8_192).validate()

        let carried = 8_192 - VisionImageTokenBudget.maximumTokensPerImage
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest(
                modelDirectory: existingDirectory, prompt: "and these",
                imageAttachments: attachments, maxContextTokens: 8_192,
                continuesConversation: true,
                conversationTokens: carried).validate()
        }
    }

    @Test func aTurnCarryingOneImageStillFitsLateInAConversation() throws {
        // One image, the reply's reserve, and a little text still fit.
        let carried = 8_192 - VisionImageTokenBudget.maximumTokensPerImage
            - ConversationGenerationReserve.tokens - 16
        try AppGenerationRequest(
            modelDirectory: existingDirectory, prompt: "what is this",
            imageAttachments: [image("one.png")], maxContextTokens: 8_192,
            continuesConversation: true,
            conversationTokens: carried).validate()
        // Without room for the reply, the same image is refused here rather
        // than after the runtime has encoded it.
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest(
                modelDirectory: existingDirectory, prompt: "what is this",
                imageAttachments: [image("one.png")], maxContextTokens: 8_192,
                continuesConversation: true,
                conversationTokens: carried + ConversationGenerationReserve.tokens).validate()
        }
    }

    @Test func aOneShotRequestReservesNothingAndKeepsItsOldCapacity() throws {
        let request = AppGenerationRequest(
            modelDirectory: existingDirectory, prompt: "hello")
        #expect(!request.continuesConversation)
        #expect(request.conversationTokens == 0)
        try request.validate()
    }

    @Test(arguments: [Int.min, -1, 8_193, Int.max])
    func invalidConversationTokenCountsAreRejectedBeforeBudgetArithmetic(_ tokens: Int) {
        let request = AppGenerationRequest(
            modelDirectory: existingDirectory,
            prompt: "hello",
            imageAttachments: [image("one.png")],
            maxContextTokens: 8_192,
            conversationTokens: tokens)

        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
    }

    @Test func conversationTokenBoundariesAreValid() throws {
        for tokens in [0, 8_192] {
            try AppGenerationRequest(
                modelDirectory: existingDirectory,
                prompt: "hello",
                maxContextTokens: 8_192,
                conversationTokens: tokens).validate()
        }
    }

    /// The model's `max_position_embeddings`. A context above it is not a
    /// memory question — no machine makes a position the model was never
    /// trained to address valid — so it is refused here rather than surfacing
    /// as a KV allocation the runtime throws on.
    @Test func acontextAboveTheModelCeilingIsRejectedNamingBothNumbers() throws {
        let ceiling = ArchConfig.gemma4_26B_A4B.maxPositionEmbeddings
        #expect(ceiling == 262_144)

        try AppGenerationRequest(
            modelDirectory: existingDirectory, prompt: "hello",
            maxContextTokens: ceiling).validate()

        do {
            try AppGenerationRequest(
                modelDirectory: existingDirectory, prompt: "hello",
                maxContextTokens: ceiling + 1).validate()
            Issue.record("a context above the model ceiling was accepted")
        } catch let error as AppInferenceError {
            let message = "\(error)"
            #expect(message.contains("262145"))
            #expect(message.contains("262144"))
        }
    }

    @Test func invalidContextCannotOverflowImageCapacity() {
        let request = AppGenerationRequest(
            modelDirectory: existingDirectory,
            prompt: "hello",
            imageAttachments: [image("one.png")],
            maxContextTokens: Int.min,
            conversationTokens: Int.max)

        #expect(throws: AppInferenceError.self) {
            try request.validate()
        }
        #expect(VisionImageTokenBudget.capacity(
            maxContext: Int.min, reservedTextTokens: Int.max) == 0)
        #expect(VisionImageTokenBudget.capacity(
            maxContext: Int.max, reservedTextTokens: Int.min) == 0)
    }

    @Test func duplicateAndMalformedImageDescriptorsAreRejected() {
        let id = UUID()
        let attachment = StagedImage(
            id: id,
            fileURL: URL(fileURLWithPath: "/tmp/image.png"),
            displayName: "image.png",
            encodedBytes: 4,
            sha256: String(repeating: "a", count: 64))
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest(
                modelDirectory: existingDirectory,
                prompt: "",
                imageAttachments: [attachment, attachment]).validate()
        }
        let malformed = StagedImage(
            fileURL: URL(fileURLWithPath: "/tmp/image.png"),
            displayName: "image.png",
            encodedBytes: 4,
            sha256: "not-a-digest")
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest(
                modelDirectory: existingDirectory,
                prompt: "",
                imageAttachments: [malformed]).validate()
        }
    }

    /// D13: the app reads the ceiling from the installed manifest, so a Qwen4
    /// pack admits the rungs above the 262,144 every other family was held to,
    /// and a context past its 1,048,576 is refused naming that ceiling.
    @Test func qwen4PackAdmitsTheContextsAboveTheGemmaCeiling() throws {
        let directory = try writeQwen4Manifest()
        defer { try? FileManager.default.removeItem(at: directory) }
        for context in [262_145, 524_288, 1_048_576] {
            try AppGenerationRequest(
                modelDirectory: directory, prompt: "hello",
                maxContextTokens: context).validate()
        }
        do {
            try AppGenerationRequest(
                modelDirectory: directory, prompt: "hello",
                maxContextTokens: 1_048_577).validate()
            Issue.record("a context above the Qwen4 ceiling was accepted")
        } catch let error as AppInferenceError {
            let message = "\(error)"
            #expect(message.contains("1048577"))
            #expect(message.contains("1048576"))
        }
    }

    /// Just the manifest, with the pinned Qwen4 constants (D1, D2, C4): the
    /// family and its 1,048,576 ceiling are read from it alone.
    private func writeQwen4Manifest() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-qwen4-app-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: dir.appendingPathComponent("packed_experts"), withIntermediateDirectories: true)
        func slot(_ bits: Int) -> [String: Any] {
            ["weightBits": bits, "scheme": "affine", "scaleType": "BF16",
             "biasType": "BF16", "groupSize": 64]
        }
        let zeroSHA = String(repeating: "0", count: 64)
        let manifest: [String: Any] = [
            "magic": "GTURBO", "versionMajor": 1, "versionMinor": 0,
            "flags": ["streamingPresent": true],
            "modelID": "mlx-community/Qwen4-35B-A3B-4bit-text",
            "modelFamily": "qwen4_moe",
            "qwen4": [
                "linearNumKeyHeads": 16, "linearNumValueHeads": 32,
                "linearKeyHeadDim": 128, "linearValueHeadDim": 128,
                "linearConvKernel": 4, "rmsNormEps": 1e-6,
                "normWeightsShifted": true, "deltaNetGate": "sigmoid",
                "routerDType": "bf16", "hcCount": 4, "hcLowRank": 256,
                "indexerHeads": 4, "indexerHeadDim": 128, "indexerBudget": 2048,
                "indexerCompressRatio": 4, "pleLayer": 1, "ngramSize": 3,
                "ngramHeads": 16, "pleConvKernel": 4, "pleConvDilation": 3,
                "maxPositionEmbeddings": 1_048_576,
            ],
            "arch": [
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
            ],
            "quant": [
                "embedding": slot(4), "attention": slot(4), "router": slot(4),
                "sharedExpert": slot(4), "routedExpert": slot(4),
            ],
            "files": [
                "model_weights.bin": ["size": 0, "sha256": zeroSHA],
                "packed_experts/layout.json": ["size": 0, "sha256": zeroSHA],
            ],
            "expertsPerLayer": 256,
            "numLayers": 40,
            "expertStride": 16_384,
        ]
        let data = try JSONSerialization.data(
            withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: dir.appendingPathComponent("manifest.json"))
        return dir
    }
}
