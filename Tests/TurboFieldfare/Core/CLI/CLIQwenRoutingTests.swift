import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareCLICore

/// S22: the CLI routes by the family the installed manifest declares (D3),
/// refuses image input for Qwen before any model work (D12), and fills the
/// sampling knobs the user left untouched with the checkpoint's own
/// `generation_config.json` values (D10, U4). The routing tests run against
/// a manifest-only directory: the refusal and the variant read never touch
/// weights or a tokenizer, so no installed model is needed.
@Suite struct CLIQwenRoutingTests {

    private static let zeroSHA = String(repeating: "0", count: 64)

    /// A manifest-only directory carrying the pinned Qwen values, valid for
    /// `ManifestReader.load` and therefore for `CLIModelVariant.read`.
    private static func writeQwenManifestDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen-manifest-test-\(UUID().uuidString)")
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
        let qwen35: [String: Any] = [
            "linearNumKeyHeads": 16, "linearNumValueHeads": 32,
            "linearKeyHeadDim": 128, "linearValueHeadDim": 128,
            "linearConvKernel": 4, "rmsNormEps": 1e-6,
            "normWeightsShifted": true, "attentionOutputGate": true,
            "sharedExpertGate": true,
        ]
        func slot(_ bits: Int) -> [String: Any] {
            ["weightBits": bits, "scheme": "affine", "scaleType": "BF16",
             "biasType": "BF16", "groupSize": 64]
        }
        func write(_ root: [String: Any]) throws -> URL {
            let data = try JSONSerialization.data(
                withJSONObject: root, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: dir.appendingPathComponent("manifest.json"))
            return dir
        }
        let root: [String: Any] = [
            "magic": "GTURBO", "versionMajor": 1, "versionMinor": 0,
            "flags": ["streamingPresent": true, "turboQuantKV": false,
                      "aneSharedExpert": false],
            "modelID": "mlx-community/Qwen3.6-35B-A3B-4bit",
            "modelFamily": "qwen3_5_moe",
            "qwen35": qwen35,
            "arch": arch,
            "quant": [
                "embedding": slot(4), "attention": slot(4), "router": slot(8),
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
        return try write(root)
    }

    /// A manifest-only directory for the Qwen4 family (S25): the same
    /// pinned Qwen4 geometry the routing tests use, with the `qwen4` block
    /// of C4 in place of the Qwen3.6 one. The router slot is 4 bits: the
    /// `qwen4Affine4` profile of C5, the only pair the Qwen4 family gate
    /// accepts.
    private static func writeQwen4ManifestDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen4-manifest-test-\(UUID().uuidString)")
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
        func slot(_ bits: Int) -> [String: Any] {
            ["weightBits": bits, "scheme": "affine", "scaleType": "BF16",
             "biasType": "BF16", "groupSize": 64]
        }
        let root: [String: Any] = [
            "magic": "GTURBO", "versionMajor": 1, "versionMinor": 0,
            "flags": ["streamingPresent": true, "turboQuantKV": false,
                      "aneSharedExpert": false],
            "modelID": "mlx-community/Qwen4-35B-A3B-4bit-text",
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

    private static func capture(_ url: URL) throws -> String {
        String(data: try Data(contentsOf: url), encoding: .utf8) ?? ""
    }

    /// Routing is the manifest's, never a flag: the family read from the
    /// installed pack names itself in the variant footer.
    @Test func qwenManifestNamesTheFamilyInVariantAndFooter() throws {
        let directory = try Self.writeQwenManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let variant = try CLIModelVariant.read(modelDirectory: directory)
        #expect(variant.family == .qwen35Moe)
        #expect(variant.label == "4-bit")
        #expect(variant.manifestModelID == "mlx-community/Qwen3.6-35B-A3B-4bit")
        #expect(variant.footerLine
            == "[variant=4-bit family=qwen3_5_moe "
            + "manifest_model_id=mlx-community/Qwen3.6-35B-A3B-4bit]")
    }

    /// D12: an image on a Qwen pack is refused up front, fail-closed, before
    /// any tokenizer or GPU work. The manifest-only directory proves the
    /// refusal needs no model: it happens on the first line of the Qwen
    /// branch, and the same message the server will use.
    @Test func qwenImagePromptIsRefusedBeforeAnyModelWork() async throws {
        let directory = try Self.writeQwenManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen-img-out-\(UUID().uuidString)")
        let errURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen-img-err-\(UUID().uuidString)")
        try Data().write(to: outURL)
        try Data().write(to: errURL)
        let stdout = try FileHandle(forWritingTo: outURL)
        let stderr = try FileHandle(forWritingTo: errURL)
        defer { try? stdout.close(); try? stderr.close() }
        let args = Args(model: directory.path,
                        chatPrompt: "what is in this image?",
                        images: ["/nonexistent/missing.png"],
                        maxNew: 8)
        let result = await run(args: args, stdout: stdout, stderr: stderr)
        #expect(result.exitCode == 2)
        #expect(try Self.capture(outURL).isEmpty)
        #expect(try Self.capture(errURL)
            == "error: image input is not available for this model\n")
    }

    /// `--messages-file` reaches the image path with `args.images` empty, so
    /// the refusal must ask the parsed input, not the flag list: an
    /// `image_file` part is refused with the same message and code.
    @Test func qwenMessagesFileImageIsRefusedToo() async throws {
        let directory = try Self.writeQwenManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let messagesURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen-messages-\(UUID().uuidString).json")
        let messages: [[String: Any]] = [[
            "role": "user",
            "content": [
                ["type": "text", "text": "what is in this image?"],
                ["type": "image_file", "path": "/nonexistent/missing.png"],
            ],
        ]]
        let data = try JSONSerialization.data(withJSONObject: messages)
        try data.write(to: messagesURL)
        defer { try? FileManager.default.removeItem(at: messagesURL) }
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen-msg-out-\(UUID().uuidString)")
        let errURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen-msg-err-\(UUID().uuidString)")
        try Data().write(to: outURL)
        try Data().write(to: errURL)
        let stdout = try FileHandle(forWritingTo: outURL)
        let stderr = try FileHandle(forWritingTo: errURL)
        defer { try? stdout.close(); try? stderr.close() }
        let args = Args(model: directory.path,
                        messagesFile: messagesURL.path,
                        maxNew: 8)
        let result = await run(args: args, stdout: stdout, stderr: stderr)
        #expect(result.exitCode == 2)
        #expect(try Self.capture(outURL).isEmpty)
        #expect(try Self.capture(errURL)
            == "error: image input is not available for this model\n")
    }

    @Test func noThinkingDefaultsOffAndTheFlagTurnsItOn() throws {
        let plain = try Args.parse(["--model", "m.gturbo", "--chat-prompt", "hi"])
        #expect(!plain.noThinking)
        let off = try Args.parse([
            "--model", "m.gturbo", "--chat-prompt", "hi", "--no-thinking",
        ])
        #expect(off.noThinking)
    }

    /// Reasoning depth (D11): the depth parses to a level, and its absence is the unbounded run
    /// this CLI has always done. The flag belongs to Qwen3.6, so the parse
    /// needs a Qwen3.6 manifest directory (S25's family gate reads it).
    @Test func reasoningDepthParsesToALevelAndDefaultsToUnbounded() throws {
        let directory = try Self.writeQwenManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let plain = try Args.parse(["--model", directory.path, "--chat-prompt", "hi"])
        #expect(plain.reasoningDepth == nil)
        for depth in ReasoningDepth.allCases {
            let args = try Args.parse([
                "--model", directory.path, "--chat-prompt", "hi",
                "--reasoning-depth", depth.rawValue,
            ])
            #expect(args.reasoningDepth == depth)
        }
    }

    @Test func reasoningDepthRefusesAValueThatIsNotALevel() {
        #expect(throws: ArgsError.invalidValue(flag: "--reasoning-depth", value: "deep")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--chat-prompt", "hi",
                "--reasoning-depth", "deep",
            ])
        }
    }

    /// A depth for a turn that does no reasoning bounds nothing: refused,
    /// rather than silently dropping one of the two flags.
    @Test func reasoningDepthAndNoThinkingAreMutuallyExclusive() {
        #expect(throws: ArgsError.mutuallyExclusive("--no-thinking", "--reasoning-depth")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--chat-prompt", "hi",
                "--no-thinking", "--reasoning-depth", "low",
            ])
        }
    }

    /// The knob-level tracking behind D10: a flag the user passed is recorded
    /// as set, and only a flag they passed; the parse-level defaults stay
    /// Gemma's either way.
    @Test func samplingFlagsRecordWhoSetThem() throws {
        let untouched = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(untouched.temperature == 0.2 && !untouched.temperatureSet)
        #expect(untouched.topK == 64 && !untouched.topKSet)
        #expect(untouched.topP == 0.95 && !untouched.topPSet)

        let passed = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--temperature", "0.3", "--top-k", "8", "--top-p", "0.5",
        ])
        #expect(passed.temperature == 0.3 && passed.temperatureSet)
        #expect(passed.topK == 8 && passed.topKSet)
        #expect(passed.topP == 0.5 && passed.topPSet)
    }

    /// U4: on Qwen, every knob the user left untouched takes the checkpoint's
    /// own value; the user's knobs survive untouched.
    @Test func qwenSamplingDefaultsFollowTheCheckpoint() throws {
        let arguments = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        let config = try qwenGenerationConfig(args: arguments, maxNewTokens: 32)
        #expect(config.maxNewTokens == 32)
        #expect(config.temperature == 1.0)
        #expect(config.topK == 20)
        #expect(config.topP == 0.95)

        let mine = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--temperature", "0", "--top-p", "1",
        ])
        let kept = try qwenGenerationConfig(args: mine, maxNewTokens: 8)
        #expect(kept.temperature == 0)
        #expect(kept.topK == 20)   // untouched: still the checkpoint's
        #expect(kept.topP == 1.0)  // set by the user: theirs
    }

    // MARK: - S25 step 2: the reasoning-effort flag

    /// D11: `--reasoning-effort` parses to a Qwen4 effort level and its
    /// absence leaves the format's reference mapping in charge (default
    /// `high`); `--no-thinking` stays the `off` request.
    @Test func reasoningEffortParsesToALevelAndDefaultsToAbsent() throws {
        let directory = try Self.writeQwen4ManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let plain = try Args.parse(["--model", directory.path, "--chat-prompt", "hi"])
        #expect(plain.reasoningEffort == nil)
        #expect(!plain.noThinking)
        for effort in Qwen4ReasoningEffort.allCases {
            let args = try Args.parse([
                "--model", directory.path, "--chat-prompt", "hi",
                "--reasoning-effort", effort.rawValue,
            ])
            #expect(args.reasoningEffort == effort)
        }
    }

    /// An unknown effort name is refused by the flag itself, before any
    /// family reading.
    @Test func reasoningEffortRefusesAValueThatIsNotALevel() {
        #expect(throws: ArgsError.invalidValue(flag: "--reasoning-effort", value: "medium")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--chat-prompt", "hi",
                "--reasoning-effort", "medium",
            ])
        }
    }

    /// The family gate (S25, D11): the manifest is a few kilobytes, so the
    /// flag is refused before any model load on every family but Qwen4, and
    /// `--reasoning-depth` on every family but Qwen3.6. A directory that
    /// names no family answers the Gemma fallback here, the same one the
    /// ceiling check uses; the load refuses it with its own precise reason.
    @Test func reasoningEffortIsRefusedOnOtherFamilies() throws {
        let qwen4 = try Self.writeQwen4ManifestDirectory()
        let qwen36 = try Self.writeQwenManifestDirectory()
        defer {
            try? FileManager.default.removeItem(at: qwen4)
            try? FileManager.default.removeItem(at: qwen36)
        }
        // Qwen4 takes the flag; the Qwen3.6 pack refuses it.
        _ = try Args.parse([
            "--model", qwen4.path, "--chat-prompt", "hi",
            "--reasoning-effort", "high",
        ])
        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", qwen36.path, "--chat-prompt", "hi",
                "--reasoning-effort", "high",
            ])
        }
        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--chat-prompt", "hi",
                "--reasoning-effort", "high",
            ])
        }
        // The mirror gate: `--reasoning-depth` is Qwen3.6-only.
        _ = try Args.parse([
            "--model", qwen36.path, "--chat-prompt", "hi",
            "--reasoning-depth", "low",
        ])
        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", qwen4.path, "--chat-prompt", "hi",
                "--reasoning-depth", "low",
            ])
        }
    }

    /// A native effort and a token depth bound the same reasoning by two
    /// measures that cannot be reconciled: refused together. Qwen4 refuses
    /// `--reasoning-depth` on its own family gate first, so the exclusive
    /// check is proven on the Qwen3.6 directory, where the depth parses.
    @Test func reasoningEffortAndReasoningDepthAreMutuallyExclusive() throws {
        let qwen36 = try Self.writeQwenManifestDirectory()
        defer { try? FileManager.default.removeItem(at: qwen36) }
        #expect(throws: ArgsError.mutuallyExclusive("--reasoning-effort", "--reasoning-depth")) {
            _ = try Args.parse([
                "--model", qwen36.path, "--chat-prompt", "hi",
                "--reasoning-effort", "high", "--reasoning-depth", "low",
            ])
        }
    }

    /// D11/U4: the generation config fills an untouched knob with the family
    /// default for the resolved effort — 1.0/20/0.95 with reasoning,
    /// 0.7/20/0.80 with `off` — and a knob the user set keeps their value.
    @Test func qwen4SamplingDefaultsFollowTheResolvedEffort() throws {
        let arguments = Args(model: "q4.gturbo", prompt: "hi")
        for effort in [Qwen4ReasoningEffort.low, .high, .xhigh] {
            let config = try qwen4GenerationConfig(args: arguments,
                                                   effort: effort,
                                                   maxNewTokens: 32)
            #expect(config.maxNewTokens == 32)
            #expect(config.temperature == 1.0)
            #expect(config.topK == 20)
            #expect(config.topP == 0.95)
        }
        let off = try qwen4GenerationConfig(args: arguments,
                                            effort: .off,
                                            maxNewTokens: 32)
        #expect(off.temperature == 0.7)
        #expect(off.topK == 20)
        #expect(off.topP == 0.80)

        let mine = Args(model: "q4.gturbo", prompt: "hi",
                        temperature: 0.3, topP: 1.0,
                        temperatureSet: true, topPSet: true)
        let kept = try qwen4GenerationConfig(args: mine,
                                             effort: .high,
                                             maxNewTokens: 8)
        #expect(kept.temperature == 0.3)
        #expect(kept.topK == 20)   // untouched: still the family default
        #expect(kept.topP == 1.0)  // set by the user: theirs
    }

    /// The family-aware companion of the parse-level `--top-p` check: a
    /// disabled top-k cannot pair with an effective top-p under one (D10).
    @Test func qwenSamplingRefusesTopPWithoutTopK() {
        let arguments = Args(model: "m.gturbo", prompt: "hi",
                             topK: nil, topP: 0.95,
                             topKSet: true)
        #expect(throws: ArgsError.invalidValue(
            flag: "--top-p",
            value: "0.95 requires --top-k between 1 and 256")) {
            _ = try qwenGenerationConfig(args: arguments, maxNewTokens: 8)
        }
    }

    // MARK: - S25 step 5: Qwen4 arguments and errors

    /// D12 on Qwen4: an image is refused before any tokenizer or GPU work,
    /// fail-closed, with the message and exit code the Qwen3.6 branch uses.
    /// The manifest-only directory proves the refusal needs no model: it
    /// happens on the first line of the Qwen4 branch.
    @Test func qwen4ImagePromptIsRefusedBeforeAnyModelWork() async throws {
        let directory = try Self.writeQwen4ManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen4-img-out-\(UUID().uuidString)")
        let errURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen4-img-err-\(UUID().uuidString)")
        try Data().write(to: outURL)
        try Data().write(to: errURL)
        let stdout = try FileHandle(forWritingTo: outURL)
        let stderr = try FileHandle(forWritingTo: errURL)
        defer { try? stdout.close(); try? stderr.close() }
        let args = Args(model: directory.path,
                        chatPrompt: "what is in this image?",
                        images: ["/nonexistent/missing.png"],
                        maxNew: 8)
        let result = await run(args: args, stdout: stdout, stderr: stderr)
        #expect(result.exitCode == 2)
        #expect(try Self.capture(outURL).isEmpty)
        #expect(try Self.capture(errURL)
            == "error: image input is not available for this model\n")
    }

    /// `--messages-file` reaches the image path with `args.images` empty, so
    /// the Qwen4 refusal must ask the parsed input too: an `image_file` part
    /// is refused with the same message and code.
    @Test func qwen4MessagesFileImageIsRefusedToo() async throws {
        let directory = try Self.writeQwen4ManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let messagesURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen4-messages-\(UUID().uuidString).json")
        let messages: [[String: Any]] = [[
            "role": "user",
            "content": [
                ["type": "text", "text": "what is in this image?"],
                ["type": "image_file", "path": "/nonexistent/missing.png"],
            ],
        ]]
        let data = try JSONSerialization.data(withJSONObject: messages)
        try data.write(to: messagesURL)
        defer { try? FileManager.default.removeItem(at: messagesURL) }
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen4-msg-out-\(UUID().uuidString)")
        let errURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("cli-qwen4-msg-err-\(UUID().uuidString)")
        try Data().write(to: outURL)
        try Data().write(to: errURL)
        let stdout = try FileHandle(forWritingTo: outURL)
        let stderr = try FileHandle(forWritingTo: errURL)
        defer { try? stdout.close(); try? stderr.close() }
        let args = Args(model: directory.path,
                        messagesFile: messagesURL.path,
                        maxNew: 8)
        let result = await run(args: args, stdout: stdout, stderr: stderr)
        #expect(result.exitCode == 2)
        #expect(try Self.capture(outURL).isEmpty)
        #expect(try Self.capture(errURL)
            == "error: image input is not available for this model\n")
    }

    /// `--no-thinking` and `--reasoning-effort off` ask the same thing (D11):
    /// redundant but not contradictory, so the parse admits the pair and the
    /// run uses `.off` either way.
    @Test func noThinkingAndReasoningEffortOffParseTogether() throws {
        let directory = try Self.writeQwen4ManifestDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let args = try Args.parse([
            "--model", directory.path, "--chat-prompt", "hi",
            "--no-thinking", "--reasoning-effort", "off",
        ])
        #expect(args.noThinking)
        #expect(args.reasoningEffort == .off)
    }

    /// The family gate's errors name the flag, the family the pack declares,
    /// and why — not just "an ArgsError". A directory that cannot answer the
    /// family reads as the Gemma fallback, the same one the ceiling check
    /// uses, and the rejection says so.
    @Test func familyGateErrorsNameTheFlagAndTheFamily() throws {
        let qwen4 = try Self.writeQwen4ManifestDirectory()
        let qwen36 = try Self.writeQwenManifestDirectory()
        defer {
            try? FileManager.default.removeItem(at: qwen4)
            try? FileManager.default.removeItem(at: qwen36)
        }
        #expect(throws: ArgsError.invalidValue(
            flag: "--reasoning-effort",
            value: "the model at \(qwen36.path) is not Qwen4 "
                + "(family qwen3_5_moe); this flag is Qwen4-only")) {
            _ = try Args.parse([
                "--model", qwen36.path, "--chat-prompt", "hi",
                "--reasoning-effort", "high",
            ])
        }
        // The unreadable directory falls back to Gemma.
        #expect(throws: ArgsError.invalidValue(
            flag: "--reasoning-effort",
            value: "the model at m.gturbo is not Qwen4 "
                + "(family gemma4); this flag is Qwen4-only")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--chat-prompt", "hi",
                "--reasoning-effort", "high",
            ])
        }
        // The mirror gate names Qwen3.6 the same way.
        #expect(throws: ArgsError.invalidValue(
            flag: "--reasoning-depth",
            value: "the model at \(qwen4.path) is not Qwen3.6 "
                + "(family qwen4_moe); this flag is Qwen-only")) {
            _ = try Args.parse([
                "--model", qwen4.path, "--chat-prompt", "hi",
                "--reasoning-depth", "low",
            ])
        }
    }

    /// The CLI's message conversion maps roles and text only (S25, step 1):
    /// every `GFTokenizer.Role` has its Qwen4 counterpart, a string content
    /// becomes `.text`, an absent one `.none`, and a historical tool call
    /// does not survive — the CLI surface has no tools.
    @Test func qwen4ChatMessagesMapsRolesAndTextOnly() throws {
        let messages = [
            GFTokenizer.Message(role: .system, content: "be brief"),
            GFTokenizer.Message(role: .user, content: nil),
            GFTokenizer.Message(role: .assistant, content: "done"),
            GFTokenizer.Message(role: .tool, content: "result",
                                toolCallID: "call-1"),
        ]
        let mapped = try qwen4ChatMessages(messages)
        #expect(mapped.count == 4)
        #expect(mapped.map(\.role) == [.system, .user, .assistant, .tool])
        #expect(mapped[0].content == .text("be brief"))
        #expect(mapped[1].content == .none)
        #expect(mapped[2].content == .text("done"))
        #expect(mapped[3].content == .text("result"))
        #expect(mapped[3].toolCalls.isEmpty)
        #expect(mapped[3].toolCallID == nil)
    }

    /// The family-aware companion of the parse-level `--top-p` check, on the
    /// Qwen4 config builder: the same disabled-top-k pairing is refused (D10).
    @Test func qwen4GenerationConfigRefusesTopPWithoutTopK() {
        let arguments = Args(model: "q4.gturbo", prompt: "hi",
                             topK: nil, topP: 0.95,
                             topKSet: true)
        #expect(throws: ArgsError.invalidValue(
            flag: "--top-p",
            value: "0.95 requires --top-k between 1 and 256")) {
            _ = try qwen4GenerationConfig(args: arguments,
                                          effort: .high,
                                          maxNewTokens: 8)
        }
    }

    /// The closed failure the run reports when the model emits a tool-call
    /// block anyway: the CLI has no tool surface (S25, step 3).
    @Test func qwen4ToolCallRefusedNamesTheClosedFailure() {
        #expect(Qwen4ToolCallRefused().description
            == "tool call output is not available for this CLI")
    }
}
