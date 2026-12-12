import Foundation
import Metal
import TurboFieldfare

/// The Qwen4 branch of the CLI run (S25, D3). The runner and the tokenizer
/// come from `LanguageModelRunnerFactory`, the same factory the Gemma and
/// Qwen3.6 branches use; the family is the one the installed manifest
/// declared, and the footer names it. Text in, text out: images are refused
/// up front (D12), the same rule the Qwen3.6 branch applies.
func runQwen4Family(args: Args,
                    input: PromptInput,
                    modelURL: URL,
                    stdout: FileHandle,
                    stderr: FileHandle,
                    variant: CLIModelVariant) async -> RunResult {
    do {
        // D12: Qwen4 packs have no vision companion. Refuse before any GPU
        // work, fail-closed, with the message the Qwen3.6 branch uses.
        if !args.images.isEmpty || input.hasImages {
            return errored(stderr, "image input is not available for this model", 2)
        }
        let chatTokenizer: any ChatTokenizer = try await LanguageModelRunnerFactory.loadTokenizer(
            family: .qwen4Moe, forModelDirectory: modelURL)
        guard let tokenizer = chatTokenizer as? Qwen4Tokenizer else {
            return errored(stderr, "tokenizer does not match the model family", 1)
        }
        // The S11 Qwen4 chat format renders the conversation and appends the
        // generation prompt; with no effort request the reference mapping
        // resolves the default effort (D11: `high`). The reasoning-effort
        // flags and the reasoning/content split arrive with the next steps
        // of this section; until then a chat turn streams verbatim.
        var promptIds: [Int32]
        switch input {
        case .raw(let text):
            // Qwen has no BOS token; `encode` ignores `addBOS` by design.
            promptIds = tokenizer.encode(text, addBOS: false)
        case .messages(let messages):
            promptIds = try Qwen4ChatFormat(tokenizer: tokenizer).encode(
                messages: try qwen4ChatMessages(messages),
                options: Qwen4ChatOptions(addGenerationPrompt: true))
        case .multimodal:
            return errored(stderr, "image input is not available for this model", 2)
        }
        guard !promptIds.isEmpty else { return errored(stderr, "empty prompt", 2) }
        guard promptIds.count < args.maxContext else {
            return errored(
                stderr,
                "context overflow: prompt \(promptIds.count) reaches maxContext \(args.maxContext)",
                2)
        }

        // `auto` resolves from the prompt's real length; the prompt is
        // already encoded, so no cheap estimate is needed here.
        var effectiveArgs = args
        if args.resolvesPrefillChunkAuto {
            effectiveArgs.prefillChunkTokens =
                PrefillRuntimeConfig.autoChunkTokens(promptTokens: promptIds.count)
            if !args.quiet {
                let line = "[prefill chunk auto: "
                    + "\(effectiveArgs.prefillChunkTokens) tokens for a "
                    + "\(promptIds.count)-token prompt]\n"
                stderr.write(Data(line.utf8))
            }
        }
        let args = effectiveArgs
        let runtime = try args.resolvedRuntimeConfiguration(
            forceLogitsHead: false, imagePrompt: false)
        // Before the model load: an invalid sampling combination is refused
        // in milliseconds, the way the Qwen3.6 branch does. Until the
        // effort flags land, an untouched knob takes the checkpoint's own
        // value, which is the family default for a reasoning turn (U4).
        let effectiveMaxNew = min(args.maxNew, args.maxContext - promptIds.count)
        let config = try qwenGenerationConfig(args: args, maxNewTokens: effectiveMaxNew)

        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: modelURL,
            device: context.device,
            streamingMode: .pread(slotCount: runtime.expertCacheSlots),
            expertCachePolicy: runtime.modelExpertCachePolicy,
            integrityPolicy: .fullSha256)
        let runner = try LanguageModelRunnerFactory.make(
            model: model,
            context: context,
            maxContext: args.maxContext)
        let scratch = try RawCompletionScratch(context: context,
                                               vocab: model.config.vocabSize)

        let stats = try await runRawCompletion(
            producer: runner,
            tokenizer: chatTokenizer,
            promptIds: promptIds,
            multimodalInput: nil,
            config: config,
            context: context,
            scratch: scratch,
            prefillConfig: runtime.prefillConfig) { progress in
                switch progress {
                case .prefill:
                    break
                case .token(_, _, let delta):
                    if !delta.isEmpty { stdout.write(Data(delta.utf8)) }
                case .tail(let tail):
                    stdout.write(Data(tail.utf8))
                }
            }

        if !args.quiet {
            // The loaded model's own record, not the pre-load read: the
            // footer names what actually ran, family included.
            let footer = timingFooter(
                reason: String(describing: stats.reason),
                prefillTokens: stats.prefillTokens,
                newTokens: stats.newTokens,
                decodeSeconds: stats.decodeSeconds,
                variant: CLIModelVariant(profile: model.quantProfile,
                                         manifestModelID: model.modelID,
                                         family: model.family))
            stderr.write(Data(footer.utf8))
        }
        return RunResult(exitCode: 0)
    } catch let error as ArgsError {
        return errored(stderr, "\(error)", 2)
    } catch is CancellationError {
        stdout.write(Data("\n".utf8))
        return RunResult(exitCode: 130)
    } catch {
        return errored(stderr, "\(error)", 1)
    }
}

/// The CLI's parsed messages in the S11 Qwen4 chat shape. The CLI's message
/// surface carries no tool calls and no reasoning history, so the conversion
/// maps roles and text content only; the role sets are identical.
func qwen4ChatMessages(_ messages: [GFTokenizer.Message]) throws -> [Qwen4ChatMessage] {
    try messages.map { message in
        guard let role = Qwen4ChatMessage.Role(rawValue: message.role.rawValue) else {
            throw ArgsError.invalidValue(
                flag: "--messages-file", value: "unknown role: \(message.role.rawValue)")
        }
        return Qwen4ChatMessage(role: role,
                                content: message.content.map { .text($0) } ?? .none)
    }
}