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
        // D11: `--reasoning-effort` names the effort and `--no-thinking`
        // means `off`; with neither, the format's reference mapping resolves
        // the default (`high`). The parser has already refused the flag on
        // other families and the pairing with `--reasoning-depth`.
        var chatOptions = Qwen4ChatOptions(addGenerationPrompt: true)
        if args.noThinking {
            chatOptions.reasoningEffort = .off
        } else if let effort = args.reasoningEffort {
            chatOptions.reasoningEffort = effort
        }
        let effort = try chatOptions.resolvedEffort()

        // The split only exists in chat mode, where the generation prompt
        // carries the think frame; a raw prompt streams verbatim, the way
        // the Qwen3.6 branch and the S8 golden do.
        let chatMode: Bool
        var promptIds: [Int32]
        switch input {
        case .raw(let text):
            chatMode = false
            // Qwen has no BOS token; `encode` ignores `addBOS` by design.
            promptIds = tokenizer.encode(text, addBOS: false)
        case .messages(let messages):
            chatMode = true
            promptIds = try Qwen4ChatFormat(tokenizer: tokenizer).encode(
                messages: try qwen4ChatMessages(messages),
                options: chatOptions)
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
        // in milliseconds, the way the Qwen3.6 branch does. An untouched knob
        // takes the family default for the resolved effort (U4, D14): 1.0/20/
        // 0.95 with reasoning, 0.7/20/0.80 with effort `off`.
        let effectiveMaxNew = min(args.maxNew, args.maxContext - promptIds.count)
        let config = try qwen4GenerationConfig(args: args,
                                               effort: effort,
                                               maxNewTokens: effectiveMaxNew)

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

/// The generation config for a Qwen4 run (S25, D11, U4): a sampling knob the
/// user left untouched takes the family default for the resolved effort —
/// `FamilySampling.defaults(forFamily: .qwen4Moe, reasoningEffort:)`; a knob
/// the user set keeps their value.
func qwen4GenerationConfig(args: Args,
                           effort: Qwen4ReasoningEffort,
                           maxNewTokens: Int) throws -> GenerationConfig {
    guard let defaults = FamilySampling.defaults(forFamily: .qwen4Moe,
                                                 reasoningEffort: effort) else {
        // The resolver answers `nil` only for the families that keep their
        // own handling; Qwen4 always has defaults. Unreachable, but a silent
        // fallback would invent numbers the plan never fixed.
        throw ArgsError.invalidValue(flag: "--reasoning-effort",
                                     value: "no sampling defaults for \(effort.rawValue)")
    }
    let temperature = args.temperatureSet ? args.temperature : defaults.temperature
    let topK = args.topKSet ? args.topK : defaults.topK
    let topP = args.topPSet ? args.topP : defaults.topP
    // The parse-level check only sees the raw flag values, where Gemma's
    // defaults are what fill the gaps; this is the family-aware one.
    guard !(temperature > 0 && topK == nil && topP.map({ $0 < 1 }) == true) else {
        throw ArgsError.invalidValue(
            flag: "--top-p",
            value: "\(topP ?? 0) requires --top-k between 1 and 256")
    }
    return GenerationConfig(
        maxNewTokens: maxNewTokens,
        temperature: temperature,
        topK: topK,
        topP: topP,
        repetitionPenalty: args.repetitionPenalty,
        seed: args.seed,
        stopStrings: args.stops,
        extraStopTokens: [])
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