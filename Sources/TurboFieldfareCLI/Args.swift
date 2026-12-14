import Foundation
import TurboFieldfare

public struct Args: Equatable, Sendable {
    public var model: String
    public var prompt: String?
    public var chatPrompt: String?
    public var messagesFile: String?
    public var images: [String]
    public var visionPack: String?
    public var visionResidency: VisionResidencyPolicy
    public var maxNew: Int
    public var maxContext: Int
    public var temperature: Float
    public var topK: Int?
    public var topP: Float?
    /// True when the user passed the sampling flag at all (D10): the family
    /// applies its own default (U4) to a knob the flag left untouched.
    public var temperatureSet: Bool
    public var topKSet: Bool
    public var topPSet: Bool
    public var repetitionPenalty: Float
    public var seed: UInt64?
    public var stops: [String]
    /// Qwen only (D11): when set, the generation prompt starts the turn after
    /// an empty think block instead of inside one, so the model answers
    /// without a reasoning block.
    public var noThinking: Bool
    /// Qwen only: how many tokens the model may spend inside its think block
    /// before the runtime closes it and makes it answer. nil leaves the
    /// reasoning unbounded, which is what every run did before the flag
    /// existed. Mutually exclusive with `noThinking`: a depth for a turn that
    /// does no reasoning is refused rather than silently dropped.
    public var reasoningDepth: ReasoningDepth?
    /// Qwen4 only (S25, D11): the native reasoning effort of the chat
    /// template. nil leaves the decision to the format's reference mapping
    /// (default `high`); `--no-thinking` means `.off`. The parser refuses the
    /// flag for the other families, so no run outside Qwen4 ever reads it.
    public var reasoningEffort: Qwen4ReasoningEffort?
    public var quiet: Bool
    public var expertCacheSlots: Int
    public var expertCachePolicy: RuntimeExpertCachePolicy
    public var prefillPolicy: RuntimePrefillPolicy
    public var prefillChunkTokens: Int
    /// `--prefill-chunk-tokens auto`: the size is decided once the prompt length
    /// is known, which needs the tokenizer and, for images, their geometry.
    public var prefillChunkTokensAuto: Bool
    public var rdadvisePolicy: RDAdvicePolicyMode
    public var earlyExpertRead: RuntimeEarlyExpertRead

    public init(model: String,
                prompt: String? = nil,
                chatPrompt: String? = nil,
                messagesFile: String? = nil,
                images: [String] = [],
                visionPack: String? = nil,
                visionResidency: VisionResidencyPolicy = .defaultPolicy,
                maxNew: Int = 1_024,
                maxContext: Int = 8192,
                temperature: Float = 0.2,
                topK: Int? = 64,
                topP: Float? = 0.95,
                temperatureSet: Bool = false,
                topKSet: Bool = false,
                topPSet: Bool = false,
                repetitionPenalty: Float = 1.0,
                seed: UInt64? = nil,
                stops: [String] = [],
                noThinking: Bool = false,
                reasoningDepth: ReasoningDepth? = nil,
                reasoningEffort: Qwen4ReasoningEffort? = nil,
                quiet: Bool = false,
                expertCacheSlots: Int = RuntimeConfiguration.production.expertCacheSlots,
                expertCachePolicy: RuntimeExpertCachePolicy = RuntimeConfiguration.production.expertCachePolicy,
                prefillPolicy: RuntimePrefillPolicy = RuntimeConfiguration.production.prefillPolicy,
                prefillChunkTokens: Int = RuntimeConfiguration.production.prefillChunkTokens,
                prefillChunkTokensAuto: Bool = false,
                rdadvisePolicy: RDAdvicePolicyMode = RuntimeConfiguration.production.rdadvisePolicy,
                earlyExpertRead: RuntimeEarlyExpertRead = RuntimeConfiguration.production.earlyExpertRead) {
        self.model = model
        self.prompt = prompt
        self.chatPrompt = chatPrompt
        self.messagesFile = messagesFile
        self.images = images
        self.visionPack = visionPack
        self.visionResidency = visionResidency
        self.maxNew = maxNew
        self.maxContext = maxContext
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.temperatureSet = temperatureSet
        self.topKSet = topKSet
        self.topPSet = topPSet
        self.repetitionPenalty = repetitionPenalty
        self.seed = seed
        self.stops = stops
        self.noThinking = noThinking
        self.reasoningDepth = reasoningDepth
        self.reasoningEffort = reasoningEffort
        self.quiet = quiet
        self.expertCacheSlots = expertCacheSlots
        self.expertCachePolicy = expertCachePolicy
        self.prefillPolicy = prefillPolicy
        self.prefillChunkTokens = prefillChunkTokens
        self.prefillChunkTokensAuto = prefillChunkTokensAuto
        self.rdadvisePolicy = rdadvisePolicy
        self.earlyExpertRead = earlyExpertRead
    }
}

public enum ArgsError: Error, Equatable, CustomStringConvertible {
    case helpRequested
    case unknownFlag(String)
    case missingValue(flag: String)
    case invalidValue(flag: String, value: String)
    case requiredMissing(String)
    case mutuallyExclusive(String, String)
    case modeMissing
    case imagePromptNeedsExpertCacheSlots(have: Int, need: Int)
    case contextExceedsModel(requested: Int, maximum: Int)

    public var description: String {
        switch self {
        case .helpRequested: return "help requested"
        case .unknownFlag(let flag): return "unknown flag: \(flag)"
        case .missingValue(let flag): return "missing value for \(flag)"
        case .invalidValue(let flag, let value): return "invalid value for \(flag): \(value)"
        case .requiredMissing(let flag): return "required flag missing: \(flag)"
        case .mutuallyExclusive(let a, let b): return "\(a) and \(b) are mutually exclusive"
        case .modeMissing:
            return "one of --prompt, --chat-prompt or --messages-file is required"
        case .imagePromptNeedsExpertCacheSlots(let have, let need):
            return "--image requires chunked prefill, which needs at least \(need) "
                + "expert-cache slots; --expert-cache-slots \(have) cannot serve it: "
                + "raise --expert-cache-slots to \(need) or more, or drop --image"
        case .contextExceedsModel(let requested, let maximum):
            return "--max-context \(requested) exceeds the model's maximum position \(maximum)"
        }
    }
}

extension Args {
    /// Whether `--prefill-chunk-tokens auto` has a size to resolve at all.
    ///
    /// Under `--prefill off` the config is `.off` and the size is inert, and an
    /// image turn there is coerced to the runtime's own chunked default rather
    /// than to a resolved size, so resolving one would only announce a number
    /// nothing goes on to use.
    public var resolvesPrefillChunkAuto: Bool {
        prefillChunkTokensAuto && prefillPolicy != .off
    }

    public static let usage = """
    TurboFieldfareCLI — Gemma 4 26B-A4B and Qwen 3.6 35B-A3B text generation

    usage: TurboFieldfareCLI --model <dir>
           (--prompt <string> | --chat-prompt <string> | --messages-file <path>) [options]

    required:
      --model <dir>             Path to a .gturbo model directory, 4-bit or 8-bit;
                                the variant and the family are read from its manifest.
      --prompt <string>         Raw-completion prompt.
      --chat-prompt <string>    Single-turn instruction chat; pairs with --image
      --messages-file <path>    JSON chat messages with role and content fields.
      --image <path>            Attach an image; repeatable. Needs --chat-prompt
                                and an installed companion pack.
      --vision-pack <dir>       Companion pack (default beside the model).
      --vision-residency <on-demand|keep-ready>
                                Routed-expert residency during vision (default on-demand).

    options:
      --max-new <int>            Generated-token limit (default 1024).
      --max-context <int>        Context limit in tokens (default 8192; the ceiling
                                 is the model family's: 262144, or 1048576 for Qwen4).
      --temperature <float>      Sampling temperature (Gemma 0.2, Qwen 1.0; 0 = greedy).
      --top-k <int>              Top-k truncation, 1...256 (Gemma 64, Qwen 20; 0 = off).
      --top-p <float>            Nucleus truncation (default 0.95 for both families).
      --repetition-penalty <f>   Repetition penalty (default 1.0).
      --seed <uint64>            Deterministic sampling seed (default off).
      --stop <string>            Stop substring (repeatable).
      --no-thinking              Qwen only: start the turn after an empty think
                                 block, so the model answers without reasoning
                                 (default: reasoning on, streamed to stderr).
                                 On Qwen4 it means --reasoning-effort off.
      --reasoning-depth <level>  Qwen only: how deeply to reason before answering:
                                 low (\(ReasoningDepth.low.budgetTokens) tokens), medium (\(ReasoningDepth.medium.budgetTokens)) or high (\(ReasoningDepth.high.budgetTokens)).
                                 When the budget runs out the runtime closes the
                                 think block so the model answers. Default:
                                 unbounded, which on this checkpoint can spend
                                 the whole --max-new reasoning and answer
                                 nothing. Rejected together with --no-thinking
                                 (reasoning off has no depth to bound) or with
                                 --reasoning-effort. Qwen4 refuses this flag
      --reasoning-effort <effort>
                                 Qwen4 only: the native reasoning effort of the
                                 chat template: off, low, high or xhigh
                                 (default: the template's own, high). With
                                 --no-thinking it means off. Rejected together
                                 with --reasoning-depth. The other families
                                 refuse this flag.
      --quiet                    Suppress the footer: a variant line
                                 (variant=4-bit or variant=8-bit, plus the
                                 model family) and the timing line.
      --expert-cache-slots <n>   Expert-cache slots: \(RuntimeConfiguration.allowedValueList(RuntimeConfiguration.allowedExpertCacheSlots)) (default 16).
      --expert-cache-policy <s>  Expert-cache policy: lfu or lru (default lfu).
      --prefill on|off           Enable or disable chunked prompt prefill (default on).
                                 Chunked prefill requires 16 or more cache slots.
      --prefill-chunk-tokens <n|auto>
                                 Prefill chunk size: \(RuntimeConfiguration.allowedValueList(RuntimeConfiguration.allowedPrefillChunkTokens, alsoAccepting: ["auto"]))
                                 (default 128). Each chunk re-reads the routed
                                 expert pool, so larger chunks read less; auto
                                 picks the smallest size that covers the prompt.
      --rdadvise <s>             Read-advice policy: off, default, bounded, or adaptive (default off).
      --early-expert-read <s>    Prefetch predicted next-layer expert weights:
                                 off or router (default off).
      --help                     Show this message.
    """

    public func resolvedRuntimeConfiguration(
        forceLogitsHead: Bool,
        imagePrompt: Bool = false) throws -> RuntimeConfiguration {
        // Images reach the runtime two ways, `--image` and `image_file` parts
        // inside `--messages-file`, and only the first fills `images`. Asking
        // the caller keeps the second from surviving validation and dying in
        // the routed tile scheduler after the model load and every GPU encode.
        guard !imagePrompt
                || expertCacheSlots
                >= RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill else {
            throw ArgsError.imagePromptNeedsExpertCacheSlots(
                have: expertCacheSlots,
                need: RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill)
        }
        guard RuntimeConfiguration.allowedExpertCacheSlots.contains(expertCacheSlots) else {
            throw ArgsError.invalidValue(
                flag: "--expert-cache-slots", value: "\(expertCacheSlots)")
        }
        guard RuntimeConfiguration.allowedPrefillChunkTokens.contains(prefillChunkTokens) else {
            throw ArgsError.invalidValue(
                flag: "--prefill-chunk-tokens", value: "\(prefillChunkTokens)")
        }
        let chunkedPrefillSupported = expertCacheSlots >=
            RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill
        guard prefillPolicy == .off || chunkedPrefillSupported else {
            throw ArgsError.invalidValue(
                flag: "--expert-cache-slots",
                value: "\(expertCacheSlots) requires --prefill off")
        }
        return RuntimeConfiguration(
            expertCacheSlots: expertCacheSlots,
            expertCachePolicy: expertCachePolicy,
            rdadvisePolicy: rdadvisePolicy,
            prefillEnabled: prefillPolicy == .chunked,
            prefillChunkTokens: prefillChunkTokens,
            forceLogitsHead: forceLogitsHead,
            earlyExpertRead: earlyExpertRead)
    }

    public static func parse(_ argv: [String]) throws -> Args {
        var model: String?
        var prompt: String?
        var chatPrompt: String?
        var messagesFile: String?
        var images: [String] = []
        var visionPack: String?
        var visionResidency: VisionResidencyPolicy = .defaultPolicy
        var maxNew = 1_024
        var maxContext = 8192
        var temperature: Float = 0.2
        var topK: Int? = 64
        var topP: Float? = 0.95
        var temperatureSet = false
        var topKSet = false
        var topPSet = false
        var repetitionPenalty: Float = 1.0
        var seed: UInt64?
        var stops: [String] = []
        var noThinking = false
        var reasoningDepth: ReasoningDepth?
        var reasoningEffort: Qwen4ReasoningEffort?
        var quiet = false
        let runtimeDefaults = RuntimeConfiguration.production
        var expertCacheSlots = runtimeDefaults.expertCacheSlots
        var expertCachePolicy = runtimeDefaults.expertCachePolicy
        var prefillPolicy = runtimeDefaults.prefillPolicy
        var prefillChunkTokens = runtimeDefaults.prefillChunkTokens
        var prefillChunkTokensAuto = false
        var rdadvisePolicy = runtimeDefaults.rdadvisePolicy
        var earlyExpertRead = runtimeDefaults.earlyExpertRead

        var index = 0
        while index < argv.count {
            let flag = argv[index]
            switch flag {
            case "--help":
                throw ArgsError.helpRequested
            case "--quiet":
                quiet = true
                index += 1
            case "--model":
                model = try takeValue(argv, &index, flag: flag)
            case "--prompt":
                prompt = try takeValue(argv, &index, flag: flag)
            case "--chat-prompt":
                chatPrompt = try takeValue(argv, &index, flag: flag)
            case "--image":
                images.append(try takeValue(argv, &index, flag: flag))
            case "--vision-pack":
                visionPack = try takeValue(argv, &index, flag: flag)
            case "--vision-residency":
                let value = try takeValue(argv, &index, flag: flag)
                guard let policy = VisionResidencyPolicy(rawValue: value) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                visionResidency = policy
            case "--messages-file":
                messagesFile = try takeValue(argv, &index, flag: flag)
            case "--max-new":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value), parsed > 0 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                maxNew = parsed
            case "--max-context":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value), parsed > 0 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                // The ceiling is checked after the loop: it is the model
                // family's (D13), and the family is named by the manifest the
                // `--model` path leads to.
                maxContext = parsed
            case "--temperature":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Float(value), parsed >= 0 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                temperature = parsed
                temperatureSet = true
            case "--top-k":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value), (0...256).contains(parsed) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                topK = parsed == 0 ? nil : parsed
                topKSet = true
            case "--top-p":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Float(value), parsed > 0, parsed <= 1 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                topP = parsed
                topPSet = true
            case "--repetition-penalty":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Float(value), parsed > 0 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                repetitionPenalty = parsed
            case "--seed":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = UInt64(value) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                seed = parsed
            case "--stop":
                stops.append(try takeValue(argv, &index, flag: flag))
            case "--no-thinking":
                noThinking = true
                index += 1
            case "--reasoning-depth":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = ReasoningDepth(rawValue: value) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                reasoningDepth = parsed
            case "--reasoning-effort":
                let value = try takeValue(argv, &index, flag: flag)
                // Unknown names get the flag's own invalid-value complaint;
                // the family gate below refuses the flag where it does not
                // belong.
                guard let parsed = Qwen4ReasoningEffort(rawValue: value) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                reasoningEffort = parsed
            case "--expert-cache-slots":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value),
                      RuntimeConfiguration.allowedExpertCacheSlots.contains(parsed) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                expertCacheSlots = parsed
            case "--expert-cache-policy":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = RuntimeExpertCachePolicy(rawValue: value) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                expertCachePolicy = parsed
            case "--prefill":
                let value = try takeValue(argv, &index, flag: flag)
                switch value {
                case "on": prefillPolicy = .chunked
                case "off": prefillPolicy = .off
                default: throw ArgsError.invalidValue(flag: flag, value: value)
                }
            case "--prefill-chunk-tokens":
                let value = try takeValue(argv, &index, flag: flag)
                if value == "auto" {
                    prefillChunkTokensAuto = true
                    break
                }
                guard let parsed = Int(value),
                      RuntimeConfiguration.allowedPrefillChunkTokens.contains(parsed) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                // A repeated flag is last-one-wins in both directions: without
                // this clear, an explicit size after `auto` parses and is then
                // overridden at run time by the resolved size.
                prefillChunkTokensAuto = false
                prefillChunkTokens = parsed
            case "--rdadvise":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = RDAdvicePolicyMode(rawValue: value) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                rdadvisePolicy = parsed
            case "--early-expert-read":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = RuntimeEarlyExpertRead(rawValue: value) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                earlyExpertRead = parsed
            default:
                throw ArgsError.unknownFlag(flag)
            }
        }

        guard let model else { throw ArgsError.requiredMissing("--model") }
        // The ceiling is the checkpoint's, and it is the family's own (D13):
        // Gemma and Qwen3.6 answer 262,144, Qwen4 answers 1,048,576. The
        // manifest names the family; a directory that cannot answer it is
        // measured against the Gemma ceiling every model was refused above
        // before Qwen4 existed, and the load would fail on that same manifest
        // with its precise reason.
        let ceiling = ContextAdmission.maxPositionCeiling(
            modelDirectory: URL(fileURLWithPath: model))
        guard maxContext <= ceiling else {
            throw ArgsError.contextExceedsModel(requested: maxContext, maximum: ceiling)
        }
        if prompt != nil && messagesFile != nil {
            throw ArgsError.mutuallyExclusive("--prompt", "--messages-file")
        }
        if prompt != nil, chatPrompt != nil {
            throw ArgsError.mutuallyExclusive("--prompt", "--chat-prompt")
        }
        if messagesFile != nil, chatPrompt != nil {
            throw ArgsError.mutuallyExclusive("--chat-prompt", "--messages-file")
        }
        if prompt != nil, !images.isEmpty {
            throw ArgsError.mutuallyExclusive("--prompt", "--image")
        }
        // A depth for a turn that does no reasoning at all has nothing to
        // bound. Refusing is the fail-closed answer the rest of this parser
        // gives: silently dropping one of the two would leave the caller
        // believing a control they passed took effect.
        if noThinking, reasoningDepth != nil {
            throw ArgsError.mutuallyExclusive("--no-thinking", "--reasoning-depth")
        }
        // A native effort and a token depth bound the same reasoning by
        // two measures that cannot be reconciled: refused together.
        // `--reasoning-effort off` and `--no-thinking` ask the same thing
        // (D11), so passing both is redundant but not contradictory; the run
        // uses `.off` either way.
        if reasoningEffort != nil, reasoningDepth != nil {
            throw ArgsError.mutuallyExclusive("--reasoning-effort", "--reasoning-depth")
        }
        let minimumSlots = RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill
        if !images.isEmpty, expertCacheSlots < minimumSlots {
            throw ArgsError.imagePromptNeedsExpertCacheSlots(
                have: expertCacheSlots, need: minimumSlots)
        }
        if !images.isEmpty, chatPrompt == nil {
            // Naming the flag the user actually left out. Reporting a conflict
            // with `--messages-file` sent them looking for a flag they never
            // passed, in the most likely first-run mistake there is.
            throw messagesFile == nil
                ? ArgsError.requiredMissing("--chat-prompt")
                : ArgsError.mutuallyExclusive("--image", "--messages-file")
        }
        if prompt == nil && chatPrompt == nil && messagesFile == nil {
            throw ArgsError.modeMissing
        }
        if temperature > 0, topK == nil, let topP, topP < 1 {
            throw ArgsError.invalidValue(
                flag: "--top-p",
                value: "\(topP) requires --top-k between 1 and 256")
        }
        // The reasoning flags belong to a family before any model load:
        // the manifest is a few kilobytes and names the family (S25, D11).
        // `--reasoning-effort` is Qwen4-only and `--reasoning-depth` is
        // Qwen3.6-only, so passing either to another family is a clear
        // error, never a silently ignored knob. A model directory that
        // cannot be read answers the Gemma family here, the same fallback
        // the ceiling check above uses; the load refuses it with its own
        // precise reason.
        let modelFamily: ModelFamily = {
            guard let manifest = try? ManifestReader.load(
                    directoryURL: URL(fileURLWithPath: model),
                    expecting: .gemma4_26B_A4B),
                  let name = manifest.modelFamily else {
                // An absent or unreadable manifest answers Gemma, the same
                // fallback the ceiling check above uses.
                return .gemma4
            }
            return ModelFamily(rawValue: name) ?? .gemma4
        }()
        if reasoningEffort != nil, modelFamily != .qwen4Moe {
            throw ArgsError.invalidValue(
                flag: "--reasoning-effort",
                value: "the model at \(model) is not Qwen4 "
                    + "(family \(modelFamily.rawValue)); this flag is Qwen4-only")
        }
        if reasoningDepth != nil, modelFamily != .qwen35Moe {
            throw ArgsError.invalidValue(
                flag: "--reasoning-depth",
                value: "the model at \(model) is not Qwen3.6 "
                    + "(family \(modelFamily.rawValue)); this flag is Qwen-only")
        }
        let arguments = Args(model: model,
                             prompt: prompt,
                             chatPrompt: chatPrompt,
                             messagesFile: messagesFile,
                             images: images,
                             visionPack: visionPack,
                             visionResidency: visionResidency,
                             maxNew: maxNew,
                             maxContext: maxContext,
                             temperature: temperature,
                             topK: topK,
                             topP: topP,
                             temperatureSet: temperatureSet,
                             topKSet: topKSet,
                             topPSet: topPSet,
                             repetitionPenalty: repetitionPenalty,
                             seed: seed,
                             stops: stops,
                             noThinking: noThinking,
                             reasoningDepth: reasoningDepth,
                             reasoningEffort: reasoningEffort,
                             quiet: quiet,
                             expertCacheSlots: expertCacheSlots,
                             expertCachePolicy: expertCachePolicy,
                             prefillPolicy: prefillPolicy,
                             prefillChunkTokens: prefillChunkTokens,
                             prefillChunkTokensAuto: prefillChunkTokensAuto,
                             rdadvisePolicy: rdadvisePolicy,
                             earlyExpertRead: earlyExpertRead)
        _ = try arguments.resolvedRuntimeConfiguration(forceLogitsHead: false)
        return arguments
    }

    private static func takeValue(_ argv: [String],
                                  _ index: inout Int,
                                  flag: String) throws -> String {
        guard index + 1 < argv.count else { throw ArgsError.missingValue(flag: flag) }
        let value = argv[index + 1]
        index += 2
        return value
    }
}
