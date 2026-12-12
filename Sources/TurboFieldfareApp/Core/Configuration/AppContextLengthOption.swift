import TurboFieldfare

public enum AppContextLengthOption: Int, CaseIterable, Identifiable, Sendable {
    case fourK = 4_096
    case eightK = 8_192
    case sixteenK = 16_384
    case thirtyTwoK = 32_768
    case sixtyFourK = 65_536
    case oneTwentyEightK = 131_072
    case twoFiftySixK = 262_144
    // S27, D13: the two rungs above the ceiling Gemma and Qwen3.6 share.
    // Only Qwen4's checkpoint addresses them; `available` gates them by
    // `maxPositionEmbeddings`, so no other family ever sees them.
    case fiveHundredTwelveK = 524_288
    case oneMillion = 1_048_576

    public var id: Int { rawValue }
    public var tokens: Int { rawValue }

    public var shortLabel: String {
        switch self {
        case .oneMillion: "1M"
        default: "\(tokens / 1_024)K"
        }
    }

    /// A rung beyond the 262,144-token ceiling Gemma and Qwen3.6 share (D13).
    /// S27 keeps these visible in Qwen4's picker — disabled, with the reason
    /// — when memory admission withholds them on this Mac, instead of hiding
    /// them the way the smaller rungs are.
    public var isLongContextRung: Bool {
        tokens > AppContextLengthOption.twoFiftySixK.tokens
    }

    /// The architecture the parameterless members below derive their figures
    /// from, which is Gemma's because it was the only family when they were
    /// written. Nothing in the app reaches them any more: the picker reads
    /// `menuLabel(config:)` with the loaded model's `admissionArchConfig`, and
    /// every admission call passes its own `config`, because the KV geometry
    /// is per family — Qwen3.6 keeps a cache in ten of its forty layers and
    /// holds recurrent state in the rest (S24). They survive for the tests
    /// that pin the Gemma figures, so a reader should not take this constant
    /// for what the menu shows.
    private static let architecture = ArchConfig.gemma4_26B_A4B

    /// Delegated rather than recomputed: the menu label, the loader's refusal,
    /// the server's and the CLI's answers all have to be the same arithmetic,
    /// and they were not when each surface carried its own copy.
    public var fp16KVBytes: UInt64 {
        ContextAdmission.fp16KVBytes(config: Self.architecture, maxContext: tokens)
    }

    public var projectedFootprintBytes: UInt64 {
        projectedFootprintBytes(footprint: .affine4Measured)
    }

    public var minimumHostMemoryBytes: UInt64 {
        minimumHostMemoryBytes(footprint: .affine4Measured)
    }

    /// The same figures for another variant. The Gemma variants share the FP16
    /// geometry; what changes is the footprint around it. A variant of another
    /// family passes its own pinned `config`, whose layer mask and window say
    /// how that model allocates KV (S24).
    public func projectedFootprintBytes(footprint: ModelFootprint,
                                        config: ArchConfig = .gemma4_26B_A4B) -> UInt64 {
        ContextAdmission.projectedFootprintBytes(config: config,
                                                 maxContext: tokens,
                                                 footprint: footprint)
    }

    public func minimumHostMemoryBytes(footprint: ModelFootprint,
                                       config: ArchConfig = .gemma4_26B_A4B) -> UInt64 {
        ContextAdmission.minimumHostMemoryBytes(config: config,
                                                maxContext: tokens,
                                                footprint: footprint)
    }

    public func availability(hostMemoryBytes: UInt64, expertCacheSlots: Int = 16,
                             footprint: ModelFootprint = .affine4Measured,
                             config: ArchConfig = .gemma4_26B_A4B) -> ContextAdmission.Availability {
        ContextAdmission.availability(config: config,
                                      maxContext: tokens,
                                      hostMemoryBytes: hostMemoryBytes, expertCacheSlots: expertCacheSlots,
                                      footprint: footprint)
    }

    public func needDescription(hostMemoryBytes: UInt64, expertCacheSlots: Int = 16,
                                footprint: ModelFootprint = .affine4Measured,
                                config: ArchConfig = .gemma4_26B_A4B) -> String {
        ContextAdmission.needDescription(config: config,
                                         maxContext: tokens,
                                         hostMemoryBytes: hostMemoryBytes, expertCacheSlots: expertCacheSlots,
                                         footprint: footprint)
    }

    /// The options this host can actually back, in ascending order.
    ///
    /// A 262,144-token KV is charged in full the moment a command buffer binds
    /// it — one full-attention layer over sixteen rows already costs the whole
    /// 1,085 MiB — so admission is decided by the cap, never by how much of it
    /// a conversation happens to use.
    ///
    /// Empty when the variant whose `footprint` this is cannot run on this host
    /// at any context; the app then refuses the load outright.
    ///
    /// Gated by the family's checkpoint ceiling as well as by memory (D13):
    /// the 512K and 1M rungs exist for Qwen4's `max_position_embeddings`
    /// alone, so a Gemma or Qwen3.6 menu never grows them however large the
    /// Mac is.
    public static func available(on hostMemoryBytes: UInt64, expertCacheSlots: Int = 16,
                                 footprint: ModelFootprint = .affine4Measured,
                                 config: ArchConfig = .gemma4_26B_A4B) -> [AppContextLengthOption] {
        allCases.filter {
            $0.tokens <= config.maxPositionEmbeddings
                && $0.availability(hostMemoryBytes: hostMemoryBytes, expertCacheSlots: expertCacheSlots,
                                   footprint: footprint, config: config) == .available
        }
    }

    /// The largest context this host can back, for clamping a stored choice it
    /// cannot. A host too small even for the smallest option still gets one:
    /// the loader refuses an unbacked context before it allocates, so the
    /// refusal is where that machine is told, not a menu with no rows in it.
    public static func largestAvailable(on hostMemoryBytes: UInt64, expertCacheSlots: Int = 16,
                                        footprint: ModelFootprint = .affine4Measured,
                                        config: ArchConfig = .gemma4_26B_A4B) -> AppContextLengthOption {
        available(on: hostMemoryBytes, expertCacheSlots: expertCacheSlots, footprint: footprint,
                  config: config).last ?? .fourK
    }

    public static let defaultOption: AppContextLengthOption = .eightK

    /// The default row is labeled as such; every other row shows its FP16 KV
    /// allocation relative to the default, computed from `fp16KVBytes` rather
    /// than hardcoded so a default change moves every delta with it.
    public var menuLabel: String { menuLabel(config: Self.architecture) }

    /// The label for a variant of another family, whose pinned `config`
    /// decides the KV geometry the delta is computed from (S24).
    public func menuLabel(config: ArchConfig) -> String {
        guard self != Self.defaultOption else { return "\(shortLabel), Default" }
        let delta = Int64(ContextAdmission.fp16KVBytes(config: config, maxContext: tokens))
            - Int64(ContextAdmission.fp16KVBytes(config: config, maxContext: Self.defaultOption.tokens))
        return "\(shortLabel), \(Self.formattedDelta(delta))"
    }

    private static func formattedDelta(_ bytes: Int64) -> String {
        let sign = bytes < 0 ? "-" : "+"
        let megabytes = Double(abs(bytes)) / 1_000_000
        guard megabytes < 1_000 else {
            return String(format: "%@%.2f GB", sign, megabytes / 1_000)
        }
        let rounded = Int((megabytes / 5).rounded()) * 5
        return "\(sign)\(rounded) MB"
    }
}

/// One row of the Context picker (S27).
///
/// A row carries its own disabled state and reason: the long-context rungs
/// Qwen4 adds stay in the menu when this Mac cannot back them, greyed out
/// with the admission's need sentence, instead of disappearing the way the
/// smaller rungs do.
public struct AppContextMenuItem: Identifiable, Equatable, Sendable {
    public let option: AppContextLengthOption
    public let isEnabled: Bool
    /// Why the row is disabled; nil when it is enabled.
    public let reason: String?

    public var id: Int { option.tokens }

    public init(option: AppContextLengthOption, isEnabled: Bool, reason: String? = nil) {
        self.option = option
        self.isEnabled = isEnabled
        self.reason = reason
    }
}
