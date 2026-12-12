import Foundation

/// The sampling defaults a family recommends for one generation (U4, D14).
///
/// A knob the user has chosen always wins: callers fill only the knobs they
/// have no value for from these — the CLI's `--temperatureSet`-style flags
/// and the server's explicit request fields are the source of "chosen".
public struct FamilySamplingDefaults: Sendable, Equatable {
    public let temperature: Float
    public let topK: Int
    public let topP: Float

    public init(temperature: Float, topK: Int, topP: Float) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
    }
}

/// The family branch of the sampling defaults (D14), next to the family-
/// agnostic generation loop it feeds.
public enum FamilySampling {
    /// The defaults `family` recommends, or `nil` when the family keeps the
    /// defaults its call sites already use: Gemma and Qwen3.6 are unchanged
    /// (U4), so their front ends keep today's handling untouched.
    ///
    /// Qwen4 (U4): with reasoning, temperature 1.0, top-k 20, top-p 0.95 —
    /// the checkpoint's own `generation_config.json`; with effort `off`,
    /// 0.7 / 20 / 0.80 from the model card. The recommended
    /// `presence_penalty` 1.5 has no runtime knob: it stays unapplied and
    /// documented (U4).
    public static func defaults(forFamily family: ModelFamily,
                                reasoningEffort: Qwen4ReasoningEffort = .high)
                                -> FamilySamplingDefaults? {
        switch family {
        case .gemma4, .qwen35Moe:
            return nil
        case .qwen4Moe:
            switch reasoningEffort {
            case .off:
                return FamilySamplingDefaults(temperature: 0.7, topK: 20, topP: 0.80)
            case .low, .high, .xhigh:
                return FamilySamplingDefaults(temperature: 1.0, topK: 20, topP: 0.95)
            }
        }
    }
}