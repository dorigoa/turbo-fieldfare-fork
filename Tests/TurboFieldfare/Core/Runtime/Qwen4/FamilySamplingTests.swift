import Foundation
import Testing
@testable import TurboFieldfare

/// S24 step 3 (U4, D14): the per-family sampling defaults. Qwen4 takes the
/// checkpoint's `generation_config.json` values with reasoning and the model
/// card's with effort `off`; Gemma and Qwen3.6 keep their existing handling,
/// so the resolver answers `nil` for them and their call sites do not change.
struct FamilySamplingTests {
    @Test("Qwen4 with reasoning takes 1.0 / 20 / 0.95")
    func qwen4ReasoningDefaults() {
        for effort in [Qwen4ReasoningEffort.low, .high, .xhigh] {
            let defaults = FamilySampling.defaults(forFamily: .qwen4Moe,
                                                   reasoningEffort: effort)
            #expect(defaults == FamilySamplingDefaults(temperature: 1.0, topK: 20, topP: 0.95),
                    "wrong defaults for effort \(effort.rawValue)")
        }
        // The default effort is `high` (D11): the same values.
        #expect(FamilySampling.defaults(forFamily: .qwen4Moe)
                == FamilySamplingDefaults(temperature: 1.0, topK: 20, topP: 0.95))
    }

    @Test("Qwen4 with effort off takes 0.7 / 20 / 0.80")
    func qwen4OffDefaults() {
        #expect(FamilySampling.defaults(forFamily: .qwen4Moe, reasoningEffort: .off)
                == FamilySamplingDefaults(temperature: 0.7, topK: 20, topP: 0.80))
    }

    @Test("Gemma and Qwen3.6 keep their existing defaults")
    func otherFamiliesUnchanged() {
        for family in [ModelFamily.gemma4, .qwen35Moe] {
            for effort in Qwen4ReasoningEffort.allCases {
                #expect(FamilySampling.defaults(forFamily: family, reasoningEffort: effort) == nil,
                        "\(family.rawValue) must not gain family defaults")
            }
            #expect(FamilySampling.defaults(forFamily: family) == nil)
        }
    }
}