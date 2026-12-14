import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

/// S24, U4: sampling defaults per family. The Qwen keys are additive and
/// optional — a file that never saw them keeps answering with the family's
/// own values, and one that carries them round-trips the user's changes
/// without moving anything in the Gemma keys that predate variants.
@Suite struct MacAppSettingsSamplingTests {

    @Test func theFamiliesCarryThePlannedDefaults() throws {
        let qwen = AppModelVariant.qwen36.defaultSampling
        #expect(qwen.temperature == 1.0)
        #expect(qwen.topK == 20)
        #expect(qwen.topP == 0.95)
        #expect(qwen.topKEnabled && qwen.topPEnabled)
        let gemma = AppModelVariant.int4.defaultSampling
        #expect(gemma.temperature == 0.2)
        #expect(gemma.topK == 64)
        #expect(gemma.topP == 0.95)
        #expect(AppModelVariant.int8.defaultSampling == gemma)

        // S27, U4 and D14: Qwen4 carries its own per-effort defaults — the
        // checkpoint's `generation_config.json` values with reasoning, the
        // model card's with effort `off`. The presence_penalty 1.5 U4
        // recommends has no runtime knob and stays unapplied.
        let qwen4 = AppModelVariant.qwen4.defaultSampling
        #expect(qwen4.temperature == 1.0)
        #expect(qwen4.topK == 20)
        #expect(qwen4.topP == 0.95)
        #expect(qwen4.topKEnabled && qwen4.topPEnabled)
        let off = AppModelVariant.qwen4.defaultSampling(reasoningEffort: .off)
        #expect(off.temperature == 0.7)
        #expect(off.topK == 20)
        #expect(off.topP == 0.80)
        for effort in [Qwen4ReasoningEffort.low, .high, .xhigh] {
            #expect(AppModelVariant.qwen4.defaultSampling(reasoningEffort: effort) == qwen4)
        }
        // Effort is a Qwen4 concept (D11); the other families answer with
        // their own defaults whatever the effort.
        #expect(AppModelVariant.qwen36.defaultSampling(reasoningEffort: .off) == qwen)
        #expect(AppModelVariant.int4.defaultSampling(reasoningEffort: .off) == gemma)
        // And Qwen4's figures are the runtime's family branch exactly, so the
        // app and the CLI cannot drift apart (the app carries Doubles for the
        // sliders, the runtime Floats for the generation config).
        for effort in [Qwen4ReasoningEffort.off, .low, .high, .xhigh] {
            let app = AppModelVariant.qwen4.defaultSampling(reasoningEffort: effort)
            let runtime = try #require(FamilySampling.defaults(forFamily: .qwen4Moe,
                                                               reasoningEffort: effort))
            #expect(Float(app.temperature) == runtime.temperature)
            #expect(app.topK == runtime.topK)
            #expect(Float(app.topP) == runtime.topP)
        }
    }

    /// A file written before the Qwen keys existed reads as it did, and the
    /// Qwen family answers with its defaults — there is nothing of the user's
    /// for it yet.
    @Test func aFileWithoutTheQwenSamplingKeysReadsAsTheFamilyDefaults() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        try Data("""
        {"version":4,"selectedModelPath":"/models/gemma4.gturbo",\
        "contextTokens":8192,"expertCacheSlots":16,"temperature":0.5,\
        "topKEnabled":false,"topK":40,"topPEnabled":true,"topP":0.9,\
        "prefillEnabled":true}
        """.utf8).write(to: file)

        let settings = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(settings.temperatureQwen36 == nil)
        let qwen = settings.sampling(for: .qwen36)
        #expect(qwen == AppModelVariant.qwen36.defaultSampling)
        let gemma = settings.sampling(for: .int4)
        #expect(gemma.temperature == 0.5)
        #expect(!gemma.topKEnabled)
        #expect(gemma.topK == 40)
        #expect(gemma.topP == 0.9)
        #expect(settings.sampling(for: .int8) == gemma)
    }

    /// A changed Qwen sampling is stored under its own keys, survives a save
    /// and reload, and leaves the Gemma keys exactly as they were.
    @Test func changedQwenSamplingRoundTripsUnderItsOwnKeys() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        var settings = MacAppSettings(temperature: 0.2, topK: 64, topP: 0.95)
        settings.setSampling(AppSamplingValues(temperature: 0.5, topKEnabled: true, topK: 30,
                                               topPEnabled: false, topP: 0.8),
                             for: .qwen36)
        try MacAppSettingsFileStore.save(settings, at: file)

        let read = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(read.temperatureQwen36 == 0.5)
        #expect(read.topKQwen36 == 30)
        #expect(read.sampling(for: .qwen36).temperature == 0.5)
        #expect(read.sampling(for: .qwen36).topK == 30)
        #expect(!read.sampling(for: .qwen36).topPEnabled)
        #expect(read.temperature == 0.2)
        #expect(read.topK == 64)
        #expect(read.topP == 0.95)
        let raw = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        #expect(raw["temperatureQwen36"] as? Double == 0.5)
    }

    /// A Qwen sampling equal to the family defaults was never really moved:
    /// the overrides are dropped, so the family's values keep steering.
    @Test func qwenSamplingAtTheDefaultsStaysUnsaved() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        var settings = MacAppSettings()
        settings.setSampling(AppSamplingValues(temperature: 0.9, topKEnabled: true, topK: 20,
                                               topPEnabled: true, topP: 0.95),
                             for: .qwen36)
        #expect(settings.temperatureQwen36 == 0.9)
        settings.setSampling(AppModelVariant.qwen36.defaultSampling, for: .qwen36)
        #expect(settings.temperatureQwen36 == nil)
        try MacAppSettingsFileStore.save(settings, at: file)

        let raw = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        #expect(raw["temperatureQwen36"] == nil)
        let read = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(read.sampling(for: .qwen36) == AppModelVariant.qwen36.defaultSampling)
    }

    /// The two Gemma variants share the keys they had before variants; a Gemma
    /// edit is stored where Gemma has always been stored, not per variant.
    @Test func aGemmaEditLandsInTheKeysThatPredateVariants() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        var settings = MacAppSettings()
        settings.setSampling(AppSamplingValues(temperature: 0.8, topKEnabled: true, topK: 50,
                                               topPEnabled: true, topP: 0.9),
                             for: .int8)
        try MacAppSettingsFileStore.save(settings, at: file)

        let read = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(read.temperature == 0.8)
        #expect(read.topK == 50)
        #expect(read.sampling(for: .int4).temperature == 0.8)
        #expect(read.temperatureQwen36 == nil)
        #expect(read.sampling(for: .qwen36) == AppModelVariant.qwen36.defaultSampling)
    }

    /// S27: Qwen4 keeps its sampling under its own keys with the same rules
    /// as Qwen3.6 — a changed record round-trips, one at the defaults stays
    /// unsaved, and neither family's record moves.
    @Test func aChangedQwen4SamplingRoundTripsUnderItsOwnKeys() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        var settings = MacAppSettings(temperature: 0.2, topK: 64, topP: 0.95)
        settings.setSampling(AppSamplingValues(temperature: 0.7, topKEnabled: true, topK: 20,
                                               topPEnabled: true, topP: 0.8),
                             for: .qwen4)
        try MacAppSettingsFileStore.save(settings, at: file)

        let read = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(read.temperatureQwen4 == 0.7)
        #expect(read.topKQwen4 == 20)
        #expect(read.sampling(for: .qwen4).temperature == 0.7)
        #expect(read.sampling(for: .qwen4).topP == 0.8)
        #expect(read.temperature == 0.2, "the Gemma record moved over a Qwen4 edit")
        #expect(read.temperatureQwen36 == nil, "the Qwen3.6 record absorbed a Qwen4 edit")
        #expect(read.sampling(for: .qwen36) == AppModelVariant.qwen36.defaultSampling)
        let raw = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        #expect(raw["temperatureQwen4"] as? Double == 0.7)
    }

    /// A Qwen4 sampling equal to the family defaults was never really moved:
    /// the overrides are dropped, so the defaults keep steering.
    @Test func qwen4SamplingAtTheDefaultsStaysUnsaved() throws {
        var settings = MacAppSettings()
        settings.setSampling(AppSamplingValues(temperature: 0.7, topKEnabled: true, topK: 20,
                                               topPEnabled: true, topP: 0.8),
                             for: .qwen4)
        #expect(settings.temperatureQwen4 == 0.7)
        settings.setSampling(AppModelVariant.qwen4.defaultSampling, for: .qwen4)
        #expect(settings.temperatureQwen4 == nil)
    }

    /// The Qwen4 thinking and depth keys follow the Qwen3.6 rules exactly:
    /// the shipped state is remembered as absence, a change round-trips.
    @Test func qwen4ThinkingAndDepthKeysRoundTripUnderTheirOwnKeys() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        var settings = MacAppSettings()
        settings.setThinkingEnabled(false, for: .qwen4)
        settings.setReasoningDepth(.unbounded, for: .qwen4)
        try MacAppSettingsFileStore.save(settings, at: file)

        let read = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(read.thinkingEnabledQwen4 == false)
        #expect(!read.thinkingEnabled(for: .qwen4))
        #expect(read.thinkingEnabled(for: .qwen36), "the Qwen3.6 frame closed over a Qwen4 edit")
        #expect(read.reasoningDepthQwen4 == .unbounded)
        #expect(read.reasoningDepth(for: .qwen4) == .unbounded)
        #expect(read.reasoningDepth(for: .qwen36) == AppReasoningDepth.familyDefault)
        let raw = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        #expect(raw["thinkingEnabledQwen4"] as? Bool == false)
        #expect(raw["reasoningDepthQwen4"] as? String == "unbounded")

        // Back at the shipped state, both keys go away again.
        settings.setThinkingEnabled(true, for: .qwen4)
        settings.setReasoningDepth(AppReasoningDepth.familyDefault, for: .qwen4)
        #expect(settings.thinkingEnabledQwen4 == nil)
        #expect(settings.reasoningDepthQwen4 == nil)
    }

    /// Overrides are written as a complete set; half of one names values no
    /// slider could have produced, which is settings recovery, not guessing.
    @Test(arguments: ["\"temperatureQwen36\":1.5",
                      "\"temperatureQwen36\":1.5,\"topKEnabledQwen36\":true",
                      "\"temperatureQwen36\":3.0,\"topKEnabledQwen36\":true,\"topKQwen36\":20,"
                          + "\"topPEnabledQwen36\":true,\"topPQwen36\":0.95",
                      "\"temperatureQwen4\":1.5",
                      "\"temperatureQwen4\":1.5,\"topKEnabledQwen4\":true",
                      "\"temperatureQwen4\":3.0,\"topKEnabledQwen4\":true,\"topKQwen4\":20,"
                          + "\"topPEnabledQwen4\":true,\"topPQwen4\":0.95"])
    func aDamagedQwenSamplingRecordIsRefused(_ fields: String) throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        try Data("""
        {"version":4,"contextTokens":8192,"expertCacheSlots":16,"temperature":0.2,\
        "topKEnabled":true,"topK":64,"topPEnabled":true,"topP":0.95,\
        "prefillEnabled":true,\(fields)}
        """.utf8).write(to: file)
        #expect(throws: (any Error).self) {
            _ = try MacAppSettingsFileStore.load(at: file)
        }
    }

    /// S25, D11: the thinking key is additive and optional. A file that never
    /// saw it answers with the shipped defaults — Qwen runs its frame open,
    /// Gemma has no frame and answers yes anyway, same as an unset key.
    @Test func theThinkingKeyDefaultsToTheFamilyAnswers() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        try Data("""
        {"version":4,"selectedModelPath":"/models/gemma4.gturbo",\
        "contextTokens":8192,"expertCacheSlots":16,"temperature":0.5,\
        "topKEnabled":false,"topK":40,"topPEnabled":true,"topP":0.9,\
        "prefillEnabled":true}
        """.utf8).write(to: file)

        let settings = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(settings.thinkingEnabledQwen36 == nil)
        #expect(settings.thinkingEnabled(for: .qwen36))
        #expect(settings.thinkingEnabled(for: .int4))
        #expect(settings.thinkingEnabled(for: .int8))
    }

    /// Turning Qwen's frame off stores its own key, survives a save and
    /// reload, and moves nothing in the records that predate variants.
    @Test func aQwenThinkingChangeRoundTripsUnderItsOwnKey() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        var settings = MacAppSettings()
        settings.setThinkingEnabled(false, for: .qwen36)
        try MacAppSettingsFileStore.save(settings, at: file)

        let read = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(read.thinkingEnabledQwen36 == false)
        #expect(!read.thinkingEnabled(for: .qwen36))
        #expect(read.thinkingEnabled(for: .int4))
        #expect(read.thinkingEnabled(for: .int8))
        let raw = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        #expect(raw["thinkingEnabledQwen36"] as? Bool == false)
    }

    /// A frame turned back on is the shipped state again, so its key goes
    /// away and a later change of the default keeps steering; Gemma has no
    /// key for a switch it can never show, so writes for it are dropped.
    @Test func thinkingAtTheDefaultStaysUnsavedAndGemmaHasNoKey() throws {
        var settings = MacAppSettings()
        settings.setThinkingEnabled(false, for: .qwen36)
        #expect(settings.thinkingEnabledQwen36 == false)
        settings.setThinkingEnabled(true, for: .qwen36)
        #expect(settings.thinkingEnabledQwen36 == nil)

        settings.setThinkingEnabled(false, for: .int4)
        settings.setThinkingEnabled(false, for: .int8)
        #expect(settings.thinkingEnabledQwen36 == nil)
        #expect(settings.thinkingEnabled(for: .int4))

        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        var saved = MacAppSettings()
        saved.setThinkingEnabled(false, for: .int8)
        try MacAppSettingsFileStore.save(saved, at: file)
        let raw = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        #expect(raw["thinkingEnabledQwen36"] == nil)
    }

    /// Reasoning depth (D11): a settings file written before the depth existed reads as the
    /// family default, and Gemma reads unbounded — the no-cap value its turns
    /// have always had.
    @Test func aFileWithoutTheDepthReadsTheFamilyDefault() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        try Data("""
        {"version":4,"selectedModelPath":"/models/gemma4.gturbo",\
        "contextTokens":8192,"expertCacheSlots":16,"temperature":0.5,\
        "topKEnabled":false,"topK":40,"topPEnabled":true,"topP":0.9,\
        "prefillEnabled":true}
        """.utf8).write(to: file)

        let settings = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(settings.reasoningDepthQwen36 == nil)
        #expect(settings.reasoningDepth(for: .qwen36) == AppReasoningDepth.familyDefault)
        #expect(settings.reasoningDepth(for: .int4) == .unbounded)
        #expect(settings.reasoningDepth(for: .int8) == .unbounded)
    }

    /// A depth away from the default stores its own key and survives a round
    /// trip; back at the default the key goes away, so an install left as it
    /// ships keeps following a later change of that default.
    @Test func aQwenDepthChangeRoundTripsAndTheDefaultStaysUnsaved() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        var settings = MacAppSettings()
        settings.setReasoningDepth(.unbounded, for: .qwen36)
        try MacAppSettingsFileStore.save(settings, at: file)

        let read = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(read.reasoningDepthQwen36 == .unbounded)
        #expect(read.reasoningDepth(for: .qwen36) == .unbounded)
        #expect(read.reasoningDepth(for: .int4) == .unbounded)
        let raw = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        #expect(raw["reasoningDepthQwen36"] as? String == "unbounded")

        settings.setReasoningDepth(AppReasoningDepth.familyDefault, for: .qwen36)
        #expect(settings.reasoningDepthQwen36 == nil)
        // Gemma has no depth to store, so writes for it are dropped.
        settings.setReasoningDepth(.low, for: .int4)
        settings.setReasoningDepth(.low, for: .int8)
        #expect(settings.reasoningDepthQwen36 == nil)
        #expect(settings.reasoningDepth(for: .int4) == .unbounded)
    }

    /// A depth a newer build wrote reads as absence — the family default —
    /// rather than taking the whole settings file down with it.
    @Test func anUnknownDepthReadsAsTheFamilyDefault() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)
        try Data("""
        {"version":4,"selectedModelPath":"/models/gemma4.gturbo",\
        "contextTokens":8192,"expertCacheSlots":16,"temperature":0.5,\
        "topKEnabled":false,"topK":40,"topPEnabled":true,"topP":0.9,\
        "prefillEnabled":true,"reasoningDepthQwen36":"exhaustive"}
        """.utf8).write(to: file)

        let settings = try #require(try MacAppSettingsFileStore.load(at: file))
        #expect(settings.reasoningDepthQwen36 == nil)
        #expect(settings.reasoningDepth(for: .qwen36) == AppReasoningDepth.familyDefault)
        #expect(settings.temperature == 0.5, "one unreadable key lost the rest of the file")
    }

    private func makeRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("settings-sampling-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }
}
