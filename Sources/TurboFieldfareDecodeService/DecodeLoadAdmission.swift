import Foundation
import TurboFieldfare

/// Whether the service may attempt a load at the requested context.
///
/// Pure and separate from the command loop so the decision is testable without
/// a socket, a model or a machine of the size in question. The service is the
/// process that would be killed: a 262,144-token KV is charged in full the
/// moment a command buffer binds it, so an unbacked context is not a load that
/// runs slowly — it is a jetsam kill with no event on the wire, which the app
/// can only report as a lost connection.
enum DecodeLoadAdmission {
    /// Diagnostics only. Set it to run a context this rule refuses and find out
    /// what actually happens on the machine, which is the measurement the rule
    /// itself came from.
    static let overrideEnvironmentKey = "TURBO_FIELDFARE_ALLOW_UNBACKED_CONTEXT"

    /// The message to answer the load with, or nil to proceed.
    ///
    /// `footprint` is the model's own; the default is the 4-bit pack's, which
    /// is what every caller meant before the 8-bit variant existed.
    static func refusal(maxContextTokens: Int,
                        hostMemoryBytes: UInt64,
                        environment: [String: String], expertCacheSlots: Int = 16,
                        footprint: ModelFootprint = .affine4Measured) -> String? {
        decide(maxContextTokens: maxContextTokens,
               hostMemoryBytes: hostMemoryBytes,
               environment: environment,
               expertCacheSlots: expertCacheSlots,
               footprint: { (.gemma4_26B_A4B, footprint) })
    }

    /// The same rule for the model about to be loaded, sized from its
    /// manifest: an 8-bit pack maps about twice the resident weights and fills
    /// slots twice the size, so the 4-bit figures would admit a context the
    /// host cannot back, and a Qwen pack needs its family's geometry and its
    /// family's ceiling, not Gemma's (S24, D13).
    ///
    /// Reads only `manifest.json`, and only once. A manifest that cannot be
    /// read is a refusal, not a fallback to the 4-bit footprint: guessing low
    /// is exactly the kill this rule exists to prevent.
    static func refusal(modelDirectory: URL,
                        maxContextTokens: Int,
                        hostMemoryBytes: UInt64,
                        environment: [String: String], expertCacheSlots: Int = 16) -> String? {
        decide(maxContextTokens: maxContextTokens,
               hostMemoryBytes: hostMemoryBytes,
               environment: environment,
               expertCacheSlots: expertCacheSlots,
               footprint: { try ContextAdmission.admissionProfile(forModelDirectory: modelDirectory) })
    }

    private static func decide(maxContextTokens: Int,
                               hostMemoryBytes: UInt64,
                               environment: [String: String], expertCacheSlots: Int,
                               footprint readProfile: () throws -> (config: ArchConfig,
                                                                    footprint: ModelFootprint)) -> String? {
        // The manifest is read once, up front: the ceiling is the
        // checkpoint's, not the host's, so no override reaches it — memory
        // cannot make a position the model was never trained to address valid
        // — and it is the family's own (D13), so only the checkpoint being
        // loaded names it. A manifest that cannot be read leaves the ceiling
        // at the Gemma one every model was refused above before Qwen4
        // existed: the refusal below then reports the same manifest with its
        // precise reason, and guessing a Qwen4 ceiling from a manifest nobody
        // could read would admit exactly the kill this rule exists to prevent.
        let profile: (config: ArchConfig, footprint: ModelFootprint)?
        let manifestRefusal: String?
        do {
            profile = try readProfile()
            manifestRefusal = nil
        } catch {
            profile = nil
            manifestRefusal =
                "The model's memory needs could not be read from its manifest: \(error)"
        }
        let ceiling = profile?.config.maxPositionEmbeddings
            ?? ArchConfig.gemma4_26B_A4B.maxPositionEmbeddings
        guard maxContextTokens <= ceiling else {
            return ModelError.contextExceedsModel(
                requested: maxContextTokens,
                maximum: ceiling).description
        }
        guard environment[overrideEnvironmentKey] != "1" else { return nil }
        guard let profile else { return manifestRefusal }
        let config = profile.config
        guard case .needsMemory = ContextAdmission.availability(
            config: config,
            maxContext: maxContextTokens,
            hostMemoryBytes: hostMemoryBytes, expertCacheSlots: expertCacheSlots,
            footprint: profile.footprint) else { return nil }
        return ContextAdmission.needDescription(config: config,
                                                maxContext: maxContextTokens,
                                                hostMemoryBytes: hostMemoryBytes, expertCacheSlots: expertCacheSlots,
                                                footprint: profile.footprint)
    }
}
