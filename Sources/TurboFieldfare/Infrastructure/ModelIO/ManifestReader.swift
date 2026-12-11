import Foundation
import TurboFieldfareFormat

public struct ManifestFileEntry: Decodable, Equatable, Sendable {
    public let size: UInt64
    public let sha256: String
}

public struct ManifestArch: Decodable, Equatable, Sendable {
    public let hiddenSize: Int
    public let ffnIntermediate: Int
    public let moeIntermediateSize: Int
    public let numHeads: Int
    public let numKVHeads: Int
    public let numFullKVHeads: Int
    public let headDim: Int
    public let fullHeadDim: Int
    public let vocabSize: Int
    public let slidingWindow: Int
    public let finalLogitSoftcap: Double
    public let ropeTheta: Double
    public let fullRopeTheta: Double
    public let partialRotaryFactor: Double
    public let numLayers: Int
    public let numExperts: Int
    public let topKExperts: Int
    public let tieWordEmbeddings: Bool
    public let attentionKEqV: Bool
    public let hiddenActivation: String
    public let fullAttentionLayerMask: [Int]
}

public struct ManifestQuantSlot: Decodable, Equatable, Sendable {
    public let weightBits: Int
    public let scheme: String
    public let scaleType: String
    public let biasType: String
    public let groupSize: Int
}

public struct ManifestQuant: Decodable, Equatable, Sendable {
    public let embedding: ManifestQuantSlot
    public let attention: ManifestQuantSlot
    public let router: ManifestQuantSlot
    public let sharedExpert: ManifestQuantSlot
    public let routedExpert: ManifestQuantSlot
}

/// The optional `qwen35` manifest block (C4), as the runtime reads it.
public struct ManifestQwen35: Decodable, Equatable, Sendable {
    public let linearNumKeyHeads: Int
    public let linearNumValueHeads: Int
    public let linearKeyHeadDim: Int
    public let linearValueHeadDim: Int
    public let linearConvKernel: Int
    public let rmsNormEps: Double
    public let normWeightsShifted: Bool
    public let attentionOutputGate: Bool
    public let sharedExpertGate: Bool
}

/// The optional `qwen4` manifest block (C4), as the runtime reads it.
public struct ManifestQwen4: Decodable, Equatable, Sendable {
    public let linearNumKeyHeads: Int
    public let linearNumValueHeads: Int
    public let linearKeyHeadDim: Int
    public let linearValueHeadDim: Int
    public let linearConvKernel: Int
    public let rmsNormEps: Double
    public let normWeightsShifted: Bool
    public let deltaNetGate: String
    public let routerDType: String
    public let hcCount: Int
    public let hcLowRank: Int
    public let indexerHeads: Int
    public let indexerHeadDim: Int
    public let indexerBudget: Int
    public let indexerCompressRatio: Int
    public let pleLayer: Int
    public let ngramSize: Int
    public let ngramHeads: Int
    public let pleConvKernel: Int
    public let pleConvDilation: Int
    public let maxPositionEmbeddings: Int
}

public struct Manifest: Decodable, Equatable, Sendable {
    public let magic: String
    public let versionMajor: Int
    public let versionMinor: Int
    public let flags: [String: Bool]
    public let modelID: String
    public let sourceSnapshotHash: String?
    public let arch: ManifestArch
    public let quant: ManifestQuant?
    public let files: [String: ManifestFileEntry]
    public let expertsPerLayer: Int
    public let numLayers: Int
    public let expertStride: UInt64
    /// `ModelFamily` raw value, `nil` for Gemma (D1). The format codec has
    /// already rejected any family this build does not know.
    public let modelFamily: String?
    public let qwen35: ManifestQwen35?
    public let qwen4: ManifestQwen4?
}

public enum ManifestReader {
    public static let defaultMaxBytes: UInt64 = 4 * 1024 * 1024

    /// Recognized flag keys. Anything else in `manifest.flags` is an error.
    public static let knownFlags: Set<String> = GTurboFormatV1.knownFlags

    /// Fixed required entries. Packed-layer filenames come from layout.json and
    /// are cross-validated only after that document is decoded.
    public static let requiredFiles: [String] = [
        "model_weights.bin",
        "packed_experts/layout.json",
    ]

    public static func load(directoryURL: URL,
                            expecting: ArchConfig,
                            maxBytes: UInt64 = defaultMaxBytes) throws -> Manifest {
        let directory = try GTurboModelDirectory(rootURL: directoryURL)
        let data: Data
        do {
            data = try directory.readMetadata("manifest.json", maxBytes: maxBytes)
        } catch ModelError.missingFile {
            throw ModelError.partialInstall(path: directoryURL.path)
        }
        return try decode(data: data, expecting: expecting)
    }

    package static func decode(data: Data,
                               expecting: ArchConfig) throws -> Manifest {
        let manifest: Manifest
        do {
            let wire = try GTurboManifestCodec.decodeUnchecked(data)
            guard wire.magic == GTurboFormatV1.magic else {
                throw ModelError.notAGTurboDirectory
            }
            guard wire.versionMajor == GTurboFormatV1.versionMajor,
                  wire.versionMinor >= 0 else {
                throw ModelError.unsupportedVersion(major: wire.versionMajor,
                                                    minor: wire.versionMinor)
            }
            for key in wire.flags.keys where !GTurboFormatV1.knownFlags.contains(key) {
                throw ModelError.unknownFlag(name: key)
            }
            if wire.expertStride % GTurboFormatV1.alignmentBytes != 0 {
                throw ModelError.expertStrideNotPageAligned(
                    stride: wire.expertStride,
                    pageSize: Int(GTurboFormatV1.alignmentBytes))
            }
            try GTurboManifestCodec.validate(wire)
            manifest = Manifest(wire: wire)
        } catch let error as ModelError {
            throw error
        } catch {
            throw ModelError.indexCorrupt(detail: "manifest.json: \(error)")
        }

        try validate(manifest, against: expecting)
        return manifest
    }

    static func validate(_ m: Manifest,
                         against expected: ArchConfig) throws {
        if m.flags["turboQuantKV"] == true {
            throw ModelError.indexCorrupt(
                detail: "manifest requests removed TurboQuant KV runtime support")
        }
        if let family = try modelFamily(of: m) {
            // D2: a Qwen manifest is validated against the pinned Qwen
            // constants only; the Gemma default in `expecting` is ignored.
            switch family {
            case .qwen35Moe:
                try validateArch(m.arch, expected: ArchConfig.qwen36_35B_A3B)
                guard let qwen35 = m.qwen35 else {
                    throw ModelError.indexCorrupt(
                        detail: "manifest.qwen35 is required for model family "
                            + "\(ModelFamily.qwen35Moe.rawValue)")
                }
                try validateQwen35(qwen35)
            case .qwen4Moe:
                try validateArch(m.arch, expected: ArchConfig.qwen4_35B_A3B)
                guard let qwen4 = m.qwen4 else {
                    throw ModelError.indexCorrupt(
                        detail: "manifest.qwen4 is required for model family "
                            + "\(ModelFamily.qwen4Moe.rawValue)")
                }
                try validateQwen4(qwen4)
            case .gemma4:
                // The format codec never accepts an explicit Gemma family
                // string; reaching here means a hand-built manifest.
                throw ModelError.indexCorrupt(
                    detail: "manifest.modelFamily \"\(ModelFamily.gemma4.rawValue)\" "
                        + "is not a supported model family")
            }
            if let quant = m.quant {
                try validateQuant(quant, family: family)
            } else {
                throw ModelError.indexCorrupt(detail: "manifest.quant is required for the production architecture")
            }
        } else {
            try validateArch(m.arch, expected: expected)
            if let quant = m.quant {
                try validateQuant(quant, family: nil)
            } else if expected.numLayers == ArchConfig.gemma4_26B_A4B.numLayers,
                      expected.hiddenSize == ArchConfig.gemma4_26B_A4B.hiddenSize {
                throw ModelError.indexCorrupt(detail: "manifest.quant is required for the production architecture")
            }
        }
        for f in requiredFiles {
            if m.files[f] == nil { throw ModelError.missingFile(name: f) }
        }
    }

    /// `nil` for a Gemma manifest (the key is absent — the pre-Qwen default),
    /// `.qwen35Moe` or `.qwen4Moe` for a Qwen manifest. The format codec
    /// rejects any other value before this point; the guard here keeps
    /// `validate` safe even when called with a hand-built manifest.
    private static func modelFamily(of m: Manifest) throws -> ModelFamily? {
        guard let name = m.modelFamily else { return nil }
        guard let family = ModelFamily(rawValue: name), family != .gemma4 else {
            throw ModelError.indexCorrupt(
                detail: "manifest.modelFamily \"\(name)\" is not a supported model family")
        }
        return family
    }

    private static func validateQwen35(_ q: ManifestQwen35,
                                       expected e: QwenHybridConfig = .qwen36_35B_A3B) throws {
        func check<T: Equatable & CustomStringConvertible>(
            _ field: String, _ actual: T, _ expected: T) throws {
            if actual != expected {
                throw ModelError.archMismatch(field: field,
                                              expected: "\(expected)",
                                              actual: "\(actual)")
            }
        }
        try check("qwen35.linearNumKeyHeads",   q.linearNumKeyHeads,   e.linearNumKeyHeads)
        try check("qwen35.linearNumValueHeads", q.linearNumValueHeads, e.linearNumValueHeads)
        try check("qwen35.linearKeyHeadDim",    q.linearKeyHeadDim,    e.linearKeyHeadDim)
        try check("qwen35.linearValueHeadDim",  q.linearValueHeadDim,  e.linearValueHeadDim)
        try check("qwen35.linearConvKernel",    q.linearConvKernel,    e.linearConvKernel)
        try check("qwen35.rmsNormEps",          q.rmsNormEps,          e.rmsNormEps)
        try check("qwen35.normWeightsShifted",  q.normWeightsShifted,  e.normWeightsShifted)
        try check("qwen35.attentionOutputGate", q.attentionOutputGate, e.attentionOutputGate)
        try check("qwen35.sharedExpertGate",    q.sharedExpertGate,    e.sharedExpertGate)
    }

    private static func validateQwen4(_ q: ManifestQwen4,
                                      expected e: Qwen4Config = .qwen4_35B_A3B) throws {
        func check<T: Equatable & CustomStringConvertible>(
            _ field: String, _ actual: T, _ expected: T) throws {
            if actual != expected {
                throw ModelError.archMismatch(field: field,
                                              expected: "\(expected)",
                                              actual: "\(actual)")
            }
        }
        try check("qwen4.linearNumKeyHeads",     q.linearNumKeyHeads,     e.linearNumKeyHeads)
        try check("qwen4.linearNumValueHeads",   q.linearNumValueHeads,   e.linearNumValueHeads)
        try check("qwen4.linearKeyHeadDim",      q.linearKeyHeadDim,      e.linearKeyHeadDim)
        try check("qwen4.linearValueHeadDim",    q.linearValueHeadDim,    e.linearValueHeadDim)
        try check("qwen4.linearConvKernel",      q.linearConvKernel,      e.linearConvKernel)
        try check("qwen4.rmsNormEps",            q.rmsNormEps,            e.rmsNormEps)
        try check("qwen4.normWeightsShifted",    q.normWeightsShifted,    e.normWeightsShifted)
        try check("qwen4.deltaNetGate",          q.deltaNetGate,          e.deltaNetGate)
        try check("qwen4.routerDType",           q.routerDType,           e.routerDType)
        try check("qwen4.hcCount",               q.hcCount,               e.hcCount)
        try check("qwen4.hcLowRank",             q.hcLowRank,             e.hcLowRank)
        try check("qwen4.indexerHeads",          q.indexerHeads,          e.indexerHeads)
        try check("qwen4.indexerHeadDim",        q.indexerHeadDim,        e.indexerHeadDim)
        try check("qwen4.indexerBudget",         q.indexerBudget,         e.indexerBudget)
        try check("qwen4.indexerCompressRatio",  q.indexerCompressRatio,  e.indexerCompressRatio)
        try check("qwen4.pleLayer",              q.pleLayer,              e.pleLayer)
        try check("qwen4.ngramSize",             q.ngramSize,             e.ngramSize)
        try check("qwen4.ngramHeads",            q.ngramHeads,            e.ngramHeads)
        try check("qwen4.pleConvKernel",         q.pleConvKernel,         e.pleConvKernel)
        try check("qwen4.pleConvDilation",       q.pleConvDilation,       e.pleConvDilation)
        try check("qwen4.maxPositionEmbeddings", q.maxPositionEmbeddings, e.maxPositionEmbeddings)
    }

    private static func validateQuant(_ quant: ManifestQuant,
                                      family: ModelFamily?) throws {
        let slots: [(String, ManifestQuantSlot)] = [
            ("embedding", quant.embedding),
            ("attention", quant.attention),
            ("router", quant.router),
            ("sharedExpert", quant.sharedExpert),
            ("routedExpert", quant.routedExpert),
        ]
        for (name, slot) in slots {
            guard slot.scheme.lowercased() == "affine",
                  slot.scaleType.lowercased() == "bf16",
                  slot.biasType.lowercased() == "bf16",
                  slot.groupSize == Quantization.groupSize else {
                throw ModelError.indexCorrupt(detail: "unsupported quantization for \(name)")
            }
        }
        // Bit widths are accepted only as one of the profiles the runtime
        // has kernels for, never slot by slot.
        let profile = try QuantProfile(manifestQuant: quant)
        // The family picks the profile: `qwen4Affine4` describes the Qwen4
        // router slot (BF16 router, 4-bit shared-expert gate) and is only
        // meaningful for `qwen4_moe`; the Gemma and Qwen3.6 families keep
        // the 8-bit-router profiles. A manifest wearing the wrong pair is
        // corrupt, not a new combination to guess kernels for.
        switch family {
        case .qwen4Moe:
            guard profile == .qwen4Affine4 else {
                throw ModelError.indexCorrupt(
                    detail: "model family \(ModelFamily.qwen4Moe.rawValue) requires the "
                        + "qwen4Affine4 quantization profile, got \(profile.rawValue)")
            }
        case .qwen35Moe, .gemma4, nil:
            guard profile == .affine4 || profile == .affine8 else {
                throw ModelError.indexCorrupt(
                    detail: "model family \(family?.rawValue ?? ModelFamily.gemma4.rawValue) "
                        + "admits only the affine4 or affine8 quantization profiles, "
                        + "got \(profile.rawValue)")
            }
        }
    }

    private static func validateArch(_ a: ManifestArch,
                                     expected e: ArchConfig) throws {
        func check<T: Equatable & CustomStringConvertible>(
            _ field: String, _ actual: T, _ expected: T) throws {
            if actual != expected {
                throw ModelError.archMismatch(field: field,
                                              expected: "\(expected)",
                                              actual: "\(actual)")
            }
        }
        try check("hiddenSize",          a.hiddenSize,          e.hiddenSize)
        try check("ffnIntermediate",     a.ffnIntermediate,     e.intermediateSize)
        try check("moeIntermediateSize", a.moeIntermediateSize, e.moeIntermediateSize)
        try check("numHeads",            a.numHeads,            e.numHeads)
        try check("numKVHeads",          a.numKVHeads,          e.numKVHeads)
        try check("numFullKVHeads",      a.numFullKVHeads,      e.numFullKVHeads)
        try check("headDim",             a.headDim,             e.headDim)
        try check("fullHeadDim",         a.fullHeadDim,         e.fullHeadDim)
        try check("vocabSize",           a.vocabSize,           e.vocabSize)
        try check("slidingWindow",       a.slidingWindow,       e.slidingWindow)
        try check("finalLogitSoftcap",   a.finalLogitSoftcap,   e.finalLogitSoftcap)
        try check("ropeTheta",           a.ropeTheta,           e.ropeTheta)
        try check("fullRopeTheta",       a.fullRopeTheta,       e.fullRopeTheta)
        try check("partialRotaryFactor", a.partialRotaryFactor, e.partialRotaryFactor)
        try check("numLayers",           a.numLayers,           e.numLayers)
        try check("numExperts",          a.numExperts,          e.numExperts)
        try check("topKExperts",         a.topKExperts,         e.topKExperts)
        try check("tieWordEmbeddings",   a.tieWordEmbeddings,   e.tieWordEmbeddings)
        try check("attentionKEqV",       a.attentionKEqV,       e.attentionKEqV)
        try check("hiddenActivation",    a.hiddenActivation,    e.hiddenActivation)
        let actualMask = a.fullAttentionLayerMask.map { UInt8($0) }
        try check("fullAttentionLayerMask",
                  actualMask.description,
                  e.fullAttentionLayerMask.description)
    }
}

private extension ManifestFileEntry {
    init(wire: GTurboManifestFileV1) {
        self.init(size: wire.size, sha256: wire.sha256)
    }
}

private extension ManifestArch {
    init(wire: GTurboManifestArchV1) {
        self.init(hiddenSize: wire.hiddenSize,
                  ffnIntermediate: wire.ffnIntermediate,
                  moeIntermediateSize: wire.moeIntermediateSize,
                  numHeads: wire.numHeads,
                  numKVHeads: wire.numKVHeads,
                  numFullKVHeads: wire.numFullKVHeads,
                  headDim: wire.headDim,
                  fullHeadDim: wire.fullHeadDim,
                  vocabSize: wire.vocabSize,
                  slidingWindow: wire.slidingWindow,
                  finalLogitSoftcap: wire.finalLogitSoftcap,
                  ropeTheta: wire.ropeTheta,
                  fullRopeTheta: wire.fullRopeTheta,
                  partialRotaryFactor: wire.partialRotaryFactor,
                  numLayers: wire.numLayers,
                  numExperts: wire.numExperts,
                  topKExperts: wire.topKExperts,
                  tieWordEmbeddings: wire.tieWordEmbeddings,
                  attentionKEqV: wire.attentionKEqV,
                  hiddenActivation: wire.hiddenActivation,
                  fullAttentionLayerMask: wire.fullAttentionLayerMask)
    }
}

private extension ManifestQuantSlot {
    init(wire: GTurboManifestQuantSlotV1) {
        self.init(weightBits: wire.weightBits, scheme: wire.scheme,
                  scaleType: wire.scaleType, biasType: wire.biasType,
                  groupSize: wire.groupSize)
    }
}

private extension ManifestQuant {
    init(wire: GTurboManifestQuantV1) {
        self.init(embedding: ManifestQuantSlot(wire: wire.embedding),
                  attention: ManifestQuantSlot(wire: wire.attention),
                  router: ManifestQuantSlot(wire: wire.router),
                  sharedExpert: ManifestQuantSlot(wire: wire.sharedExpert),
                  routedExpert: ManifestQuantSlot(wire: wire.routedExpert))
    }
}

private extension ManifestQwen35 {
    init(wire: GTurboManifestQwen35V1) {
        self.init(linearNumKeyHeads: wire.linearNumKeyHeads,
                  linearNumValueHeads: wire.linearNumValueHeads,
                  linearKeyHeadDim: wire.linearKeyHeadDim,
                  linearValueHeadDim: wire.linearValueHeadDim,
                  linearConvKernel: wire.linearConvKernel,
                  rmsNormEps: wire.rmsNormEps,
                  normWeightsShifted: wire.normWeightsShifted,
                  attentionOutputGate: wire.attentionOutputGate,
                  sharedExpertGate: wire.sharedExpertGate)
    }
}

private extension ManifestQwen4 {
    init(wire: GTurboManifestQwen4V1) {
        self.init(linearNumKeyHeads: wire.linearNumKeyHeads,
                  linearNumValueHeads: wire.linearNumValueHeads,
                  linearKeyHeadDim: wire.linearKeyHeadDim,
                  linearValueHeadDim: wire.linearValueHeadDim,
                  linearConvKernel: wire.linearConvKernel,
                  rmsNormEps: wire.rmsNormEps,
                  normWeightsShifted: wire.normWeightsShifted,
                  deltaNetGate: wire.deltaNetGate,
                  routerDType: wire.routerDType,
                  hcCount: wire.hcCount,
                  hcLowRank: wire.hcLowRank,
                  indexerHeads: wire.indexerHeads,
                  indexerHeadDim: wire.indexerHeadDim,
                  indexerBudget: wire.indexerBudget,
                  indexerCompressRatio: wire.indexerCompressRatio,
                  pleLayer: wire.pleLayer,
                  ngramSize: wire.ngramSize,
                  ngramHeads: wire.ngramHeads,
                  pleConvKernel: wire.pleConvKernel,
                  pleConvDilation: wire.pleConvDilation,
                  maxPositionEmbeddings: wire.maxPositionEmbeddings)
    }
}

private extension Manifest {
    init(wire: GTurboManifestV1) {
        self.init(magic: wire.magic,
                  versionMajor: wire.versionMajor,
                  versionMinor: wire.versionMinor,
                  flags: wire.flags,
                  modelID: wire.modelID,
                  sourceSnapshotHash: wire.sourceSnapshotHash,
                  arch: ManifestArch(wire: wire.arch),
                  quant: wire.quant.map(ManifestQuant.init(wire:)),
                  files: wire.files.mapValues(ManifestFileEntry.init(wire:)),
                  expertsPerLayer: wire.expertsPerLayer,
                  numLayers: wire.numLayers,
                  expertStride: wire.expertStride,
                  modelFamily: wire.modelFamily,
                  qwen35: wire.qwen35.map(ManifestQwen35.init(wire:)),
                  qwen4: wire.qwen4.map(ManifestQwen4.init(wire:)))
    }
}
