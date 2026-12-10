import Foundation

package struct GTurboManifestFileV1: Codable, Equatable, Sendable {
    package let size: UInt64
    package let sha256: String

    package init(size: UInt64, sha256: String) {
        self.size = size
        self.sha256 = sha256
    }
}

package struct GTurboManifestArchV1: Codable, Equatable, Sendable {
    package let hiddenSize: Int
    package let ffnIntermediate: Int
    package let moeIntermediateSize: Int
    package let numHeads: Int
    package let numKVHeads: Int
    package let numFullKVHeads: Int
    package let headDim: Int
    package let fullHeadDim: Int
    package let vocabSize: Int
    package let slidingWindow: Int
    package let finalLogitSoftcap: Double
    package let ropeTheta: Double
    package let fullRopeTheta: Double
    package let partialRotaryFactor: Double
    package let numLayers: Int
    package let numExperts: Int
    package let topKExperts: Int
    package let tieWordEmbeddings: Bool
    package let attentionKEqV: Bool
    package let hiddenActivation: String
    package let fullAttentionLayerMask: [Int]

    package init(hiddenSize: Int, ffnIntermediate: Int, moeIntermediateSize: Int,
                 numHeads: Int, numKVHeads: Int, numFullKVHeads: Int,
                 headDim: Int, fullHeadDim: Int, vocabSize: Int,
                 slidingWindow: Int, finalLogitSoftcap: Double,
                 ropeTheta: Double, fullRopeTheta: Double,
                 partialRotaryFactor: Double, numLayers: Int, numExperts: Int,
                 topKExperts: Int, tieWordEmbeddings: Bool, attentionKEqV: Bool,
                 hiddenActivation: String, fullAttentionLayerMask: [Int]) {
        self.hiddenSize = hiddenSize
        self.ffnIntermediate = ffnIntermediate
        self.moeIntermediateSize = moeIntermediateSize
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads
        self.numFullKVHeads = numFullKVHeads
        self.headDim = headDim
        self.fullHeadDim = fullHeadDim
        self.vocabSize = vocabSize
        self.slidingWindow = slidingWindow
        self.finalLogitSoftcap = finalLogitSoftcap
        self.ropeTheta = ropeTheta
        self.fullRopeTheta = fullRopeTheta
        self.partialRotaryFactor = partialRotaryFactor
        self.numLayers = numLayers
        self.numExperts = numExperts
        self.topKExperts = topKExperts
        self.tieWordEmbeddings = tieWordEmbeddings
        self.attentionKEqV = attentionKEqV
        self.hiddenActivation = hiddenActivation
        self.fullAttentionLayerMask = fullAttentionLayerMask
    }
}

package struct GTurboManifestQuantSlotV1: Codable, Equatable, Sendable {
    package let weightBits: Int
    package let scheme: String
    package let scaleType: String
    package let biasType: String
    package let groupSize: Int

    package init(weightBits: Int, scheme: String, scaleType: String,
                 biasType: String, groupSize: Int) {
        self.weightBits = weightBits
        self.scheme = scheme
        self.scaleType = scaleType
        self.biasType = biasType
        self.groupSize = groupSize
    }
}

package struct GTurboManifestQuantV1: Codable, Equatable, Sendable {
    package let embedding: GTurboManifestQuantSlotV1
    package let attention: GTurboManifestQuantSlotV1
    package let router: GTurboManifestQuantSlotV1
    package let sharedExpert: GTurboManifestQuantSlotV1
    package let routedExpert: GTurboManifestQuantSlotV1

    package init(embedding: GTurboManifestQuantSlotV1,
                 attention: GTurboManifestQuantSlotV1,
                 router: GTurboManifestQuantSlotV1,
                 sharedExpert: GTurboManifestQuantSlotV1,
                 routedExpert: GTurboManifestQuantSlotV1) {
        self.embedding = embedding
        self.attention = attention
        self.router = router
        self.sharedExpert = sharedExpert
        self.routedExpert = routedExpert
    }
}

/// Qwen hybrid geometry carried by the optional `qwen35` manifest block (C4).
/// The manifest is the wire contract; the runtime matches these values
/// field-by-field against its pinned `QwenHybridConfig` at load time.
package struct GTurboManifestQwen35V1: Codable, Equatable, Sendable {
    package let linearNumKeyHeads: Int
    package let linearNumValueHeads: Int
    package let linearKeyHeadDim: Int
    package let linearValueHeadDim: Int
    package let linearConvKernel: Int
    package let rmsNormEps: Double
    package let normWeightsShifted: Bool
    package let attentionOutputGate: Bool
    package let sharedExpertGate: Bool

    package init(linearNumKeyHeads: Int, linearNumValueHeads: Int,
                 linearKeyHeadDim: Int, linearValueHeadDim: Int,
                 linearConvKernel: Int, rmsNormEps: Double,
                 normWeightsShifted: Bool, attentionOutputGate: Bool,
                 sharedExpertGate: Bool) {
        self.linearNumKeyHeads = linearNumKeyHeads
        self.linearNumValueHeads = linearNumValueHeads
        self.linearKeyHeadDim = linearKeyHeadDim
        self.linearValueHeadDim = linearValueHeadDim
        self.linearConvKernel = linearConvKernel
        self.rmsNormEps = rmsNormEps
        self.normWeightsShifted = normWeightsShifted
        self.attentionOutputGate = attentionOutputGate
        self.sharedExpertGate = sharedExpertGate
    }
}

/// Qwen4 geometry carried by the optional `qwen4` manifest block (C4). The
/// manifest is the wire contract; the runtime matches these values
/// field-by-field against its pinned `Qwen4Config` at load time.
package struct GTurboManifestQwen4V1: Codable, Equatable, Sendable {
    package let linearNumKeyHeads: Int
    package let linearNumValueHeads: Int
    package let linearKeyHeadDim: Int
    package let linearValueHeadDim: Int
    package let linearConvKernel: Int
    package let rmsNormEps: Double
    package let normWeightsShifted: Bool
    package let deltaNetGate: String
    package let routerDType: String
    package let hcCount: Int
    package let hcLowRank: Int
    package let indexerHeads: Int
    package let indexerHeadDim: Int
    package let indexerBudget: Int
    package let indexerCompressRatio: Int
    package let pleLayer: Int
    package let ngramSize: Int
    package let ngramHeads: Int
    package let pleConvKernel: Int
    package let pleConvDilation: Int
    package let maxPositionEmbeddings: Int

    package init(linearNumKeyHeads: Int, linearNumValueHeads: Int,
                 linearKeyHeadDim: Int, linearValueHeadDim: Int,
                 linearConvKernel: Int, rmsNormEps: Double,
                 normWeightsShifted: Bool, deltaNetGate: String,
                 routerDType: String, hcCount: Int, hcLowRank: Int,
                 indexerHeads: Int, indexerHeadDim: Int, indexerBudget: Int,
                 indexerCompressRatio: Int, pleLayer: Int, ngramSize: Int,
                 ngramHeads: Int, pleConvKernel: Int, pleConvDilation: Int,
                 maxPositionEmbeddings: Int) {
        self.linearNumKeyHeads = linearNumKeyHeads
        self.linearNumValueHeads = linearNumValueHeads
        self.linearKeyHeadDim = linearKeyHeadDim
        self.linearValueHeadDim = linearValueHeadDim
        self.linearConvKernel = linearConvKernel
        self.rmsNormEps = rmsNormEps
        self.normWeightsShifted = normWeightsShifted
        self.deltaNetGate = deltaNetGate
        self.routerDType = routerDType
        self.hcCount = hcCount
        self.hcLowRank = hcLowRank
        self.indexerHeads = indexerHeads
        self.indexerHeadDim = indexerHeadDim
        self.indexerBudget = indexerBudget
        self.indexerCompressRatio = indexerCompressRatio
        self.pleLayer = pleLayer
        self.ngramSize = ngramSize
        self.ngramHeads = ngramHeads
        self.pleConvKernel = pleConvKernel
        self.pleConvDilation = pleConvDilation
        self.maxPositionEmbeddings = maxPositionEmbeddings
    }
}

package struct GTurboManifestV1: Codable, Equatable, Sendable {
    package let magic: String
    package let versionMajor: Int
    package let versionMinor: Int
    package let flags: [String: Bool]
    package let modelID: String
    package let sourceSnapshotHash: String?
    package let arch: GTurboManifestArchV1
    package let quant: GTurboManifestQuantV1?
    package let files: [String: GTurboManifestFileV1]
    package let expertsPerLayer: Int
    package let numLayers: Int
    package let expertStride: UInt64
    package let bitWidthOverridesHonored: Int?
    /// `GTurboModelFamily` raw value, or `nil` for Gemma 4 (D1). Stored as a
    /// string so an unknown family fails with a clear message in `validate`
    /// instead of a decoder error.
    package let modelFamily: String?
    package let qwen35: GTurboManifestQwen35V1?
    /// The optional `qwen4` block (C4); `nil` for every family that is not
    /// `qwen4_moe`. Defaults to `nil` so existing construction sites keep
    /// compiling unchanged.
    package let qwen4: GTurboManifestQwen4V1?

    package init(magic: String = GTurboFormatV1.magic,
                 versionMajor: Int = GTurboFormatV1.versionMajor,
                 versionMinor: Int = GTurboFormatV1.versionMinor,
                 flags: [String: Bool], modelID: String,
                 sourceSnapshotHash: String?, arch: GTurboManifestArchV1,
                 quant: GTurboManifestQuantV1?,
                 files: [String: GTurboManifestFileV1],
                 expertsPerLayer: Int, numLayers: Int, expertStride: UInt64,
                 bitWidthOverridesHonored: Int?,
                 modelFamily: String? = nil,
                 qwen35: GTurboManifestQwen35V1? = nil,
                 qwen4: GTurboManifestQwen4V1? = nil) {
        self.magic = magic
        self.versionMajor = versionMajor
        self.versionMinor = versionMinor
        self.flags = flags
        self.modelID = modelID
        self.sourceSnapshotHash = sourceSnapshotHash
        self.arch = arch
        self.quant = quant
        self.files = files
        self.expertsPerLayer = expertsPerLayer
        self.numLayers = numLayers
        self.expertStride = expertStride
        self.bitWidthOverridesHonored = bitWidthOverridesHonored
        self.modelFamily = modelFamily
        self.qwen35 = qwen35
        self.qwen4 = qwen4
    }
}

package enum GTurboManifestCodec {
    package static func decode(_ data: Data) throws -> GTurboManifestV1 {
        let manifest = try decodeUnchecked(data)
        try validate(manifest)
        return manifest
    }

    package static func decodeUnchecked(_ data: Data) throws -> GTurboManifestV1 {
        let manifest: GTurboManifestV1
        do { manifest = try JSONDecoder().decode(GTurboManifestV1.self, from: data) }
        catch { throw GTurboFormatError.invalid(field: "manifest.json", reason: "\(error)") }
        return manifest
    }

    package static func encode(_ manifest: GTurboManifestV1) throws -> Data {
        try validate(manifest)
        let encoder = JSONEncoder()
        do {
            let object = try JSONSerialization.jsonObject(with: encoder.encode(manifest))
            return try JSONSerialization.data(
                withJSONObject: object,
                options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        } catch {
            throw GTurboFormatError.invalid(field: "manifest.json", reason: "\(error)")
        }
    }

    package static func validate(_ manifest: GTurboManifestV1) throws {
        guard manifest.magic == GTurboFormatV1.magic else {
            throw GTurboFormatError.invalid(field: "manifest.magic", reason: "expected GTURBO")
        }
        guard manifest.versionMajor == GTurboFormatV1.versionMajor,
              manifest.versionMinor >= 0 else {
            throw GTurboFormatError.invalid(field: "manifest.version", reason: "unsupported version")
        }
        for flag in manifest.flags.keys where !GTurboFormatV1.knownFlags.contains(flag) {
            throw GTurboFormatError.invalid(field: "manifest.flags.\(flag)", reason: "unknown v1 flag")
        }
        let family: GTurboModelFamily?
        if let name = manifest.modelFamily {
            guard let parsed = GTurboModelFamily(rawValue: name) else {
                throw GTurboFormatError.invalid(
                    field: "manifest.modelFamily",
                    reason: "unknown model family \"\(name)\"")
            }
            family = parsed
            // Each family carries its own geometry block and nothing else
            // (D1): a block from another family fails closed instead of being
            // silently ignored.
            switch parsed {
            case .qwen35Moe:
                guard manifest.qwen35 != nil else {
                    throw GTurboFormatError.invalid(
                        field: "manifest.qwen35",
                        reason: "required for model family \"\(name)\"")
                }
                guard manifest.qwen4 == nil else {
                    throw GTurboFormatError.invalid(
                        field: "manifest.qwen4",
                        reason: "present without model family \"qwen4_moe\"")
                }
            case .qwen4Moe:
                guard manifest.qwen4 != nil else {
                    throw GTurboFormatError.invalid(
                        field: "manifest.qwen4",
                        reason: "required for model family \"\(name)\"")
                }
                guard manifest.qwen35 == nil else {
                    throw GTurboFormatError.invalid(
                        field: "manifest.qwen35",
                        reason: "present without model family \"qwen3_5_moe\"")
                }
            }
        } else {
            family = nil
            guard manifest.qwen35 == nil else {
                throw GTurboFormatError.invalid(
                    field: "manifest.qwen35",
                    reason: "present without manifest.modelFamily")
            }
            guard manifest.qwen4 == nil else {
                throw GTurboFormatError.invalid(
                    field: "manifest.qwen4",
                    reason: "present without manifest.modelFamily")
            }
        }
        guard !manifest.modelID.isEmpty,
              manifest.numLayers > 0, manifest.expertsPerLayer > 0,
              manifest.expertStride > 0,
              manifest.expertStride % GTurboFormatV1.alignmentBytes == 0 else {
            throw GTurboFormatError.invalid(field: "manifest", reason: "invalid dimensions or stride")
        }
        guard manifest.arch.numLayers == manifest.numLayers,
              manifest.arch.numExperts == manifest.expertsPerLayer else {
            throw GTurboFormatError.invalid(
                field: "manifest.arch", reason: "dimensions disagree with streaming metadata")
        }
        let arch = manifest.arch
        // Qwen 3.5-MoE and Qwen4 have no sliding window at all (D1); Gemma
        // keeps the original strictly-positive rule untouched.
        let minimumSlidingWindow = family == .qwen35Moe || family == .qwen4Moe ? 0 : 1
        guard arch.hiddenSize > 0, arch.ffnIntermediate > 0,
              arch.moeIntermediateSize > 0, arch.numHeads > 0,
              arch.numKVHeads > 0, arch.numFullKVHeads > 0,
              arch.headDim > 0, arch.fullHeadDim > 0,
              arch.vocabSize > 0, arch.slidingWindow >= minimumSlidingWindow,
              arch.topKExperts > 0, arch.topKExperts <= arch.numExperts,
              arch.finalLogitSoftcap.isFinite,
              arch.ropeTheta.isFinite, arch.ropeTheta > 0,
              arch.fullRopeTheta.isFinite, arch.fullRopeTheta > 0,
              arch.partialRotaryFactor.isFinite,
              arch.partialRotaryFactor >= 0, arch.partialRotaryFactor <= 1,
              !arch.hiddenActivation.isEmpty,
              arch.fullAttentionLayerMask.count == arch.numLayers,
              arch.fullAttentionLayerMask.allSatisfy({ $0 == 0 || $0 == 1 }) else {
            throw GTurboFormatError.invalid(
                field: "manifest.arch", reason: "invalid architecture values")
        }
        if let quant = manifest.quant {
            for (name, slot) in [
                ("embedding", quant.embedding),
                ("attention", quant.attention),
                ("router", quant.router),
                ("sharedExpert", quant.sharedExpert),
                ("routedExpert", quant.routedExpert),
            ] {
                guard slot.weightBits > 0, slot.weightBits <= 32,
                      slot.groupSize > 0,
                      !slot.scheme.isEmpty, !slot.scaleType.isEmpty,
                      !slot.biasType.isEmpty else {
                    throw GTurboFormatError.invalid(
                        field: "manifest.quant.\(name)", reason: "invalid quantization values")
                }
            }
        }
        if let qwen35 = manifest.qwen35 {
            guard qwen35.linearNumKeyHeads > 0, qwen35.linearNumValueHeads > 0,
                  qwen35.linearKeyHeadDim > 0, qwen35.linearValueHeadDim > 0,
                  qwen35.linearConvKernel > 0,
                  qwen35.rmsNormEps.isFinite, qwen35.rmsNormEps > 0 else {
                throw GTurboFormatError.invalid(
                    field: "manifest.qwen35", reason: "invalid hybrid values")
            }
        }
        if let qwen4 = manifest.qwen4 {
            guard qwen4.linearNumKeyHeads > 0, qwen4.linearNumValueHeads > 0,
                  qwen4.linearKeyHeadDim > 0, qwen4.linearValueHeadDim > 0,
                  qwen4.linearConvKernel > 0,
                  qwen4.rmsNormEps.isFinite, qwen4.rmsNormEps > 0,
                  qwen4.hcCount > 0, qwen4.hcLowRank > 0,
                  qwen4.indexerHeads > 0, qwen4.indexerHeadDim > 0,
                  qwen4.indexerBudget > 0, qwen4.indexerCompressRatio > 0,
                  qwen4.pleLayer >= 0, qwen4.ngramSize > 0,
                  qwen4.ngramHeads > 0, qwen4.pleConvKernel > 0,
                  qwen4.pleConvDilation > 0, qwen4.maxPositionEmbeddings > 0,
                  !qwen4.deltaNetGate.isEmpty, !qwen4.routerDType.isEmpty else {
                throw GTurboFormatError.invalid(
                    field: "manifest.qwen4", reason: "invalid Qwen4 values")
            }
        }
        let reservedFiles: Set<String> = ["manifest.json", "verified-install.json"]
        let filePaths = manifest.files.keys.sorted()
        var canonicalPaths: [String: String] = [:]
        for path in filePaths {
            try GTurboPathValidator.validateRelativePath(path, field: "manifest.files.\(path)")
            let key = GTurboPathValidator.appleFilesystemKey(path)
            guard canonicalPaths.updateValue(path, forKey: key) == nil else {
                throw GTurboFormatError.invalid(
                    field: "manifest.files.\(path)", reason: "filesystem-equivalent duplicate path")
            }
            guard key != "tokenizer",
                  !reservedFiles.contains(key),
                  !reservedFiles.contains(where: { key.hasPrefix("\($0)/") }) else {
                throw GTurboFormatError.invalid(
                    field: "manifest.files.\(path)", reason: "reserved artifact filename")
            }
            let entry = manifest.files[path]!
            guard entry.sha256.count == 64,
                  entry.sha256.unicodeScalars.allSatisfy({ scalar in
                      ("0"..."9").contains(Character(String(scalar)))
                          || ("a"..."f").contains(Character(String(scalar)))
                          || ("A"..."F").contains(Character(String(scalar)))
                  }) else {
                throw GTurboFormatError.invalid(
                    field: "manifest.files.\(path).sha256", reason: "expected 64 hexadecimal characters")
            }
        }
        for (key, path) in canonicalPaths {
            var components = key.split(separator: "/").map(String.init)
            while components.count > 1 {
                _ = components.removeLast()
                let ancestor = components.joined(separator: "/")
                if canonicalPaths[ancestor] != nil {
                    throw GTurboFormatError.invalid(
                        field: "manifest.files.\(path)",
                        reason: "file path collides with a directory prefix")
                }
            }
        }
    }

}
