import Foundation

/// Compile-time baseline for the Qwen4 block (D2, C4).
/// `manifest.json -> qwen4` must match this field-by-field at load time;
/// mismatches throw `ModelError.archMismatch` with the `qwen4.`-prefixed
/// field name, the same gate `ArchConfig` provides for `arch`.
public struct Qwen4Config: Sendable, Equatable {
    public let linearNumKeyHeads: Int
    public let linearNumValueHeads: Int
    public let linearKeyHeadDim: Int
    public let linearValueHeadDim: Int
    public let linearConvKernel: Int
    public let rmsNormEps: Double
    /// True when the checkpoint's norm weights already carry the +1 offset,
    /// so the runtime applies `x̂ · w` instead of `x̂ · (1 + w)`.
    public let normWeightsShifted: Bool
    /// Gate of the Gated DeltaNet linear block ("sigmoid").
    public let deltaNetGate: String
    /// Data type of the router weights ("bf16"); the router stays BF16.
    public let routerDType: String
    /// Hyper-connection count and low-rank width (D5).
    public let hcCount: Int
    public let hcLowRank: Int
    /// QSA indexer geometry and per-layer block budget (S17).
    public let indexerHeads: Int
    public let indexerHeadDim: Int
    public let indexerBudget: Int
    public let indexerCompressRatio: Int
    /// Parallel-loop-engine layer, n-gram store, and PLE conv geometry (D8).
    public let pleLayer: Int
    public let ngramSize: Int
    public let ngramHeads: Int
    public let pleConvKernel: Int
    public let pleConvDilation: Int
    /// The checkpoint's `max_position_embeddings`; the Qwen4 ceiling is
    /// 1.048.576, mirrored by `ArchConfig.qwen4_35B_A3B`.
    public let maxPositionEmbeddings: Int

    public init(
        linearNumKeyHeads: Int,
        linearNumValueHeads: Int,
        linearKeyHeadDim: Int,
        linearValueHeadDim: Int,
        linearConvKernel: Int,
        rmsNormEps: Double,
        normWeightsShifted: Bool,
        deltaNetGate: String,
        routerDType: String,
        hcCount: Int,
        hcLowRank: Int,
        indexerHeads: Int,
        indexerHeadDim: Int,
        indexerBudget: Int,
        indexerCompressRatio: Int,
        pleLayer: Int,
        ngramSize: Int,
        ngramHeads: Int,
        pleConvKernel: Int,
        pleConvDilation: Int,
        maxPositionEmbeddings: Int
    ) {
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

    /// Canonical Qwen4 35B-A3B block, checked against the installed model
    /// manifest (C4).
    public static let qwen4_35B_A3B = Qwen4Config(
        linearNumKeyHeads: 16,
        linearNumValueHeads: 32,
        linearKeyHeadDim: 128,
        linearValueHeadDim: 128,
        linearConvKernel: 4,
        rmsNormEps: 1e-6,
        normWeightsShifted: true,
        deltaNetGate: "sigmoid",
        routerDType: "bf16",
        hcCount: 4,
        hcLowRank: 256,
        indexerHeads: 4,
        indexerHeadDim: 128,
        indexerBudget: 2048,
        indexerCompressRatio: 4,
        pleLayer: 1,
        ngramSize: 3,
        ngramHeads: 16,
        pleConvKernel: 4,
        pleConvDilation: 3,
        maxPositionEmbeddings: 1_048_576
    )
}