import Foundation

/// The weight bit widths the runtime knows how to execute, as one value.
///
/// `manifest.quant` records bits per slot, which admits combinations no
/// kernel set was written for. The runtime accepts exactly the pinned
/// checkpoints' layouts and refuses everything else at load, so a manifest
/// cannot pair, say, 8-bit embeddings with 4-bit routed experts and reach a
/// kernel that would read them with the wrong unpack.
///
/// - `affine4`: embedding 4, attention 4, router 8, shared expert 4 or 8
///   (8 is the historical shared-expert pack), routed experts 4.
/// - `affine8`: every slot 8.
/// - `qwen4Affine4`: embedding 4, attention 4, router 4, shared expert 4,
///   routed experts 4. Qwen4 keeps the router BF16 (`mlp.gate.weight` is
///   never quantized); the manifest `router` slot describes
///   `shared_expert_gate` at 4 bits (C5), so `routerWeightBits` reads 16.
public enum QuantProfile: String, Sendable, Equatable, CaseIterable {
    case affine4
    case affine8
    case qwen4Affine4

    public init(manifestQuant quant: ManifestQuant) throws {
        let embedding = quant.embedding.weightBits
        let attention = quant.attention.weightBits
        let router = quant.router.weightBits
        let shared = quant.sharedExpert.weightBits
        let routed = quant.routedExpert.weightBits
        if embedding == 4, attention == 4, router == 8,
           shared == 4 || shared == 8, routed == 4 {
            self = .affine4
        } else if embedding == 8, attention == 8, router == 8,
                  shared == 8, routed == 8 {
            self = .affine8
        } else if embedding == 4, attention == 4, router == 4,
                  shared == 4, routed == 4 {
            self = .qwen4Affine4
        } else {
            throw ModelError.indexCorrupt(
                detail: "unsupported quantization profile: embedding \(embedding), "
                    + "attention \(attention), router \(router), sharedExpert \(shared), "
                    + "routedExpert \(routed) bits")
        }
    }

    /// Bits of the embedding, the tied LM head and the attention projections.
    public var denseWeightBits: Int {
        switch self {
        case .affine4: 4
        case .affine8: 8
        case .qwen4Affine4: 4
        }
    }

    /// Bits of the streamed routed experts.
    public var routedWeightBits: Int {
        switch self {
        case .affine4: 4
        case .affine8: 8
        case .qwen4Affine4: 4
        }
    }

    /// Bits of the router weights. The Gemma and Qwen3.6 checkpoints
    /// quantize the router at 8; Qwen4 keeps it BF16 and unquantized, so
    /// its profile reports 16 (C5).
    public var routerWeightBits: Int {
        switch self {
        case .affine4: 8
        case .affine8: 8
        case .qwen4Affine4: 16
        }
    }
}

/// Raised when a model's profile is recognized but this build cannot run it.
public enum QuantProfileError: Error, Equatable, CustomStringConvertible {
    case runtimeKernelsUnavailable(QuantProfile)

    public var description: String {
        switch self {
        case .runtimeKernelsUnavailable(let profile):
            "this build recognizes \(profile.rawValue) models but has no runtime kernels for them; "
                + "update TurboFieldfare to run this model"
        }
    }
}
