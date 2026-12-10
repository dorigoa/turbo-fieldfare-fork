import Foundation

/// FP32 CPU references for the Qwen4 normalization and router kernels
/// (plan S14).
///
/// Same contract as `Qwen4HyperRef` (S13): plain `[Float]` in and out, the
/// callers round to FP16 where the kernel contract says a buffer is FP16,
/// and the operation sequence deliberately differs from the Metal kernels
/// (plain scalar accumulation here, `fma` chains and `simd_sum` trees there).
///
/// Shapes follow 3.5 ("Layer lineare" and "Blocco MoE"): the gated norm is
/// `[T][numHeads * headDim]` with a shared `[headDim]` weight and a sigmoid
/// gate; the router consumes FP32 logits `[T][experts]`.
public enum Qwen4NormRef {

    /// Gated per-head RMSNorm with a sigmoid gate (3.5 "Layer lineare"):
    ///
    ///   inv = 1 / sqrt(mean(o_i^2) + eps)          per (token, head)
    ///   y_i = o_i * inv * w[i] / (1 + exp(-z_i))
    ///
    /// `o`, `z` and the result share the `[T][numHeads * headDim]` layout;
    /// `weight` is the shared `[headDim]` plain weight.
    public static func gatedRmsNormSigmoid(o: [Float],
                                           z: [Float],
                                           weight: [Float],
                                           headDim: Int,
                                           numHeads: Int,
                                           eps: Float) -> [Float] {
        precondition(o.count == z.count)
        precondition(o.count % (numHeads * headDim) == 0)
        precondition(weight.count == headDim)
        let rows = o.count / (numHeads * headDim)
        var out = [Float](repeating: 0, count: o.count)
        for r in 0..<rows {
            for h in 0..<numHeads {
                let base = (r * numHeads + h) * headDim
                var acc: Double = 0
                for i in 0..<headDim {
                    let v = Double(o[base + i])
                    acc += v * v
                }
                let inv = Float(1.0 / (acc / Double(headDim) + Double(eps)).squareRoot())
                for i in 0..<headDim {
                    let gate = 1.0 / (1.0 + exp(-Double(z[base + i])))
                    out[base + i] = o[base + i] * inv * weight[i] * Float(gate)
                }
            }
        }
        return out
    }
}