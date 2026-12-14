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

    /// BF16 matrix-vector product with an FP32 result (3.5 "Blocco MoE",
    /// router logits): `y[t * m + i] = sum_j w[i * n + j] * x[t * n + j]`.
    ///
    /// `w` is row-major `[m][n]` (BF16-rounded by the caller), `x` is
    /// `[tokens][n]` (FP16-rounded by the caller), the result is `[tokens]
    /// [m]` FP32. Accumulation in `Double` here, `fma` chains in FP32 in
    /// the kernel.
    public static func gemvBf16F32(w: [Float],
                                   x: [Float],
                                   m: Int,
                                   n: Int) -> [Float] {
        precondition(w.count == m * n)
        precondition(x.count % n == 0)
        let tokens = x.count / n
        var out = [Float](repeating: 0, count: tokens * m)
        for t in 0..<tokens {
            for i in 0..<m {
                var acc: Double = 0
                for j in 0..<n {
                    acc += Double(w[i * n + j]) * Double(x[t * n + j])
                }
                out[t * m + i] = Float(acc)
            }
        }
        return out
    }

    /// MoE router top-K over FP32 logits (3.5 "Blocco MoE"): the `topK`
    /// largest logits, weights = softmax over ONLY the selected logits
    /// (mathematically the renormalized full softmax the kernel computes).
    /// Ties: the LOWEST index wins (stable descending sort).
    ///
    /// `logits` is one row of `experts` FP32 values; the result is the
    /// selection order (descending probability, ties by ascending index).
    public static func routerTopKF32(logits: [Float],
                                     experts: Int,
                                     topK: Int) -> (indices: [UInt32],
                                                    weights: [Float]) {
        precondition(logits.count == experts)
        precondition(topK >= 1 && topK <= experts)
        let order = (0..<experts).sorted { a, b in
            logits[a] == logits[b] ? a < b : logits[a] > logits[b]
        }.prefix(topK)
        let selected = order.map { logits[$0] }
        let mx = selected.max()!
        let exps = selected.map { exp(Double($0 - mx)) }
        let sum = exps.reduce(0, +)
        return (order.map { UInt32($0) }, exps.map { Float($0 / sum) })
    }
}