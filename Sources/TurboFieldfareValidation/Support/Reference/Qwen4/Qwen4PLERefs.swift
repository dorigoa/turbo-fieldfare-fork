import Foundation

/// FP32 CPU references for the Qwen4 PLE block kernels (plan S16,
/// 3.5 "PLE (solo layer 1)").
///
/// Deliberately reaches the same answers through a different operation
/// sequence than the Metal kernels: plain sequential loops for the dots
/// and the conv taps, while the kernels use per-thread `fma` chains,
/// two-stage `simd_sum` trees and `rsqrt`. Inputs and outputs are plain
/// `[Float]`; the callers round to FP16 where the kernel contract says a
/// buffer is FP16. `RMSNormG` itself is `Qwen4HyperRef.rmsNormG` (S13):
/// the PLE norms have the same per-slice shape.
///
/// Shapes follow 3.5: the H stream and the scores are `[T][hcCount *
/// sliceDim]` / `[T][hcCount]`, `v` and the conv channels are `[T][channels]`,
/// the conv state is `[9][channels]` FP32 (`state[r * channels + c]` =
/// `N[t_last − 8 + r][c]` after the last token of a call; rows before the
/// sequence start are zero and contribute 0).
public enum Qwen4PLERef {

    /// The PLE gate (3.5): per-slice scores from the `k · q` dots, the
    /// signed-sqrt compression, and the sigmoid gate times the broadcast
    /// `v`.
    ///
    ///   s[t][m]     = (Σ_c k[t][m·sliceDim+c] · q[t][m·sliceDim+c])
    ///                 / sqrt(sliceDim)
    ///   s[t][m]     = sign(s) · sqrt(max(|s|, 1e-6))    (sign(0) = 0)
    ///   G[t][m·sliceDim+c] = sigmoid(s[t][m]) · v[t][c]
    ///
    /// Returns the FP32 scores `[T * hcCount]` and the FP32 gate `[T *
    /// hcCount * sliceDim]`.
    public static func gate(k: [Float],
                            q: [Float],
                            v: [Float],
                            sliceDim: Int,
                            hcCount: Int) -> (s: [Float], G: [Float]) {
        precondition(k.count == q.count)
        precondition(k.count % (sliceDim * hcCount) == 0)
        precondition(v.count % sliceDim == 0)
        precondition(v.count / sliceDim == k.count / (sliceDim * hcCount))
        let tokens = k.count / (sliceDim * hcCount)
        let invRoot = 1.0 / Float(sliceDim).squareRoot()
        var s = [Float](repeating: 0, count: tokens * hcCount)
        var G = [Float](repeating: 0, count: tokens * hcCount * sliceDim)
        for t in 0..<tokens {
            for m in 0..<hcCount {
                let base = (t * hcCount + m) * sliceDim
                var dot: Float = 0
                for c in 0..<sliceDim {
                    dot += k[base + c] * q[base + c]
                }
                let gate = dot * invRoot
                let magnitude = max(abs(gate), 1e-6).squareRoot()
                let sign: Float = gate > 0 ? 1 : (gate < 0 ? -1 : 0)
                s[t * hcCount + m] = sign * magnitude
                let gated = 1.0 / (1.0 + exp(-s[t * hcCount + m]))
                for c in 0..<sliceDim {
                    G[base + c] = gated * v[t * sliceDim + c]
                }
            }
        }
        return (s, G)
    }

    /// The PLE dilated causal depthwise conv (3.5): kernel 4, dilation 3,
    /// FP32 state of the last 9 rows of `N`.
    ///
    ///   C[t][c] = Σ_j w[c][j] · N[t − 3·(3 − j)][c]     (zero before start)
    ///   pleOut[t][c] = G[t][c] + silu(C[t][c])
    ///
    /// `w` is the channel-major `[channels * 4]` conv weight (taps
    /// contiguous); `state` is the incoming `[9 * channels]` FP32 state.
    /// Returns the FP32 conv output `C [T * channels]`, the residual delta
    /// `pleOut [T * channels]` (the caller adds it to `H` in FP32) and the
    /// outgoing state.
    public static func convAdd(n: [Float],
                               g: [Float],
                               w: [Float],
                               state: [Float],
                               tokens: Int,
                               channels: Int) -> (C: [Float],
                                                  pleOut: [Float],
                                                  state: [Float]) {
        precondition(n.count == tokens * channels)
        precondition(g.count == tokens * channels)
        precondition(w.count == channels * 4)
        precondition(state.count == 9 * channels)
        var C = [Float](repeating: 0, count: tokens * channels)
        var pleOut = [Float](repeating: 0, count: tokens * channels)
        var window = state
        for t in 0..<tokens {
            for c in 0..<channels {
                // window[r] = N[t − 9 + r][c]; taps: r = 0, 3, 6 and cur.
                let cur = n[t * channels + c]
                var acc: Float = 0
                for j in 0..<4 {
                    let lag = 3 * (3 - j)          // 9, 6, 3, 0
                    let value = lag == 0 ? cur : window[(9 - lag) * channels + c]
                    acc += w[c * 4 + j] * value
                }
                C[t * channels + c] = acc
                let s = acc / (1.0 + exp(-acc))
                pleOut[t * channels + c] = g[t * channels + c] + s
            }
            for c in 0..<channels {
                // Shift the per-channel window: drop the oldest, append cur.
                for r in 0..<8 {
                    window[r * channels + c] = window[(r + 1) * channels + c]
                }
                window[8 * channels + c] = n[t * channels + c]
            }
        }
        return (C, pleOut, window)
    }

    /// `silu(x) = x · sigmoid(x)` in FP32.
    public static func silu(_ x: Float) -> Float {
        x / (1.0 + exp(-x))
    }
}