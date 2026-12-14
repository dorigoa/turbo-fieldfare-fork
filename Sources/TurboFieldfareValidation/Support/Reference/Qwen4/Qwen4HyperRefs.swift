import Foundation
import Accelerate

/// FP32 CPU references for the Qwen4 hyper-connection kernels (plan S13).
///
/// Deliberately reaches the same answers through a different operation
/// sequence than the Metal kernels: `vDSP_svesq` / `vDSP_dotpr` for the
/// reductions and scalar `squareRoot` + division, while the kernels use
/// per-thread `fma` chains, `simd_sum` tree reductions and `rsqrt`.
/// Inputs and outputs are plain `[Float]`; the callers round to FP16 where
/// the kernel contract says a buffer is FP16.
///
/// Shapes follow 3.5 ("Gated Residual") and D5 (`H` stays FP32 between
/// kernels): `H` is `[T][hcCount * sliceDim]`, every other inter-kernel
/// activation is FP16 in the kernels and FP32 here.
public enum Qwen4HyperRef {

    /// Embedding tile: replicate each FP16 embedding row into the FP32
    /// stream, `H[t][m * sliceDim + c] = e[t][c]`.
    public static func tile(embedding: [Float],
                            sliceDim: Int,
                            hcCount: Int) -> [Float] {
        precondition(embedding.count % sliceDim == 0)
        let tokens = embedding.count / sliceDim
        var h = [Float](repeating: 0, count: tokens * hcCount * sliceDim)
        for t in 0..<tokens {
            for m in 0..<hcCount {
                for c in 0..<sliceDim {
                    h[(t * hcCount + m) * sliceDim + c] = embedding[t * sliceDim + c]
                }
            }
        }
        return h
    }

    /// RMSNormG (3.5): per slice of `sliceDim`, RMSNorm over the mean of the
    /// slice, then the full-width weight `[hcCount * sliceDim]`.
    public static func rmsNormG(h: [Float],
                                weight: [Float],
                                sliceDim: Int,
                                hcCount: Int,
                                eps: Float) -> [Float] {
        precondition(h.count % (sliceDim * hcCount) == 0)
        precondition(weight.count == sliceDim * hcCount)
        let tokens = h.count / (sliceDim * hcCount)
        var y = [Float](repeating: 0, count: h.count)
        for t in 0..<tokens {
            for m in 0..<hcCount {
                let base = (t * hcCount + m) * sliceDim
                // The weight spans one token: index it within the slice,
                // not with the token offset.
                let wBase = m * sliceDim
                var sumSq: Float = 0
                h.withUnsafeBufferPointer { p in
                    vDSP_svesq(p.baseAddress! + base, 1, &sumSq, vDSP_Length(sliceDim))
                }
                let inv = 1.0 / (sumSq / Float(sliceDim) + eps).squareRoot()
                for c in 0..<sliceDim {
                    y[base + c] = h[base + c] * inv * weight[wBase + c]
                }
            }
        }
        return y
    }

    /// Gated Residual activations from `d` (3.5):
    /// `a[c] = silu(d[c] / hcCount)` and, when `d` carries the inject rows
    /// (`d.count == lowRank + hcCount`), `inj[m] = 2 * sigmoid(d[lowRank + m] / hcCount)`.
    /// The final mixer passes `lowRank` rows and gets an empty `inj`.
    public static func act(d: [Float],
                           lowRank: Int,
                           hcCount: Int) -> (a: [Float], inj: [Float]) {
        precondition(d.count == lowRank || d.count == lowRank + hcCount)
        let invCount = 1.0 / Float(hcCount)
        var a = [Float](repeating: 0, count: lowRank)
        for c in 0..<lowRank {
            let v = d[c] * invCount
            a[c] = v / (1.0 + exp(-v))
        }
        var inj = [Float]()
        if d.count == lowRank + hcCount {
            inj.reserveCapacity(hcCount)
            for m in 0..<hcCount {
                let v = d[lowRank + m] * invCount
                inj.append(2.0 / (1.0 + exp(-v)))
            }
        }
        return (a, inj)
    }

    /// Slice average of the sigmoid-gated slices (3.5): `g` is the raw W_up
    /// output; the sigmoid is applied here.
    /// `x[t][c] = (1/hcCount) * sum_m sigmoid(g[t][m*sliceDim + c]) * n[t][m*sliceDim + c]`.
    public static func mix(g: [Float],
                           n: [Float],
                           sliceDim: Int,
                           hcCount: Int) -> [Float] {
        precondition(g.count == n.count)
        precondition(g.count % (sliceDim * hcCount) == 0)
        let tokens = g.count / (sliceDim * hcCount)
        let invCount = 1.0 / Float(hcCount)
        var x = [Float](repeating: 0, count: tokens * sliceDim)
        for t in 0..<tokens {
            for c in 0..<sliceDim {
                var acc: Float = 0
                for m in 0..<hcCount {
                    let idx = (t * hcCount + m) * sliceDim + c
                    let gv: Float = 1.0 / (1.0 + exp(-g[idx]))
                    acc += gv * n[idx]
                }
                x[t * sliceDim + c] = acc * invCount
            }
        }
        return x
    }

    /// Inject, in FP32 (D5): `H[t][m*sliceDim + c] += inj[t][m] * y[t][c]`.
    public static func inject(h: [Float],
                              inj: [Float],
                              y: [Float],
                              sliceDim: Int,
                              hcCount: Int) -> [Float] {
        precondition(h.count % (sliceDim * hcCount) == 0)
        let tokens = h.count / (sliceDim * hcCount)
        precondition(inj.count == tokens * hcCount)
        precondition(y.count == tokens * sliceDim)
        var out = h
        for t in 0..<tokens {
            for m in 0..<hcCount {
                let scale = inj[t * hcCount + m]
                for c in 0..<sliceDim {
                    out[(t * hcCount + m) * sliceDim + c] +=
                        scale * y[t * sliceDim + c]
                }
            }
        }
        return out
    }

    /// `y = W * x` for dense FP32 rows (already dequantized), one
    /// `vDSP_dotpr` per row.
    public static func matvec(rows: [[Float]], x: [Float]) -> [Float] {
        var y = [Float](repeating: 0, count: rows.count)
        for r in 0..<rows.count {
            precondition(rows[r].count == x.count)
            var dot: Float = 0
            rows[r].withUnsafeBufferPointer { pw in
                x.withUnsafeBufferPointer { px in
                    vDSP_dotpr(pw.baseAddress!, 1, px.baseAddress!, 1,
                               &dot, vDSP_Length(x.count))
                }
            }
            y[r] = dot
        }
        return y
    }

    /// One token through the full Gated Residual (3.5) with dense FP32
    /// weights: `n = RMSNormG(H)`, `d = W_down * n`, activations,
    /// `g = W_up * a`, `x = mix(g, n)`. `wDown` has `lowRank + hcCount`
    /// rows; the final mixer passes `lowRank` rows (`produceInject: false`)
    /// and gets an empty inject.
    public static func gatedResidual(h: [Float],
                                     normWeight: [Float],
                                     eps: Float,
                                     wDown: [[Float]],
                                     wUp: [[Float]],
                                     sliceDim: Int,
                                     hcCount: Int,
                                     lowRank: Int,
                                     produceInject: Bool) -> (x: [Float], inj: [Float]) {
        precondition(h.count == sliceDim * hcCount, "one token at a time")
        let n = rmsNormG(h: h, weight: normWeight, sliceDim: sliceDim,
                         hcCount: hcCount, eps: eps)
        let d = matvec(rows: wDown, x: n)
        let (a, allInj) = act(d: d, lowRank: lowRank, hcCount: hcCount)
        let inj = produceInject ? allInj : []
        let g = matvec(rows: wUp, x: a)
        let x = mix(g: g, n: n, sliceDim: sliceDim, hcCount: hcCount)
        return (x, inj)
    }
}