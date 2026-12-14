import Foundation

/// CPU references for the Qwen4 precise RoPE kernel (plan S15).
///
/// Same contract as `Qwen4NormRef` (S14): plain `[Float]` in and out, the
/// callers round to FP16 where the kernel contract says a buffer is FP16.
/// The rotation is evaluated in `Double` from the FP32 angle the kernel uses
/// (3.5 "RoPE precisa": angle = `Float(p) * inv_freq[i]`, an FP32 product),
/// so the reference isolates the sine/cosine precision from the angle
/// rounding, exactly like C8 asks ("stesso angolo FP32").
public enum Qwen4RopeRef {

    /// Number of rotated pairs: the first 64 dimensions, paired `(i, i + 32)`
    /// for `i` in 0..<32 (3.5 "Layer di attention con QSA").
    public static let pairs = 32

    /// The Hugging Face inverse-frequency table, computed in `Float` like the
    /// reference implementation (3.5 "RoPE precisa"):
    /// `inv_freq[i] = 1 / powf(1e7, Float(2i) / 64)`.
    public static func invFreq() -> [Float] {
        (0..<pairs).map { i in
            1.0 / powf(1e7, Float(2 * i) / 64.0)
        }
    }

    /// Sine and cosine of the RoPE angle for one (position, frequency index):
    /// the FP32 angle `Float(position) * invFreq[index]`, then `Double`
    /// sine and cosine of that exact angle.
    public static func cossin(position: Int,
                              invFreq: [Float],
                              index: Int) -> (sin: Double, cos: Double) {
        precondition(!invFreq.isEmpty)
        precondition(index >= 0 && index < invFreq.count)
        let angle = Float(position) * invFreq[index]
        return (sin(Double(angle)), cos(Double(angle)))
    }

    /// Precise RoPE64 over one row: the pairs `(i, i + 32)`, `i` in 0..<32,
    /// rotate in `Double` from the FP32 angle; dimensions 64 onwards pass
    /// through unchanged.
    ///
    ///   out[i]      = x[i] * cos - x[i + 32] * sin
    ///   out[i + 32] = x[i] * sin + x[i + 32] * cos
    ///
    /// `x` is one row of `headDim` values (64 rotated, the rest untouched);
    /// the result has the same layout.
    public static func rotateRow(x: [Float],
                                 position: Int,
                                 invFreq: [Float]) -> [Float] {
        precondition(x.count >= 2 * pairs)
        var out = x
        for i in 0..<pairs {
            let (s, c) = cossin(position: position, invFreq: invFreq, index: i)
            let xi = Double(x[i])
            let xj = Double(x[i + pairs])
            out[i] = Float(xi * c - xj * s)
            out[i + pairs] = Float(xi * s + xj * c)
        }
        return out
    }

    /// Batched precise RoPE64: `x` is `[rows][numHeads * headDim]` (FP16 in
    /// the kernel contract, rounded by the caller), `positions` one `Int`
    /// per row (the block keys of S17 pass `4n`), every head row rotated
    /// with the same table. The result keeps the layout.
    public static func rotate(x: [Float],
                              positions: [Int],
                              invFreq: [Float],
                              headDim: Int,
                              numHeads: Int) -> [Float] {
        precondition(x.count % (numHeads * headDim) == 0)
        precondition(positions.count == x.count / (numHeads * headDim))
        precondition(headDim >= 2 * pairs)
        var out = [Float](repeating: 0, count: x.count)
        for row in 0..<positions.count {
            for head in 0..<numHeads {
                let base = row * numHeads * headDim + head * headDim
                let rotated = rotateRow(x: Array(x[base..<base + headDim]),
                                        position: positions[row],
                                        invFreq: invFreq)
                for i in 0..<headDim {
                    out[base + i] = rotated[i]
                }
            }
        }
        return out
    }
}