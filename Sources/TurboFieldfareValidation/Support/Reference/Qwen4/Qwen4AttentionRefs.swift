import Foundation

/// CPU references for the Qwen4 sparse attention kernel (plan S18, 3.5
/// "Layer di attention con QSA").
///
/// Same contract as the other Qwen4 references: plain `[Float]` in and out,
/// FP16-rounded by the callers where the kernel contract says a buffer is
/// FP16. The dot products are evaluated in `Double` so the GPU's FP32
/// accumulation can be compared against it within the C8 tolerances; the
/// positions a query attends are the set `Qwen4IndexerRef.selectedPositions`
/// describes — the indexer's selection is S17's reference, not re-implemented
/// here.
public enum Qwen4AttentionRef {

    /// The attention geometry (3.2 / C4), fixed for Qwen4: 16 query heads of
    /// 256 dims over 2 KV heads (GQA ratio 8), score scale 1/16.
    public static let queryHeads = 16
    public static let kvHeads = 2
    public static let headDim = 256
    /// GQA ratio: query head `h` reads KV head `h / qPerKV`.
    public static let qPerKV = queryHeads / kvHeads   // 8
    /// The score scale (3.5): 1/sqrt(headDim) = 1/16.
    public static let scale: Float = 1.0 / 16.0

    /// One query's attention over an explicit position set (S18 card step
    /// 1): the CPU twin of `qwen4_attention_sparse`.
    ///
    /// `q` is `[queryHeads * headDim]` (one query token, after norm and
    /// RoPE, FP16-rounded by the caller); `k`/`v` are the layer cache laid
    /// out `[position][kvHeads * headDim]` (the D6 `[posizione][2][256]`
    /// buffers flattened, indexed by ABSOLUTE position, so they hold
    /// `cachePositions` rows); `positions` the set S this query attends
    /// (any order, no duplicates required).
    ///
    /// Per head: `s_p = (q_h · k_p) · scale`, FP32 softmax over S (max
    /// subtraction, sum, division), `out_h = Σ_p softmax_p · v_p`. Returns
    /// `[queryHeads * headDim]` in FP32; the kernel rounds once to FP16.
    public static func attention(q: [Float],
                                 k: [Float],
                                 v: [Float],
                                 positions: [Int],
                                 cachePositions: Int,
                                 scale: Float = Qwen4AttentionRef.scale) -> [Float] {
        precondition(q.count == queryHeads * headDim)
        precondition(k.count == cachePositions * kvHeads * headDim)
        precondition(v.count == k.count)
        precondition(positions.allSatisfy { $0 >= 0 && $0 < cachePositions })
        var out = [Float](repeating: 0, count: queryHeads * headDim)
        var scores = [Double](repeating: 0, count: positions.count)
        for h in 0..<queryHeads {
            let kvh = h / qPerKV
            let qBase = h * headDim
            // Scores over the selected positions.
            for (i, p) in positions.enumerated() {
                precondition(p >= 0)
                let kBase = p * kvHeads * headDim + kvh * headDim
                var dot: Double = 0
                for d in 0..<headDim {
                    dot += Double(q[qBase + d]) * Double(k[kBase + d])
                }
                scores[i] = dot * Double(scale)
            }
            // FP32 softmax over S (the reference's Double scores mirror the
            // kernel's FP32 accumulation).
            let m = scores.max() ?? 0
            var weights = [Double](repeating: 0, count: positions.count)
            var sum: Double = 0
            for i in 0..<positions.count {
                let w = exp(scores[i] - m)
                weights[i] = w
                sum += w
            }
            // Weighted value sum.
            let oBase = h * headDim
            for (i, p) in positions.enumerated() {
                let w = weights[i] / sum
                let vBase = p * kvHeads * headDim + kvh * headDim
                for d in 0..<headDim {
                    out[oBase + d] += Float(w) * v[vBase + d]
                }
            }
        }
        return out
    }

    /// The position set of one query for the kernel contract (S18 card
    /// step 2): the dense flag selects `{0 .. p}` (dense causal, `nc ≤ 512`;
    /// the merge's `blockIds` then hold every block `0 .. nc−1`, which the
    /// kernel reads); otherwise the indexer's 512 blocks plus the
    /// incomplete tail `{4·nc .. p}` (`Qwen4IndexerRef.selectedPositions`).
    public static func attendedPositions(p: Int, dense: Bool, blocks: [Int32]) -> [Int] {
        if dense {
            return Array(0...p)
        }
        return Qwen4IndexerRef.selectedPositions(position: p, blocks: blocks)
    }
}