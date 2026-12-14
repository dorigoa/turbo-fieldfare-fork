import Foundation

/// CPU references for the Qwen4 QSA indexer kernels (plan S17, 3.5
/// "Layer di attention con QSA" → "Indexer QSA").
///
/// Same contract as the other Qwen4 references: plain `[Float]` in and out,
/// the callers round to FP16 where the kernel contract says a buffer is
/// FP16. The selection order is the total order the GPU kernels use:
/// score descending, ties broken by the lowest block index (the S17 card
/// "pareggi: indice più basso"), so `selectTopBlocks` is the exact
/// reference for `qwen4_indexer_select` + `qwen4_indexer_merge`.
public enum Qwen4IndexerRef {

    /// 3.2 / C4: the QSA indexer geometry.
    public static let heads = 4
    public static let headDim = 128
    public static let compressRatio = 4
    public static let budget = 2048
    /// The budget in blocks: `indexerBudget / compressRatio`.
    public static let topK = budget / compressRatio   // 512

    /// Total number of complete blocks visible at position `p`:
    /// `nc = (p + 1) / 4` (integer division, 3.5).
    public static func blockCount(position p: Int) -> Int {
        (p + 1) / compressRatio
    }

    /// The dense rule (3.5): with `nc ≤ 512` complete blocks the attention
    /// is dense causal, `S = {0 .. p}`, and the indexer selection does not
    /// run at all.
    public static func isDense(position p: Int) -> Bool {
        blockCount(position: p) <= topK
    }

    /// One indexer score (3.5):
    /// `score_n = Σ_h relu(q_idx_h · kb_n) / sqrt(128)`.
    ///
    /// `q` is `[heads * headDim]` (the FP32 `q_idx` row, FP16-rounded by
    /// the caller where the kernel reads FP16), `kb` one `[headDim]` block
    /// key. Evaluated in `Double`; the GPU kernel accumulates in FP32.
    public static func score(q: [Float], kb: [Float]) -> Double {
        precondition(q.count == heads * headDim)
        precondition(kb.count == headDim)
        var total: Double = 0
        for h in 0..<heads {
            var dot: Double = 0
            let qBase = h * headDim
            for i in 0..<headDim {
                dot += Double(q[qBase + i]) * Double(kb[i])
            }
            total += max(dot, 0)
        }
        return total / Double(headDim).squareRoot()
    }

    /// The exact top-`topK` selection (S17 card step 1): the `topK` blocks
    /// with the highest score, ties broken by the lowest index.
    ///
    /// `scores` has one entry per block (`nc ≥ topK` required; the dense
    /// rule covers `nc ≤ topK`). Returns the block indices ordered by the
    /// total order (score descending, index ascending), which is exactly
    /// what the GPU merge writes to `blockIds`.
    public static func selectTopBlocks(scores: [Float]) -> [Int32] {
        precondition(scores.count >= topK)
        let order = (0..<scores.count).sorted { a, b in
            if scores[a] != scores[b] { return scores[a] > scores[b] }
            return a < b
        }
        return order.prefix(topK).map { Int32($0) }
    }

    /// The selected position set `S` (3.5): the tokens of the selected
    /// blocks plus the incomplete tail `{4·nc .. p}`. Only meaningful for
    /// the sparse case (`nc > topK`); the dense case is `{0 .. p}`.
    public static func selectedPositions(position p: Int,
                                         blocks: [Int32]) -> [Int] {
        let nc = blockCount(position: p)
        var set = Set<Int>()
        for b in blocks {
            let n = Int(b)
            precondition(n >= 0 && n < nc)
            for j in 0..<compressRatio {
                set.insert(n * compressRatio + j)
            }
        }
        // The tail {4·nc .. p}: empty when p ≡ 3 (mod 4) (4·nc = p + 1).
        if nc * compressRatio <= p {
            for t in (nc * compressRatio)...p {
                set.insert(t)
            }
        }
        return set.sorted()
    }

    /// The raw-key queue state of one indexer across `prepare` calls
    /// (S17 card step 2): the FP32 `[compressRatio][headDim]` queue the
    /// kernel carries from one call to the next, plus the next block index
    /// it will write.
    public struct PrepareState {
        /// The queue, oldest slot first; `[0]` is the oldest raw key.
        public var queue: [[Float]]
        /// The block index the next completed block gets.
        public var nextBlock: Int

        /// A state at the start of a sequence: an empty queue and block 0.
        public init() {
            queue = Array(repeating: [Float](repeating: 0, count: headDim),
                          count: compressRatio)
            nextBlock = 0
        }

        /// The queue after the raw key `kraw` of position `p` entered it:
        /// the slot the kernel writes is `p mod 4`, so the queue read at a
        /// block boundary (`p ≡ 3 mod 4`) holds the four keys of that block
        /// in order, oldest first.
        mutating func push(_ kraw: [Float], at p: Int) {
            precondition(kraw.count == headDim)
            queue[p % compressRatio] = kraw
        }

        /// The block key of the block completed at position `p`
        /// (`p ≡ 3 mod 4`): FP32 mean of the four queued raw keys,
        /// `k_layernorm` RMSNorm (plain stored weight, `normWeightsShifted`
        /// per S1), precise RoPE64 at position `4n` (S15 reference).
        /// The caller rounds the result to FP16 where the kernel writes it.
        func blockKey(at p: Int, kWeight: [Float], invFreq: [Float]) -> [Float] {
            precondition(p % compressRatio == compressRatio - 1)
            precondition(kWeight.count == headDim)
            var mean = [Float](repeating: 0, count: headDim)
            for j in 0..<compressRatio {
                for i in 0..<headDim {
                    mean[i] += queue[j][i] / Float(compressRatio)
                }
            }
            var acc: Double = 0
            for i in 0..<headDim {
                let v = Double(mean[i])
                acc += v * v
            }
            let inv = Float(1.0 / (acc / Double(headDim) + 1e-6).squareRoot())
            var normed = [Float](repeating: 0, count: headDim)
            for i in 0..<headDim {
                normed[i] = mean[i] * inv * kWeight[i]
            }
            let n = (p - (compressRatio - 1)) / compressRatio
            return Qwen4RopeRef.rotateRow(x: normed,
                                          position: n * compressRatio,
                                          invFreq: invFreq)
        }
    }

    /// The `prepare` step of one token range (S17 card step 2), the CPU
    /// twin of `qwen4_indexer_prepare`.
    ///
    /// `u` is `[tokens][heads * headDim + headDim]` FP16-rounded by the
    /// caller (the FP16 input buffer): `u[0:512]` are the four query heads,
    /// `u[512:640]` the raw key. `positions` one position per token
    /// (absolute, `p0 + t`). `qWeight` / `kWeight` the FP32 `[headDim]`
    /// RMSNorm weights (plain stored weights). Writes, in order:
    ///
    ///   q_idx[t] = RoPE64(RMSNorm(u[t][0:512]; qWeight), positions[t])
    ///              in FP32, `[tokens][heads * headDim]`;
    ///   at every `p ≡ 3 (mod 4)` the block key of block `(p − 3) / 4`,
    ///              FP32 (the kernel rounds to FP16), at
    ///              `state.nextBlock`, which advances by one.
    ///
    /// `state` is updated in place and carries to the next call, exactly
    /// like the kernel's queue buffer.
    public static func prepare(u: [Float],
                               positions: [Int],
                               qWeight: [Float],
                               kWeight: [Float],
                               invFreq: [Float],
                               state: inout PrepareState)
        -> (qIdx: [Float], blockKeys: [Float]) {
        let rowDim = heads * headDim + headDim     // 640
        let tokens = u.count / rowDim
        precondition(u.count % rowDim == 0)
        precondition(positions.count == tokens)
        precondition(qWeight.count == headDim)
        var qIdx = [Float](repeating: 0, count: tokens * heads * headDim)
        var blockKeys: [Float] = []
        for t in 0..<tokens {
            let p = positions[t]
            let base = t * rowDim
            // The four query heads: RMSNorm then precise RoPE64 at p.
            for h in 0..<heads {
                var row = [Float](repeating: 0, count: headDim)
                for i in 0..<headDim {
                    row[i] = u[base + h * headDim + i]
                }
                var acc: Double = 0
                for i in 0..<headDim {
                    let v = Double(row[i])
                    acc += v * v
                }
                let inv = Float(1.0 / (acc / Double(headDim) + 1e-6).squareRoot())
                for i in 0..<headDim {
                    row[i] = row[i] * inv * qWeight[i]
                }
                let rotated = Qwen4RopeRef.rotateRow(x: row, position: p,
                                                     invFreq: invFreq)
                for i in 0..<headDim {
                    qIdx[t * heads * headDim + h * headDim + i] = rotated[i]
                }
            }
            // The raw key enters the queue; a completed block writes its key.
            var kraw = [Float](repeating: 0, count: headDim)
            for i in 0..<headDim {
                kraw[i] = u[base + heads * headDim + i]
            }
            state.push(kraw, at: p)
            if p % compressRatio == compressRatio - 1 {
                let key = state.blockKey(at: p, kWeight: kWeight,
                                         invFreq: invFreq)
                blockKeys.append(contentsOf: key)
                state.nextBlock += 1
            }
        }
        return (qIdx, blockKeys)
    }
}