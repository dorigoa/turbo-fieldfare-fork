import Testing
import Foundation
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// S17 step 1: the CPU reference `Qwen4IndexerRef` on its own — block keys
/// with the raw-key queue, scores, the exact top-512 with the tie rule
/// (ties: lowest index), the dense rule (`nc ≤ 512`) and the position set
/// `S`. No GPU here; the kernel tests compare against this reference.
@Suite struct Qwen4IndexerRefTests {

    // MARK: - Block count and the dense rule

    @Test func blockCountAndDenseRule() {
        #expect(Qwen4IndexerRef.blockCount(position: 0) == 0)
        #expect(Qwen4IndexerRef.blockCount(position: 2) == 0)
        #expect(Qwen4IndexerRef.blockCount(position: 3) == 1)
        #expect(Qwen4IndexerRef.blockCount(position: 2047) == 512)
        #expect(Qwen4IndexerRef.blockCount(position: 2048) == 512)
        #expect(Qwen4IndexerRef.blockCount(position: 2050) == 512)
        #expect(Qwen4IndexerRef.blockCount(position: 2051) == 513)
        #expect(Qwen4IndexerRef.blockCount(position: 262_143) == 65_536)

        // The card's dense boundaries: p + 1 = 2048, 2051, 2052.
        #expect(Qwen4IndexerRef.isDense(position: 2047))   // p+1 = 2048, nc = 512
        #expect(Qwen4IndexerRef.isDense(position: 2050))   // p+1 = 2051, nc = 512
        #expect(!Qwen4IndexerRef.isDense(position: 2051))  // p+1 = 2052, nc = 513
        // One block per four positions, dense exactly up to nc = 512.
        for p in [0, 1, 3, 100, 2043, 2046] {
            #expect(Qwen4IndexerRef.isDense(position: p))
        }
    }

    // MARK: - Scores

    @Test func scoreMatchesFormula() {
        var rng = SeedTree(17).key("indexer-score")
        let q = (0..<512).map { _ in rng.uniform(-2.0, 2.0) }
        let kb = (0..<128).map { _ in rng.uniform(-2.0, 2.0) }
        // Re-reads 3.5 by hand for one head layout: Σ_h relu(q_h · kb)/sqrt(128).
        var expect: Double = 0
        for h in 0..<4 {
            var dot: Double = 0
            for i in 0..<128 {
                dot += Double(q[h * 128 + i]) * Double(kb[i])
            }
            expect += max(dot, 0)
        }
        expect /= sqrt(128.0)
        #expect(abs(Qwen4IndexerRef.score(q: q, kb: kb) - expect) < 1e-9)

        // An all-zero query scores exactly 0 (the relu tie source C8 warns
        // about): every head dot is 0.
        let zero = [Float](repeating: 0, count: 512)
        #expect(Qwen4IndexerRef.score(q: zero, kb: kb) == 0)
        // Sanity: the random query scores > 0.
        #expect(Qwen4IndexerRef.score(q: q, kb: kb) > 0)
    }

    // MARK: - Exact top-512 with the tie rule

    @Test func topBlocksOrdersByScoreThenIndex() {
        var rng = SeedTree(17).key("indexer-topk")
        let nc = 2000
        let scores = (0..<nc).map { _ in rng.uniform(-1.0, 5.0) }
        let top = Qwen4IndexerRef.selectTopBlocks(scores: scores)
        #expect(top.count == 512)
        // Sorted by the total order: score descending, index ascending.
        for j in 0..<511 {
            let a = Int(top[j]), b = Int(top[j + 1])
            #expect(scores[a] > scores[b] || (scores[a] == scores[b] && a < b))
        }
        // Every excluded block is not better than the 512th under the order.
        let last = Int(top[511])
        let chosen = Set(top.map { Int($0) })
        for n in 0..<nc where !chosen.contains(n) {
            #expect(scores[n] < scores[last]
                    || (scores[n] == scores[last] && n > last))
        }
    }

    @Test func topBlocksTiesPreferLowestIndex() {
        // All scores equal (the relu-zero case): the 512 lowest indices.
        let flat = [Float](repeating: 0, count: 600)
        let flatTop = Qwen4IndexerRef.selectTopBlocks(scores: flat)
        #expect(flatTop == (0..<512).map { Int32($0) })

        // A tie group straddling the boundary: 511 strict leaders, then 900
        // zeros. The 512th and 513th tie at 0: the lowest index wins, so
        // index 511 is in and 512 is out.
        var rng = SeedTree(17).key("indexer-tie-boundary")
        var scores = (0..<511).map { _ in rng.uniform(1.0, 2.0) }
        scores += [Float](repeating: 0, count: 900)
        let topSet = Set(Qwen4IndexerRef.selectTopBlocks(scores: scores).map { Int($0) })
        #expect(topSet.count == 512)
        #expect(topSet.contains(511))
        #expect(!topSet.contains(512))
    }

    // MARK: - The selected position set

    @Test func selectedPositionsUnionAndTail() {
        // p = 2051: nc = 513, the tail is {2052 .. 2051} = ∅ ... pick a
        // position with a non-empty tail: p = 2054 → nc = 513, tail {2052..2054}.
        let p = 2054
        var rng = SeedTree(17).key("indexer-positions")
        let scores = (0..<513).map { _ in rng.uniform(0, 1) }
        let top = Qwen4IndexerRef.selectTopBlocks(scores: scores)
        let positions = Qwen4IndexerRef.selectedPositions(position: p,
                                                          blocks: top)
        // 512 blocks × 4 + 3 tail tokens, all within {0 .. p}, no duplicates.
        #expect(positions.count == 512 * 4 + 3)
        #expect(Set(positions).count == positions.count)
        #expect(positions.allSatisfy { $0 >= 0 && $0 <= p })
        // The tail positions are exactly {4·nc .. p}.
        for t in (513 * 4)...p {
            #expect(positions.contains(t))
        }
    }

    // MARK: - Prepare: queue, block keys, q_idx

    /// One FP32 RMSNorm + RoPE row, re-derived here for the check.
    private static func normRope(_ row: [Float], p: Int,
                                 w: [Float], invFreq: [Float]) -> [Float] {
        var acc: Double = 0
        for i in 0..<128 {
            let v = Double(row[i])
            acc += v * v
        }
        let inv = Float(1.0 / (acc / 128.0 + 1e-6).squareRoot())
        var normed = [Float](repeating: 0, count: 128)
        for i in 0..<128 {
            normed[i] = row[i] * inv * w[i]
        }
        return Qwen4RopeRef.rotateRow(x: normed, position: p, invFreq: invFreq)
    }

    @Test func prepareQueueCarriesAcrossCalls() {
        let invFreq = Qwen4RopeRef.invFreq()
        // Independent streams: the weights and the u values must not share
        // an RNG, or the replay below would drift.
        var qRng = SeedTree(17).key("indexer-qw")
        var kRng = SeedTree(17).key("indexer-kw")
        let qWeight = (0..<128).map { _ in qRng.uniform(0.8, 1.2) }
        let kWeight = (0..<128).map { _ in kRng.uniform(0.8, 1.2) }
        var rng = SeedTree(17).key("indexer-prepare")

        // 10 tokens in calls of 3 + 4 + 3, positions 0..9: the queue and
        // the block counter must carry across the calls.
        var state = Qwen4IndexerRef.PrepareState()
        var allQ: [Float] = []
        var allKeys: [Float] = []
        let chunks = [(0, 3), (3, 4), (7, 3)]
        for (start, count) in chunks {
            let u = (0..<count * 640).map { _ in rng.uniform(-2.0, 2.0) }
            let positions = Array(start..<start + count)
            let out = Qwen4IndexerRef.prepare(u: u, positions: positions,
                                              qWeight: qWeight,
                                              kWeight: kWeight,
                                              invFreq: invFreq,
                                              state: &state)
            allQ.append(contentsOf: out.qIdx)
            allKeys.append(contentsOf: out.blockKeys)
        }
        #expect(state.nextBlock == 2)          // blocks 0 and 1 completed
        #expect(allQ.count == 10 * 512)
        #expect(allKeys.count == 2 * 128)

        // Replay the same RNG stream to recover the u values, then check
        // the block keys against the formula: block n averages the raw
        // keys of positions 4n..4n+3.
        var rngReplay = SeedTree(17).key("indexer-prepare")
        var uAll: [Float] = []
        for (_, count) in chunks {
            uAll.append(contentsOf:
                (0..<count * 640).map { _ in rngReplay.uniform(-2.0, 2.0) })
        }
        for n in 0..<2 {
            var mean = [Float](repeating: 0, count: 128)
            for j in 0..<4 {
                for i in 0..<128 {
                    mean[i] += uAll[(n * 4 + j) * 640 + 512 + i] / 4.0
                }
            }
            let key = Self.normRope(mean, p: n * 4, w: kWeight, invFreq: invFreq)
            let got = Array(allKeys[(n * 128)..<((n + 1) * 128)])
            for i in 0..<128 {
                #expect(abs(got[i] - key[i]) < 1e-6,
                        "block \(n) dim \(i): \(got[i]) vs \(key[i])")
            }
        }
        // q_idx rows: RMSNorm + RoPE at the token position.
        for t in 0..<10 {
            for h in 0..<4 {
                var row = [Float](repeating: 0, count: 128)
                for i in 0..<128 {
                    row[i] = uAll[t * 640 + h * 128 + i]
                }
                let key = Self.normRope(row, p: t, w: qWeight, invFreq: invFreq)
                for i in 0..<128 {
                    let got = allQ[t * 512 + h * 128 + i]
                    #expect(abs(got - key[i]) < 1e-6)
                }
            }
        }
    }
}