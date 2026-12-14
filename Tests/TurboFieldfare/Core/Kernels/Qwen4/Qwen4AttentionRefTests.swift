import Testing
import Foundation
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// S18 step 1: the CPU reference `Qwen4AttentionRef` on its own — attention
/// over an explicit position set with GQA (head h reads KV head h / 8),
/// scale 1/16 and FP32 softmax. No GPU here; the kernel tests (step 3)
/// compare against this reference.
@Suite struct Qwen4AttentionRefTests {

    /// Builds one cache position: `[position][kvHeads * headDim]` flattened.
    private static func cacheRow(kv: [Float]) -> [Float] {
        precondition(kv.count == Qwen4AttentionRef.kvHeads
                     * Qwen4AttentionRef.headDim)
        return kv
    }

    @Test func singlePositionReturnsTheValueRow() {
        var rng = SeedTree(1801).key("attn-ref-single")
        let q = (0..<(16 * 256)).map { _ in rng.uniform(-1.0, 1.0) }
        let kv = (0..<512).map { _ in rng.uniform(-1.0, 1.0) }
        let cache = Self.cacheRow(kv: kv)
        // A single selected position: the softmax weight is 1, so the output
        // is exactly the value row of every head's KV head. (Position 0:
        // the cache is indexed by absolute position.)
        let out = Qwen4AttentionRef.attention(q: q, k: cache, v: cache,
                                              positions: [0], cachePositions: 1)
        #expect(out.count == 16 * 256)
        for h in 0..<16 {
            let kvh = h / Qwen4AttentionRef.qPerKV
            for d in 0..<256 {
                let expected = kv[kvh * 256 + d]
                #expect(abs(out[h * 256 + d] - expected) < 1e-6,
                        "head \(h) dim \(d): \(out[h * 256 + d]) vs \(expected)")
            }
        }
    }

    @Test func equalScoresGiveTheMeanOfTheValues() {
        var rng = SeedTree(1802).key("attn-ref-uniform")
        // q = 0 makes every score 0: the softmax is uniform over S and the
        // output is the mean of the selected value rows (per KV head).
        let q = [Float](repeating: 0, count: 16 * 256)
        // Positions 0..2: the cache is indexed by absolute position.
        let positions = [0, 1, 2]
        var cache = [Float]()
        for _ in positions {
            cache.append(contentsOf: (0..<512).map { _ in rng.uniform(-1.0, 1.0) })
        }
        let out = Qwen4AttentionRef.attention(q: q, k: cache, v: cache,
                                              positions: positions, cachePositions: positions.count)
        for h in 0..<16 {
            let kvh = h / Qwen4AttentionRef.qPerKV
            for d in 0..<256 {
                var mean: Double = 0
                for (i, _) in positions.enumerated() {
                    mean += Double(cache[i * 512 + kvh * 256 + d])
                }
                mean /= Double(positions.count)
                #expect(abs(Double(out[h * 256 + d]) - mean) < 1e-5,
                        "head \(h) dim \(d): \(out[h * 256 + d]) vs \(mean)")
            }
        }
    }

    @Test func gqaMapsHeadsToKvHeadDividedByEight() {
        var rng = SeedTree(1803).key("attn-ref-gqa")
        let q = (0..<(16 * 256)).map { _ in rng.uniform(-1.0, 1.0) }
        let positions = [0, 1, 2]
        var cache = [Float]()
        for _ in positions {
            cache.append(contentsOf: (0..<512).map { _ in rng.uniform(-1.0, 1.0) })
        }
        let out = Qwen4AttentionRef.attention(q: q, k: cache, v: cache,
                                              positions: positions, cachePositions: positions.count)
        // Perturb only KV head 1 of position 1: the eight query heads of
        // group 1 (h = 8..15) must change, group 0 (h = 0..7) must not.
        var cache2 = cache
        for d in 0..<256 {
            cache2[1 * 512 + 1 * 256 + d] += 0.5
        }
        let out2 = Qwen4AttentionRef.attention(q: q, k: cache2, v: cache2,
                                               positions: positions,
                                               cachePositions: positions.count)
        for h in 0..<16 {
            let group = h / Qwen4AttentionRef.qPerKV
            var changed = false
            for d in 0..<256 {
                if abs(out[h * 256 + d] - out2[h * 256 + d]) > 1e-7 {
                    changed = true
                }
            }
            #expect(changed == (group == 1),
                    "head \(h) (KV group \(group)) changed=\(changed)")
        }
    }

    @Test func scaleIsOneOverSixteen() {
        var rng = SeedTree(1804).key("attn-ref-scale")
        let q = (0..<(16 * 256)).map { _ in rng.uniform(-1.0, 1.0) }
        let positions = [0, 5]
        // The cache is indexed by absolute position: rows 0..5.
        var cache = [Float]()
        for _ in 0...5 {
            cache.append(contentsOf: (0..<512).map { _ in rng.uniform(-1.0, 1.0) })
        }
        // The same call with the default scale and with 1/16 written out:
        // identical, and different from an un-scaled run.
        let withDefault = Qwen4AttentionRef.attention(q: q, k: cache, v: cache,
                                                      positions: positions,
                                                      cachePositions: 6)
        let withExplicit = Qwen4AttentionRef.attention(q: q, k: cache, v: cache,
                                                       positions: positions, cachePositions: 6,
                                                       scale: 1.0 / 16.0)
        #expect(withDefault == withExplicit)
        let unscaled = Qwen4AttentionRef.attention(q: q, k: cache, v: cache,
                                                   positions: positions, cachePositions: 6,
                                                   scale: 1.0)
        #expect(withDefault != unscaled)
        #expect(Qwen4AttentionRef.scale == 1.0 / 16.0)
    }

    @Test func attendedPositionsFollowsTheDenseRule() {
        // Dense: S = {0 .. p}.
        #expect(Qwen4AttentionRef.attendedPositions(p: 100, dense: true,
                                                    blocks: []) == Array(0...100))
        // Sparse: the indexer's blocks plus the tail {4·nc .. p}.
        let blocks: [Int32] = [7, 2, 9]
        let p = 2051   // nc = 513, tail {2052...}? no: nc·4 = 2052 > p
        let sparse = Qwen4AttentionRef.attendedPositions(p: p, dense: false,
                                                         blocks: blocks)
        let expected = Qwen4IndexerRef.selectedPositions(position: p,
                                                         blocks: blocks)
        #expect(sparse == expected)
        // A tail exists when p ≡ 3 (mod 4) fails: p = 2050 → nc = 512,
        // tail {2048..2050}... nc = (2050+1)/4 = 512, 4·nc = 2048 ≤ p.
        let withTail = Qwen4AttentionRef.attendedPositions(p: 2050,
                                                           dense: false,
                                                           blocks: [0])
        #expect(withTail.contains(2048) && withTail.contains(2049)
                && withTail.contains(2050))
        #expect(withTail == [0, 1, 2, 3, 2048, 2049, 2050])
    }
}