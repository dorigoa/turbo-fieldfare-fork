import Testing
import Foundation
@testable import TurboFieldfare

/// S16 step 1: the n-gram row hash (3.5 "Hash n-gram") against the p0
/// golden rows of `layer1_ple.json` (contract C7/C8: rows and indices are
/// integers and must be **identical**) and against independent vectors
/// computed from the 3.5 recipe (the plan's own `ngram_consts.py`
/// reconstruction: splitmix64 multipliers, sixteen primes after 9,999,999).
///
/// The embedded edge-case vectors come from a Python implementation of the
/// 3.5 pseudocode run over `scratch/S16-verify-ple.py` (throwaway oracle,
/// same recipe as `docs/plans/qwen4-migration/tools/ngram_consts.py`).
@Suite struct Qwen4NgramHasherTests {

    // MARK: - Fixture loading

    private struct FixtureFailure: Error {}

    private static func fixtureJSON(_ relative: String) throws -> Any {
        let url = Qwen4TestResources.fixtures
            .appendingPathComponent(relative)
        let data = try Data(contentsOf: url)
        return try JSONSerialization.jsonObject(with: data)
    }

    /// The token IDs of a named prompt of `model/prompts.json`.
    private static func promptIDs(_ name: String) throws -> [Int] {
        guard let list = try fixtureJSON("model/prompts.json") as? [[String: Any]],
              let prompt = list.first(where: { $0["name"] as? String == name }),
              let ids = prompt["ids"] as? [Int]
        else {
            Issue.record("prompts.json: no prompt \(name) with integer ids")
            throw FixtureFailure()
        }
        return ids
    }

    /// The golden rows `[T][16]` of `model/layer1_ple.json`.
    private static func goldenPLERows() throws -> [[Int]] {
        guard let dict = try fixtureJSON("model/layer1_ple.json") as? [String: Any],
              let rows = dict["rows"] as? [[Int]]
        else {
            Issue.record("layer1_ple.json: missing integer rows")
            throw FixtureFailure()
        }
        return rows
    }

    // MARK: - Constants (3.5, verified at first access)

    @Test func constantsMatchThePlan35() {
        // Accessing `multipliers`/`primes` runs the verification against
        // the pinned 3.5 values (a disagreement traps); here we also check
        // the recomputation itself and the independent Python tool's
        // values.
        #expect(Qwen4NgramHasher.multipliers
                == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071])
        #expect(Qwen4NgramHasher.primes
                == [10_000_019, 10_000_079, 10_000_103, 10_000_121,
                    10_000_139, 10_000_141, 10_000_169, 10_000_189,
                    10_000_223, 10_000_229, 10_000_247, 10_000_253,
                    10_000_261, 10_000_271, 10_000_303, 10_000_339])
        #expect(Qwen4NgramHasher.recomputedMultipliers()
                == Qwen4NgramHasher.multipliers)
        #expect(Qwen4NgramHasher.recomputedPrimes() == Qwen4NgramHasher.primes)
        #expect(Qwen4NgramHasher.eosToken == 248_044)
        #expect(Qwen4NgramHasher.headCount == 16)
    }

    @Test func splitmix64MatchesTheRecipe() {
        // Independent vectors: the Python recipe (the plan's own
        // `ngram_consts.py` logic) run on the three seeds the multipliers
        // use, plus splitmix64(0) = 0xE220A8397B1DCDAF.
        let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
        let seeds: [UInt64] = [
            1234 &+ gamma &* 1,
            1234 &+ gamma &* 2,
            1234 &+ gamma &* 3,
        ]
        #expect(seeds == [0x9E37_79B9_7F4A_80E7,
                          0x3C6E_F372_FE94_FCFC,
                          0xDAA6_6D2C_7DDF_7911])
        #expect(Qwen4NgramHasher.splitmix64(seeds[0]) == 0x97C7_A136_4DF0_6524)
        #expect(Qwen4NgramHasher.splitmix64(seeds[1]) == 0x33BE_FAE4_9BC0_25DA)
        #expect(Qwen4NgramHasher.splitmix64(seeds[2]) == 0x4E62_41F2_52D0_A033)
        #expect(Qwen4NgramHasher.splitmix64(0) == 0xE220_A839_7B1D_CDAF)
    }

    // MARK: - p0 golden rows (identical, C8)

    @Test func p0RowsAreIdenticalToTheGolden() throws {
        let ids = try Self.promptIDs("p0")
        let golden = try Self.goldenPLERows()
        #expect(ids.count == golden.count, "p0 length vs golden rows")

        var hasher = Qwen4NgramHasher()
        for (t, id) in ids.enumerated() {
            let rows = hasher.rows(for: id)
            #expect(rows == golden[t], "token t=\(t) id=\(id)")
            hasher.advance(with: id)
        }
    }

    // MARK: - Edge cases

    /// Independent 3.5-recipe vectors: fresh history `[eos, eos]`.
    private static let freshRowsFor248319 = [
        1_464_083, 7_662_168, 55_574, 568_411, 696_385, 4_637_518,
        2_276_537, 4_834_653, 5_499_842, 691_518, 993_881, 9_337_208,
        1_686_682, 9_093_536, 9_500_903, 5_494_836,
    ]
    private static let freshRowsFor0 = [
        2_302_223, 5_210_671, 8_928_836, 6_925_060, 7_241_955, 8_161_161,
        2_926_551, 9_926_659, 3_908_907, 4_586_862, 6_036_378, 6_324_737,
        1_001_969, 6_605_249, 6_049_404, 5_859_265,
    ]
    private static let freshRowsForEOS = [
        1_179_884, 8_354_413, 7_190_740, 55_241, 2_551_794, 7_868_267,
        4_783_548, 1_135_206, 7_338_318, 4_071_581, 8_970_553, 8_836_446,
        6_542_459, 3_132_790, 4_840_611, 9_638_230,
    ]

    @Test func sequenceStartUsesTheEOSHistory() {
        var hasher = Qwen4NgramHasher()
        #expect(hasher.rows(for: 0) == Self.freshRowsFor0)
        #expect(hasher.rows(for: Qwen4NgramHasher.eosToken) == Self.freshRowsForEOS)
        #expect(hasher.rows(for: 248_319) == Self.freshRowsFor248319)
    }

    @Test func eosAsT1ForcesT2ToEOS() {
        // History (t1 = eos, t2 = 5): the 3.5 rule forces t2 = eos, so the
        // rows equal those of a fresh-then-eos history, and of the fresh
        // history itself for the largest token.
        var withPast = Qwen4NgramHasher()
        withPast.advance(with: 5)
        withPast.advance(with: Qwen4NgramHasher.eosToken)
        var eosOnly = Qwen4NgramHasher()
        eosOnly.advance(with: Qwen4NgramHasher.eosToken)

        for token in [7, 0, 248_319, Qwen4NgramHasher.eosToken] {
            #expect(withPast.rows(for: token) == eosOnly.rows(for: token),
                    "token \(token): t1 == eos must force t2 == eos")
        }
        #expect(withPast.rows(for: 248_319) == Self.freshRowsFor248319)

        // ... and the rule really matters: with t1 = 9, t2 = 5 the rows
        // differ (the oracle confirms token 7 diverges).
        var other = Qwen4NgramHasher()
        other.advance(with: 9)
        other.advance(with: 5)
        #expect(other.rows(for: 7) != withPast.rows(for: 7))
    }

    @Test func tokenRangeUpTo248319StaysInBounds() {
        // The full control-inclusive token range: rows are integers below
        // P_h, and the history update never perturbs the bounds.
        var hasher = Qwen4NgramHasher()
        let tokens = [0, 1, 248_043, 248_044, 248_045, 248_318, 248_319]
        for token in tokens {
            let rows = hasher.rows(for: token)
            #expect(rows.count == Qwen4NgramHasher.headCount)
            for (h, r) in rows.enumerated() {
                #expect(r >= 0 && UInt64(r) < Qwen4NgramHasher.primes[h],
                        "head \(h) row \(r) out of bounds for token \(token)")
            }
            hasher.advance(with: token)
        }
    }
}