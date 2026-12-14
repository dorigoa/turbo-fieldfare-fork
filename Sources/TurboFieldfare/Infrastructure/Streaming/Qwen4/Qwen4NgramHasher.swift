import Foundation

/// Qwen4 n-gram row hash (plan 3.5 "Hash n-gram", D8, C5).
///
/// For every token the runtime picks 16 table rows (one per head): `t0` is
/// the current token, `t1`/`t2` the previous two tokens of the sequence —
/// the history starts as `[eos, eos]` and `t2` is forced to `eos` whenever
/// `t1 == eos`:
///
///   b = (t0 · m0) XOR (t1 · m1)     heads 0..7:  r_h = b mod P_h
///   c = b XOR (t2 · m2)             heads 8..15: r_h = c mod P_h
///
/// Unsigned 64-bit arithmetic throughout; the products stay below 2^63
/// (tokens < 2^18, multipliers < 2^45). The multipliers and the head sizes
/// are *recomputed* from the splitmix64 recipe and the sixteen primes after
/// 9,999,999, and checked against the pinned 3.5 constants the first time
/// they are used: a disagreement traps, so a wrong constant fails closed
/// instead of reading the wrong rows (the same contract `ngram/layout.json`
/// records, C5).
struct Qwen4NgramHasher {

    /// End-of-sequence token: seeds the history and forces `t2` (3.5, C5
    /// `eosToken`).
    static let eosToken = 248_044

    /// Number of head tables, `h = 0..15` (C4 `ngramHeads`, D8).
    static let headCount = 16

    // MARK: - Constants: recomputed and verified (3.5)

    /// The 3.5 multipliers `m0`, `m1`, `m2`, verified against the
    /// recomputation at first access.
    static let multipliers: [UInt64] = verified(
        recomputedMultipliers(),
        pinned: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        what: "n-gram multipliers")

    /// The head sizes `P_h` (h = 0..15): the sixteen primes after 9,999,999,
    /// `P_0` the first one. Verified against the recomputation at first
    /// access. Row `r` of head `h` lives at offset `r · 72` in
    /// `ngram/head_HH.bin` (D8), so `P_h` is also the row count of each
    /// table.
    static let primes: [UInt64] = verified(
        recomputedPrimes(),
        pinned: [10_000_019, 10_000_079, 10_000_103, 10_000_121,
                 10_000_139, 10_000_141, 10_000_169, 10_000_189,
                 10_000_223, 10_000_229, 10_000_247, 10_000_253,
                 10_000_261, 10_000_271, 10_000_303, 10_000_339],
        what: "n-gram head sizes")

    // splitmix64 constants (3.5).
    private static let splitmixGamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    private static let splitmixM1: UInt64 = 0xBF58_476D_1CE4_E5B9
    private static let splitmixM2: UInt64 = 0x94D0_49BB_1331_11EB

    /// `splitmix64(v)` of 3.5: add GAMMA, then the two multiply/shift/xor
    /// rounds, all modulo 2^64 (Swift `&*`/`&+` wrap).
    static func splitmix64(_ v: UInt64) -> UInt64 {
        var z = v &+ splitmixGamma
        z = (z ^ (z >> 30)) &* splitmixM1
        z = (z ^ (z >> 27)) &* splitmixM2
        return z ^ (z >> 31)
    }

    /// `m_i = 2 · (splitmix64(1234 + GAMMA · (i + 1)) mod half) + 1` for
    /// i = 0..2, with `half = ((2^63 − 1) / 248320) / 2` (integer
    /// divisions, 3.5).
    static func recomputedMultipliers() -> [UInt64] {
        let half = ((UInt64.max >> 1) / 248_320) / 2
        return (0..<3).map { i in
            2 * (splitmix64(1234 &+ splitmixGamma &* UInt64(i + 1)) % half) &+ 1
        }
    }

    /// The sixteen primes after 9,999,999: `P_0` the first prime after
    /// 9,999,999, `P_1` the next, and so on (3.5).
    static func recomputedPrimes() -> [UInt64] {
        var primes: [UInt64] = []
        var candidate: UInt64 = 9_999_999
        for _ in 0..<headCount {
            repeat { candidate += 1 } while !isPrime(candidate)
            primes.append(candidate)
        }
        return primes
    }

    /// Trial division by 2 and the odd numbers up to `sqrt(v)`.
    static func isPrime(_ v: UInt64) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var divisor: UInt64 = 3
        while divisor * divisor <= v {
            if v % divisor == 0 { return false }
            divisor += 2
        }
        return true
    }

    /// Fails closed when the recomputation disagrees with the pinned 3.5
    /// constants: the hash would then read the wrong rows, so the runtime
    /// must not run.
    private static func verified(_ recomputed: [UInt64],
                                 pinned: [UInt64],
                                 what: String) -> [UInt64] {
        guard recomputed == pinned else {
            fatalError("Qwen4NgramHasher: recomputed \(what) \(recomputed) "
                + "disagrees with the pinned plan 3.5 constants \(pinned)")
        }
        return pinned
    }

    // MARK: - Per-sequence history

    /// `x[t−1]`: the previous token, `eosToken` before the first token.
    private var previous: Int

    /// `x[t−2]`: the token before that; used only when `previous` is not
    /// `eosToken` (3.5: `t2 = (t1 == eos) ? eos : x[t−2]`).
    private var beforePrevious: Int

    /// Sequence start: the history is `[eos, eos]` (3.5).
    init() {
        previous = Self.eosToken
        beforePrevious = Self.eosToken
    }

    /// History update after consuming `token`: `x[t−2] ← x[t−1]`,
    /// `x[t−1] ← token`.
    mutating func advance(with token: Int) {
        beforePrevious = previous
        previous = token
    }

    /// The 16 rows (heads 0..15) that `token` selects given the current
    /// history. Does not touch the history: call `advance(with:)` after
    /// consuming the token. Rows are integers below `P_h`.
    func rows(for token: Int) -> [Int] {
        precondition(token >= 0, "n-gram token \(token) is negative")
        let t0 = UInt64(token)
        let t1 = UInt64(previous)
        let t2 = previous == Self.eosToken
            ? UInt64(Self.eosToken)
            : UInt64(beforePrevious)
        let multipliers = Self.multipliers
        let primes = Self.primes
        let b = (t0 &* multipliers[0]) ^ (t1 &* multipliers[1])
        let c = b ^ (t2 &* multipliers[2])
        var rows = [Int](repeating: 0, count: Self.headCount)
        for h in 0..<(Self.headCount / 2) {
            rows[h] = Int(b % primes[h])
        }
        for h in (Self.headCount / 2)..<Self.headCount {
            rows[h] = Int(c % primes[h])
        }
        return rows
    }
}