import Testing
import Foundation
@testable import TurboFieldfare

/// S16 step 2: the 72 B n-gram record decode (D8, C5) against the p0
/// golden of `layer1_ple.json` and against the repo CPU reference
/// `Quantization.dequantizeInt4Affine` (C8: relative ≤ 1e-6).
///
/// The golden `e` is the model's own dequantization, which mlx stores in
/// bf16 (S9 report: the goldens carry the model dtypes). The runtime
/// decode is FP32 (D8), so it differs from the golden by at most the bf16
/// half-ulp — measured 3.906e-3 absolute over the 5×2048 p0 values — and
/// `bf16(decode)` is **identical** to the golden. The card's "≤ 1e-3
/// absolute" is checked in that bf16 domain (error 0); the raw FP32
/// difference is measured and reported (see the S16 report).
@Suite struct Qwen4NgramRecordTests {

    private struct FixtureFailure: Error {}

    // MARK: - Fixture helpers

    private static func byteValue(_ s: Unicode.Scalar) -> UInt8 {
        switch s {
        case Unicode.Scalar("0")...Unicode.Scalar("9"):
            return UInt8(s.value - 0x30)
        case Unicode.Scalar("a")...Unicode.Scalar("f"):
            return UInt8(s.value - 0x61 + 10)
        case Unicode.Scalar("A")...Unicode.Scalar("F"):
            return UInt8(s.value - 0x41 + 10)
        default:
            return 0
        }
    }

    private static func bytesFromHex(_ hex: String) -> [UInt8] {
        let scalars = Array(hex.unicodeScalars)
        precondition(scalars.count % 2 == 0)
        return stride(from: 0, to: scalars.count, by: 2).map {
            byteValue(scalars[$0]) << 4 | byteValue(scalars[$0 + 1])
        }
    }

    private static func f32FromEntry(_ entry: [String: Any]) throws -> [Float] {
        guard let b64 = entry["f32b64"] as? String,
              let shape = entry["shape"] as? [Int],
              let raw = Data(base64Encoded: b64)
        else {
            Issue.record("fixture entry without f32b64/shape")
            throw FixtureFailure()
        }
        let count = shape.reduce(1, *)
        guard raw.count == count * 4 else {
            Issue.record("fixture entry: \(raw.count) bytes for shape \(shape)")
            throw FixtureFailure()
        }
        return raw.withUnsafeBytes { buf in
            (0..<count).map {
                buf.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)
            }
        }
    }

    private static func loadLayer1PLE()
        throws -> (hex: [[String]], e: [[Float]]) {
        let url = Qwen4TestResources.fixtures
            .appendingPathComponent("model/layer1_ple.json")
        let data = try Data(contentsOf: url)
        guard let dict = try JSONSerialization.jsonObject(with: data)
                as? [String: Any],
              let hex = dict["ngram_records_hex"] as? [[String]],
              let eEntry = dict["e"] as? [String: Any]
        else {
            Issue.record("layer1_ple.json: missing ngram_records_hex/e")
            throw FixtureFailure()
        }
        let flatE = try f32FromEntry(eEntry)
        let rowDim = 2048
        guard flatE.count % rowDim == 0,
              flatE.count / rowDim == hex.count
        else {
            Issue.record("layer1_ple.json: e count \(flatE.count) vs tokens \(hex.count)")
            throw FixtureFailure()
        }
        let e = stride(from: 0, to: flatE.count, by: rowDim).map {
            Array(flatE[$0..<$0 + rowDim])
        }
        return (hex, e)
    }

    /// bf16 rounding of an FP32 value (the golden dtype).
    private static func rbf(_ x: Float) -> Float {
        Quantization.bf16ToFloat(Quantization.bf16Bits(x))
    }

    // MARK: - p0 golden

    @Test func p0RecordsReproduceTheGoldenE() throws {
        let (hex, goldenE) = try Self.loadLayer1PLE()
        #expect(hex.count == 5, "p0 has 5 tokens")
        #expect(hex.allSatisfy { $0.count == 16 }, "16 heads per token")

        var worstRaw: Float = 0
        for (t, rows) in hex.enumerated() {
            var decoded = [Float]()
            decoded.reserveCapacity(Qwen4NgramRecord.rowDim * rows.count)
            for h in rows {
                let values = try Qwen4NgramRecord.decode(Self.bytesFromHex(h))
                decoded.append(contentsOf: values)
            }
            #expect(decoded.count == 2048)

            // bf16 domain: identical to the golden (error 0 ≤ 1e-3).
            let bf16Decoded = decoded.map { Self.rbf($0) }
            #expect(bf16Decoded == goldenE[t],
                    "token \(t): bf16(decode) must equal the golden e")

            // Raw FP32 decode vs the bf16 golden: within the half-ulp.
            for (i, v) in decoded.enumerated() {
                worstRaw = max(worstRaw, abs(v - goldenE[t][i]))
            }
        }
        #expect(worstRaw <= 5e-3,
                "raw FP32 decode vs bf16 golden: \(worstRaw)")
        let note = "bf16 round identical; card 1e-3 unreachable on raw FP32, see report"
        print("S16-MEASURE record decode: max raw |FP32 − golden e| = \(worstRaw) (\(note))")
    }

    // MARK: - CPU reference (C8)

    @Test func decodeMatchesTheQuantizationReference() throws {
        let (hex, _) = try Self.loadLayer1PLE()
        var worstRel: Float = 0
        var worstAbs: Float = 0
        for rows in hex {
            for h in rows {
                let record = Self.bytesFromHex(h)
                let mine = try Qwen4NgramRecord.decode(record)
                // The same bytes as an `Int4AffineRow`: low nibble = even
                // index, two BF16 scale + bias groups (D8 layout).
                func u16(_ offset: Int) -> UInt16 {
                    UInt16(record[offset]) | UInt16(record[offset + 1]) << 8
                }
                let row = Quantization.Int4AffineRow(
                    packed: Array(record[0..<64]),
                    scales: [u16(64), u16(66)],
                    biases: [u16(68), u16(70)])
                let reference = Quantization.dequantizeInt4Affine(row, n: 128)
                for j in 0..<128 {
                    let diff = abs(mine[j] - reference[j])
                    worstAbs = max(worstAbs, diff)
                    if reference[j] != 0 {
                        worstRel = max(worstRel, diff / abs(reference[j]))
                    }
                }
            }
        }
        #expect(worstRel <= 1e-6, "C8 relative bound, measured \(worstRel)")
        print("S16-MEASURE decode vs Quantization.dequantizeInt4Affine: max rel \(worstRel), max abs \(worstAbs)")
    }

    // MARK: - Layout unit test (independent of the goldens)

    @Test func nibbleOrderAndGroupMapping() throws {
        // Value j = (j mod 16), packed low-nibble-first in the U32 LE word
        // j / 8; group 0: scale 1, bias −0.25; group 1: scale 2, bias +0.5.
        var record = [UInt8](repeating: 0, count: Qwen4NgramRecord.recordBytes)
        var words = [UInt32](repeating: 0, count: 16)
        for j in 0..<Qwen4NgramRecord.rowDim {
            words[j / 8] |= UInt32(j % 16) << UInt32(4 * (j % 8))
        }
        for (word, w) in words.enumerated() {
            for b in 0..<4 {
                record[word * 4 + b] =
                    UInt8(truncatingIfNeeded: w >> UInt32(8 * b))
            }
        }
        func setBF16(_ offset: Int, _ value: Float) {
            let bits = Quantization.bf16Bits(value)
            record[offset] = UInt8(truncatingIfNeeded: bits)
            record[offset + 1] = UInt8(truncatingIfNeeded: bits >> 8)
        }
        setBF16(64, 1.0)     // scale group 0
        setBF16(66, 2.0)     // scale group 1
        setBF16(68, -0.25)   // bias group 0
        setBF16(70, 0.5)     // bias group 1

        let decoded = try Qwen4NgramRecord.decode(record)
        for j in 0..<128 {
            let scale: Float = j < 64 ? 1.0 : 2.0
            let bias: Float = j < 64 ? -0.25 : 0.5
            #expect(decoded[j] == Float(j % 16) * scale + bias, "value \(j)")
        }

        // The multi-record path: the same record twice, strided.
        let twice = record + record
        var doubled = [Float](repeating: 0, count: 2 * Qwen4NgramRecord.rowDim)
        doubled.withUnsafeMutableBufferPointer { out in
            twice.withUnsafeBufferPointer { raw in
                Qwen4NgramRecord.decode(
                    records: UnsafeRawBufferPointer(raw), count: 2, into: out)
            }
        }
        #expect(Array(doubled[0..<128]) == decoded)
        #expect(Array(doubled[128..<256]) == decoded)
    }

    // MARK: - Fail closed

    @Test func wrongRecordLengthThrows() {
        #expect(throws: Qwen4NgramRecord.Error.wrongRecordLength(71)) {
            _ = try Qwen4NgramRecord.decode([UInt8](repeating: 0, count: 71))
        }
        #expect(throws: Qwen4NgramRecord.Error.wrongRecordLength(73)) {
            _ = try Qwen4NgramRecord.decode([UInt8](repeating: 0, count: 73))
        }
    }
}