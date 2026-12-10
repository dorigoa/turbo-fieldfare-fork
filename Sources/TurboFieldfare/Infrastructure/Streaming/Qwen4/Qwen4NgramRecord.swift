import Foundation

/// One 72 B Qwen4 n-gram record and its dequantization (plan D8, C5, S16).
///
/// Record layout (D8): `[64 B weight U32 | 2 scale BF16 | 2 bias BF16]` —
/// the 128 4-bit values of the row, packed as 16 little-endian U32 words:
/// value `j` is nibble `j mod 8` of word `j / 8`, low nibble first; the
/// two groups `j / 64` carry one BF16 scale and one BF16 bias each.
/// Affine 4-bit (3.5 "Formule"): `x_j = q_j · scale[j / 64] + bias[j / 64]`,
/// evaluated in FP32 (D8: the runtime dequantizes in FP32 and writes the
/// shared FP16 buffer).
///
/// The packed weight bytes are the same layout `Quantization.Int4AffineRow`
/// uses (low nibble = even index), so `Quantization.dequantizeInt4Affine`
/// is the CPU reference for this decode (C8: relative ≤ 1e-6).
enum Qwen4NgramRecord {

    /// Bytes of one record (D8, C5 `recordBytes`).
    static let recordBytes = 72

    /// Weight payload: 64 B = 16 U32 words = 128 nibbles.
    static let weightBytes = 64

    /// Values per record (C5 `rowDim`).
    static let rowDim = 128

    /// BF16 scale + bias per group of 64 values (2 groups per record).
    static let groupsPerRecord = 2

    /// Dequantize one record into `rowDim` FP32 values.
    ///
    /// Throws `.wrongRecordLength` unless the record is exactly
    /// `recordBytes` bytes.
    static func decode(_ record: [UInt8]) throws -> [Float] {
        guard record.count == recordBytes else {
            throw Error.wrongRecordLength(record.count)
        }
        var out = [Float](repeating: 0, count: rowDim)
        out.withUnsafeMutableBufferPointer { values in
            record.withUnsafeBufferPointer { raw in
                decode(record: UnsafeRawBufferPointer(raw), into: values)
            }
        }
        return out
    }

    /// Dequantize `count` consecutive records at `base` (stride
    /// `recordBytes`) into `out` (stride `rowDim`, FP32). Preconditions:
    /// the caller guarantees the byte and value ranges.
    static func decode(records base: UnsafeRawBufferPointer,
                       count: Int,
                       into out: UnsafeMutableBufferPointer<Float>) {
        precondition(base.count >= count * recordBytes,
                     "n-gram record buffer shorter than \(count) records")
        precondition(out.count >= count * rowDim,
                     "n-gram output buffer shorter than \(count * rowDim) values")
        for r in 0..<count {
            let rec = base.baseAddress!.advanced(by: r * recordBytes)
            let scale0 = Quantization.bf16ToFloat(
                loadU16(rec, weightBytes))
            let scale1 = Quantization.bf16ToFloat(
                loadU16(rec, weightBytes + 2))
            let bias0 = Quantization.bf16ToFloat(
                loadU16(rec, weightBytes + 4))
            let bias1 = Quantization.bf16ToFloat(
                loadU16(rec, weightBytes + 6))
            let dst = out.baseAddress!.advanced(by: r * rowDim)
            for j in 0..<rowDim {
                let word = loadU32(rec, (j / 8) * 4)
                let nibble = (word >> UInt32(4 * (j % 8))) & 0xF
                let group = j / 64
                let scale = group == 0 ? scale0 : scale1
                let bias = group == 0 ? bias0 : bias1
                dst[j] = Float(nibble) * scale + bias
            }
        }
    }

    /// One record from a raw buffer into 128 FP32 values.
    static func decode(record: UnsafeRawBufferPointer,
                       into out: UnsafeMutableBufferPointer<Float>) {
        precondition(record.count >= recordBytes,
                     "n-gram record buffer shorter than \(recordBytes) bytes")
        precondition(out.count >= rowDim,
                     "n-gram output buffer shorter than \(rowDim) values")
        decode(records: record, count: 1, into: out)
    }

    /// Little-endian UInt16 at `offset` of a record buffer.
    private static func loadU16(_ base: UnsafeRawPointer, _ offset: Int) -> UInt16 {
        base.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
    }

    /// Little-endian UInt32 at `offset` of a record buffer. Apple silicon
    /// is little-endian; `loadUnaligned` keeps the packed-word reads safe
    /// at any offset.
    private static func loadU32(_ base: UnsafeRawPointer, _ offset: Int) -> UInt32 {
        base.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
    }

    enum Error: Swift.Error, Equatable {
        case wrongRecordLength(Int)
    }
}