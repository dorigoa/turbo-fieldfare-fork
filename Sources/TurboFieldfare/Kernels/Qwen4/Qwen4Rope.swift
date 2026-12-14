import Foundation
import Metal

/// Swift wrapper for the Qwen4 precise RoPE kernels in `qwen4_rope.metal`
/// (plan S15).
///
///   RoPE64 over the first 64 dimensions (pairs `(i, i + 32)`, i in 0..31)
///   of FP16 rows, precise to position 2^20 - 1 (3.5 "RoPE precisa"): the
///   angle is the FP32 product `Float(position) * inv_freq[i]` and the
///   sine/cosine are the `precise::` MSL functions. The inverse-frequency
///   table is computed on the CPU in FP32 like Hugging Face and passed in
///   as a buffer; positions arrive one `UInt32` per token, so the QSA
///   block keys (S17) pass `4n` in the same buffer.
///
/// Qwen3.6 uses `mx.fast.rope`-class fast math there (see the S9 report);
/// the Qwen4 angle and precision contract differs, so this is a new kernel,
/// not a reused wrapper (2.3).
final class Qwen4Rope {

    /// Rotated pairs per row: the first 64 dimensions, `(i, i + 32)`.
    static let pairs = 32

    private let psoPrecise: MTLComputePipelineState
    private let psoCossinF32: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoPrecise = try context.pipeline("qwen4_rope_precise")
        self.psoCossinF32 = try context.pipeline("qwen4_rope_cossin_f32")
    }

    /// Precise RoPE64 in place: `x` holds `rows` tokens x `numHeads` heads x
    /// `headDim` FP16 values (`[rows][numHeads * headDim]`); `positions` is
    /// a `UInt32` buffer with one position per token; `invFreq` is the FP32
    /// `[32]` Hugging Face table. Dimensions 64 onwards are untouched.
    func encodePrecise(commandBuffer: MTLCommandBuffer,
                       x: MTLBuffer, xOffset: Int = 0,
                       positions: MTLBuffer, positionsOffset: Int = 0,
                       invFreq: MTLBuffer, invFreqOffset: Int = 0,
                       headDim: UInt32,
                       numHeads: Int,
                       rows: Int) {
        guard rows > 0, numHeads > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoPrecise)
        enc.setBuffer(x,         offset: xOffset,          index: 0)
        enc.setBuffer(positions, offset: positionsOffset,  index: 1)
        enc.setBuffer(invFreq,   offset: invFreqOffset,    index: 2)
        var hd = headDim
        var nh = UInt32(numHeads)
        enc.setBytes(&hd, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&nh, length: MemoryLayout<UInt32>.size, index: 4)
        // One thread per (token, head, pair): tokens * numHeads * 32.
        let threads = rows * numHeads * Self.pairs
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256,
                                                           height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Test-only (S15): the kernel's sine/cosine helper on its own. Writes
    /// the FP32 sine and cosine of every (token, frequency index): `sin` and
    /// `cos` are `[rows * 32]` FP32 buffers, `positions` a `UInt32 [rows]`
    /// buffer, `invFreq` the FP32 `[32]` table.
    func encodeCossinF32(commandBuffer: MTLCommandBuffer,
                         positions: MTLBuffer, positionsOffset: Int = 0,
                         invFreq: MTLBuffer, invFreqOffset: Int = 0,
                         rows: Int,
                         sin outSin: MTLBuffer, sinOffset: Int = 0,
                         cos outCos: MTLBuffer, cosOffset: Int = 0) {
        guard rows > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoCossinF32)
        enc.setBuffer(positions, offset: positionsOffset, index: 0)
        enc.setBuffer(invFreq,   offset: invFreqOffset,   index: 1)
        enc.setBuffer(outSin,    offset: sinOffset,       index: 2)
        enc.setBuffer(outCos,    offset: cosOffset,       index: 3)
        enc.dispatchThreads(MTLSize(width: rows * Self.pairs, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256,
                                                           height: 1, depth: 1))
        enc.endEncoding()
    }
}