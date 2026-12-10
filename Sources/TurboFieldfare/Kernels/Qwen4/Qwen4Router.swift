import Foundation
import Metal

/// Swift wrapper for the Qwen4 MoE router kernels in `qwen4_norms.metal`
/// (plan S14, math from 3.5 "Blocco MoE"):
///
///   gemv    logit = W_gate * x with W_gate BF16 [m][n] and FP32
///           accumulation; the FP32 result feeds the router top-K without
///           the FP16 narrowing the Qwen3.6 router does
///   topK    top-8 selection and renormalized weights over the FP32 logits
///
/// The Qwen3.6 router (`QwenRouter`) reads FP16 logits and lives in
/// `Kernels/Qwen/`; Qwen4 logits are FP32 (BF16 weights, FP32 accumulation),
/// so these are new `qwen4_` kernels, not calls into the old wrapper (2.3).
///
/// `tokens` is the token count T: 1 is decode, T > 1 is prefill.
final class Qwen4Router {

    private let psoGemv: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoGemv = try context.pipeline("qwen4_gemv_bf16_f32")
    }

    /// BF16 matrix-vector product with an FP32 result: `w` row-major
    /// [m][n] BF16, `x` [tokens][n] FP16, `y` [tokens][m] FP32. One
    /// threadgroup of 256 threads per (row, token).
    func encodeGemvBf16F32(commandBuffer: MTLCommandBuffer,
                           w: MTLBuffer, wOffset: Int = 0,
                           x: MTLBuffer, xOffset: Int = 0,
                           y: MTLBuffer, yOffset: Int = 0,
                           m: Int,
                           n: Int,
                           tokens: Int) {
        guard tokens > 0, m > 0, n > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoGemv)
        enc.setBuffer(w, offset: wOffset, index: 0)
        enc.setBuffer(x, offset: xOffset, index: 1)
        enc.setBuffer(y, offset: yOffset, index: 2)
        var mVar = UInt32(m)
        var nVar = UInt32(n)
        enc.setBytes(&mVar, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&nVar, length: MemoryLayout<UInt32>.size, index: 4)
        let threadsPerGroup = min(Int(psoGemv.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(MTLSize(width: m, height: tokens, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threadsPerGroup,
                                                                height: 1, depth: 1))
        enc.endEncoding()
    }
}