import Foundation
import Metal

/// Swift wrapper for the Qwen4 normalization kernels in `qwen4_norms.metal`
/// (plan S14).
///
///   gated per-head RMSNorm with a sigmoid gate (DeltaNet output, 3.5
///   "Layer lineare"): o normalized with the shared BF16 weight (plain `w`,
///   3.3) times sigmoid(z), the gate evaluated in FP32. Qwen3.6 uses silu
///   there (`QwenNorms.encodeGatedPerHead`); the Qwen4 signature differs in
///   the gate, so this is a new kernel, not a reused wrapper (2.3).
///
/// `o`, `z` and `out` share the `[tokens][numHeads * headDim]` layout.
/// `tokens` is the token count T: 1 is decode, T > 1 is prefill.
final class Qwen4Norms {

    private let psoGatedPerHead: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoGatedPerHead = try context.pipeline("qwen4_gated_rmsnorm_sigmoid")
    }

    /// Gated per-head RMSNorm: (o normalized with the shared BF16 weight,
    /// always plain `w`) * sigmoid(z), over `rows` tokens x `numHeads` heads.
    /// `o`, `z` and `out` share the `[rows][numHeads * headDim]` layout.
    func encodeGatedPerHead(commandBuffer: MTLCommandBuffer,
                            o: MTLBuffer, oOffset: Int = 0,
                            z: MTLBuffer, zOffset: Int = 0,
                            weight: MTLBuffer, weightOffset: Int = 0,
                            out: MTLBuffer, outOffset: Int = 0,
                            headDim: UInt32,
                            numHeads: Int,
                            rows: Int,
                            eps: Float) {
        guard rows > 0, numHeads > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoGatedPerHead)
        enc.setBuffer(o,      offset: oOffset,      index: 0)
        enc.setBuffer(z,      offset: zOffset,      index: 1)
        enc.setBuffer(weight, offset: weightOffset, index: 2)
        enc.setBuffer(out,    offset: outOffset,    index: 3)
        var hd  = headDim
        var nh  = UInt32(numHeads)
        var epsVar = eps
        enc.setBytes(&hd,     length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&nh,     length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,  index: 6)
        // One head per threadgroup, 256 threads: a multiple of the 32-lane
        // SIMD width on Apple silicon (QwenNorms.dispatch precedent).
        let threadsPerGroup = min(Int(psoGatedPerHead.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(MTLSize(width: numHeads, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threadsPerGroup,
                                                                height: 1, depth: 1))
        enc.endEncoding()
    }
}