import Foundation
import Metal

/// Swift wrapper for the Qwen4 hyper-connection kernel family (S13).
///
///   tile    e FP16 -> H FP32 (the embedding row replicated over hcCount slices)
///   norm    H FP32 -> n FP16 (RMSNormG: per-slice RMSNorm times the
///           full-width BF16 weight, 3.5)
///   act     d FP16 -> a FP16 = silu(d / hcCount) and inj FP32 =
///           2 * sigmoid(d[lowRank + m] / hcCount); the final-mixer variant
///           (pipeline function constant, C3 index 250) computes `a` only
///   mix     g FP16 (raw W_up output) and n FP16 -> x FP16, the slice
///           average of the sigmoid-gated slices
///   inject  H += inj (*) y, in FP32, in place
///
/// The W_down and W_up projections reuse `DequantInt4GEMV`: the GR shapes
/// (m = 260 or 256, n = 8192 or 256) satisfy its constraints, so no Qwen4
/// GEMV kernel exists here.
///
/// `H` is FP32 [tokens][hcCount * sliceDim] and stays FP32 between kernels
/// (D5); every other inter-kernel activation is FP16, like the rest of the
/// runtime. `tokens` is the token count T: 1 is decode, T > 1 is prefill.
final class Qwen4HyperConnection {

    private static let noInjectConstantIndex: Int = 250

    private let psoTile: MTLComputePipelineState
    private let psoNorm: MTLComputePipelineState
    private let psoAct: MTLComputePipelineState
    private let psoActNoInject: MTLComputePipelineState
    private let psoMix: MTLComputePipelineState
    private let psoInject: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoTile        = try context.pipeline("qwen4_hc_tile")
        self.psoNorm        = try context.pipeline("qwen4_hc_norm")
        self.psoAct         = try context.pipeline("qwen4_hc_act")
        self.psoActNoInject = try context.pipeline(
            "qwen4_hc_act",
            constants: [MetalFunctionConstant(index: Self.noInjectConstantIndex,
                                              value: .bool(true))])
        self.psoMix         = try context.pipeline("qwen4_hc_mix")
        self.psoInject      = try context.pipeline("qwen4_hc_inject")
    }

    /// Embedding tile: `e` [tokens][sliceDim] FP16 replicated into `H`
    /// [tokens][hcCount * sliceDim] FP32.
    func encodeTile(commandBuffer: MTLCommandBuffer,
                    e: MTLBuffer, xOffset: Int = 0,
                    H: MTLBuffer, HOffset: Int = 0,
                    sliceDim: UInt32,
                    hcCount: Int,
                    tokens: Int) {
        guard tokens > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoTile)
        enc.setBuffer(e, offset: xOffset, index: 0)
        enc.setBuffer(H, offset: HOffset, index: 1)
        var sd = sliceDim
        var hc = UInt32(hcCount)
        enc.setBytes(&sd, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&hc, length: MemoryLayout<UInt32>.size, index: 3)
        dispatch(enc: enc, pso: psoTile, width: tokens, height: 1)
        enc.endEncoding()
    }

    /// RMSNormG over the hyper-connection stream: `H` [tokens][hcCount *
    /// sliceDim] FP32 with the [hcCount * sliceDim] BF16 weight becomes `n`
    /// FP16 in the same layout.
    func encodeNorm(commandBuffer: MTLCommandBuffer,
                    H: MTLBuffer, HOffset: Int = 0,
                    weight: MTLBuffer, weightOffset: Int = 0,
                    out: MTLBuffer, outOffset: Int = 0,
                    sliceDim: UInt32,
                    hcCount: Int,
                    tokens: Int,
                    eps: Float) {
        guard tokens > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoNorm)
        enc.setBuffer(H,      offset: HOffset,      index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(out,    offset: outOffset,    index: 2)
        var sd = sliceDim
        var hc = UInt32(hcCount)
        var epsVar = eps
        enc.setBytes(&sd, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&hc, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,  index: 5)
        dispatch(enc: enc, pso: psoNorm, width: tokens, height: 1)
        enc.endEncoding()
    }

    /// Gated Residual activations from `d` [tokens][dLen] FP16
    /// (dLen = lowRank + hcCount, or lowRank for the final mixer):
    /// `a` [tokens][lowRank] FP16 and, unless `mixer`, `inj` [tokens][hcCount]
    /// FP32.
    func encodeAct(commandBuffer: MTLCommandBuffer,
                   d: MTLBuffer, dOffset: Int = 0,
                   a: MTLBuffer, aOffset: Int = 0,
                   inj: MTLBuffer? = nil, injOffset: Int = 0,
                   dLen: UInt32,
                   lowRank: UInt32,
                   hcCount: Int,
                   tokens: Int,
                   mixer: Bool) {
        guard tokens > 0 else { return }
        if !mixer { precondition(inj != nil, "the GR variant of qwen4_hc_act writes inj") }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        let pso = mixer ? psoActNoInject : psoAct
        enc.setComputePipelineState(pso)
        enc.setBuffer(d, offset: dOffset, index: 0)
        enc.setBuffer(a, offset: aOffset, index: 1)
        if !mixer, let inj {
            enc.setBuffer(inj, offset: injOffset, index: 2)
        }
        var dl = dLen
        var lr = lowRank
        var hc = UInt32(hcCount)
        enc.setBytes(&dl, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&lr, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&hc, length: MemoryLayout<UInt32>.size, index: 5)
        dispatch(enc: enc, pso: pso, width: tokens, height: 1)
        enc.endEncoding()
    }

    /// Slice average of the sigmoid-gated slices: the raw W_up output `g`
    /// [tokens][hcCount * sliceDim] FP16 and `n` FP16 in the same layout
    /// become `x` [tokens][sliceDim] FP16.
    func encodeMix(commandBuffer: MTLCommandBuffer,
                   g: MTLBuffer, gOffset: Int = 0,
                   n: MTLBuffer, nOffset: Int = 0,
                   x: MTLBuffer, xOffset: Int = 0,
                   sliceDim: UInt32,
                   hcCount: Int,
                   tokens: Int) {
        guard tokens > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoMix)
        enc.setBuffer(g, offset: gOffset, index: 0)
        enc.setBuffer(n, offset: nOffset, index: 1)
        enc.setBuffer(x, offset: xOffset, index: 2)
        var sd = sliceDim
        var hc = UInt32(hcCount)
        enc.setBytes(&sd, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&hc, length: MemoryLayout<UInt32>.size, index: 4)
        dispatch(enc: enc, pso: psoMix, width: tokens, height: 1)
        enc.endEncoding()
    }

    /// Inject: `H` [tokens][hcCount * sliceDim] FP32 += `inj` [tokens][hcCount]
    /// FP32 (*) `y` [tokens][sliceDim] FP16, broadcast over the slices.
    /// `H` is updated in place.
    func encodeInject(commandBuffer: MTLCommandBuffer,
                      H: MTLBuffer, HOffset: Int = 0,
                      inj: MTLBuffer, injOffset: Int = 0,
                      y: MTLBuffer, yOffset: Int = 0,
                      sliceDim: UInt32,
                      hcCount: Int,
                      tokens: Int) {
        guard tokens > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoInject)
        enc.setBuffer(H,   offset: HOffset,   index: 0)
        enc.setBuffer(inj, offset: injOffset, index: 1)
        enc.setBuffer(y,   offset: yOffset,   index: 2)
        var sd = sliceDim
        var hc = UInt32(hcCount)
        enc.setBytes(&sd, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&hc, length: MemoryLayout<UInt32>.size, index: 4)
        // One threadgroup per (token, slice).
        dispatch(enc: enc, pso: psoInject, width: tokens, height: hcCount)
        enc.endEncoding()
    }

    private func dispatch(enc: MTLComputeCommandEncoder,
                          pso: MTLComputePipelineState,
                          width: Int,
                          height: Int) {
        // One token (or slice) per threadgroup, 256 threads: 256 is a
        // multiple of the 32-lane SIMD width on Apple silicon.
        let threadsPerGroup = min(Int(pso.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(MTLSize(width: width, height: height, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threadsPerGroup,
                                                                height: 1, depth: 1))
    }
}