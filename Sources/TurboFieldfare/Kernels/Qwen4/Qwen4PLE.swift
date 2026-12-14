import Foundation
import Metal

/// Swift wrapper for the Qwen4 PLE block kernels in `qwen4_ple.metal`
/// (plan S16, 3.5 "PLE (solo layer 1)").
///
/// The PLE block of layer 1 turns the n-gram embedding `e` and the FP32
/// hyper-connection stream `H` into the residual `ple_out`:
///
///   k = RMSNormG(W_key · e; norm_key)     `encodeRmsnormF16` on the GEMV
///   q = RMSNormG(H; norm_query)           `encodeQueryNorm` (S13 kernel)
///   s, G = gate(k, q, v)                  `encodeGate`
///   N = RMSNormG(G; norm_conv)            `encodeRmsnormF16`
///   C = dilated conv(N), H += G + silu(C) `encodeConvAdd`
///
/// Inter-kernel activations are FP16; the `H` stream and the PLE conv
/// state (`[9][channels]` FP32, zero at the sequence start) are FP32 (D5).
/// `tokens` is the token count T: 1 is decode, T > 1 prefill; the conv
/// state carries the window across calls.
///
/// `q = RMSNormG(H; norm_query)` reuses S13: `qwen4_hc_norm` already takes
/// the FP32 stream, the BF16 weight, the slice geometry and eps as
/// parameters, so `encodeQueryNorm` delegates to `Qwen4HyperConnection`
/// instead of adding a kernel (2.3 "riuso dei kernel").
final class Qwen4PLE {

    private let psoRmsnormF16: MTLComputePipelineState
    private let psoGate: MTLComputePipelineState
    private let psoConvAdd: MTLComputePipelineState
    private let hyper: Qwen4HyperConnection

    init(context: MetalContext) throws {
        self.psoRmsnormF16 = try context.pipeline("qwen4_ple_rmsnorm_f16")
        self.psoGate = try context.pipeline("qwen4_ple_gate")
        self.psoConvAdd = try context.pipeline("qwen4_ple_conv_add")
        self.hyper = try Qwen4HyperConnection(context: context)
    }

    /// RMSNormG over an FP16 input: `x` is `[tokens][hcCount * sliceDim]`
    /// FP16 (k from the key GEMV, N from the gate), `weight` the BF16
    /// `[hcCount * sliceDim]` norm weight, `out` FP16 with the same layout.
    func encodeRmsnormF16(commandBuffer: MTLCommandBuffer,
                          x: MTLBuffer, xOffset: Int = 0,
                          weight: MTLBuffer, weightOffset: Int = 0,
                          out: MTLBuffer, outOffset: Int = 0,
                          sliceDim: UInt32,
                          hcCount: Int,
                          tokens: Int,
                          eps: Float) {
        guard tokens > 0, hcCount > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoRmsnormF16)
        enc.setBuffer(x,      offset: xOffset,      index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(out,    offset: outOffset,    index: 2)
        var sd = sliceDim
        var hc = UInt32(hcCount)
        var epsVar = eps
        enc.setBytes(&sd,     length: MemoryLayout<UInt32>.size,  index: 3)
        enc.setBytes(&hc,     length: MemoryLayout<UInt32>.size,  index: 4)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,   index: 5)
        // One token per threadgroup, 256 threads (the S13 hc_norm shape).
        let threadsPerGroup = min(Int(psoRmsnormF16.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(MTLSize(width: tokens, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threadsPerGroup,
                                                                height: 1, depth: 1))
        enc.endEncoding()
    }

    /// `q = RMSNormG(H; norm_query)` on the FP32 hyper-connection stream:
    /// delegates to the S13 `qwen4_hc_norm` kernel through
    /// `Qwen4HyperConnection.encodeNorm` (the signature fits: FP32 `H`,
    /// BF16 weight, FP16 output, slice geometry and eps as parameters).
    func encodeQueryNorm(commandBuffer: MTLCommandBuffer,
                         H: MTLBuffer, HOffset: Int = 0,
                         weight: MTLBuffer, weightOffset: Int = 0,
                         out: MTLBuffer, outOffset: Int = 0,
                         sliceDim: UInt32,
                         hcCount: Int,
                         tokens: Int,
                         eps: Float) {
        hyper.encodeNorm(commandBuffer: commandBuffer,
                         H: H, HOffset: HOffset,
                         weight: weight, weightOffset: weightOffset,
                         out: out, outOffset: outOffset,
                         sliceDim: sliceDim, hcCount: hcCount,
                         tokens: tokens, eps: eps)
    }

    /// The PLE gate: `k`, `q` are `[tokens][hcCount * sliceDim]` FP16,
    /// `v` is `[tokens][sliceDim]` FP16; writes the FP32 scores
    /// `s [tokens][hcCount]` and the FP16 gated `G [tokens][hcCount *
    /// sliceDim]`, with `G[t][m * sliceDim + c] = sigmoid(s[t][m]) ·
    /// v[t][c]`. `hcCount` must be ≤ 4 (the PLE block).
    func encodeGate(commandBuffer: MTLCommandBuffer,
                    k: MTLBuffer, kOffset: Int = 0,
                    q: MTLBuffer, qOffset: Int = 0,
                    v: MTLBuffer, vOffset: Int = 0,
                    s: MTLBuffer, sOffset: Int = 0,
                    G: MTLBuffer, GOffset: Int = 0,
                    sliceDim: UInt32,
                    hcCount: Int,
                    tokens: Int) {
        guard tokens > 0, hcCount > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoGate)
        enc.setBuffer(k, offset: kOffset, index: 0)
        enc.setBuffer(q, offset: qOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(s, offset: sOffset, index: 3)
        enc.setBuffer(G, offset: GOffset, index: 4)
        var sd = sliceDim
        var hc = UInt32(hcCount)
        enc.setBytes(&sd, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&hc, length: MemoryLayout<UInt32>.size, index: 6)
        // One token per threadgroup, 256 threads.
        let threadsPerGroup = min(Int(psoGate.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(MTLSize(width: tokens, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threadsPerGroup,
                                                                height: 1, depth: 1))
        enc.endEncoding()
    }

    /// The PLE dilated causal depthwise conv (kernel 4, dilation 3) and
    /// residual: `N`, `G` are `[tokens][channels]` FP16; `w` the BF16
    /// `[channels * 4]` conv weights (channel-major, taps contiguous);
    /// `H` the FP32 `[tokens][channels]` stream, updated in place with
    /// `G + silu(C)`; `C` the FP32 `[tokens][channels]` conv output;
    /// `state` the FP32 `[9 * channels]` conv state, in place (zero at the
    /// sequence start, carried across calls). One thread per channel; the
    /// token loop carries the window in registers.
    func encodeConvAdd(commandBuffer: MTLCommandBuffer,
                       N: MTLBuffer, NOffset: Int = 0,
                       G: MTLBuffer, GOffset: Int = 0,
                       w: MTLBuffer, wOffset: Int = 0,
                       H: MTLBuffer, HOffset: Int = 0,
                       C: MTLBuffer, COffset: Int = 0,
                       state: MTLBuffer, stateOffset: Int = 0,
                       channels: UInt32,
                       tokens: Int) {
        guard tokens > 0, channels > 0 else { return }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoConvAdd)
        enc.setBuffer(N,     offset: NOffset,     index: 0)
        enc.setBuffer(G,     offset: GOffset,     index: 1)
        enc.setBuffer(w,     offset: wOffset,     index: 2)
        enc.setBuffer(H,     offset: HOffset,     index: 3)
        enc.setBuffer(C,     offset: COffset,     index: 4)
        enc.setBuffer(state, offset: stateOffset, index: 5)
        var ch = channels
        var tk = UInt32(tokens)
        enc.setBytes(&ch, length: MemoryLayout<UInt32>.size, index: 6)
        enc.setBytes(&tk, length: MemoryLayout<UInt32>.size, index: 7)
        // One thread per channel: ceil(channels / 256) threadgroups.
        let groups = (Int(channels) + 255) / 256
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256,
                                                                height: 1, depth: 1))
        enc.endEncoding()
    }
}