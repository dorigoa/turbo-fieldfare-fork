import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// The indexer select + merge in the shapes `Qwen4ForwardRunner` dispatches:
/// `blocksPerSlice` = 512 and the slice count the runner derives from its
/// `maxContext` (16 at 32.768, 64 at 131.072), one query for the decode and
/// a 128-row chunk for the prefill. The positions match the S25 passkey runs
/// (31.236 and 130.520 prompt tokens).
///
/// Two checks per shape:
/// - the merge is exact: the GPU `blockIds` equal, element for element, the
///   CPU top-512 of the same GPU candidates under the total order (score
///   descending, id ascending), so any change to the merge must keep the
///   selection bit-identical;
/// - the GPU time of each kernel (min of 3 runs, `gpuStartTime` /
///   `gpuEndTime`), printed as `MERGE-TIMING` lines. No threshold.
@Suite struct Qwen4IndexerMergeTimingTests {

    private struct AllocFailure: Error {}

    struct Shape: CustomTestStringConvertible, Sendable {
        let nc: Int
        let queries: Int
        let slices: Int
        var testDescription: String {
            "nc=\(nc) queries=\(queries) slices=\(slices)"
        }
    }

    static let shapes: [Shape] = [
        Shape(nc: 7_809, queries: 1, slices: 16),     // decode at ~31K
        Shape(nc: 32_630, queries: 1, slices: 64),    // decode at ~130K
        Shape(nc: 7_809, queries: 128, slices: 16),   // prefill chunk at ~31K
    ]

    @Test(arguments: shapes)
    func runnerShapeIsExactAndTimed(shape: Shape) throws {
        var rng = SeedTree(29).key("indexer-merge-\(shape.nc)-\(shape.queries)")
        let ctx = try MetalContext()
        let kernel = try Qwen4Indexer(context: ctx)
        let queries = shape.queries
        let slices = shape.slices
        #expect(slices * Qwen4Indexer.topK >= shape.nc)

        // Consecutive positions ending at the last position with `nc`
        // complete blocks, as in a prefill chunk (one position for decode).
        let lastPosition = 4 * shape.nc - 1
        let positions = (0..<queries).map {
            UInt32(lastPosition - (queries - 1 - $0))
        }
        let qIdx = (0..<queries * 512).map { _ in rng.uniform(-1.0, 1.0) }
        let blockKeys = (0..<shape.nc * 128).map { _ in
            Float16(rng.uniform(-1.0, 1.0))
        }

        let candidates = queries * slices * 512
        guard let qBuf = qIdx.withUnsafeBufferPointer({
                  ctx.device.makeBuffer(bytes: $0.baseAddress!,
                                        length: $0.count * MemoryLayout<Float>.size,
                                        options: .storageModeShared) }),
              let pBuf = positions.withUnsafeBufferPointer({
                  ctx.device.makeBuffer(bytes: $0.baseAddress!,
                                        length: $0.count * MemoryLayout<UInt32>.size,
                                        options: .storageModeShared) }),
              let kBuf = Fp16Buffer.make(ctx.device, halves: blockKeys),
              let candScore = ctx.device.makeBuffer(
                  length: candidates * MemoryLayout<Float>.size,
                  options: .storageModeShared),
              let candId = ctx.device.makeBuffer(
                  length: candidates * MemoryLayout<UInt32>.size,
                  options: .storageModeShared),
              let candCount = ctx.device.makeBuffer(
                  length: queries * slices * MemoryLayout<UInt32>.size,
                  options: .storageModeShared),
              let idsBuf = ctx.device.makeBuffer(
                  length: queries * 512 * MemoryLayout<Int32>.size,
                  options: .storageModeShared),
              let denseBuf = ctx.device.makeBuffer(
                  length: queries * MemoryLayout<UInt32>.size,
                  options: .storageModeShared)
        else {
            Issue.record("allocation failed")
            throw AllocFailure()
        }

        var selectTimes: [Double] = []
        var mergeTimes: [Double] = []
        for _ in 0..<3 {
            let cb1 = ctx.queue.makeCommandBuffer()!
            kernel.encodeSelect(commandBuffer: cb1,
                                qIdx: qBuf, blockKeys: kBuf, positions: pBuf,
                                candScore: candScore, candId: candId,
                                candCount: candCount,
                                queries: queries, numSlices: slices,
                                blocksPerSlice: Qwen4Indexer.topK)
            cb1.commit(); cb1.waitUntilCompleted()
            #expect(cb1.status == .completed)
            selectTimes.append(cb1.gpuEndTime - cb1.gpuStartTime)

            let cb2 = ctx.queue.makeCommandBuffer()!
            kernel.encodeMerge(commandBuffer: cb2,
                               candScore: candScore, candId: candId,
                               candCount: candCount, positions: pBuf,
                               blockIds: idsBuf, dense: denseBuf,
                               queries: queries, numSlices: slices)
            cb2.commit(); cb2.waitUntilCompleted()
            #expect(cb2.status == .completed)
            mergeTimes.append(cb2.gpuEndTime - cb2.gpuStartTime)
        }
        let select = selectTimes.min() ?? 0
        let merge = mergeTimes.min() ?? 0
        print("MERGE-TIMING \(shape.testDescription): "
              + "select=\(String(format: "%.3f", select * 1e3)) ms "
              + "merge=\(String(format: "%.3f", merge * 1e3)) ms "
              + "(min of 3, GPU time; all merge runs: "
              + mergeTimes.map { String(format: "%.3f", $0 * 1e3) }
                  .joined(separator: ", ") + " ms)")

        // Exactness: the CPU top-512 of the GPU candidates, element for
        // element, in the total order.
        let scores = candScore.contents().bindMemory(to: Float.self,
                                                     capacity: candidates)
        let ids = candId.contents().bindMemory(to: UInt32.self,
                                               capacity: candidates)
        let counts = candCount.contents().bindMemory(to: UInt32.self,
                                                     capacity: queries * slices)
        let gpuIds = idsBuf.contents().bindMemory(to: Int32.self,
                                                  capacity: queries * 512)
        let dense = denseBuf.contents().bindMemory(to: UInt32.self,
                                                   capacity: queries)
        var mismatchedQueries = 0
        for q in 0..<queries {
            #expect(dense[q] == 0)
            var pool: [(Float, UInt32)] = []
            for s in 0..<slices {
                let base = (q * slices + s) * 512
                for i in 0..<Int(counts[q * slices + s]) {
                    pool.append((scores[base + i], ids[base + i]))
                }
            }
            pool.sort { $0.0 > $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
            #expect(pool.count >= 512)
            var expected = pool.prefix(512).map { Int32(bitPattern: $0.1) }
            while expected.count < 512 { expected.append(-1) }
            let got = (0..<512).map { gpuIds[q * 512 + $0] }
            if got != expected { mismatchedQueries += 1 }
        }
        #expect(mismatchedQueries == 0,
                "\(mismatchedQueries) of \(queries) queries differ from the CPU merge")
    }
}
