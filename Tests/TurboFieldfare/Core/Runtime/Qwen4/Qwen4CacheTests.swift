import Testing
import Foundation
import Metal
@testable import TurboFieldfare

/// S20 step 4: `Qwen4Cache` allocation, position, truncation, raw-key queue,
/// snapshots (D6, D7) on synthetic data, plus the computed 1.048.576 figures
/// of 3.4. No installed model needed.
@Suite struct Qwen4CacheTests {

    private static func makeCache(maxContext: Int) throws -> (Qwen4Cache, MTLDevice) {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let cache = try Qwen4Cache(device: device, maxContext: maxContext)
        return (cache, device)
    }

    // MARK: - Allocation dimensions (3.4)

    @Test func allocatesThePinnedGeometryAt4096And32768() throws {
        for (maxContext, kvBytesPerLayer, blockKeyBufferBytes, kvAndBlockKeyBytes)
            in [(4_096, 4_194_304, 262_144, 86_507_520),
                (32_768, 33_554_432, 2_097_152, 692_060_160)] {
            let (cache, _) = try Self.makeCache(maxContext: maxContext)
            // Ten attention layers (3, 7, …, 39), thirty DeltaNet layers.
            #expect(cache.attentionLayers == stride(from: 3, to: 40, by: 4).map { $0 })
            #expect(cache.linearLayers.count == 30)
            #expect(cache.kBuffers.count == 10)
            #expect(cache.vBuffers.count == 10)
            #expect(cache.blockKeyBuffers.count == 10)
            for buffer in cache.kBuffers {
                #expect(buffer.length == kvBytesPerLayer)
            }
            for buffer in cache.vBuffers {
                #expect(buffer.length == kvBytesPerLayer)
            }
            for buffer in cache.blockKeyBuffers {
                #expect(buffer.length == blockKeyBufferBytes)
            }
            // Constant state (3.4): DeltaNet 60 MiB, conv ≈ 2.8 MiB,
            // PLE conv 288 KiB, raw-key queue 20 KiB.
            #expect(cache.deltaStateBuffer.length == 62_914_560)
            #expect(cache.convStateBuffer.length == 2_949_120)
            #expect(cache.pleConvStateBuffer.length == 294_912)
            #expect(cache.rawKeyQueueBuffer.length == 20_480)
            // Per-token figures (3.4): 20.480 B KV + 640 B block keys.
            #expect(cache.kvBytesPerToken == 20_480)
            #expect(cache.blockKeyBytesPerToken == 640)
            #expect(cache.kvAndBlockKeyBytes == kvAndBlockKeyBytes)
            // Snapshot ≈ 63 MiB (D7).
            #expect(cache.snapshotBytes == 66_179_072)
        }
    }

    /// 3.4: at 1.048.576 positions the KV plus block keys are 21.120 B per
    /// token (20,63 GiB) and each attention layer's K and V buffer is 1 GiB,
    /// under `maxBufferLength`. Computed, never allocated.
    @Test func computedSizeAtOneMillionMatchesThePlan() throws {
        let totals = try Qwen4Cache.computedByteTotals(maxContext: 1_048_576)
        #expect(totals.kvBytesPerToken == 20_480)
        #expect(totals.blockKeyBytesPerToken == 640)
        #expect(totals.kvAndBlockKeyBytes == 1_048_576 * 21_120)
        #expect(totals.kvAndBlockKeyBytes == 22_145_925_120)
        #expect(totals.kvBytesPerLayer == 1_073_741_824)
        #expect(totals.blockKeyBufferBytes == 67_108_864)
        #expect(totals.deltaStateBytes == 62_914_560)
        #expect(totals.convStateBytes == 2_949_120)
        #expect(totals.pleConvStateBytes == 294_912)
        #expect(totals.rawKeyQueueBytes == 20_480)
        #expect(totals.snapshotBytes == 66_179_072)
        #expect(totals.totalBufferBytes == 22_212_104_192)
    }

    // MARK: - Position and truncation (D6)

    @Test func truncateFollowsTheStatePosition() throws {
        let (cache, _) = try Self.makeCache(maxContext: 64)
        cache.advance(by: 10)
        #expect(cache.position == 10)
        #expect(cache.statePosition == 10)
        #expect(throws: Qwen4CacheError.truncationTargetOutOfRange(target: 12, position: 10)) {
            try cache.truncate(to: 12)
        }
        // A target that is not the state position would strand the DeltaNet
        // state ahead of the KV tail.
        #expect(throws: Qwen4CacheError.deltaStateCannotRewind(target: 5, statePosition: 10)) {
            try cache.truncate(to: 5)
        }
        try cache.truncate(to: 10)
        #expect(cache.position == 10)
    }

    // MARK: - Snapshot / restore (D7)

    /// Writes a deterministic pattern into every state buffer, so a restore
    /// can be compared byte for byte.
    private static func fillState(_ cache: Qwen4Cache, seed: UInt8) {
        func fill(_ buffer: MTLBuffer) {
            let pointer = buffer.contents().assumingMemoryBound(to: UInt8.self)
            for index in 0..<buffer.length {
                pointer[index] = UInt8(seed &+ UInt8(truncatingIfNeeded: index))
            }
        }
        fill(cache.deltaStateBuffer)
        fill(cache.convStateBuffer)
        fill(cache.pleConvStateBuffer)
        fill(cache.rawKeyQueueBuffer)
    }

    private static func isZeroed(_ buffer: MTLBuffer) -> Bool {
        let pointer = buffer.contents().assumingMemoryBound(to: UInt8.self)
        return (0..<buffer.length).allSatisfy { pointer[$0] == 0 }
    }

    private static func stateMatches(_ cache: Qwen4Cache, seed: UInt8) -> Bool {
        func matches(_ buffer: MTLBuffer) -> Bool {
            let pointer = buffer.contents().assumingMemoryBound(to: UInt8.self)
            for index in 0..<buffer.length where pointer[index]
                != UInt8(seed &+ UInt8(truncatingIfNeeded: index)) {
                return false
            }
            return true
        }
        return matches(cache.deltaStateBuffer)
            && matches(cache.convStateBuffer)
            && matches(cache.pleConvStateBuffer)
            && matches(cache.rawKeyQueueBuffer)
    }

    @Test func snapshotRoundTripsStateAndNgramHistory() throws {
        let (cache, _) = try Self.makeCache(maxContext: 64)
        cache.advanceNgramHistory(with: 100)
        cache.advanceNgramHistory(with: 200)
        Self.fillState(cache, seed: 0x5A)
        let expectedRows = cache.ngramRows(for: 777)
        let snapshot = cache.snapshot()
        #expect(snapshot.position == 0)

        // Diverge: zero state, move the history and the position forward.
        memset(cache.deltaStateBuffer.contents(), 0, cache.deltaStateBytes)
        memset(cache.convStateBuffer.contents(), 0, cache.convStateBytes)
        memset(cache.pleConvStateBuffer.contents(), 0, cache.pleConvStateBytes)
        memset(cache.rawKeyQueueBuffer.contents(), 0, cache.rawKeyQueueBytes)
        cache.advanceNgramHistory(with: 300)
        cache.advance(by: 6)

        try cache.restore(snapshot)
        #expect(cache.statePosition == 0)
        #expect(cache.position == 6)
        #expect(Self.stateMatches(cache, seed: 0x5A))
        // The n-gram history came back to (200, 100): the probe token picks
        // the same 16 rows it did before the divergence.
        #expect(cache.ngramRows(for: 777) == expectedRows)
        // The legal join: truncate to the snapshot position.
        try cache.truncate(to: 0)
        #expect(cache.position == 0)
        // With the tail back at 0, a forward target is out of range.
        #expect(throws: Qwen4CacheError.truncationTargetOutOfRange(target: 3, position: 0)) {
            try cache.truncate(to: 3)
        }
    }

    @Test func snapshotStoreKeepsAtMostTwoAndEvictsTheOldest() throws {
        let (cache, _) = try Self.makeCache(maxContext: 64)
        #expect(Qwen4Cache.maxStoredSnapshots == 2)
        // Snapshots at positions 1, 3 and 6 (cumulative advances).
        for step in 1...3 {
            cache.advance(by: step)
            cache.store(cache.snapshot())
        }
        #expect(cache.storedSnapshots.count == 2)
        #expect(cache.storedSnapshots.map(\.position) == [3, 6])
    }

    @Test func snapshotFromAnotherLayoutIsRefused() throws {
        let (cache, _) = try Self.makeCache(maxContext: 64)
        let snapshot = cache.snapshot()
        // A different attention-layer count changes the layout key.
        var mask = [UInt8](repeating: 0, count: 40)
        for i in stride(from: 3, to: 40, by: 4) { mask[i] = 1 }
        mask[0] = 1
        let other = ArchConfig(
            hiddenSize: 2048, intermediateSize: 512, moeIntermediateSize: 512,
            numHeads: 16, numKVHeads: 2, numFullKVHeads: 2,
            headDim: 256, fullHeadDim: 256, vocabSize: 248_320,
            slidingWindow: 0, finalLogitSoftcap: 0,
            ropeTheta: 10_000_000, fullRopeTheta: 10_000_000,
            partialRotaryFactor: 0.25, numLayers: 40,
            numExperts: 256, topKExperts: 8,
            tieWordEmbeddings: false, attentionKEqV: false,
            fullAttentionLayerMask: mask, hiddenActivation: "silu",
            maxPositionEmbeddings: 1_048_576)
        let device = try #require(MTLCreateSystemDefaultDevice())
        let otherCache = try Qwen4Cache(device: device, config: other, maxContext: 64)
        #expect(throws: Qwen4CacheError.snapshotLayoutMismatch) {
            try otherCache.restore(snapshot)
        }
    }

    // MARK: - Reset

    @Test func resetClearsStateHistoryAndPosition() throws {
        let (cache, _) = try Self.makeCache(maxContext: 64)
        let fresh = try Qwen4Cache(device: try #require(MTLCreateSystemDefaultDevice()),
                                   maxContext: 64)
        let freshRows = fresh.ngramRows(for: 4242)

        cache.advanceNgramHistory(with: 11)
        cache.advanceNgramHistory(with: 22)
        Self.fillState(cache, seed: 0x11)
        cache.advance(by: 4)
        cache.reset()

        #expect(cache.position == 0)
        #expect(cache.statePosition == 0)
        #expect(cache.ngramRows(for: 4242) == freshRows)
        #expect(Self.isZeroed(cache.deltaStateBuffer))
        #expect(Self.isZeroed(cache.convStateBuffer))
        #expect(Self.isZeroed(cache.pleConvStateBuffer))
        #expect(Self.isZeroed(cache.rawKeyQueueBuffer))
    }
}