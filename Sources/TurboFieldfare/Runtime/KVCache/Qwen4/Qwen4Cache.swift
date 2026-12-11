import Foundation
import Metal

/// Errors for `Qwen4Cache` (D6): every rewind that cannot restore a
/// consistent DeltaNet state fails closed instead of corrupting it.
public enum Qwen4CacheError: Error, Equatable, Sendable {
    case invalidMaxContext(Int)
    case invalidGeometry(detail: String)
    case truncationTargetOutOfRange(target: Int, position: Int)
    case deltaStateCannotRewind(target: Int, statePosition: Int)
    case snapshotLayoutMismatch
}

/// Qwen4 hybrid cache (S20, D6/D7).
///
/// Layout (D6, 3.4):
/// - KV FP16, only the full-attention layers, one K and one V buffer per
///   attention layer: `[position][KV head][headDim]` (1.024 B per position,
///   20.480 B per token across the ten layers). Per-layer buffers keep each
///   buffer under `maxBufferLength` even at 1.048.576 positions (1 GiB).
/// - Indexer block keys FP16, one buffer per attention layer:
///   `[block][indexerHeadDim]`, one block per `indexerCompressRatio`
///   positions (640 B per token across the ten layers).
/// - DeltaNet state FP32 and conv state FP32, packed like Qwen3.6:
///   `[linear layer][value head][column][row]` and
///   `[linear layer][tap][qkv rows]`.
/// - PLE conv state FP32: `[(pleConvKernel − 1) · pleConvDilation]
///   [hcCount · hidden]`, one buffer (the PLE lives on one layer).
/// - Indexer raw-key queue FP32: `[attention slot][compressRatio]
///   [indexerHeadDim]`, the current block's raw keys (20 KiB).
/// - The n-gram history (the last two tokens, 3.5) is CPU state owned here.
///
/// Prefix reuse (D7): the DeltaNet state cannot be rewound. Continuing at the
/// tail always works. `snapshot()` copies the recurrent state (DeltaNet, conv,
/// PLE conv, raw-key queue, n-gram history; ≈ 63 MiB) at the current
/// position; the cache keeps at most two stored snapshots and evicts the
/// oldest; `restore(_:)` puts a stored snapshot's state back and records its
/// position; `truncate(to:)` then moves the KV tail (and, implicitly, the
/// block keys, whose readers stop at `position`) to that position. Truncating
/// anywhere else throws `deltaStateCannotRewind` and the caller re-prefills.
public final class Qwen4Cache {

    public let device: MTLDevice
    public let config: ArchConfig
    public let qwen4: Qwen4Config
    public let maxContext: Int

    /// Model layer indices with full attention, in model order.
    public let attentionLayers: [Int]
    /// Model layer indices with linear (DeltaNet) attention, in model order.
    public let linearLayers: [Int]
    /// Model layer → slot in the per-layer KV and block-key buffers.
    public let attentionSlot: [Int: Int]
    /// Model layer → slot in the packed DeltaNet/conv buffers.
    public let linearSlot: [Int: Int]

    // MARK: - Byte geometry (3.4)

    /// Bytes per position inside one layer's K (or V) buffer.
    public let kvBytesPerPositionPerLayer: Int
    /// Bytes per token across all attention layers, K and V together.
    public let kvBytesPerToken: Int
    /// Block-key bytes per token across all attention layers.
    public let blockKeyBytesPerToken: Int
    /// KV plus block keys for the whole context: the per-token figures times
    /// `maxContext` (21.120 B per token at the pinned geometry).
    public let kvAndBlockKeyBytes: Int
    /// Total bytes of the packed DeltaNet state buffer (constant).
    public let deltaStateBytes: Int
    /// Total bytes of the packed conv state buffer (constant).
    public let convStateBytes: Int
    /// Bytes of the PLE conv state (constant).
    public let pleConvStateBytes: Int
    /// Bytes of the packed raw-key queue (constant).
    public let rawKeyQueueBytes: Int
    /// Bytes copied by `snapshot()`: DeltaNet + conv + PLE conv + raw-key
    /// queue (D7, ≈ 63 MiB). The n-gram history is two integers.
    public let snapshotBytes: Int

    /// Byte stride between positions inside one layer's KV buffer.
    public var kvPositionStrideBytes: Int { kvBytesPerPositionPerLayer }
    /// Byte stride between blocks inside one layer's block-key buffer.
    public var blockKeyStrideBytes: Int { qwen4.indexerHeadDim * 2 }
    /// Byte stride between linear layers inside the packed state buffers.
    public var deltaStateLayerStrideBytes: Int {
        deltaStateBytes / max(linearLayers.count, 1)
    }
    public var convStateLayerStrideBytes: Int {
        convStateBytes / max(linearLayers.count, 1)
    }
    /// Byte stride between attention slots inside the raw-key queue.
    public var rawKeyQueueLayerStrideBytes: Int {
        rawKeyQueueBytes / max(attentionLayers.count, 1)
    }
    /// Number of block-key blocks one layer's buffer holds.
    public var blockCountPerLayer: Int {
        (maxContext + qwen4.indexerCompressRatio - 1) / qwen4.indexerCompressRatio
    }

    // MARK: - Buffers

    /// Per-attention-slot K buffer: `[position][KV head][headDim]` FP16.
    public let kBuffers: [MTLBuffer]
    /// Per-attention-slot V buffer, same layout as `kBuffers`.
    public let vBuffers: [MTLBuffer]
    /// Per-attention-slot block-key buffer: `[block][indexerHeadDim]` FP16.
    public let blockKeyBuffers: [MTLBuffer]
    /// Packed DeltaNet state: `[linear slot][value head][column][row]`.
    public let deltaStateBuffer: MTLBuffer
    /// Packed conv state: `[linear slot][tap][qkv row]`.
    public let convStateBuffer: MTLBuffer
    /// PLE conv state: `[tap][hyper stream]`, FP32.
    public let pleConvStateBuffer: MTLBuffer
    /// Raw-key queue: `[attention slot][compressRatio][indexerHeadDim]`,
    /// FP32.
    public let rawKeyQueueBuffer: MTLBuffer

    /// Token position at the KV tail.
    public private(set) var position: Int = 0
    /// Position the recurrent state (DeltaNet, conv, PLE conv, raw-key queue,
    /// n-gram history) currently describes. After `restore(_:)` this is the
    /// snapshot position while `position` may still be ahead of it;
    /// `truncate(to:)` is the only legal join.
    public private(set) var statePosition: Int = 0

    // MARK: - N-gram history (D6, on the CPU)

    private var ngramHasher = Qwen4NgramHasher()
    /// Shadow of the hasher's two-token history (`x[t−1]`, `x[t−2]`), so a
    /// snapshot can copy it and a restore can rebuild the hasher by replaying
    /// two advances.
    private var ngramPrevious: Int = Qwen4NgramHasher.eosToken
    private var ngramBeforePrevious: Int = Qwen4NgramHasher.eosToken

    /// The 16 n-gram rows `token` selects under the history recorded so far.
    /// Does not touch the history.
    public func ngramRows(for token: Int) -> [Int] {
        ngramHasher.rows(for: token)
    }

    /// Consumes `token` into the n-gram history: call after the token's rows
    /// were read.
    public func advanceNgramHistory(with token: Int) {
        ngramHasher.advance(with: token)
        ngramBeforePrevious = ngramPrevious
        ngramPrevious = token
    }

    // MARK: - Snapshot / restore (D7)

    public struct Snapshot {
        fileprivate let layoutKey: CacheLayoutKey
        fileprivate let deltaBytes: Data
        fileprivate let convBytes: Data
        fileprivate let pleConvBytes: Data
        fileprivate let rawKeyBytes: Data
        fileprivate let ngramPrevious: Int
        fileprivate let ngramBeforePrevious: Int
        /// Position the restored state describes; the only truncation target
        /// legal after this snapshot is restored.
        public let position: Int
    }

    fileprivate struct CacheLayoutKey: Equatable {
        let attentionLayerCount: Int
        let linearLayerCount: Int
        let deltaStateBytes: Int
        let convStateBytes: Int
        let pleConvStateBytes: Int
        let rawKeyQueueBytes: Int
    }
    private let layoutKey: CacheLayoutKey

    /// The stored snapshots, oldest first; at most `maxStoredSnapshots`.
    public private(set) var storedSnapshots: [Snapshot] = []

    /// D7: at most two snapshots are kept; storing a third evicts the oldest.
    public static let maxStoredSnapshots = 2

    /// Copies the recurrent state (≈ 63 MiB, D7) at the current position.
    public func snapshot() -> Snapshot {
        precondition(statePosition == position,
                     "snapshot needs a consistent recurrent state")
        var delta = Data(count: deltaStateBytes)
        var conv = Data(count: convStateBytes)
        var pleConv = Data(count: pleConvStateBytes)
        var rawKeys = Data(count: rawKeyQueueBytes)
        _ = delta.withUnsafeMutableBytes { (target: UnsafeMutableRawBufferPointer) in
            memcpy(target.baseAddress!, deltaStateBuffer.contents(), deltaStateBytes)
        }
        _ = conv.withUnsafeMutableBytes { (target: UnsafeMutableRawBufferPointer) in
            memcpy(target.baseAddress!, convStateBuffer.contents(), convStateBytes)
        }
        _ = pleConv.withUnsafeMutableBytes { (target: UnsafeMutableRawBufferPointer) in
            memcpy(target.baseAddress!, pleConvStateBuffer.contents(), pleConvStateBytes)
        }
        _ = rawKeys.withUnsafeMutableBytes { (target: UnsafeMutableRawBufferPointer) in
            memcpy(target.baseAddress!, rawKeyQueueBuffer.contents(), rawKeyQueueBytes)
        }
        return Snapshot(layoutKey: layoutKey,
                        deltaBytes: delta,
                        convBytes: conv,
                        pleConvBytes: pleConv,
                        rawKeyBytes: rawKeys,
                        ngramPrevious: ngramPrevious,
                        ngramBeforePrevious: ngramBeforePrevious,
                        position: statePosition)
    }

    /// Stores `snapshot`, evicting the oldest when more than
    /// `maxStoredSnapshots` are kept (D7). The caller decides which stored
    /// snapshot its prefix matches; the cache never interprets positions.
    public func store(_ snapshot: Snapshot) {
        storedSnapshots.append(snapshot)
        if storedSnapshots.count > Self.maxStoredSnapshots {
            storedSnapshots.removeFirst(storedSnapshots.count - Self.maxStoredSnapshots)
        }
    }

    /// Drops the stored snapshots past `position` (D7): once a rewind has
    /// truncated the KV there, they address rows the next prefill overwrites.
    public func discardStoredSnapshots(after position: Int) {
        storedSnapshots.removeAll { $0.position > position }
    }

    /// Drops every stored snapshot: the runner's reset, after which a prefill
    /// from position 0 overwrites the KV ranges they address (D7).
    public func discardStoredSnapshots() {
        storedSnapshots.removeAll()
    }

    /// Puts a snapshot's recurrent state back. The KV tail stays where it is;
    /// `truncate(to: snapshot.position)` is then the legal join.
    public func restore(_ snapshot: Snapshot) throws {
        guard snapshot.layoutKey == layoutKey else {
            throw Qwen4CacheError.snapshotLayoutMismatch
        }
        _ = snapshot.deltaBytes.withUnsafeBytes {
            (source: UnsafeRawBufferPointer) in
            memcpy(deltaStateBuffer.contents(), source.baseAddress!, deltaStateBytes)
        }
        _ = snapshot.convBytes.withUnsafeBytes {
            (source: UnsafeRawBufferPointer) in
            memcpy(convStateBuffer.contents(), source.baseAddress!, convStateBytes)
        }
        _ = snapshot.pleConvBytes.withUnsafeBytes {
            (source: UnsafeRawBufferPointer) in
            memcpy(pleConvStateBuffer.contents(), source.baseAddress!, pleConvStateBytes)
        }
        _ = snapshot.rawKeyBytes.withUnsafeBytes {
            (source: UnsafeRawBufferPointer) in
            memcpy(rawKeyQueueBuffer.contents(), source.baseAddress!, rawKeyQueueBytes)
        }
        // Rebuild the history: two advances map (x, y) onto the pair
        // (beforePrevious = x, previous = y) from the `[eos, eos]` seed.
        ngramHasher = Qwen4NgramHasher()
        ngramHasher.advance(with: snapshot.ngramBeforePrevious)
        ngramHasher.advance(with: snapshot.ngramPrevious)
        ngramPrevious = snapshot.ngramPrevious
        ngramBeforePrevious = snapshot.ngramBeforePrevious
        statePosition = snapshot.position
    }

    // MARK: - Init

    public init(device: MTLDevice,
                config: ArchConfig = .qwen4_35B_A3B,
                qwen4: Qwen4Config = .qwen4_35B_A3B,
                maxContext: Int) throws {
        guard maxContext > 0 else {
            throw Qwen4CacheError.invalidMaxContext(maxContext)
        }
        guard config.fullAttentionLayerMask.count == config.numLayers,
              config.numLayers > 0 else {
            throw Qwen4CacheError.invalidGeometry(
                detail: "fullAttentionLayerMask does not cover every layer")
        }
        let attentionLayers = (0..<config.numLayers).filter {
            config.fullAttentionLayerMask[$0] != 0
        }
        let linearLayers = (0..<config.numLayers).filter {
            config.fullAttentionLayerMask[$0] == 0
        }
        guard !attentionLayers.isEmpty, !linearLayers.isEmpty else {
            throw Qwen4CacheError.invalidGeometry(
                detail: "a hybrid cache needs both attention and linear layers")
        }
        // The Qwen kernels read every attention layer with the full geometry
        // and every linear layer with the hybrid geometry; fail closed rather
        // than mis-stride a per-layer head dimension.
        guard config.headDim == config.fullHeadDim,
              config.numKVHeads == config.numFullKVHeads,
              config.slidingWindow == 0,
              qwen4.linearConvKernel >= 2,
              qwen4.linearNumKeyHeads > 0,
              qwen4.linearNumValueHeads > 0,
              qwen4.linearKeyHeadDim > 0,
              qwen4.linearValueHeadDim > 0,
              qwen4.indexerCompressRatio > 0,
              qwen4.indexerHeadDim > 0,
              qwen4.hcCount > 0,
              qwen4.pleConvKernel >= 1,
              qwen4.pleConvDilation >= 1 else {
            throw Qwen4CacheError.invalidGeometry(
                detail: "config does not use the single Qwen attention geometry")
        }

        let totals = try Self.computedByteTotals(
            maxContext: maxContext, config: config, qwen4: qwen4)

        self.device = device
        self.config = config
        self.qwen4 = qwen4
        self.maxContext = maxContext
        self.attentionLayers = attentionLayers
        self.linearLayers = linearLayers
        self.attentionSlot = Dictionary(
            uniqueKeysWithValues: attentionLayers.enumerated().map { ($0.element, $0.offset) })
        self.linearSlot = Dictionary(
            uniqueKeysWithValues: linearLayers.enumerated().map { ($0.element, $0.offset) })
        self.kvBytesPerPositionPerLayer = totals.kvBytesPerPositionPerLayer
        self.kvBytesPerToken = totals.kvBytesPerToken
        self.blockKeyBytesPerToken = totals.blockKeyBytesPerToken
        self.kvAndBlockKeyBytes = totals.kvAndBlockKeyBytes
        self.deltaStateBytes = totals.deltaStateBytes
        self.convStateBytes = totals.convStateBytes
        self.pleConvStateBytes = totals.pleConvStateBytes
        self.rawKeyQueueBytes = totals.rawKeyQueueBytes
        self.snapshotBytes = totals.snapshotBytes
        self.layoutKey = CacheLayoutKey(
            attentionLayerCount: attentionLayers.count,
            linearLayerCount: linearLayers.count,
            deltaStateBytes: totals.deltaStateBytes,
            convStateBytes: totals.convStateBytes,
            pleConvStateBytes: totals.pleConvStateBytes,
            rawKeyQueueBytes: totals.rawKeyQueueBytes)

        var kBuffers: [MTLBuffer] = []
        var vBuffers: [MTLBuffer] = []
        var blockKeyBuffers: [MTLBuffer] = []
        kBuffers.reserveCapacity(attentionLayers.count)
        vBuffers.reserveCapacity(attentionLayers.count)
        blockKeyBuffers.reserveCapacity(attentionLayers.count)
        for _ in attentionLayers {
            guard let k = device.makeBuffer(length: totals.kvBytesPerPositionPerLayer
                                                    * maxContext,
                                            options: .storageModeShared),
                  let v = device.makeBuffer(length: totals.kvBytesPerPositionPerLayer
                                                    * maxContext,
                                            options: .storageModeShared),
                  let blockKeys = device.makeBuffer(
                            length: totals.blockKeyBufferBytes,
                            options: .storageModeShared) else {
                throw Qwen4CacheError.invalidGeometry(
                    detail: "could not allocate per-layer KV or block-key buffers")
            }
            kBuffers.append(k)
            vBuffers.append(v)
            blockKeyBuffers.append(blockKeys)
        }
        guard let deltaStateBuffer = device.makeBuffer(
                    length: totals.deltaStateBytes, options: .storageModeShared),
              let convStateBuffer = device.makeBuffer(
                    length: totals.convStateBytes, options: .storageModeShared),
              let pleConvStateBuffer = device.makeBuffer(
                    length: totals.pleConvStateBytes, options: .storageModeShared),
              let rawKeyQueueBuffer = device.makeBuffer(
                    length: totals.rawKeyQueueBytes, options: .storageModeShared) else {
            throw Qwen4CacheError.invalidGeometry(
                detail: "could not allocate state buffers")
        }
        self.kBuffers = kBuffers
        self.vBuffers = vBuffers
        self.blockKeyBuffers = blockKeyBuffers
        self.deltaStateBuffer = deltaStateBuffer
        self.convStateBuffer = convStateBuffer
        self.pleConvStateBuffer = pleConvStateBuffer
        self.rawKeyQueueBuffer = rawKeyQueueBuffer
        // The recurrences read the state before writing it, so the state must
        // start zeroed; fresh Metal buffers make no such promise.
        memset(deltaStateBuffer.contents(), 0, totals.deltaStateBytes)
        memset(convStateBuffer.contents(), 0, totals.convStateBytes)
        memset(pleConvStateBuffer.contents(), 0, totals.pleConvStateBytes)
        memset(rawKeyQueueBuffer.contents(), 0, totals.rawKeyQueueBytes)
    }

    // MARK: - Computed sizes (no allocation)

    /// Every buffer size the init would allocate, computed from the geometry
    /// alone (S20 step 4 checks the 1.048.576 figures against 3.4 without
    /// allocating 20 GiB).
    public struct ByteTotals: Equatable, Sendable {
        public let kvBytesPerPositionPerLayer: Int
        public let kvBytesPerToken: Int
        public let blockKeyBytesPerToken: Int
        public let kvAndBlockKeyBytes: Int
        /// Bytes of one attention layer's K (or V) buffer.
        public let kvBytesPerLayer: Int
        /// Bytes of one attention layer's block-key buffer.
        public let blockKeyBufferBytes: Int
        public let deltaStateBytes: Int
        public let convStateBytes: Int
        public let pleConvStateBytes: Int
        public let rawKeyQueueBytes: Int
        public let snapshotBytes: Int
        /// Sum of every allocated buffer.
        public let totalBufferBytes: Int
    }

    public static func computedByteTotals(maxContext: Int,
                                          config: ArchConfig = .qwen4_35B_A3B,
                                          qwen4: Qwen4Config = .qwen4_35B_A3B)
        throws -> ByteTotals {
        guard maxContext > 0 else {
            throw Qwen4CacheError.invalidMaxContext(maxContext)
        }
        func checked(_ lhs: Int, _ rhs: Int, _ what: String) throws -> Int {
            let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
            guard !overflow, value >= 0 else {
                throw Qwen4CacheError.invalidGeometry(
                    detail: "\(what) byte count overflows Int")
            }
            return value
        }
        let attentionCount = config.fullAttentionLayerMask.reduce(0) { $0 + ($1 != 0 ? 1 : 0) }
        let linearCount = config.numLayers - attentionCount
        let valueDim = qwen4.linearNumValueHeads * qwen4.linearValueHeadDim
        let qkvRows = 2 * qwen4.linearNumKeyHeads * qwen4.linearKeyHeadDim + valueDim
        let streamWidth = qwen4.hcCount * config.hiddenSize
        let pleConvTaps = (qwen4.pleConvKernel - 1) * qwen4.pleConvDilation

        let kvBytesPerPositionPerLayer = try checked(
            config.numFullKVHeads * config.fullHeadDim, 2, "KV per position")
        let kvBytesPerToken = try checked(
            attentionCount, 2 * kvBytesPerPositionPerLayer, "KV per token")
        let kvBytesPerLayer = try checked(maxContext, kvBytesPerPositionPerLayer,
                                          "per-layer KV buffer")
        let blocksPerLayer = (maxContext + qwen4.indexerCompressRatio - 1)
            / qwen4.indexerCompressRatio
        let blockKeyBufferBytes = try checked(
            blocksPerLayer, qwen4.indexerHeadDim * 2, "per-layer block-key buffer")
        // 3.4: one FP16 key of `indexerHeadDim` per compressed position, so
        // a layer costs `indexerHeadDim · 2 / compressRatio` bytes per token
        // (64 B at the pinned geometry, 640 B across the ten layers).
        let blockKeyBytesPerLayerPerToken = (qwen4.indexerHeadDim * 2
            + qwen4.indexerCompressRatio - 1) / qwen4.indexerCompressRatio
        let blockKeyBytesPerToken = try checked(
            attentionCount, blockKeyBytesPerLayerPerToken, "block keys per token")
        let deltaStateBytes = try checked(
            linearCount * qwen4.linearNumValueHeads * qwen4.linearValueHeadDim,
            qwen4.linearKeyHeadDim * 4, "DeltaNet state")
        let convStateBytes = try checked(
            linearCount * (qwen4.linearConvKernel - 1) * qkvRows, 4, "conv state")
        let pleConvStateBytes = try checked(pleConvTaps * streamWidth, 4,
                                            "PLE conv state")
        let rawKeyQueueBytes = try checked(
            attentionCount * qwen4.indexerCompressRatio * qwen4.indexerHeadDim, 4,
            "raw-key queue")
        let kvAndBlockKeyBytes = try checked(
            maxContext, kvBytesPerToken + blockKeyBytesPerToken, "KV and block keys")
        let snapshotBytes = deltaStateBytes + convStateBytes + pleConvStateBytes
            + rawKeyQueueBytes
        let totalBufferBytes = kvBytesPerLayer * attentionCount * 2
            + blockKeyBufferBytes * attentionCount
            + deltaStateBytes + convStateBytes + pleConvStateBytes + rawKeyQueueBytes
        return ByteTotals(
            kvBytesPerPositionPerLayer: kvBytesPerPositionPerLayer,
            kvBytesPerToken: kvBytesPerToken,
            blockKeyBytesPerToken: blockKeyBytesPerToken,
            kvAndBlockKeyBytes: kvAndBlockKeyBytes,
            kvBytesPerLayer: kvBytesPerLayer,
            blockKeyBufferBytes: blockKeyBufferBytes,
            deltaStateBytes: deltaStateBytes,
            convStateBytes: convStateBytes,
            pleConvStateBytes: pleConvStateBytes,
            rawKeyQueueBytes: rawKeyQueueBytes,
            snapshotBytes: snapshotBytes,
            totalBufferBytes: totalBufferBytes)
    }

    // MARK: - Buffer addressing

    /// Byte offset of `position` inside the layer's K/V buffer
    /// (`kBuffers[attentionSlot[layer]!]` / `vBuffers[...]`).
    public func kvByteOffset(layer: Int, position: Int) -> Int? {
        guard attentionSlot[layer] != nil,
              position >= 0, position < maxContext else { return nil }
        return position * kvBytesPerPositionPerLayer
    }

    /// Byte offset of `block` inside the layer's block-key buffer
    /// (`blockKeyBuffers[attentionSlot[layer]!]`).
    public func blockKeyByteOffset(layer: Int, block: Int) -> Int? {
        guard attentionSlot[layer] != nil,
              block >= 0, block < blockCountPerLayer else { return nil }
        return block * blockKeyStrideBytes
    }

    /// Byte offset of one linear layer inside the packed DeltaNet state.
    public func deltaStateByteOffset(layer: Int) -> Int? {
        guard let slot = linearSlot[layer] else { return nil }
        return slot * deltaStateLayerStrideBytes
    }

    /// Byte offset of one linear layer inside the packed conv state.
    public func convStateByteOffset(layer: Int) -> Int? {
        guard let slot = linearSlot[layer] else { return nil }
        return slot * convStateLayerStrideBytes
    }

    /// Byte offset of one attention layer inside the raw-key queue.
    public func rawKeyQueueByteOffset(layer: Int) -> Int? {
        guard let slot = attentionSlot[layer] else { return nil }
        return slot * rawKeyQueueLayerStrideBytes
    }

    // MARK: - Position (D6)

    /// Advances the KV tail after tokens were written at the old tail. The
    /// recurrent state is always advanced in lockstep by the decode step that
    /// writes these tokens, so `statePosition` follows.
    public func advance(by tokens: Int) {
        precondition(tokens >= 0, "advance cannot move backwards")
        precondition(statePosition == position,
                     "the recurrent state is out of sync; truncate or restore first")
        precondition(position + tokens <= maxContext,
                     "advance past maxContext (\(maxContext))")
        position += tokens
        statePosition = position
    }

    /// Drops the KV tail (and, implicitly, the block keys past it) down to
    /// `newPosition`. Only a target that keeps the recurrent state consistent
    /// is legal: the current state position (D6: continuing at the tail, or
    /// discarding tokens written after it). Any other rewind throws
    /// `deltaStateCannotRewind` and the caller re-prefills.
    public func truncate(to newPosition: Int) throws {
        guard newPosition >= 0, newPosition <= position else {
            throw Qwen4CacheError.truncationTargetOutOfRange(
                target: newPosition, position: position)
        }
        guard newPosition == statePosition else {
            throw Qwen4CacheError.deltaStateCannotRewind(
                target: newPosition, statePosition: statePosition)
        }
        position = newPosition
    }

    // MARK: - Reset

    /// Clears everything for a new sequence: zeroed DeltaNet/conv/PLE-conv/
    /// raw-key state (the recurrences read before they write), n-gram history
    /// back to `[eos, eos]`, and position 0. The KV and block keys need no
    /// zeroing because every reader stops at `position`. Stored snapshots
    /// survive: D7 decides which of them a new prompt may extend, and that is
    /// the caller's decision, not the cache's.
    public func reset() {
        memset(deltaStateBuffer.contents(), 0, deltaStateBytes)
        memset(convStateBuffer.contents(), 0, convStateBytes)
        memset(pleConvStateBuffer.contents(), 0, pleConvStateBytes)
        memset(rawKeyQueueBuffer.contents(), 0, rawKeyQueueBytes)
        ngramHasher = Qwen4NgramHasher()
        ngramPrevious = Qwen4NgramHasher.eosToken
        ngramBeforePrevious = Qwen4NgramHasher.eosToken
        position = 0
        statePosition = 0
    }
}