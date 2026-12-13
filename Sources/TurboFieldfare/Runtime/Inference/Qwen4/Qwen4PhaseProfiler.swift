import Foundation
import Metal

/// S29 step 1: opt-in phase profiler for `Qwen4ForwardRunner`.
///
/// When attached (`Qwen4ForwardRunner.phaseProfiler`), the runner splits
/// its work into several command buffers at the phase boundaries (it
/// commits without waiting, so the queue order — and the results — are
/// unchanged), tags each buffer with a phase, and times the synchronous
/// SSD reads (n-gram rows, routed experts) on the CPU side. After the
/// run completes, `finish()` sums the GPU durations
/// (`gpuEndTime − gpuStartTime`) per phase.
///
/// The categories are the S29 card's: `ngram` and `expert` are CPU-side
/// I/O wall time; `indexer` and `attention` are the GPU time of the QSA
/// phases; `gemv` is everything else on the GPU (embedding, hyper-
/// connections, GRs, projections, norms, RoPE, KV write, MoE compute,
/// router, final mixer, lm_head).
///
/// Caveat for the chunked prefill: the expert reads deliberately overlap
/// GPU work there, so the prefill `expert` wall time is a span of the
/// read, not an exclusive cost, and the phase columns are not additive
/// against the total wall time.
///
/// `@unchecked Sendable` like the runner: the counters are guarded by
/// `lock`, and the runner is single-threaded per call.
final class Qwen4PhaseProfiler: @unchecked Sendable {

    enum Phase: String, CaseIterable, Sendable {
        /// GPU work that is not the indexer or the sparse attention.
        case gemv
        /// GPU time of the QSA indexer (u projection, prepare, select, merge).
        case indexer
        /// GPU time of the sparse attention over the selected blocks.
        case attention
        /// CPU wall time of the n-gram table reads (D8).
        case ngram
        /// CPU wall time of the routed-expert reads (C5).
        case expert
    }

    private let lock = NSLock()
    /// The tagged buffers, kept until `finish()` reads their timestamps.
    private var segments: [(MTLCommandBuffer, Phase)] = []
    private var gpuNanosByPhase: [Phase: UInt64] = [:]
    private var wallNanosByPhase: [Phase: UInt64] = [:]
    private var countsByPhase: [Phase: Int] = [:]

    /// Tags a committed command buffer with a phase. The duration is read
    /// in `finish()`, so the buffer must be complete by then (the runner's
    /// awaits guarantee it at the end of `produce`/`prefillChunked`).
    func recordGPU(_ commandBuffer: MTLCommandBuffer, _ phase: Phase) {
        lock.lock()
        segments.append((commandBuffer, phase))
        countsByPhase[phase, default: 0] += 1
        lock.unlock()
    }

    /// Times a synchronous body and adds its wall nanoseconds to a phase.
    func measureWall<T>(_ phase: Phase, _ body: () throws -> T) rethrows -> T {
        let started = DispatchTime.now().uptimeNanoseconds
        let result = try body()
        recordWall(phase,
                   nanoseconds: DispatchTime.now().uptimeNanoseconds - started)
        return result
    }

    /// Times an async body and adds its wall nanoseconds to a phase; a
    /// distinct name keeps the sync and async helpers unambiguous.
    func measureWallAsync<T>(_ phase: Phase,
                             _ body: () async throws -> T) async rethrows -> T {
        let started = DispatchTime.now().uptimeNanoseconds
        let result = try await body()
        recordWall(phase,
                   nanoseconds: DispatchTime.now().uptimeNanoseconds - started)
        return result
    }

    private func recordWall(_ phase: Phase, nanoseconds: UInt64) {
        lock.lock()
        wallNanosByPhase[phase, default: 0] &+= nanoseconds
        countsByPhase[phase, default: 0] += 1
        lock.unlock()
    }

    /// Sums the GPU durations of the tagged buffers. Call after every
    /// committed buffer completed.
    func finish() {
        lock.lock()
        defer { lock.unlock() }
        for (buffer, phase) in segments {
            // The timestamps are NSTimeInterval seconds since boot; the
            // span of one buffer is microseconds, so the conversion to
            // nanoseconds must happen before the integer truncation.
            let start = buffer.gpuStartTime
            let end = buffer.gpuEndTime
            guard start > 0, end > start else {
                segmentsWithoutTimestamps += 1
                continue
            }
            gpuNanosByPhase[phase, default: 0] &+= UInt64((end - start) * 1e9)
        }
        segmentsWithTimestamps = segments.count - segmentsWithoutTimestamps
    }

    /// Diagnostics of `finish()`: how many tagged buffers exposed usable
    /// GPU timestamps and how many did not.
    private(set) var segmentsWithTimestamps = 0
    private(set) var segmentsWithoutTimestamps = 0

    func gpuNanos(_ phase: Phase) -> UInt64 {
        lock.lock(); defer { lock.unlock() }
        return gpuNanosByPhase[phase] ?? 0
    }

    func wallNanos(_ phase: Phase) -> UInt64 {
        lock.lock(); defer { lock.unlock() }
        return wallNanosByPhase[phase] ?? 0
    }

    func count(_ phase: Phase) -> Int {
        lock.lock(); defer { lock.unlock() }
        return countsByPhase[phase] ?? 0
    }
}