import Foundation
import Metal
import Testing

@testable import TurboFieldfare

/// S29 step 1: the baseline timing measurements of the Qwen4 runner —
/// prefill at 8K/32K/128K tokens, decode at short context/32K/128K, and
/// the per-phase split (expert I/O, n-gram I/O, indexer, attention, GEMV)
/// from the opt-in `Qwen4PhaseProfiler`.
///
/// The tests print their numbers (the report is the table); they carry no
/// thresholds. Each test is meant to run on its own through
/// `TURBO_FIELDFARE_QWEN4_SPEED_TESTS=1 Scripts/test.sh -c release --filter <name>`
/// (the card measures before and after every change), in a release build:
/// the S21/S22 numbers were debug-build figures and S29 measures the
/// runtime, not the test build.
///
/// Opt-in: the suite runs only when `TURBO_FIELDFARE_QWEN4_SPEED_TESTS` is
/// `1`. With the model installed it takes about three hours in a debug
/// build, and no test here checks correctness, so the full suite skips it.
///
/// The long prompts are the S23 passkey generator's files under
/// `scratch/S29/` (seed 23, ~10% margin), trimmed to the exact target
/// token count after `encodeData`; the prompts do not need to answer
/// anything, they only have to be realistic-length text.
@Suite("Qwen4PerformanceBaseline",
       .enabled(if: Qwen4TestResources.hasModel),
       .enabled(if: ProcessInfo.processInfo.environment[
                    "TURBO_FIELDFARE_QWEN4_SPEED_TESTS"] == "1",
                "Speed measurements: set TURBO_FIELDFARE_QWEN4_SPEED_TESTS=1"))
struct Qwen4PerformanceBaselineTests {

    private struct Environment {
        let runner: Qwen4ForwardRunner
        let model: Model
        let device: MTLDevice
    }

    private func makeEnvironment(maxContext: Int) throws -> Environment {
        let directory = try #require(Qwen4TestResources.modelURL)
        let device = try #require(MTLCreateSystemDefaultDevice())
        let model = try Model.load(directoryURL: directory, device: device)
        let context = try MetalContext()
        let runner = try Qwen4ForwardRunner(
            model: model, context: context, maxContext: maxContext)
        return Environment(runner: runner, model: model, device: device)
    }

    private static func seconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
    }

    /// The p4 prompt of `prompts.json` (39 tokens, the S21 short-context
    /// record).
    private func shortPromptIDs() throws -> [Int32] {
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/prompts.json"))
        let prompts = try JSONSerialization.jsonObject(with: data) as! [[String: Any]]
        let entry = try #require(prompts.first { ($0["name"] as? String) == "p4" })
        let ids = try #require(entry["ids"] as? [Int])
        return ids.map(Int32.init)
    }

    /// The `scratch/S29/messages-<name>.json` passkey prompt encoded as
    /// plain text and trimmed to exactly `target` tokens.
    private func longPromptIDs(name: String, target: Int) async throws -> [Int32] {
        let url = Qwen4TestResources.repoRoot
            .appendingPathComponent("scratch/S29/messages-\(name).json")
        let data = try Data(contentsOf: url)
        let messages = try #require(
            try JSONSerialization.jsonObject(with: data) as? [[String: Any]])
        let content = try #require(messages.first?["content"] as? String)
        let directory = try #require(Qwen4TestResources.modelURL)
        let tokenizer = try await Qwen4Tokenizer.load(forModelDirectory: directory)
        let ids = try tokenizer.encodeData(content)
        #expect(ids.count >= target,
                "the \(name) prompt encodes to \(ids.count) tokens, need \(target)")
        return Array(ids.prefix(target))
    }

    private func logitsBuffer(_ env: Environment) throws -> MTLBuffer {
        try #require(env.device.makeBuffer(
            length: env.model.config.vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))
    }

    /// One measured `prefillChunked` from `reset()`, chunks of
    /// `maxPrefillChunkTokens` (the runner's current default). Returns the
    /// wall seconds and the result.
    @discardableResult
    private func prefill(env: Environment, ids: [Int32],
                         label: String) async throws -> (Double, PrefillResult) {
        let logits = try logitsBuffer(env)
        env.runner.reset()
        let config = PrefillRuntimeConfig.defaultChunked
            .replacingChunkTokens(Qwen4ForwardRunner.maxPrefillChunkTokens)
        let started = ContinuousClock().now
        let result = try await env.runner.prefillChunked(
            tokens: ids[...], startPosition: 0, outputMode: .logits,
            config: config, into: logits, onProgress: { _ in })
        let elapsed = Self.seconds(ContinuousClock().now - started)
        #expect(result.newPosition == ids.count)
        print("S29 \(label): prefill of \(ids.count) tokens in "
              + String(format: "%.2f", elapsed) + " s ("
              + String(format: "%.1f", Double(ids.count) / elapsed) + " token/s)")
        return (elapsed, result)
    }

    /// The greedy decode loop over the buffer the prefill wrote: one
    /// measured `produce` per token. Returns the per-token seconds and the
    /// generated ids.
    private func decodeFrom(env: Environment, logits: MTLBuffer, count: Int,
                            label: String) async throws -> ([Double], [Int]) {
        let runner = env.runner
        var perToken: [Double] = []
        var ids: [Int] = []
        perToken.reserveCapacity(count)
        ids.reserveCapacity(count)
        let clock = ContinuousClock()
        for _ in 0..<count {
            let next = Self.argmaxFP16(logits, count: env.model.config.vocabSize)
            let started = clock.now
            try await runner.produce(token: Int32(next),
                                     position: runner.cache.position,
                                     into: logits)
            perToken.append(Self.seconds(clock.now - started))
            ids.append(next)
        }
        let mean = perToken.reduce(0, +) / Double(perToken.count)
        let sorted = perToken.sorted()
        print("S29 \(label): decode of \(count) tokens, mean "
              + String(format: "%.2f", mean * 1000) + " ms/token ("
              + String(format: "%.2f", 1 / mean) + " token/s), median "
              + String(format: "%.2f", sorted[sorted.count / 2] * 1000)
              + " ms/token, first "
              + String(format: "%.2f", perToken[0] * 1000) + " ms")
        return (perToken, ids)
    }

    /// The first maximum of an FP16 logits row.
    private static func argmaxFP16(_ buffer: MTLBuffer, count: Int) -> Int {
        let raw = UnsafeRawBufferPointer(start: buffer.contents(), count: buffer.length)
        var bestIndex = 0
        var best = raw.load(fromByteOffset: 0, as: Float16.self)
        for index in 1..<count {
            let value = raw.load(fromByteOffset: index * MemoryLayout<Float16>.size,
                                 as: Float16.self)
            if value > best { best = value; bestIndex = index }
        }
        return bestIndex
    }

    /// Prefill + decode with the same logits buffer: the measured path the
    /// tests share.
    private func prefillThenDecode(env: Environment, ids: [Int32], decodeCount: Int,
                                   label: String,
                                   profiled: Bool) async throws -> [Int] {
        let logits = try logitsBuffer(env)
        env.runner.reset()
        if profiled { env.runner.phaseProfiler = Qwen4PhaseProfiler() }
        let config = PrefillRuntimeConfig.defaultChunked
            .replacingChunkTokens(Qwen4ForwardRunner.maxPrefillChunkTokens)
        let started = ContinuousClock().now
        let result = try await env.runner.prefillChunked(
            tokens: ids[...], startPosition: 0, outputMode: .logits,
            config: config, into: logits, onProgress: { _ in })
        let prefillSeconds = Self.seconds(ContinuousClock().now - started)
        #expect(result.newPosition == ids.count)
        print("S29 \(label)\(profiled ? " (profiled)" : ""): prefill of "
              + "\(ids.count) tokens in "
              + String(format: "%.2f", prefillSeconds) + " s ("
              + String(format: "%.1f", Double(ids.count) / prefillSeconds)
              + " token/s)")
        let (perToken, generated) = try await decodeFrom(
            env: env, logits: logits, count: decodeCount, label: label)
        if let profiler = env.runner.phaseProfiler {
            profiler.finish()
            Self.report(profiler, label: label + " (profiled)",
                        runSeconds: prefillSeconds
                          + perToken.reduce(0, +))
            env.runner.phaseProfiler = nil
        }
        return generated
    }

    /// The phase table of a finished profiler: GPU time per GPU phase as a
    /// percentage of the summed GPU time, and the I/O wall time per phase.
    private static func report(_ profiler: Qwen4PhaseProfiler, label: String,
                               runSeconds: Double) {
        let phases = Qwen4PhaseProfiler.Phase.allCases
        var gpuTotalNanos: UInt64 = 0
        for phase in phases where phase != .ngram && phase != .expert {
            gpuTotalNanos += profiler.gpuNanos(phase)
        }
        let gpuTotal = Double(gpuTotalNanos) / 1e9
        for phase in phases {
            let gpu = Double(profiler.gpuNanos(phase)) / 1e9
            let wall = Double(profiler.wallNanos(phase)) / 1e9
            let share = gpuTotal > 0 ? 100 * gpu / gpuTotal : 0
            print("S29 \(label): phase=\(phase.rawValue) gpu="
                  + String(format: "%.3f", gpu) + " s ("
                  + String(format: "%.1f", share) + "% of gpu) wall="
                  + String(format: "%.3f", wall) + " s ("
                  + String(format: "%.1f", 100 * wall / runSeconds)
                  + "% of run) segments=\(profiler.count(phase))")
        }
        let withTimestamps = profiler.segmentsWithTimestamps
        let total = withTimestamps + profiler.segmentsWithoutTimestamps
        print("S29 \(label): run wall \(String(format: "%.2f", runSeconds)) s, "
              + "gpu total \(String(format: "%.3f", gpuTotal)) s, "
              + "segments with timestamps \(withTimestamps)/\(total)")
    }

    /// S29: the guard for the profiler itself — a committed, completed
    /// command buffer must expose GPU timestamps, or `finish()` would sum
    /// zeros. Prints the span of one blit.
    @Test("the Qwen4 command buffers expose GPU timestamps (report)")
    func gpuTimestampsAreAvailable() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let source = try #require(device.makeBuffer(
            length: 1024, options: .storageModeShared))
        let destination = try #require(device.makeBuffer(
            length: 1024, options: .storageModeShared))
        let commandBuffer = try #require(queue.makeCommandBuffer())
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            Issue.record("no blit encoder")
            return
        }
        blit.copy(from: source, sourceOffset: 0, to: destination,
                  destinationOffset: 0, size: 1024)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        print("S29 gpu timestamps: start=\(commandBuffer.gpuStartTime) "
              + "end=\(commandBuffer.gpuEndTime) status=\(commandBuffer.status.rawValue)")
        #expect(commandBuffer.gpuEndTime > commandBuffer.gpuStartTime,
                "the completed command buffer exposes no GPU timestamps")
    }

    // MARK: - Short context

    /// The short-context baseline: the p4 prompt, prefill twice (cold and
    /// warm), a 64-token greedy decode, and a profiled prefill+decode whose
    /// generated ids must match the unprofiled decode (the extra command
    /// buffers must not change the results).
    @Test("the Qwen4 short-context baseline (report)")
    func baselineShortContext() async throws {
        let env = try makeEnvironment(maxContext: 2048)
        let ids = try shortPromptIDs()
        _ = try await prefill(env: env, ids: ids, label: "short cold")
        _ = try await prefill(env: env, ids: ids, label: "short warm")
        // The measured decode: prefill once more, then decode 64 tokens.
        let logits = try logitsBuffer(env)
        env.runner.reset()
        _ = try await env.runner.prefillChunked(
            tokens: ids[...], startPosition: 0, outputMode: .logits,
            config: PrefillRuntimeConfig.defaultChunked
                .replacingChunkTokens(Qwen4ForwardRunner.maxPrefillChunkTokens),
            into: logits, onProgress: { _ in })
        let (plainPerToken, plainIDs) = try await decodeFrom(
            env: env, logits: logits, count: 64, label: "short")
        let profiled = try await prefillThenDecode(
            env: env, ids: ids, decodeCount: 64, label: "short", profiled: true)
        #expect(profiled == plainIDs,
                "the profiled decode generated different tokens")
        print("S29 short: plain decode mean "
              + String(format: "%.2f",
                       plainPerToken.reduce(0, +) / Double(plainPerToken.count)
                       * 1000) + " ms/token")
    }

    // MARK: - Prefill speeds

    @Test("the Qwen4 8K prefill speed (report)")
    func prefillSpeed8K() async throws {
        let env = try makeEnvironment(maxContext: 8192 + 64)
        let ids = try await longPromptIDs(name: "9k", target: 8192)
        _ = try await prefill(env: env, ids: ids, label: "8K cold")
        _ = try await prefill(env: env, ids: ids, label: "8K warm")
        _ = try await prefillThenDecode(env: env, ids: ids, decodeCount: 1,
                                        label: "8K", profiled: true)
    }

    @Test("the Qwen4 32K prefill speed (report)")
    func prefillSpeed32K() async throws {
        let env = try makeEnvironment(maxContext: 32768 + 64)
        let ids = try await longPromptIDs(name: "36k", target: 32768)
        _ = try await prefill(env: env, ids: ids, label: "32K cold")
        _ = try await prefill(env: env, ids: ids, label: "32K warm")
        _ = try await prefillThenDecode(env: env, ids: ids, decodeCount: 1,
                                        label: "32K", profiled: true)
    }

    @Test("the Qwen4 128K prefill speed (report)")
    func prefillSpeed128K() async throws {
        let env = try makeEnvironment(maxContext: 131072 + 64)
        let ids = try await longPromptIDs(name: "145k", target: 131072)
        _ = try await prefill(env: env, ids: ids, label: "128K cold")
        _ = try await prefill(env: env, ids: ids, label: "128K warm")
    }

    // MARK: - Decode speeds

    @Test("the Qwen4 32K-context decode speed (report)")
    func decodeSpeed32K() async throws {
        let env = try makeEnvironment(maxContext: 32768 + 64)
        let ids = try await longPromptIDs(name: "36k", target: 32768)
        _ = try await prefillThenDecode(env: env, ids: ids, decodeCount: 64,
                                        label: "32K", profiled: false)
        _ = try await prefillThenDecode(env: env, ids: ids, decodeCount: 16,
                                        label: "32K", profiled: true)
    }

    @Test("the Qwen4 128K-context decode speed (report)")
    func decodeSpeed128K() async throws {
        let env = try makeEnvironment(maxContext: 131072 + 64)
        let ids = try await longPromptIDs(name: "145k", target: 131072)
        _ = try await prefillThenDecode(env: env, ids: ids, decodeCount: 32,
                                        label: "128K", profiled: false)
    }

    @Test("the Qwen4 128K profiled prefill and decode (report)")
    func decodeSpeed128KProfiled() async throws {
        let env = try makeEnvironment(maxContext: 131072 + 64)
        let ids = try await longPromptIDs(name: "145k", target: 131072)
        _ = try await prefillThenDecode(env: env, ids: ids, decodeCount: 16,
                                        label: "128K", profiled: true)
    }
}