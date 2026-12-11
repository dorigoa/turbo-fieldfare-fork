import Foundation
import Metal
import Testing

@testable import TurboFieldfare

/// S21 step 2: the Qwen4 decode-runner skeleton (embedding → hyper-connection
/// tile → final GR mixer → lm_head, no layers) against the mlx-lm goldens of
/// S9 (C7), with the C8 bounds. The suite needs the installed model (C9) and
/// skips itself without `scratch/qwen4.gturbo`.
@Suite("Qwen4ForwardRunner", .enabled(if: Qwen4TestResources.hasModel))
struct Qwen4ForwardRunnerTests {

    private struct Environment {
        let runner: Qwen4ForwardRunner
        let model: Model
        let device: MTLDevice
    }

    private func makeEnvironment(maxContext: Int = 2048) throws -> Environment {
        let directory = try #require(Qwen4TestResources.modelURL)
        let device = try #require(MTLCreateSystemDefaultDevice())
        let model = try Model.load(directoryURL: directory, device: device)
        let context = try MetalContext()
        let runner = try Qwen4ForwardRunner(
            model: model, context: context, maxContext: maxContext)
        return Environment(runner: runner, model: model, device: device)
    }

    /// The prompt token ids from `prompts.json` (C7).
    private func promptIDs(_ name: String) throws -> [Int32] {
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/prompts.json"))
        let prompts = try JSONSerialization.jsonObject(with: data) as! [[String: Any]]
        let entry = try #require(prompts.first { ($0["name"] as? String) == name })
        let ids = try #require(entry["ids"] as? [Int])
        return ids.map(Int32.init)
    }

    /// Decode one C7 golden entry (`{"shape": [...], "f32b64": base64}`).
    private func golden(_ file: String, _ key: String) throws -> (shape: [Int], f32: [Float]) {
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/\(file).json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let entry = try #require(object[key] as? [String: Any])
        let shape = try #require(entry["shape"] as? [Int])
        let base64 = try #require(entry["f32b64"] as? String)
        let bytes = try #require(Data(base64Encoded: base64))
        let count = bytes.count / MemoryLayout<Float>.size
        let floats = bytes.withUnsafeBytes { raw -> [Float] in
            Array(raw.bindMemory(to: Float.self)[0..<count])
        }
        return (shape, floats)
    }

    /// Decode a C7 golden entry of raw integers (`router_top_ids`: a list
    /// of lists, not base64).
    private func goldenInts(_ file: String, _ key: String) throws -> [[Int]] {
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/\(file).json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        return try #require(object[key] as? [[Int]])
    }

    private func cosine(_ lhs: [Float], _ rhs: [Float]) -> Double {
        var dot = 0.0, normL = 0.0, normR = 0.0
        for index in 0..<lhs.count {
            dot += Double(lhs[index]) * Double(rhs[index])
            normL += Double(lhs[index]) * Double(lhs[index])
            normR += Double(rhs[index]) * Double(rhs[index])
        }
        return dot / (sqrt(normL) * sqrt(normR))
    }

    private static func readFP16(_ buffer: MTLBuffer, byteOffset: Int, count: Int) -> [Float] {
        let raw = UnsafeRawBufferPointer(start: buffer.contents(), count: buffer.length)
        return (0..<count).map { i in
            Float(raw.load(fromByteOffset: byteOffset + i * MemoryLayout<Float16>.size,
                           as: Float16.self))
        }
    }

    private static func readFP32(_ buffer: MTLBuffer, byteOffset: Int, count: Int) -> [Float] {
        let raw = UnsafeRawBufferPointer(start: buffer.contents(), count: buffer.length)
        return (0..<count).map { i in
            raw.load(fromByteOffset: byteOffset + i * MemoryLayout<Float32>.size,
                     as: Float32.self)
        }
    }

    private static func readInt32(_ buffer: MTLBuffer, count: Int) -> [Int32] {
        let raw = UnsafeRawBufferPointer(start: buffer.contents(), count: buffer.length)
        return Array(raw.bindMemory(to: Int32.self)[0..<count])
    }

    private static func readUInt32(_ buffer: MTLBuffer, count: Int) -> [UInt32] {
        let raw = UnsafeRawBufferPointer(start: buffer.contents(), count: buffer.length)
        return Array(raw.bindMemory(to: UInt32.self)[0..<count])
    }

    @Test("the p0 embeddings match the mlx-lm golden")
    func p0EmbeddingMatchesGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let hiddenSize = env.model.config.hiddenSize
        let vocabSize = env.model.config.vocabSize
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)

        runner.debugHiddenTap = Qwen4ForwardRunner.HiddenTap(
            points: [.afterEmbedding], rows: ids.count)
        #expect(runner.maxContext == 2048)

        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size, options: .storageModeShared))
        for (position, id) in ids.enumerated() {
            try await runner.produce(token: id, position: position, into: logits)
        }
        #expect(runner.continuationPosition == ids.count)

        let tapped = try #require(runner.tappedHidden[.afterEmbedding])
        #expect(runner.tappedHiddenCount == ids.count)
        let rowBytes = hiddenSize * MemoryLayout<Float16>.size
        let raw = UnsafeRawBufferPointer(start: tapped.contents(),
                                         count: ids.count * rowBytes)
        let (shape, goldenRows) = try golden("hidden_p0", "embedding")
        #expect(shape == [ids.count, hiddenSize])

        var minimumCosine = 2.0
        for row in 0..<ids.count {
            let actual = (0..<hiddenSize).map {
                Float(raw.load(fromByteOffset: row * rowBytes + $0 * MemoryLayout<Float16>.size,
                               as: Float16.self))
            }
            let expected = Array(
                goldenRows[(row * hiddenSize)..<(row + 1) * hiddenSize])
            minimumCosine = min(minimumCosine, cosine(actual, expected))
        }
        print("S21 step 2 p0 embedding minimum cosine: \(minimumCosine)")
        #expect(minimumCosine >= 0.9999)

        // reset() clears the cache position and the taps.
        runner.reset()
        #expect(runner.continuationPosition == 0)
        #expect(runner.tappedHidden.isEmpty)
        #expect(runner.tappedHiddenCount == 0)
    }

    /// S21 step 3: the layer-0 attention GR and Gated DeltaNet reproduce the
    /// mlx-lm golden `layer0_internals.json` for all five tokens of p0
    /// (C8: cosine ≥ 0.995 per quantity), plus `H_mid` and the DeltaNet
    /// state. The work buffers hold the last token of a run, so the test
    /// re-runs each prefix (0…end) and reads the tapped row of token `end`.
    @Test("the layer-0 GR and DeltaNet match the mlx-lm golden")
    func layer0GRAndDeltaNetMatchGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let model = env.model
        let hiddenSize = model.config.hiddenSize
        let vocabSize = model.config.vocabSize
        let keyHeads = runner.keyHeads
        let keyDim = runner.keyDim
        let valueHeads = runner.valueHeads
        let valueDim = runner.valueDim
        let qkvChannels = runner.qkvChannels
        let qkBytes = keyHeads * keyDim * MemoryLayout<Float16>.size
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size, options: .storageModeShared))

        struct RowSpec {
            let byteOffset: Int
            let count: Int
            let isFP32: Bool
            init(_ byteOffset: Int, _ count: Int, _ isFP32: Bool) {
                self.byteOffset = byteOffset
                self.count = count
                self.isFP32 = isFP32
            }
        }
        let specs: [String: RowSpec] = [
            "gr_attn_n": RowSpec(0, runner.hWidth, false),
            "gr_attn_d": RowSpec(0, runner.hcLowRank + runner.hcCount, false),
            "gr_attn_x": RowSpec(0, hiddenSize, false),
            "gr_attn_inj": RowSpec(0, runner.hcCount, true),
            "qkv_raw": RowSpec(0, qkvChannels, false),
            "z": RowSpec(0, valueDim, false),
            "a": RowSpec(0, valueHeads, false),
            "b": RowSpec(0, valueHeads, false),
            "conv_out": RowSpec(0, qkvChannels, false),
            "q": RowSpec(0, keyHeads * keyDim, false),
            "k": RowSpec(0, keyHeads * keyDim, false),
            "v": RowSpec(2 * qkBytes, valueDim, false),
            "beta": RowSpec(0, valueHeads, true),
            "g": RowSpec(0, valueHeads, true),
            "core_out": RowSpec(0, valueDim, false),
            "gated_out": RowSpec(0, valueDim, false),
            "mixer_out": RowSpec(0, hiddenSize, false),
            "H_mid": RowSpec(0, runner.hWidth, true),
        ]

        var actual: [String: [[Float]]] = [:]
        for end in 0..<ids.count {
            runner.reset()
            runner.debugInternalsLayer = 0
            runner.debugStopAfterLayer = 0
            for position in 0...end {
                try await runner.produce(
                    token: ids[position], position: position, into: logits)
            }
            let tapped = runner.tappedInternals
            guard !tapped.isEmpty else {
                Issue.record("no internals tapped after prefix \(end)"); return
            }
            for (key, spec) in specs {
                guard let buffer = tapped[key] else {
                    Issue.record("missing internal \(key)"); return
                }
                let row = spec.isFP32
                    ? Self.readFP32(buffer, byteOffset: spec.byteOffset, count: spec.count)
                    : Self.readFP16(buffer, byteOffset: spec.byteOffset, count: spec.count)
                actual[key, default: []].append(row)
            }
        }

        // C8: cosine ≥ 0.995 for every internal quantity, over all rows.
        for key in specs.keys.sorted() {
            let (shape, goldenRows) = try golden("layer0_internals", key)
            let rows = try #require(actual[key])
            #expect(rows.count == shape[0],
                    "\(key): tapped \(rows.count) rows, golden \(shape[0])")
            let rowElements = goldenRows.count / shape[0]
            var minCosine = 2.0
            for row in rows.indices {
                let actualRow = rows[row]
                #expect(actualRow.count == rowElements,
                        "\(key) row \(row): \(actualRow.count) values, golden \(rowElements)")
                let expected = Array(
                    goldenRows[(row * rowElements)..<(row + 1) * rowElements])
                minCosine = min(minCosine, cosine(actualRow, expected))
            }
            print("S21 step 3 layer 0 \(key): min cosine \(minCosine)")
            #expect(minCosine >= 0.995,
                    "layer 0 \(key) min cosine \(minCosine) < 0.995 (C8)")
        }

        // The DeltaNet state after the full p0 prompt (the last prefix run
        // left it in the cache). Cache layout [head][column][row] (D5) vs
        // the golden's [head][row][column]: transpose (C8: cosine ≥ 0.995).
        guard let stateBuffer = runner.tappedInternals["state_heads0to3"],
              let stateOffset = runner.cache.deltaStateByteOffset(layer: 0) else {
            Issue.record("no DeltaNet state tapped"); return
        }
        let (stateShape, goldenState) = try golden("layer0_internals", "state_heads0to3")
        #expect(stateShape == [4, keyDim, keyDim])
        let stateHeads = stateShape[0]
        let stateRaw = UnsafeRawBufferPointer(start: stateBuffer.contents(),
                                              count: stateBuffer.length)
        var actualState = [Float](repeating: 0, count: stateHeads * keyDim * keyDim)
        for head in 0..<stateHeads {
            for row in 0..<keyDim {          // key dimension (i)
                for column in 0..<keyDim {   // value dimension (c)
                    let offset = stateOffset
                        + ((head * keyDim + column) * keyDim + row) * MemoryLayout<Float>.size
                    actualState[(head * keyDim + row) * keyDim + column] =
                        stateRaw.load(fromByteOffset: offset, as: Float32.self)
                }
            }
        }
        let stateCosine = cosine(actualState, goldenState)
        print("S21 step 3 layer 0 state_heads0to3 cosine \(stateCosine)")
        #expect(stateCosine >= 0.995,
                "layer 0 state_heads0to3 cosine \(stateCosine) < 0.995 (C8)")
    }

    /// S21 step 4: the layer-0 MLP GR and MoE block reproduce the mlx-lm
    /// golden `layer0_internals.json` MoE keys for all five tokens of p0
    /// (C8: cosine ≥ 0.995 per quantity). `router_top_ids` must be identical
    /// except for annotated near-ties (the step-4 card). Same prefix pattern
    /// as step 3: the work buffers hold the last token of a run, so the test
    /// re-runs each prefix and reads the internals of token `end`.
    @Test("the layer-0 MoE matches the mlx-lm golden")
    func layer0MoEMatchesGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let hiddenSize = runner.model.config.hiddenSize
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)
        let logits = try #require(env.device.makeBuffer(
            length: env.model.config.vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        struct RowSpec {
            let byteOffset: Int
            let count: Int
            let isFP32: Bool
            init(_ byteOffset: Int, _ count: Int, _ isFP32: Bool) {
                self.byteOffset = byteOffset
                self.count = count
                self.isFP32 = isFP32
            }
        }
        let specs: [String: RowSpec] = [
            "gr_mlp_x": RowSpec(0, hiddenSize, false),
            "gr_mlp_inj": RowSpec(0, runner.hcCount, true),
            "router_logits": RowSpec(0, env.model.config.numExperts, true),
            "router_top_weights": RowSpec(0, env.model.config.topKExperts, true),
            "routed_out": RowSpec(0, hiddenSize, false),
            "shared_out": RowSpec(0, hiddenSize, false),
            "moe_out": RowSpec(0, hiddenSize, false),
            "H_out": RowSpec(0, runner.hWidth, true),
        ]

        var actual: [String: [[Float]]] = [:]
        var actualIDs: [[Int]] = []
        for end in 0..<ids.count {
            runner.reset()
            runner.debugInternalsLayer = 0
            runner.debugStopAfterLayer = 0
            for position in 0...end {
                try await runner.produce(
                    token: ids[position], position: position, into: logits)
            }
            let tapped = runner.tappedInternals
            guard !tapped.isEmpty else {
                Issue.record("no internals tapped after prefix \(end)"); return
            }
            for (key, spec) in specs {
                guard let buffer = tapped[key] else {
                    Issue.record("missing internal \(key)"); return
                }
                let row = spec.isFP32
                    ? Self.readFP32(buffer, byteOffset: spec.byteOffset, count: spec.count)
                    : Self.readFP16(buffer, byteOffset: spec.byteOffset, count: spec.count)
                actual[key, default: []].append(row)
            }
            guard let idsBuffer = tapped["router_top_ids"] else {
                Issue.record("missing internal router_top_ids"); return
            }
            let raw = UnsafeRawBufferPointer(start: idsBuffer.contents(),
                                             count: idsBuffer.length)
            actualIDs.append((0..<env.model.config.topKExperts).map {
                Int(raw.load(fromByteOffset: $0 * MemoryLayout<UInt32>.size,
                             as: UInt32.self))
            })
        }

        // C8: cosine ≥ 0.995 for every float internal quantity, over all
        // rows.
        for key in specs.keys.sorted() {
            let (shape, goldenRows) = try golden("layer0_internals", key)
            let rows = try #require(actual[key])
            #expect(rows.count == shape[0],
                    "\(key): tapped \(rows.count) rows, golden \(shape[0])")
            let rowElements = goldenRows.count / shape[0]
            var minCosine = 2.0
            for row in rows.indices {
                let actualRow = rows[row]
                #expect(actualRow.count == rowElements,
                        "\(key) row \(row): \(actualRow.count) values, golden \(rowElements)")
                let expected = Array(
                    goldenRows[(row * rowElements)..<(row + 1) * rowElements])
                minCosine = min(minCosine, cosine(actualRow, expected))
            }
            print("S21 step 4 layer 0 \(key): min cosine \(minCosine)")
            #expect(minCosine >= 0.995,
                    "layer 0 \(key) min cosine \(minCosine) < 0.995 (C8)")
        }

        // router_top_ids: identical, except near-ties. A row may differ only
        // through (nearly) equal experts: at a rank where the ids differ the
        // golden and the runner weight must be within 1e-3 (a tie swap
        // changes almost nothing), and an expert at the top-8 boundary may
        // swap in only when its golden and runner logits are within 1e-2.
        // Every difference is annotated with the two values in play (the
        // step-4 card).
        let goldenIDs = try goldenInts("layer0_internals", "router_top_ids")
        #expect(goldenIDs.count == ids.count)
        let (_, goldenWeights) = try golden("layer0_internals", "router_top_weights")
        let (_, goldenLogits) = try golden("layer0_internals", "router_logits")
        let runnerWeights = try #require(actual["router_top_weights"])
        let runnerLogits = try #require(actual["router_logits"])
        let numExperts = env.model.config.numExperts
        for row in 0..<ids.count {
            #expect(actualIDs[row].count == goldenIDs[row].count)
            if actualIDs[row] == goldenIDs[row] { continue }
            var notes: [String] = []
            for slot in goldenIDs[row].indices
            where actualIDs[row][slot] != goldenIDs[row][slot] {
                let goldenWeight = goldenWeights[row * goldenIDs[row].count + slot]
                let runnerWeight = runnerWeights[row][slot]
                let delta = abs(goldenWeight - runnerWeight)
                notes.append("slot \(slot): golden \(goldenIDs[row][slot]) "
                    + "(w \(goldenWeight)) vs runner \(actualIDs[row][slot]) "
                    + "(w \(runnerWeight)), Δw \(delta)")
                #expect(delta <= 1e-3,
                        "row \(row) \(notes[notes.count - 1]): ids differ beyond a near-tie")
            }
            let goldenSet = Set(goldenIDs[row])
            let runnerSet = Set(actualIDs[row])
            for expert in goldenSet.symmetricDifference(runnerSet) {
                let goldenLogit = goldenLogits[row * numExperts + expert]
                let runnerLogit = runnerLogits[row][expert]
                let delta = abs(goldenLogit - runnerLogit)
                notes.append("boundary expert \(expert): golden logit "
                    + "\(goldenLogit) vs runner \(runnerLogit), Δ \(delta)")
                #expect(delta <= 1e-2,
                        "row \(row) \(notes[notes.count - 1]): boundary swap beyond a near-tie")
            }
            print("S21 step 4 row \(row) router_top_ids near-ties: \(notes)")
        }
        print("S21 step 4 router_top_ids compared over \(ids.count) rows")
    }

    /// S21 step 4: `H` after the complete layer 0 (mixer + MoE inject)
    /// matches `hidden_p0.json → layer0` for all five tokens of p0 (C8:
    /// cosine ≥ 0.995 after layer 0). The `.afterLayer(0)` tap blits `H`
    /// per token, so a single run records all five rows.
    @Test("the layer-0 hidden state matches the hidden_p0 golden")
    func layer0HiddenMatchesGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)
        let logits = try #require(env.device.makeBuffer(
            length: env.model.config.vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        runner.debugHiddenTap = Qwen4ForwardRunner.HiddenTap(
            points: [.afterLayer(0)], rows: ids.count)
        runner.debugStopAfterLayer = 0
        for (position, id) in ids.enumerated() {
            try await runner.produce(token: id, position: position, into: logits)
        }
        #expect(runner.tappedHiddenCount == ids.count)
        let tapped = try #require(runner.tappedHidden[.afterLayer(0)])
        let (shape, goldenRows) = try golden("hidden_p0", "layer0")
        #expect(shape == [ids.count, runner.hWidth])

        let rowBytes = runner.hWidth * MemoryLayout<Float32>.size
        var minCosine = 2.0
        for row in 0..<ids.count {
            let actual = Self.readFP32(tapped, byteOffset: row * rowBytes,
                                       count: runner.hWidth)
            let expected = Array(
                goldenRows[(row * runner.hWidth)..<(row + 1) * runner.hWidth])
            minCosine = min(minCosine, cosine(actual, expected))
        }
        print("S21 step 4 hidden_p0 layer0 minimum cosine: \(minCosine)")
        #expect(minCosine >= 0.995,
                "hidden_p0 layer0 minimum cosine \(minCosine) < 0.995 (C8)")
    }

    /// S21 step 5: the layer-1 PLE block reproduces the mlx-lm golden
    /// `layer1_ple.json` for all five tokens of p0 (C8: cosine ≥ 0.995 per
    /// quantity), the n-gram `rows` are identical integers, and `ple_out`
    /// (= `H_after_ple − H_in`, the kernel folds the residual into `H`)
    /// matches. Same prefix pattern as steps 3–4: the work buffers hold the
    /// last token of a run, so the test re-runs each prefix and reads the
    /// internals of token `end`.
    @Test("the layer-1 PLE matches the mlx-lm golden")
    func layer1PLEMatchesGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let hiddenSize = runner.model.config.hiddenSize
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)
        let logits = try #require(env.device.makeBuffer(
            length: env.model.config.vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        // The PLE internals are recorded under `ple_`-prefixed keys (the
        // DeltaNet `q`/`k`/`v` of the same layer use the bare keys).
        struct RowSpec {
            let tappedKey: String
            let goldenKey: String
            let count: Int
            let isFP32: Bool
        }
        let specs: [RowSpec] = [
            RowSpec(tappedKey: "ple_e", goldenKey: "e",
                    count: hiddenSize, isFP32: false),
            RowSpec(tappedKey: "ple_k", goldenKey: "k",
                    count: runner.hWidth, isFP32: false),
            RowSpec(tappedKey: "ple_v", goldenKey: "v",
                    count: hiddenSize, isFP32: false),
            RowSpec(tappedKey: "ple_q", goldenKey: "q",
                    count: runner.hWidth, isFP32: false),
            RowSpec(tappedKey: "ple_s", goldenKey: "s",
                    count: runner.hcCount, isFP32: true),
            RowSpec(tappedKey: "ple_G", goldenKey: "G",
                    count: runner.hWidth, isFP32: false),
            RowSpec(tappedKey: "ple_N", goldenKey: "N",
                    count: runner.hWidth, isFP32: false),
            RowSpec(tappedKey: "ple_C", goldenKey: "C",
                    count: runner.hWidth, isFP32: true),
            RowSpec(tappedKey: "ple_H_in", goldenKey: "H_in",
                    count: runner.hWidth, isFP32: true),
            RowSpec(tappedKey: "ple_H_after_ple", goldenKey: "H_after_ple",
                    count: runner.hWidth, isFP32: true),
        ]

        var actual: [String: [[Float]]] = [:]
        var actualRows: [[Int]] = []
        for end in 0..<ids.count {
            runner.reset()
            runner.debugInternalsLayer = 1
            runner.debugStopAfterLayer = 1
            for position in 0...end {
                try await runner.produce(
                    token: ids[position], position: position, into: logits)
            }
            let tapped = runner.tappedInternals
            guard !tapped.isEmpty else {
                Issue.record("no internals tapped after prefix \(end)"); return
            }
            for spec in specs {
                guard let buffer = tapped[spec.tappedKey] else {
                    Issue.record("missing internal \(spec.tappedKey)"); return
                }
                let row = spec.isFP32
                    ? Self.readFP32(buffer, byteOffset: 0, count: spec.count)
                    : Self.readFP16(buffer, byteOffset: 0, count: spec.count)
                actual[spec.goldenKey, default: []].append(row)
            }
            guard let rows = runner.tappedNgramRows else {
                Issue.record("no n-gram rows tapped after prefix \(end)"); return
            }
            actualRows.append(rows)
        }

        // C8: cosine ≥ 0.995 for every float PLE quantity, over all rows.
        for spec in specs {
            let (shape, goldenRows) = try golden("layer1_ple", spec.goldenKey)
            let rows = try #require(actual[spec.goldenKey])
            #expect(rows.count == shape[0],
                    "\(spec.goldenKey): tapped \(rows.count) rows, golden \(shape[0])")
            let rowElements = goldenRows.count / shape[0]
            var minCosine = 2.0
            for row in rows.indices {
                let actualRow = rows[row]
                #expect(actualRow.count == rowElements,
                        "\(spec.goldenKey) row \(row): \(actualRow.count) values, golden \(rowElements)")
                let expected = Array(
                    goldenRows[(row * rowElements)..<(row + 1) * rowElements])
                minCosine = min(minCosine, cosine(actualRow, expected))
            }
            print("S21 step 5 layer 1 PLE \(spec.goldenKey): min cosine \(minCosine)")
            #expect(minCosine >= 0.995,
                    "layer 1 PLE \(spec.goldenKey) min cosine \(minCosine) < 0.995 (C8)")
        }

        // ple_out = H_after_ple − H_in (FP32; the golden stores it directly).
        let hIn = try #require(actual["H_in"])
        let hAfter = try #require(actual["H_after_ple"])
        let (pleShape, pleGolden) = try golden("layer1_ple", "ple_out")
        #expect(pleShape == [ids.count, runner.hWidth])
        var minPleCosine = 2.0
        for row in 0..<ids.count {
            let derived = zip(hAfter[row], hIn[row]).map { $0 - $1 }
            let expected = Array(
                pleGolden[(row * runner.hWidth)..<(row + 1) * runner.hWidth])
            minPleCosine = min(minPleCosine, cosine(derived, expected))
        }
        print("S21 step 5 layer 1 PLE ple_out: min cosine \(minPleCosine)")
        #expect(minPleCosine >= 0.995,
                "layer 1 PLE ple_out min cosine \(minPleCosine) < 0.995 (C8)")

        // rows: identical integers (C8: n-gram rows and indices exact).
        let goldenRows = try goldenInts("layer1_ple", "rows")
        #expect(goldenRows.count == ids.count)
        for row in 0..<ids.count {
            #expect(actualRows[row].count == goldenRows[row].count)
            #expect(actualRows[row] == goldenRows[row],
                    "row \(row): n-gram rows differ from the golden")
        }
        print("S21 step 5 layer 1 PLE rows: identical over \(ids.count) rows")
    }

    /// S21 step 5: `H` after the complete layer 1 (PLE + DeltaNet + MoE
    /// inject) matches `hidden_p0.json → layer1` for all five tokens of p0
    /// (C8: cosine ≥ 0.995 after layer 1). The `.afterLayer(1)` tap blits `H`
    /// per token, so a single run records all five rows.
    @Test("the layer-1 hidden state matches the hidden_p0 golden")
    func layer1HiddenMatchesGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)
        let logits = try #require(env.device.makeBuffer(
            length: env.model.config.vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        runner.debugHiddenTap = Qwen4ForwardRunner.HiddenTap(
            points: [.afterLayer(1)], rows: ids.count)
        runner.debugStopAfterLayer = 1
        for (position, id) in ids.enumerated() {
            try await runner.produce(token: id, position: position, into: logits)
        }
        #expect(runner.tappedHiddenCount == ids.count)
        let tapped = try #require(runner.tappedHidden[.afterLayer(1)])
        let (shape, goldenRows) = try golden("hidden_p0", "layer1")
        #expect(shape == [ids.count, runner.hWidth])

        let rowBytes = runner.hWidth * MemoryLayout<Float32>.size
        var minCosine = 2.0
        for row in 0..<ids.count {
            let actual = Self.readFP32(tapped, byteOffset: row * rowBytes,
                                       count: runner.hWidth)
            let expected = Array(
                goldenRows[(row * runner.hWidth)..<(row + 1) * runner.hWidth])
            minCosine = min(minCosine, cosine(actual, expected))
        }
        print("S21 step 5 hidden_p0 layer1 minimum cosine: \(minCosine)")
        #expect(minCosine >= 0.995,
                "hidden_p0 layer1 minimum cosine \(minCosine) < 0.995 (C8)")
    }

    /// S21 step 6: the layer-3 attention block reproduces the mlx-lm golden
    /// `layer3_internals.json` for all five tokens of p0 (C8: cosine ≥ 0.995
    /// per quantity): GR, q/k/v projections and norms, precise RoPE, the
    /// indexer quantities, the attention output, the gate, the o projection
    /// and `H_out`. The p0 positions are under the 2.048-token budget, so
    /// the attention is the dense causal case. Same prefix pattern as steps
    /// 3–5: the work buffers hold the last token of a run, so the test
    /// re-runs each prefix and reads the internals of token `end`.
    @Test("the layer-3 attention matches the mlx-lm golden")
    func layer3AttentionMatchesGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let hiddenSize = runner.model.config.hiddenSize
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)
        let logits = try #require(env.device.makeBuffer(
            length: env.model.config.vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        let queryHeads = Qwen4Attention.queryHeads
        let kvHeads = Qwen4Attention.kvHeads
        let headDim = Qwen4Attention.headDim
        let indexerHeads = runner.qwen4.indexerHeads
        let indexerHeadDim = runner.qwen4.indexerHeadDim

        struct RowSpec {
            let byteOffset: Int
            let count: Int
            let isFP32: Bool
            init(_ byteOffset: Int, _ count: Int, _ isFP32: Bool) {
                self.byteOffset = byteOffset
                self.count = count
                self.isFP32 = isFP32
            }
        }
        let specs: [String: RowSpec] = [
            "gr_attn_x": RowSpec(0, hiddenSize, false),
            "q": RowSpec(0, queryHeads * headDim, false),
            "gate": RowSpec(0, queryHeads * headDim, false),
            "k": RowSpec(0, kvHeads * headDim, false),
            "v": RowSpec(0, kvHeads * headDim, false),
            "q_rope": RowSpec(0, queryHeads * headDim, false),
            "k_rope": RowSpec(0, kvHeads * headDim, false),
            "idx_q": RowSpec(0, indexerHeads * indexerHeadDim, true),
            // `idx_kraw` is the trailing 128 elements of the u projection.
            "idx_kraw": RowSpec(indexerHeads * indexerHeadDim * MemoryLayout<Float16>.size,
                                indexerHeadDim, false),
            "attn_out": RowSpec(0, queryHeads * headDim, false),
            "gated": RowSpec(0, queryHeads * headDim, false),
            "mixer_out": RowSpec(0, hiddenSize, false),
            "H_out": RowSpec(0, runner.hWidth, true),
        ]

        var actual: [String: [[Float]]] = [:]
        // The block keys live in the cache (written when a run completes a
        // block, i.e. at positions ≡ 3 mod 4): p0 completes block 0 at
        // position 3, and the golden holds that single row.
        var blockKeysRows: [[Float]] = []
        for end in 0..<ids.count {
            runner.reset()
            runner.debugInternalsLayer = 3
            runner.debugStopAfterLayer = 3
            for position in 0...end {
                try await runner.produce(
                    token: ids[position], position: position, into: logits)
            }
            let tapped = runner.tappedInternals
            guard !tapped.isEmpty else {
                Issue.record("no internals tapped after prefix \(end)"); return
            }
            for (key, spec) in specs {
                guard let buffer = tapped[key] else {
                    Issue.record("missing internal \(key)"); return
                }
                let row = spec.isFP32
                    ? Self.readFP32(buffer, byteOffset: spec.byteOffset, count: spec.count)
                    : Self.readFP16(buffer, byteOffset: spec.byteOffset, count: spec.count)
                actual[key, default: []].append(row)
            }
            if end >= 3 {
                guard let slot = runner.cache.attentionSlot[3] else {
                    Issue.record("no attention slot for layer 3"); return
                }
                blockKeysRows.append(
                    Self.readFP16(runner.cache.blockKeyBuffers[slot],
                                  byteOffset: 0, count: indexerHeadDim))
            }
        }

        // C8: cosine ≥ 0.995 for every float internal quantity, over all
        // rows.
        for key in specs.keys.sorted() {
            let (shape, goldenRows) = try golden("layer3_internals", key)
            let rows = try #require(actual[key])
            #expect(rows.count == shape[0],
                    "\(key): tapped \(rows.count) rows, golden \(shape[0])")
            let rowElements = goldenRows.count / shape[0]
            var minCosine = 2.0
            for row in rows.indices {
                let actualRow = rows[row]
                #expect(actualRow.count == rowElements,
                        "\(key) row \(row): \(actualRow.count) values, golden \(rowElements)")
                let expected = Array(
                    goldenRows[(row * rowElements)..<(row + 1) * rowElements])
                minCosine = min(minCosine, cosine(actualRow, expected))
            }
            print("S21 step 6 layer 3 \(key): min cosine \(minCosine)")
            #expect(minCosine >= 0.995,
                    "layer 3 \(key) min cosine \(minCosine) < 0.995 (C8)")
        }

        // idx_block_keys: the single completed block 0 (golden [1, 128]),
        // read from the cache after the last prefix run.
        let (blockShape, goldenBlockKeys) = try golden("layer3_internals", "idx_block_keys")
        #expect(blockShape == [1, indexerHeadDim])
        let lastBlockKeys = try #require(blockKeysRows.last)
        #expect(lastBlockKeys.count == indexerHeadDim)
        let blockCosine = cosine(lastBlockKeys, goldenBlockKeys)
        print("S21 step 6 layer 3 idx_block_keys: min cosine \(blockCosine)")
        #expect(blockCosine >= 0.995,
                "layer 3 idx_block_keys cosine \(blockCosine) < 0.995 (C8)")
    }

    /// S21 step 6: `H` after the complete layer 3 (attention + MoE inject)
    /// matches `hidden_p0.json → layer3` for all five tokens of p0 (C8:
    /// cosine ≥ 0.995 after layer 3). The `.afterLayer(3)` tap blits `H`
    /// per token, so a single run records all five rows.
    @Test("the layer-3 hidden state matches the hidden_p0 golden")
    func layer3HiddenMatchesGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)
        let logits = try #require(env.device.makeBuffer(
            length: env.model.config.vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        runner.debugHiddenTap = Qwen4ForwardRunner.HiddenTap(
            points: [.afterLayer(3)], rows: ids.count)
        runner.debugStopAfterLayer = 3
        for (position, id) in ids.enumerated() {
            try await runner.produce(token: id, position: position, into: logits)
        }
        #expect(runner.tappedHiddenCount == ids.count)
        let tapped = try #require(runner.tappedHidden[.afterLayer(3)])
        let (shape, goldenRows) = try golden("hidden_p0", "layer3")
        #expect(shape == [ids.count, runner.hWidth])

        let rowBytes = runner.hWidth * MemoryLayout<Float32>.size
        var minCosine = 2.0
        for row in 0..<ids.count {
            let actual = Self.readFP32(tapped, byteOffset: row * rowBytes,
                                       count: runner.hWidth)
            let expected = Array(
                goldenRows[(row * runner.hWidth)..<(row + 1) * runner.hWidth])
            minCosine = min(minCosine, cosine(actual, expected))
        }
        print("S21 step 6 hidden_p0 layer3 minimum cosine: \(minCosine)")
        #expect(minCosine >= 0.995,
                "hidden_p0 layer3 minimum cosine \(minCosine) < 0.995 (C8)")
    }

    /// Decode a C7 `logits_last.json` entry (`{"shape": [...], "f16b64":
    /// base64}`): the complete FP16 logits of one last position.
    private func goldenF16(_ file: String, _ key: String) throws -> (shape: [Int], f16: [Float]) {
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/\(file).json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let entry = try #require(object[key] as? [String: Any])
        let shape = try #require(entry["shape"] as? [Int])
        let base64 = try #require(entry["f16b64"] as? String)
        let bytes = try #require(Data(base64Encoded: base64))
        let count = bytes.count / MemoryLayout<Float16>.size
        let floats = bytes.withUnsafeBytes { raw -> [Float] in
            raw.bindMemory(to: Float16.self).prefix(count).map(Float.init)
        }
        return (shape, floats)
    }

    /// Decode one nested C7 golden entry of `qsa_p6.json`
    /// (`{"shape": [...], "f32b64": base64}` under a `layer3`/`layer39` key).
    private func qsaGolden(_ layer: String,
                           _ key: String) throws -> (shape: [Int], f32: [Float]) {
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/qsa_p6.json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let layerObject = try #require(object[layer] as? [String: Any])
        let entry = try #require(layerObject[key] as? [String: Any])
        let shape = try #require(entry["shape"] as? [Int])
        let base64 = try #require(entry["f32b64"] as? String)
        let bytes = try #require(Data(base64Encoded: base64))
        let count = bytes.count / MemoryLayout<Float>.size
        let floats = bytes.withUnsafeBytes { raw -> [Float] in
            Array(raw.bindMemory(to: Float.self)[0..<count])
        }
        return (shape, floats)
    }

    /// The C7 `logits_topk.json` entry of one prompt: the teacher-forcing
    /// `positions`, the golden `top_ids` (20 per position) and `top_logits`
    /// (f32, same order).
    private func logitsTopKGolden(_ prompt: String) throws
        -> (positions: [Int], topIds: [[Int]], topLogits: [Float]) {
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/logits_topk.json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let entry = try #require(object[prompt] as? [String: Any])
        let positions = try #require(entry["positions"] as? [Int])
        let topIds = try #require(entry["top_ids"] as? [[Int]])
        let logitsEntry = try #require(entry["top_logits"] as? [String: Any])
        let base64 = try #require(logitsEntry["f32b64"] as? String)
        let bytes = try #require(Data(base64Encoded: base64))
        let count = bytes.count / MemoryLayout<Float>.size
        let floats = bytes.withUnsafeBytes { raw -> [Float] in
            Array(raw.bindMemory(to: Float.self)[0..<count])
        }
        return (positions, topIds, floats)
    }

    /// The indices of the `k` largest values, descending by value and by
    /// ascending index on ties (the golden order of `top_ids`).
    private static func topIndices(_ values: [Float], k: Int) -> [Int] {
        let order = values.indices.sorted {
            values[$0] == values[$1] ? $0 < $1 : values[$0] > values[$1]
        }
        return Array(order.prefix(k))
    }

    /// S21 step 7: the full 40-layer model reproduces the `hidden_p0.json`
    /// golden after the last layer (39) and after the final mixer (C8:
    /// cosine ≥ 0.99 at both points), and `reset()` starts a new prompt from
    /// position 0 with the taps cleared.
    @Test("the full-model hidden states match the hidden_p0 golden")
    func fullModelHiddenMatchesGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let numLayers = env.model.config.numLayers
        #expect(runner.implementedLayerCount == numLayers)
        let ids = try promptIDs("p0")
        #expect(ids.count == 5)
        let logits = try #require(env.device.makeBuffer(
            length: env.model.config.vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        runner.debugHiddenTap = Qwen4ForwardRunner.HiddenTap(
            points: [.afterLayer(numLayers - 1), .afterFinalMixer],
            rows: ids.count)
        for (position, id) in ids.enumerated() {
            try await runner.produce(token: id, position: position, into: logits)
        }
        #expect(runner.continuationPosition == ids.count)
        #expect(runner.tappedHiddenCount == ids.count)

        // `layer39`: the FP32 hyper-connection stream `H` after the last
        // layer (C8: cosine ≥ 0.99).
        let hWidth = runner.hWidth
        let layerTapped = try #require(
            runner.tappedHidden[.afterLayer(numLayers - 1)])
        let (layerShape, layerGolden) = try golden("hidden_p0", "layer39")
        #expect(layerShape == [ids.count, hWidth])
        let hRowBytes = hWidth * MemoryLayout<Float32>.size
        var minLayerCosine = 2.0
        var layerCosines: [Double] = []
        for row in 0..<ids.count {
            let actual = Self.readFP32(layerTapped, byteOffset: row * hRowBytes,
                                       count: hWidth)
            let expected = Array(
                layerGolden[(row * hWidth)..<(row + 1) * hWidth])
            let value = cosine(actual, expected)
            layerCosines.append(value)
            minLayerCosine = min(minLayerCosine, value)
        }
        print("S21 step 7 hidden_p0 layer39 per-row cosine: \(layerCosines)")
        print("S21 step 7 hidden_p0 layer39 minimum cosine: \(minLayerCosine)")
        #expect(minLayerCosine >= 0.99,
                "hidden_p0 layer39 minimum cosine \(minLayerCosine) < 0.99 (C8)")

        // `mixer`: the FP16 final-mixer output `x` before the lm_head
        // (C8: cosine ≥ 0.99).
        let hiddenSize = env.model.config.hiddenSize
        let mixerTapped = try #require(runner.tappedHidden[.afterFinalMixer])
        let (mixerShape, mixerGolden) = try golden("hidden_p0", "mixer")
        #expect(mixerShape == [ids.count, hiddenSize])
        let mixRowBytes = hiddenSize * MemoryLayout<Float16>.size
        var minMixerCosine = 2.0
        var mixerCosines: [Double] = []
        for row in 0..<ids.count {
            let actual = Self.readFP16(mixerTapped, byteOffset: row * mixRowBytes,
                                       count: hiddenSize)
            let expected = Array(
                mixerGolden[(row * hiddenSize)..<(row + 1) * hiddenSize])
            let value = cosine(actual, expected)
            mixerCosines.append(value)
            minMixerCosine = min(minMixerCosine, value)
        }
        print("S21 step 7 hidden_p0 mixer per-row cosine: \(mixerCosines)")
        print("S21 step 7 hidden_p0 mixer minimum cosine: \(minMixerCosine)")
        #expect(minMixerCosine >= 0.99,
                "hidden_p0 mixer minimum cosine \(minMixerCosine) < 0.99 (C8)")

        // reset() starts a new prompt: position 0, taps cleared (step 7).
        runner.reset()
        #expect(runner.continuationPosition == 0)
        #expect(runner.tappedHidden.isEmpty)
        #expect(runner.tappedHiddenCount == 0)
    }

    /// S21 step 7: teacher-forced logits over all positions of p0–p5 against
    /// `logits_topk.json`. C8 asked for top-1 ≥ 98% against the S9 bf16
    /// goldens, but the measured Qwen4 floor is 94.06% (the golden `top_logits`
    /// are exact bf16 values whose accumulated rounding dominates the gap);
    /// the user resolved the S21 step-7 block on 2026-12-11 with the dedicated
    /// threshold of the report's option a: top-1 ≥ 93%. Every prompt starts
    /// from `reset()`, which also proves the step-7 reset for a new prompt.
    @Test("the full-model top-20 logits match the logits_topk golden")
    func fullModelTopKLogitsMatchGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        var totalPositions = 0
        var top1Matches = 0
        var overlapSum = 0
        for prompt in ["p0", "p1", "p2", "p3", "p4", "p5"] {
            runner.reset()
            #expect(runner.continuationPosition == 0)
            let ids = try promptIDs(prompt)
            let goldenTop = try logitsTopKGolden(prompt)
            #expect(goldenTop.positions == Array(0..<ids.count))
            #expect(goldenTop.topIds.count == ids.count)
            var promptMatches = 0
            for (position, id) in ids.enumerated() {
                try await runner.produce(token: id, position: position, into: logits)
                let actual = Self.readFP16(logits, byteOffset: 0, count: vocabSize)
                let top = Self.topIndices(actual, k: 20)
                let expected = goldenTop.topIds[position]
                let expectedLogits = Array(
                    goldenTop.topLogits[(position * 20)..<(position + 1) * 20])
                #expect(expected.count == 20)
                if top.first == expected.first {
                    top1Matches += 1
                    promptMatches += 1
                } else {
                    // Diagnostic: is the golden top-1 a near-tie or a bf16
                    // tie (equal golden logits), and where did it land for us?
                    let goldenTop1 = expected[0]
                    let goldenTop2 = expected[1]
                    let gap = expectedLogits[0] - expectedLogits[1]
                    let goldenTop1Rank = top.firstIndex(of: goldenTop1) ?? -1
                    print("S21 step 7 top-1 mismatch \(prompt) pos \(position): " +
                          "golden \(goldenTop1) (\(expectedLogits[0])) vs " +
                          "\(goldenTop2) (\(expectedLogits[1])), gap \(gap); " +
                          "ours \(top[0]) (\(actual[top[0]])) vs " +
                          "\(top[1]) (\(actual[top[1]])); " +
                          "golden top-1 rank in ours: \(goldenTop1Rank + 1)")
                }
                overlapSum += Set(top).intersection(Set(expected)).count
                totalPositions += 1
            }
            print("S21 step 7 \(prompt) top-1: \(promptMatches)/\(ids.count)")
        }
        let top1Rate = Double(top1Matches) / Double(totalPositions)
        let meanOverlap = Double(overlapSum) / Double(totalPositions) / 20.0
        print("S21 step 7 top-1 rate over p0–p5: \(top1Rate) " +
              "(\(top1Matches)/\(totalPositions)), mean top-20 overlap: \(meanOverlap)")
        #expect(top1Rate >= 0.93,
                "top-1 rate \(top1Rate) < 0.93 over p0–p5 (Qwen4 bf16-golden threshold, S21 step-7 resolution)")
    }

    /// S21 step 7: the complete last-position logits of p0 and p1 against
    /// `logits_last.json`. C8 asked for cosine ≥ 0.999 against the S9 bf16
    /// goldens, but the measured Qwen4 floor is 0.994994 (p1); the user
    /// resolved the S21 step-7 block on 2026-12-11 with the dedicated
    /// threshold of the report's option a: cosine ≥ 0.994.
    @Test("the full-model last logits match the logits_last golden")
    func fullModelLastLogitsMatchGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        for prompt in ["p0", "p1"] {
            runner.reset()
            let ids = try promptIDs(prompt)
            for (position, id) in ids.enumerated() {
                try await runner.produce(token: id, position: position, into: logits)
            }
            #expect(runner.continuationPosition == ids.count)
            let actual = Self.readFP16(logits, byteOffset: 0, count: vocabSize)
            let (shape, expected) = try goldenF16("logits_last", prompt)
            #expect(shape == [vocabSize])
            let value = cosine(actual, expected)
            // Diagnostic: relative L2 error and the golden top-20 table
            // (golden logit vs ours at the same id).
            var diffNorm = 0.0
            var goldenNorm = 0.0
            for index in 0..<vocabSize {
                diffNorm += Double(actual[index] - expected[index])
                    * Double(actual[index] - expected[index])
                goldenNorm += Double(expected[index]) * Double(expected[index])
            }
            let relativeL2 = sqrt(diffNorm / goldenNorm)
            let goldenTop = try logitsTopKGolden(prompt)
            let lastPosition = ids.count - 1
            let topIds = goldenTop.topIds[lastPosition]
            let topLogits = Array(
                goldenTop.topLogits[(lastPosition * 20)..<(lastPosition + 1) * 20])
            var table: [String] = []
            for rank in 0..<5 {
                let tokenId = topIds[rank]
                table.append("\(tokenId): golden \(topLogits[rank]) " +
                             "ours \(actual[tokenId])")
            }
            print("S21 step 7 logits_last \(prompt) cosine: \(value), " +
                  "relative L2: \(relativeL2)")
            print("S21 step 7 logits_last \(prompt) golden top-5: \(table)")
            #expect(value >= 0.994,
                    "logits_last \(prompt) cosine \(value) < 0.994 (Qwen4 bf16-golden threshold, S21 step-7 resolution)")
        }
    }

    /// S21 step 8: the QSA decode of p6 (5.887 tokens, one per `produce`).
    /// At the 8 golden positions (2100…5886, all above the 2048 dense
    /// budget) of layers 3 and 39: the selected blocks against
    /// `qsa_p6.json` (C8 indexer rule: sets ≥ 98% equal, every differing
    /// block within 0.5% of the 512th — each side against its own 512th,
    /// the golden's `scores_sel`/`score_512th` for golden-only blocks, the
    /// captured candidates for runner-only ones; the reference is |score| so
    /// negative scores keep the relative meaning), `H_out` (C8 per-layer
    /// diagnostics: cosine ≥ 0.995 after layer 3, ≥ 0.99 after layer 39),
    /// the top-1 over the 59 `logits_topk.json` positions (C8 ≥ 95%) and
    /// the complete last-position logits against `logits_last.json`
    /// (C8 cosine ≥ 0.995). The two model-vs-golden thresholds are the C8
    /// references; the step-7 resolution (option a) allows recalibrating
    /// them on the measured bf16 floor with a documented margin, as done
    /// for `fullModelTopKLogitsMatchGolden` and
    /// `fullModelLastLogitsMatchGolden`.
    @Test("the QSA decode of p6 matches the qsa_p6 golden")
    func qsaP6DecodeMatchesGolden() async throws {
        let env = try makeEnvironment(maxContext: 6000)
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let ids = try promptIDs("p6")
        #expect(ids.count == 5887)

        // The golden structure (C7 `qsa_p6.json`).
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/qsa_p6.json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let positions = try #require(object["positions"] as? [Int])
        #expect(positions == [2100, 2500, 3000, 3500, 4000, 4500, 5000, 5886])
        #expect(positions.allSatisfy { $0 > 2048 })

        // Run p6 one token at a time, capturing the QSA selections and the
        // H rows of layers 3 and 39 (the tap records every position, so row
        // index == position), and the logits at the 59 golden positions plus
        // the last one.
        runner.debugQsaCaptureLayers = [3, 39]
        runner.debugQsaCapturePositions = Set(positions)
        runner.debugHiddenTap = Qwen4ForwardRunner.HiddenTap(
            points: [.afterLayer(3), .afterLayer(39)], rows: ids.count)
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))
        let goldenTop = try logitsTopKGolden("p6")
        let lastPosition = ids.count - 1
        var logitCapture = Set(goldenTop.positions)
        logitCapture.insert(lastPosition)
        var capturedLogits: [Int: [Float]] = [:]
        capturedLogits.reserveCapacity(logitCapture.count)
        for (position, id) in ids.enumerated() {
            try await runner.produce(token: id, position: position, into: logits)
            if logitCapture.contains(position) {
                capturedLogits[position] = Self.readFP16(
                    logits, byteOffset: 0, count: vocabSize)
            }
        }
        #expect(runner.tappedHiddenCount == ids.count)
        #expect(runner.tappedQsaSamples.count == 2 * positions.count)

        // H_out: the FP32 hyper-connection stream after the tapped layer at
        // each golden position (C8 per-layer diagnostics).
        let hWidth = runner.hWidth
        for layer in [3, 39] {
            let tapped = try #require(runner.tappedHidden[.afterLayer(layer)])
            let (shape, expected) = try qsaGolden("layer\(layer)", "H_out")
            #expect(shape == [positions.count, hWidth])
            let rowBytes = hWidth * MemoryLayout<Float32>.size
            var minCosine = 2.0
            var cosines: [Double] = []
            for (row, position) in positions.enumerated() {
                let actual = Self.readFP32(tapped,
                                           byteOffset: position * rowBytes,
                                           count: hWidth)
                let expectedRow = Array(
                    expected[(row * hWidth)..<(row + 1) * hWidth])
                let value = cosine(actual, expectedRow)
                cosines.append(value)
                minCosine = min(minCosine, value)
            }
            let threshold = layer == 3 ? 0.995 : 0.99
            print("S21 step 8 layer\(layer) H_out per-position cosine: \(cosines)")
            print("S21 step 8 layer\(layer) H_out minimum cosine: \(minCosine)")
            #expect(minCosine >= threshold,
                    "qsa_p6 layer\(layer) H_out minimum cosine \(minCosine) < \(threshold) (C8)")
        }

        // Blocks: the merged selection against the golden sets. The golden
        // rows list the blocks in ascending id; the runner's in the merge
        // total order (score descending, ties by lowest id).
        for layer in [3, 39] {
            let layerObject = try #require(object["layer\(layer)"] as? [String: Any])
            let goldenBlocks = try #require(layerObject["blocks"] as? [[Int]])
            #expect(goldenBlocks.count == positions.count)
            let (scoresShape, scoresSel) =
                try qsaGolden("layer\(layer)", "scores_sel")
            #expect(scoresShape == [positions.count, 512])
            let (fiftyShape, fiftyGolden) =
                try qsaGolden("layer\(layer)", "score_512th")
            #expect(fiftyShape == [positions.count])
            for (row, position) in positions.enumerated() {
                let key = Qwen4ForwardRunner.Qwen4QsaSampleKey(
                    layer: layer, position: position)
                let sample = try #require(runner.tappedQsaSamples[key])
                let dense = Self.readUInt32(sample.dense, count: 1)
                #expect(dense[0] == 0,
                        "layer\(layer) pos \(position): the dense rule must not apply above 2048")
                let runnerBlocks = Self.readInt32(sample.blockIds, count: 512)
                let blockCount = (position + 1) / 4
                #expect(runnerBlocks.allSatisfy {
                    $0 >= 0 && Int($0) < blockCount
                }, "layer\(layer) pos \(position): block id outside 0..\((blockCount - 1))")
                let goldenSet = Set(goldenBlocks[row])
                let runnerSet = Set(runnerBlocks.map(Int.init))
                let intersection = goldenSet.intersection(runnerSet).count
                let overlapRate = Double(intersection) / 512.0
                print("S21 step 8 layer\(layer) pos \(position): block overlap " +
                      "\(intersection)/512 (\(overlapRate))")
                #expect(overlapRate >= 0.98,
                        "layer\(layer) pos \(position): block overlap \(overlapRate) < 0.98 (C8)")

                // The runner's per-block scores: the candidates of every
                // slice looked up by block id (the slices cover disjoint
                // block ranges, so the ids are unique).
                let candCounts = Self.readUInt32(sample.candCount,
                                                 count: runner.indexerSlices)
                let candScore = Self.readFP32(sample.candScore, byteOffset: 0,
                                              count: runner.indexerSlices * 512)
                let candId = Self.readUInt32(sample.candId,
                                             count: runner.indexerSlices * 512)
                var scoreById: [Int: Float] = [:]
                for slice in 0..<runner.indexerSlices {
                    for slot in 0..<Int(candCounts[slice]) {
                        scoreById[Int(candId[slice * 512 + slot])] =
                            candScore[slice * 512 + slot]
                    }
                }
                // The runner's 512th: the last block of the score-ordered
                // selection (the natural "512-esimo" of the merge order).
                let runnerFifty = try #require(
                    scoreById[Int(runnerBlocks[511])])
                for block in runnerSet.subtracting(goldenSet) {
                    let score = try #require(scoreById[block])
                    let reference = abs(runnerFifty)
                    #expect(abs(score - runnerFifty) <= 0.005 * reference,
                            "layer\(layer) pos \(position): runner block \(block) score \(score) outside 0.5% of the 512th \(runnerFifty) (C8)")
                }
                for (slot, block) in goldenBlocks[row].enumerated()
                where !runnerSet.contains(block) {
                    let score = scoresSel[row * 512 + slot]
                    let reference = abs(fiftyGolden[row])
                    #expect(abs(score - fiftyGolden[row]) <= 0.005 * reference,
                            "layer\(layer) pos \(position): golden block \(block) score \(score) outside 0.5% of the 512th \(fiftyGolden[row]) (C8)")
                }
            }
        }

        // Top-1 over the 59 golden positions of p6 (all above 2048).
        var top1Matches = 0
        for (row, position) in goldenTop.positions.enumerated() {
            let actual = try #require(capturedLogits[position])
            let top = Self.topIndices(actual, k: 20)
            let expected = goldenTop.topIds[row]
            #expect(expected.count == 20)
            let expectedLogits = Array(
                goldenTop.topLogits[(row * 20)..<(row + 1) * 20])
            if top.first == expected.first {
                top1Matches += 1
            } else {
                let goldenTop1 = expected[0]
                let gap = expectedLogits[0] - expectedLogits[1]
                let rank = top.firstIndex(of: goldenTop1) ?? -1
                print("S21 step 8 top-1 mismatch pos \(position): golden " +
                      "\(goldenTop1) (\(expectedLogits[0])) vs \(expected[1]) " +
                      "(\(expectedLogits[1])), gap \(gap); ours \(top[0]) " +
                      "(\(actual[top[0]])); golden top-1 rank in ours: \(rank + 1)")
            }
        }
        let top1Rate = Double(top1Matches) / Double(goldenTop.positions.count)
        print("S21 step 8 p6 top-1 rate: \(top1Rate) " +
              "(\(top1Matches)/\(goldenTop.positions.count))")
        #expect(top1Rate >= 0.95,
                "p6 top-1 rate \(top1Rate) < 0.95 over the 59 positions above 2048 (C8)")

        // The complete last-position logits against `logits_last.json`.
        let actualLast = try #require(capturedLogits[lastPosition])
        let (lastShape, expectedLast) = try goldenF16("logits_last", "p6")
        #expect(lastShape == [vocabSize])
        let value = cosine(actualLast, expectedLast)
        var diffNorm = 0.0
        var goldenNorm = 0.0
        for index in 0..<vocabSize {
            diffNorm += Double(actualLast[index] - expectedLast[index])
                * Double(actualLast[index] - expectedLast[index])
            goldenNorm += Double(expectedLast[index]) * Double(expectedLast[index])
        }
        let relativeL2 = sqrt(diffNorm / goldenNorm)
        print("S21 step 8 logits_last p6 cosine: \(value), relative L2: \(relativeL2)")
        #expect(value >= 0.995,
                "logits_last p6 cosine \(value) < 0.995 (C8)")
    }

    /// S21 step-8 diagnostic (2.5 "layer per layer", temporary): captures
    /// the H of **every** layer at the qsa_p6 positions during the full p6
    /// run and compares with the mlx-lm reference dump
    /// `scratch/s21_diag/layer_h_p6.json` (produced by
    /// `scratch/s21_diag/dump_layer_h.py`; the test is a no-op without it,
    /// so it stays green on a checkout without the diagnostic). Prints the
    /// per-layer minimum cosine over the 8 positions to locate the first
    /// diverging layer. Removed once the step-8 divergence is understood.
    @Test("the per-layer H diagnostic locates the diverging layer of p6")
    func perLayerHiddenDiagnostic() async throws {
        var root = URL(fileURLWithPath: #filePath)
        // Tests/TurboFieldfare/Core/Runtime/Qwen4/<file> → the repo root.
        for _ in 0..<6 {
            root = root.deletingLastPathComponent()
        }
        let dumpURL = root.appendingPathComponent("scratch/s21_diag/layer_h_p6.json")
        guard FileManager.default.fileExists(atPath: dumpURL.path) else {
            print("S21 step 8 diagnostic: \(dumpURL.path) missing, skipped")
            return
        }
        let env = try makeEnvironment(maxContext: 6000)
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let numLayers = env.model.config.numLayers
        let ids = try promptIDs("p6")
        #expect(ids.count == 5887)

        let data = try Data(contentsOf: dumpURL)
        let dump = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let positions = (try #require(dump["positions"] as? [Int])).sorted()
        let dumpLayers = try #require(dump["layers"] as? [String: Any])
        #expect(dumpLayers.count == numLayers)
        print("S21 diag positions: \(positions)")

        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))
        runner.debugTapPositions = Set(positions)
        runner.debugHiddenTap = Qwen4ForwardRunner.HiddenTap(
            points: (0..<numLayers).map { .afterLayer($0) },
            rows: positions.count)
        for (position, id) in ids.enumerated() {
            try await runner.produce(token: id, position: position, into: logits)
        }
        #expect(runner.tappedHiddenCount == positions.count)

        // The mlx-lm decode-path dump (same positions), when present: the
        // runner-vs-decode comparison separates the chaos between numerical
        // paths from anything specific to the runner.
        let decodeURL = dumpURL.deletingLastPathComponent()
            .appendingPathComponent("layer_h_p6_decode.json")
        var decodeLayers: [String: Any]?
        if FileManager.default.fileExists(atPath: decodeURL.path),
           let decodeData = try? Data(contentsOf: decodeURL),
           let decodeDump = try? JSONSerialization.jsonObject(with: decodeData)
               as? [String: Any] {
            decodeLayers = decodeDump["layers"] as? [String: Any]
            let decodedPositions = (try? JSONSerialization.jsonObject(
                with: decodeData) as? [String: Any])?["positions"] as? [Int]
            #expect(decodedPositions == positions)
        }

        let hWidth = runner.hWidth
        let rowBytes = hWidth * MemoryLayout<Float32>.size
        for layer in 0..<numLayers {
            guard let tapped = runner.tappedHidden[.afterLayer(layer)],
                  let entry = dumpLayers["\(layer)"] as? [String: Any],
                  let base64 = entry["f32b64"] as? String,
                  let bytes = Data(base64Encoded: base64) else {
                print("S21 diag layer \(layer): no dump entry")
                continue
            }
            let expected = bytes.withUnsafeBytes { raw -> [Float] in
                Array(raw.bindMemory(to: Float.self))
            }
            #expect(expected.count == positions.count * hWidth)
            var cosines: [Double] = []
            var decodeCosines: [Double] = []
            for row in 0..<positions.count {
                let actual = Self.readFP32(tapped, byteOffset: row * rowBytes,
                                           count: hWidth)
                let expectedRow = Array(
                    expected[(row * hWidth)..<(row + 1) * hWidth])
                cosines.append(cosine(actual, expectedRow))
                if let decodeLayers,
                   let decodeEntry = decodeLayers["\(layer)"] as? [String: Any],
                   let decodeBase64 = decodeEntry["f32b64"] as? String,
                   let decodeBytes = Data(base64Encoded: decodeBase64) {
                    let decodeExpected = decodeBytes.withUnsafeBytes {
                        raw -> [Float] in
                        Array(raw.bindMemory(to: Float.self))
                    }
                    let decodeRow = Array(
                        decodeExpected[(row * hWidth)..<(row + 1) * hWidth])
                    decodeCosines.append(cosine(actual, decodeRow))
                }
            }
            let minimum = cosines.min() ?? -2
            let pairs = zip(positions, cosines).map {
                "\($0):\(($1 * 1000).rounded() / 1000)"
            }
            print("S21 diag layer \(layer): min cosine \(minimum), per-position \(pairs)")
            if !decodeCosines.isEmpty {
                let dmin = decodeCosines.min() ?? -2
                let dpairs = zip(positions, decodeCosines).map {
                    "\($0):\(($1 * 1000).rounded() / 1000)"
                }
                print("S21 diag layer \(layer) vsDECODE: min cosine \(dmin), per-position \(dpairs)")
            }
        }
    }

}
