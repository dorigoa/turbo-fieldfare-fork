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

    /// S22 step 2: the chunked prefill of p0–p5 (the linear layers and the
    /// MoE on the whole chunk; the PLE and the attention still run one row at
    /// a time until steps 3–4) reproduces the S21 decode last-position logits
    /// (cosine ≥ 0.9999, the card's bound) and the goldens (the revised S21
    /// threshold: `logits_last` cosine ≥ 0.994 on p0/p1). A multi-chunk run
    /// of p4 (chunk 4) proves the chunk loop, the cache advance and the n-gram
    /// history across chunks. The top-1 comparisons are printed without a
    /// threshold: the asserted criterion is the cosine, and the golden
    /// top-1s inherit the S21 bf16-golden floor.
    @Test("the chunked prefill of p0–p5 matches the decode and the goldens")
    func chunkedPrefillMatchesDecodeAndGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        for prompt in ["p0", "p1", "p2", "p3", "p4", "p5"] {
            let ids = try promptIDs(prompt)
            // S21 decode reference: token by token, the last-position logits.
            runner.reset()
            for (position, id) in ids.enumerated() {
                try await runner.produce(token: id, position: position,
                                         into: logits)
            }
            let decodeLogits = Self.readFP16(logits, byteOffset: 0,
                                             count: vocabSize)

            // Chunked prefill: one chunk (the prompts are ≤ 39 tokens).
            runner.reset()
            let config = PrefillRuntimeConfig.defaultChunked
                .replacingChunkTokens(Qwen4ForwardRunner.maxPrefillChunkTokens)
            let result = try await runner.prefillChunked(
                tokens: ids[...], startPosition: 0, outputMode: .logits,
                config: config, into: logits, onProgress: { _ in })
            #expect(result.newPosition == ids.count)
            #expect(result.seed == .logitsWritten)
            #expect(runner.continuationPosition == ids.count)
            #expect(!runner.chunkCommitState.isDirty)
            let prefillLogits = Self.readFP16(logits, byteOffset: 0,
                                              count: vocabSize)
            let value = cosine(prefillLogits, decodeLogits)
            let decodeTop = Self.topIndices(decodeLogits, k: 1).first
            let prefillTop = Self.topIndices(prefillLogits, k: 1).first
            print("S22 step 2 \(prompt) prefill-vs-decode last-logits " +
                  "cosine: \(value), top-1 decode \(decodeTop ?? -1) vs " +
                  "prefill \(prefillTop ?? -1)")
            #expect(value >= 0.9999,
                    "\(prompt) prefill-vs-decode last-logits cosine \(value) < 0.9999 (S22 card)")

            // Golden: the last-position logits of p0/p1 against
            // `logits_last.json` (revised S21 threshold), and the
            // last-position top-1 of every prompt against `logits_topk.json`
            // (printed, no threshold).
            if prompt == "p0" || prompt == "p1" {
                let (shape, expected) = try goldenF16("logits_last", prompt)
                #expect(shape == [vocabSize])
                let goldenValue = cosine(prefillLogits, expected)
                print("S22 step 2 \(prompt) prefill-vs-golden logits_last " +
                      "cosine: \(goldenValue)")
                #expect(goldenValue >= 0.994,
                        "logits_last \(prompt) cosine \(goldenValue) < 0.994 (Qwen4 bf16-golden threshold, S21 step-7 resolution)")
            }
            let goldenTop = try logitsTopKGolden(prompt)
            let lastPosition = ids.count - 1
            let expectedTop = goldenTop.topIds[lastPosition].first
            print("S22 step 2 \(prompt) last top-1: golden \(expectedTop ?? -1) " +
                  "vs prefill \(prefillTop ?? -1)")
        }

        // Multi-chunk: p4 (39 tokens) in chunks of 4, ten chunks. The chunk
        // loop, the per-chunk cache advance and the n-gram history across
        // chunks must reproduce the decode last-position logits.
        runner.reset()
        let p4 = try promptIDs("p4")
        for (position, id) in p4.enumerated() {
            try await runner.produce(token: id, position: position, into: logits)
        }
        let p4Decode = Self.readFP16(logits, byteOffset: 0, count: vocabSize)
        runner.reset()
        let smallConfig = PrefillRuntimeConfig.defaultChunked
            .replacingChunkTokens(4)
        let multiResult = try await runner.prefillChunked(
            tokens: p4[...], startPosition: 0, outputMode: .logits,
            config: smallConfig, into: logits, onProgress: { _ in })
        #expect(multiResult.newPosition == p4.count)
        #expect(multiResult.seed == .logitsWritten)
        #expect(runner.continuationPosition == p4.count)
        let p4Prefill = Self.readFP16(logits, byteOffset: 0, count: vocabSize)
        let p4Value = cosine(p4Prefill, p4Decode)
        print("S22 step 2 p4 chunk-4 prefill-vs-decode last-logits " +
              "cosine: \(p4Value)")
        #expect(p4Value >= 0.9999,
                "p4 chunk-4 prefill-vs-decode last-logits cosine \(p4Value) < 0.9999 (S22 card)")
    }

    /// S22 step 4: the QSA chunked prefill of p6 (5.887 chat tokens,
    /// `maxContext` 6000) with blocks of 2.048 and of 512, against the
    /// token-by-token decode of S21. The selection is a function of the
    /// position alone (the kernels read the absolute position and the
    /// cache state at it), so the three runs must pick the very same
    /// blocks at the `qsa_p6.json` positions, in the very same total
    /// order, and the two chunkings must produce bit-identical final
    /// logits. Against the goldens the asserted criterion is the C8 p6
    /// one: the layer-3 block sets overlap ≥ 98% with `qsa_p6.json`
    /// (layer 39 reported), and the decode-vs-prefill last-logits cosine
    /// is ≥ 0.9999 (the card's threshold, via the S22 map). The
    /// last-position top-1 against `logits_topk.json` stays report-only:
    /// inside p6's deep layers even `mlx-lm` diverges from itself between
    /// numerical paths (C8 p6 entry, S21 step-8 resolution). The run
    /// takes ~20 minutes (the decode reference).
    @Test("the chunked QSA prefill of p6 is invariant and matches the decode")
    func chunkedQsaPrefillOfP6IsInvariant() async throws {
        let env = try makeEnvironment(maxContext: 6000)
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let ids = try promptIDs("p6")
        #expect(ids.count == 5887)
        let last = ids.count - 1

        let positions = [2100, 2500, 3000, 3500, 4000, 4500, 5000, 5886]
        let layers = [3, 39]
        runner.debugQsaCaptureLayers = Set(layers)
        runner.debugQsaCapturePositions = Set(positions)

        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        /// The merged block selection of every captured (layer, position).
        func selections()
            -> [Qwen4ForwardRunner.Qwen4QsaSampleKey: [Int32]] {
            var out: [Qwen4ForwardRunner.Qwen4QsaSampleKey: [Int32]] = [:]
            for (key, sample) in runner.tappedQsaSamples {
                out[key] = Self.readInt32(sample.blockIds, count: 512)
            }
            return out
        }
        /// The merged dense flag of every captured (layer, position).
        func denseFlags()
            -> [Qwen4ForwardRunner.Qwen4QsaSampleKey: UInt32] {
            var out: [Qwen4ForwardRunner.Qwen4QsaSampleKey: UInt32] = [:]
            for (key, sample) in runner.tappedQsaSamples {
                out[key] = Self.readUInt32(sample.dense, count: 1)[0]
            }
            return out
        }

        // Run 1: the S21 decode reference, one token per `produce`.
        runner.reset()
        for (position, id) in ids.enumerated() {
            try await runner.produce(token: id, position: position,
                                     into: logits)
        }
        let decodeLogits = Self.readFP16(logits, byteOffset: 0,
                                         count: vocabSize)
        let decodeSelections = selections()
        let decodeDense = denseFlags()
        #expect(decodeSelections.count == layers.count * positions.count)

        // Run 2: chunked prefill, blocks of 2.048 (three spans).
        runner.reset()
        let bigConfig = PrefillRuntimeConfig.defaultChunked
            .replacingChunkTokens(Qwen4ForwardRunner.maxPrefillChunkTokens)
        let bigClock = ContinuousClock()
        let bigStart = bigClock.now
        let bigResult = try await runner.prefillChunked(
            tokens: ids[...], startPosition: 0, outputMode: .logits,
            config: bigConfig, into: logits, onProgress: { _ in })
        let bigSeconds = Double((bigClock.now - bigStart).components.seconds)
            + Double((bigClock.now - bigStart).components.attoseconds) / 1e18
        #expect(bigResult.newPosition == ids.count)
        #expect(bigResult.seed == .logitsWritten)
        let prefillBig = Self.readFP16(logits, byteOffset: 0,
                                       count: vocabSize)
        let selectionsBig = selections()
        let denseBig = denseFlags()

        // Run 3: chunked prefill, blocks of 512 (twelve spans).
        runner.reset()
        let smallConfig = PrefillRuntimeConfig.defaultChunked
            .replacingChunkTokens(512)
        let smallClock = ContinuousClock()
        let smallStart = smallClock.now
        let smallResult = try await runner.prefillChunked(
            tokens: ids[...], startPosition: 0, outputMode: .logits,
            config: smallConfig, into: logits, onProgress: { _ in })
        let smallSeconds = Double((smallClock.now - smallStart).components.seconds)
            + Double((smallClock.now - smallStart).components.attoseconds) / 1e18
        #expect(smallResult.newPosition == ids.count)
        #expect(smallResult.seed == .logitsWritten)
        let prefillSmall = Self.readFP16(logits, byteOffset: 0,
                                         count: vocabSize)
        let selectionsSmall = selections()
        let denseSmall = denseFlags()
        print("S22 step 4 p6 prefill wall time: 2048-blocks \(bigSeconds) s, "
              + "512-blocks \(smallSeconds) s (test build)")

        // Invariance: the same selections, in the same total order, and
        // the same dense flags (0 above the dense region) in all three
        // runs; the two chunkings bit-identical final logits.
        for layer in layers {
            for position in positions {
                let key = Qwen4ForwardRunner.Qwen4QsaSampleKey(
                    layer: layer, position: position)
                let decode = try #require(decodeSelections[key])
                let big = try #require(selectionsBig[key])
                let small = try #require(selectionsSmall[key])
                #expect(big == decode,
                        "layer\(layer) pos \(position): the prefill-2048 selection differs from the decode")
                #expect(small == decode,
                        "layer\(layer) pos \(position): the prefill-512 selection differs from the decode")
                #expect(small == big,
                        "layer\(layer) pos \(position): the two chunkings pick different blocks")
                #expect(decodeDense[key] == 0,
                        "layer\(layer) pos \(position): the decode dense flag must be 0 above 2048")
                #expect(denseBig[key] == 0,
                        "layer\(layer) pos \(position): the prefill-2048 dense flag must be 0 above 2048")
                #expect(denseSmall[key] == 0,
                        "layer\(layer) pos \(position): the prefill-512 dense flag must be 0 above 2048")
            }
        }
        #expect(prefillBig == prefillSmall,
                "the two chunkings must produce bit-identical final logits")

        // Golden: the layer-3 block sets overlap ≥ 98% with
        // `qsa_p6.json` (C8 p6); layer 39 reported. The prefill-2048
        // selections are compared (they equal the decode and the
        // prefill-512 ones by the assertions above).
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/qsa_p6.json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let goldenPositions = try #require(object["positions"] as? [Int])
        #expect(goldenPositions == positions)
        for layer in layers {
            let layerObject = try #require(object["layer\(layer)"] as? [String: Any])
            let goldenBlocks = try #require(layerObject["blocks"] as? [[Int]])
            #expect(goldenBlocks.count == positions.count)
            var minOverlap = 1.0
            for (row, position) in positions.enumerated() {
                let key = Qwen4ForwardRunner.Qwen4QsaSampleKey(
                    layer: layer, position: position)
                let chosen = try #require(selectionsBig[key])
                let goldenSet = Set(goldenBlocks[row])
                let runnerSet = Set(chosen.map(Int.init))
                let overlap =
                    Double(goldenSet.intersection(runnerSet).count) / 512.0
                minOverlap = min(minOverlap, overlap)
                print("S22 step 4 layer\(layer) pos \(position): prefill "
                      + "block overlap \(Int(overlap * 512))/512 (\(overlap))")
            }
            print("S22 step 4 layer\(layer) minimum prefill block overlap: "
                  + "\(minOverlap)")
            if layer == 3 {
                #expect(minOverlap >= 0.98,
                        "qsa_p6 layer3 minimum prefill block overlap \(minOverlap) < 0.98 (C8 p6)")
            }
        }

        // The decode-vs-prefill last-logits cosine (the card's 0.9999
        // threshold, per the S22 map): the per-row attention dispatch is
        // bit-identical to the decode, so this must hold with room. The
        // last-position top-1 against `logits_topk.json` stays
        // report-only (C8 p6: the deep layers of p6 do not discriminate
        // against the bf16 goldens).
        let decodeCosine = cosine(prefillBig, decodeLogits)
        let smallDecodeCosine = cosine(prefillSmall, decodeLogits)
        print("S22 step 4 p6 prefill-vs-decode last-logits cosine: "
              + "2048-blocks \(decodeCosine), 512-blocks "
              + "\(smallDecodeCosine)")
        #expect(decodeCosine >= 0.9999,
                "p6 prefill-2048-vs-decode last-logits cosine \(decodeCosine) < 0.9999 (S22 card)")
        #expect(smallDecodeCosine >= 0.9999,
                "p6 prefill-512-vs-decode last-logits cosine \(smallDecodeCosine) < 0.9999 (S22 card)")
        let goldenTop = try logitsTopKGolden("p6")
        if let row = goldenTop.positions.firstIndex(of: last) {
            let expectedTop = goldenTop.topIds[row].first
            let decodeTop = Self.topIndices(decodeLogits, k: 1).first
            let prefillTop = Self.topIndices(prefillBig, k: 1).first
            print("S22 step 4 p6 last top-1 (report only): golden "
                  + "\(expectedTop ?? -1) vs decode \(decodeTop ?? -1) "
                  + "vs prefill \(prefillTop ?? -1)")
        }
    }

    /// The p6 records as plain text (`p6_nll.json` → `plain.ids`, 5.864
    /// tokens): the S21 note keeps behavioural comparisons off the chat
    /// user turn.
    private func p6PlainIDs() throws -> [Int32] {
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/p6_nll.json"))
        let object = try #require(
            try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let plain = try #require(object["plain"] as? [String: Any])
        return try #require(plain["ids"] as? [Int]).map(Int32.init)
    }

    /// S22 step 5 (D7): continuation and prefix reuse on the p6 records as
    /// plain text. A = the first 1.501 tokens (not a multiple of the 4-token
    /// QSA block, so the raw-key queue carries a partial block across the
    /// join), B = the next 600 (past the dense region: positions 2051–2100
    /// run the sparse QSA). Chunks of 512. prefill(A + B), prefill(A) then
    /// prefill(B), the snapshot of A restored then prefill(B), and the
    /// snapshot of A restored then B decoded token by token must give the
    /// same last logits (cosine ≥ 0.9999, the card); a rewind target without
    /// a snapshot, and any target after `reset()`, throws.
    @Test("the Qwen4 prefill continues at the tail and rewinds to a prefix snapshot")
    func chunkedPrefillContinuesAndRewinds() async throws {
        let env = try makeEnvironment(maxContext: 2304)
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let plain = try p6PlainIDs()
        let a = Array(plain[0..<1501])
        let b = Array(plain[1501..<2101])
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))
        let config = PrefillRuntimeConfig.defaultChunked.replacingChunkTokens(512)
        func prefill(_ ids: [Int32], at start: Int) async throws -> [Float] {
            let result = try await runner.prefillChunked(
                tokens: ids[...], startPosition: start, outputMode: .logits,
                config: config, into: logits, onProgress: { _ in })
            #expect(result.newPosition == start + ids.count)
            return Self.readFP16(logits, byteOffset: 0, count: vocabSize)
        }
        func snapshotPositions() -> [Int] {
            runner.cache.storedSnapshots.map(\.position)
        }

        // 1. prefill(A + B) in one call.
        runner.reset()
        let whole = try await prefill(a + b, at: 0)
        #expect(snapshotPositions() == [a.count + b.count])

        // 2. prefill(A), then prefill(B) at the tail.
        runner.reset()
        #expect(snapshotPositions().isEmpty, "reset drops the snapshots")
        _ = try await prefill(a, at: 0)
        #expect(snapshotPositions() == [a.count])
        let continued = try await prefill(b, at: a.count)
        #expect(snapshotPositions() == [a.count, a.count + b.count])

        // 3. Rewind to the snapshot of A, then prefill(B) again.
        try runner.rewind(to: a.count)
        #expect(runner.continuationPosition == a.count)
        #expect(snapshotPositions() == [a.count],
                "the snapshot past the rewind target is dropped")
        let rewound = try await prefill(b, at: a.count)

        // 4. Rewind to A again, then decode B one token at a time.
        try runner.rewind(to: a.count)
        for (offset, id) in b.enumerated() {
            try await runner.produce(token: id, position: a.count + offset,
                                     into: logits)
        }
        let decoded = Self.readFP16(logits, byteOffset: 0, count: vocabSize)

        for (label, values) in [("prefill(A) then prefill(B)", continued),
                                ("rewind to A then prefill(B)", rewound),
                                ("rewind to A then decode(B)", decoded)] {
            let c = cosine(values, whole)
            print("S22 step 5 \(label) vs prefill(A + B): last-logits cosine "
                  + "\(c), bit-identical \(values == whole)")
            #expect(c >= 0.9999,
                    "\(label) vs prefill(A + B): cosine \(c) < 0.9999 (S22 card)")
        }

        // 5. Targets without a snapshot throw; reset drops every snapshot.
        #expect(throws: QwenRewindError.rewindUnsupported(position: a.count + 1)) {
            try runner.rewind(to: a.count + 1)
        }
        #expect(throws: QwenRewindError.rewindUnsupported(position: 0)) {
            try runner.rewind(to: 0)
        }
        #expect(runner.continuationPosition == a.count + b.count,
                "a refused rewind leaves the state untouched")
        runner.reset()
        #expect(throws: QwenRewindError.rewindUnsupported(position: a.count)) {
            try runner.rewind(to: a.count)
        }
    }

    /// Holds the runner and the logits buffer for a child task (the runner
    /// is `@unchecked Sendable`; the buffer is only read after the task).
    private final class PrefillJob: @unchecked Sendable {
        let runner: any ChunkedPrefillRunner
        let logits: MTLBuffer
        init(runner: any ChunkedPrefillRunner, logits: MTLBuffer) {
            self.runner = runner
            self.logits = logits
        }
    }

    /// S22 step 6: the runner is a `ChunkedPrefillRunner` (driven here
    /// through the protocol), and a cancelled prefill stops between chunks:
    /// the chunks already run stay committed in the cache, no prefix
    /// snapshot is stored, the runner refuses a further prefill until
    /// `reset()`, and after the reset the same prefill gives the same logits
    /// as an uninterrupted one.
    @Test("a cancelled Qwen4 chunked prefill stops between chunks and needs a reset")
    func chunkedPrefillCancellation() async throws {
        let env = try makeEnvironment(maxContext: 2048)
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let ids = Array(try p6PlainIDs()[0..<1024])
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))
        let config = PrefillRuntimeConfig.defaultChunked.replacingChunkTokens(256)
        let job = PrefillJob(runner: runner, logits: logits)

        runner.reset()
        _ = try await job.runner.prefillChunked(
            tokens: ids[...], startPosition: 0, outputMode: .logits,
            config: config, into: logits, onProgress: { _ in })
        let reference = Self.readFP16(logits, byteOffset: 0, count: vocabSize)

        runner.reset()
        let task = Task { () async throws -> PrefillResult in
            try await job.runner.prefillChunked(
                tokens: ids[...], startPosition: 0, outputMode: .logits,
                config: config, into: job.logits,
                onProgress: { completed in
                    // Cancel this task once the first chunk is committed.
                    if completed == 256 {
                        withUnsafeCurrentTask { $0?.cancel() }
                    }
                })
        }
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
        #expect(runner.cache.position == 256,
                "the first chunk stays committed, the rest never ran")
        #expect(runner.cache.storedSnapshots.isEmpty,
                "an interrupted prefill stores no prefix snapshot")
        await #expect(throws: PrefillError.self) {
            _ = try await job.runner.prefillChunked(
                tokens: ids[256...], startPosition: 256, outputMode: .logits,
                config: config, into: logits, onProgress: { _ in })
        }

        runner.reset()
        _ = try await job.runner.prefillChunked(
            tokens: ids[...], startPosition: 0, outputMode: .logits,
            config: config, into: logits, onProgress: { _ in })
        let again = Self.readFP16(logits, byteOffset: 0, count: vocabSize)
        print("S22 step 6 prefill after a cancelled one: bit-identical "
              + "\(again == reference), cosine \(cosine(again, reference))")
        #expect(again == reference,
                "a prefill after reset matches the uninterrupted prefill")
    }

    /// S22 step 6 (report): the memory of the runner's work buffers, which
    /// carry `maxPrefillChunkTokens` rows for the chunked prefill (decode
    /// uses row 0). Every `MTLBuffer` stored property is summed (the shared
    /// expert blobs and the cache reported apart); the per-token figure is
    /// that total over 2.048 rows, an upper bound since a few small buffers
    /// are decode-only.
    @Test("the Qwen4 chunk work buffers (report)")
    func chunkWorkBufferMemory() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let directory = try #require(Qwen4TestResources.modelURL)
        let model = try Model.load(directoryURL: directory, device: device)
        let context = try MetalContext()
        let before = context.device.currentAllocatedSize
        let runner = try Qwen4ForwardRunner(model: model, context: context,
                                            maxContext: 2048)
        let after = context.device.currentAllocatedSize
        var work: [(String, Int)] = []
        var sharedBlobs = 0
        for child in Mirror(reflecting: runner).children {
            if let buffer = child.value as? MTLBuffer {
                work.append((child.label ?? "?", buffer.length))
            } else if let buffers = child.value as? [MTLBuffer] {
                sharedBlobs += buffers.reduce(0) { $0 + $1.length }
            }
        }
        var cacheBytes = 0
        for child in Mirror(reflecting: runner.cache).children {
            if let buffer = child.value as? MTLBuffer {
                cacheBytes += buffer.length
            } else if let buffers = child.value as? [MTLBuffer] {
                cacheBytes += buffers.reduce(0) { $0 + $1.length }
            }
        }
        let total = work.reduce(0) { $0 + $1.1 }
        let mib = { (bytes: Int) in Double(bytes) / 1_048_576 }
        print("S22 step 6 work buffers: \(work.count) buffers, \(total) B "
              + "(\(mib(total)) MiB) at \(Qwen4ForwardRunner.maxPrefillChunkTokens) "
              + "rows, \(total / Qwen4ForwardRunner.maxPrefillChunkTokens) B per row")
        for (name, bytes) in work.sorted(by: { $0.1 > $1.1 }).prefix(8) {
            print("S22 step 6 work buffer \(name): \(bytes) B (\(mib(bytes)) MiB)")
        }
        print("S22 step 6 shared expert blobs: \(sharedBlobs) B (\(mib(sharedBlobs)) MiB); "
              + "cache at maxContext 2048: \(cacheBytes) B (\(mib(cacheBytes)) MiB); "
              + "device allocation across the runner init: \(after - before) B "
              + "(\(mib(after - before)) MiB)")
        #expect(total > 0)
    }

    /// S22 step 7 (report, no threshold): the chunked prefill speed at 2K
    /// and 6K tokens with 2.048-token chunks, on the p6 records as plain text
    /// (the first 2.048 tokens, then all 5.864). Each length runs twice from
    /// `reset()`: the first run also pages the expert files in, the second
    /// is warm. Wall time from the call to its return (the logits written),
    /// in whatever build `Scripts/test.sh` makes (debug: S29 speeds up, S30
    /// measures in release).
    @Test("the Qwen4 chunked prefill speed at 2K and 6K tokens (report)")
    func chunkedPrefillSpeed() async throws {
        let env = try makeEnvironment(maxContext: 6000)
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let plain = try p6PlainIDs()
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))
        let config = PrefillRuntimeConfig.defaultChunked.replacingChunkTokens(2048)
        let clock = ContinuousClock()
        for count in [2048, plain.count] {
            var seconds: [Double] = []
            for _ in 0..<2 {
                runner.reset()
                let started = clock.now
                let result = try await runner.prefillChunked(
                    tokens: plain[0..<count], startPosition: 0,
                    outputMode: .logits, config: config, into: logits,
                    onProgress: { _ in })
                let elapsed = clock.now - started
                #expect(result.newPosition == count)
                let parts = elapsed.components
                seconds.append(Double(parts.seconds)
                               + Double(parts.attoseconds) / 1e18)
            }
            let runs = seconds.enumerated().map { index, value in
                "run \(index + 1) \(value) s (\(Double(count) / value) token/s)"
            }.joined(separator: ", ")
            print("S22 step 7 prefill of \(count) tokens, chunks of 2048 "
                  + "(test build): \(runs)")
        }
    }

    /// The per-position outputs of one full p6 decode run (step 8).
    private struct P6Decode {
        /// Top-1 id (first maximum) of the logits at every position.
        var argmax: [Int]
        /// Teacher-forced next-token NLL at positions `0..<count-1`.
        var nll: [Float]
        /// Whether the top-1 at each of those positions is the next token.
        var hit: [Bool]
        /// Full logits row captured at the requested positions.
        var logits: [Int: [Float]]
        /// Mean `produce` time (ms) over the last 100 positions (~5.800
        /// tokens of context, step 10).
        var lateMsPerToken: Double
    }

    /// Top-1 id (first maximum, the golden tie order) of the runner's FP16
    /// logits buffer and — when `target` is non-nil — the teacher-forced
    /// next-token NLL (FP32 log-softmax over the whole vocabulary) and the
    /// top-1 hit. Reads the buffer in place; no copy of the row.
    private static func scoreLogits(
        _ buffer: MTLBuffer, vocabSize: Int, target: Int?
    ) -> (argmax: Int, nll: Float, hit: Bool) {
        let raw = UnsafeRawBufferPointer(
            start: buffer.contents(), count: buffer.length)
        func value(_ i: Int) -> Float {
            Float(raw.load(fromByteOffset: i * MemoryLayout<Float16>.size,
                           as: Float16.self))
        }
        var maxVal = -Float.infinity
        var best = 0
        for i in 0..<vocabSize {
            let v = value(i)
            if v > maxVal { maxVal = v; best = i }
        }
        guard let target else { return (best, 0, false) }
        var sumExp = 0.0
        let maxD = Double(maxVal)
        for i in 0..<vocabSize {
            sumExp += exp(Double(value(i)) - maxD)
        }
        let logProb = Double(value(target)) - (maxD + log(sumExp))
        return (best, Float(-logProb), best == target)
    }

    /// Runs the whole p6 prompt one token per `produce`, scoring the runner's
    /// logits at every position. `capture` selects the positions whose full
    /// logits row is kept; `score` also computes the teacher-forced
    /// next-token NLL (positions `0..<count-1`). The runner's QSA samples,
    /// hidden taps and dense flags are read by the caller after the run.
    private func runP6Decode(
        _ runner: Qwen4ForwardRunner, ids: [Int32], logits: MTLBuffer,
        vocabSize: Int, capture: Set<Int>, score: Bool
    ) async throws -> P6Decode {
        var argmax: [Int] = []
        argmax.reserveCapacity(ids.count)
        var nll: [Float] = []
        var hit: [Bool] = []
        var captured: [Int: [Float]] = [:]
        let last = ids.count - 1
        let clock = ContinuousClock()
        var lateTime = Duration.zero
        let lateStart = max(0, ids.count - 100)
        for (t, id) in ids.enumerated() {
            let start = clock.now
            try await runner.produce(token: id, position: t, into: logits)
            if t >= lateStart { lateTime += clock.now - start }
            let target = (score && t < last) ? Int(ids[t + 1]) : nil
            let scored = Self.scoreLogits(logits, vocabSize: vocabSize,
                                          target: target)
            argmax.append(scored.argmax)
            if target != nil {
                nll.append(scored.nll)
                hit.append(scored.hit)
            }
            if capture.contains(t) {
                captured[t] = Self.readFP16(logits, byteOffset: 0,
                                            count: vocabSize)
            }
        }
        let lateMs = Double(lateTime.components.seconds) * 1000
            + Double(lateTime.components.attoseconds) / 1e15
        return P6Decode(argmax: argmax, nll: nll, hit: hit, logits: captured,
                        lateMsPerToken: lateMs / Double(ids.count - lateStart))
    }

    /// One set of the `p6_nll.json` mlx-lm reference (all positions or those
    /// past 2048): the position count, the mean NLL and the top-1 rate.
    private func p6NllSet(_ object: [String: Any], _ sequence: String,
                          _ key: String) throws
        -> (count: Int, meanNll: Double, top1: Double) {
        let sequenceObject = try #require(object[sequence] as? [String: Any])
        let entry = try #require(sequenceObject[key] as? [String: Any])
        let count = try #require((entry["positions"] as? NSNumber)?.intValue)
        let meanNll = try #require((entry["mean_nll"] as? NSNumber)?.doubleValue)
        let top1 = try #require((entry["top1_rate"] as? NSNumber)?.doubleValue)
        return (count, meanNll, top1)
    }

    /// S21 step 8 (user decision 2026-12-11, option b + behaviour check; NLL
    /// reference moved to the plain-text records on 2026-12-11, S21 report,
    /// block (c) resolution): the QSA decode of p6 (5.887 tokens, one per
    /// `produce`). Against the bf16 goldens the deep layers of p6 are chaos
    /// between numerical paths, so the asserted criteria are the robust ones
    /// of the C8 p6 entry: the layer-3 indexer sets (≥ 98%) and `H_out`
    /// (≥ 0.995) against `qsa_p6.json`; the dense rule, i.e. the QSA path
    /// active at every position past the dense region; `reset()`;
    /// determinism (a second run over the first 2.200 tokens, dense region
    /// and QSA, bit-identical to the first); and the teacher-forced
    /// next-token behaviour against `p6_nll.json` (mean NLL within 0.02 nat
    /// per token, top-1 no more than 1 point lower, on all positions and on
    /// those past 2048) on the records of p6 as plain text (5.864 tokens,
    /// QSA active past 2050). Inside the chat user turn of p6 the model's
    /// next-token distribution is degenerate and mlx-lm's own NLL moves by
    /// ~0.1 nat between bf16 and FP32 or prefill and decode, so the chat NLL
    /// is printed without a threshold, like the 0.5% score rule, the
    /// layer-39 numbers, the top-1 against the golden and the last-position
    /// logit cosine.
    @Test("the QSA decode of p6 matches the golden and the mlx-lm NLL reference")
    func qsaP6DecodeMatchesGolden() async throws {
        let env = try makeEnvironment(maxContext: 6000)
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let ids = try promptIDs("p6")
        #expect(ids.count == 5887)
        let last = ids.count - 1

        // The golden structures (C7 `qsa_p6.json`, C8 `p6_nll.json`).
        let data = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/qsa_p6.json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let positions = try #require(object["positions"] as? [Int])
        #expect(positions == [2100, 2500, 3000, 3500, 4000, 4500, 5000, 5886])
        #expect(positions.allSatisfy { $0 > 2048 })

        let nllData = try Data(contentsOf: Qwen4TestResources.fixtures
            .appendingPathComponent("model/p6_nll.json"))
        let nllObject = try JSONSerialization.jsonObject(with: nllData) as! [String: Any]
        let plainAll = try p6NllSet(nllObject, "plain", "all")
        let plainBeyond = try p6NllSet(nllObject, "plain", "beyond_2048")
        let chatAll = try p6NllSet(nllObject, "chat", "all")
        let chatBeyond = try p6NllSet(nllObject, "chat", "beyond_2048")
        let plainObject = try #require(nllObject["plain"] as? [String: Any])
        let plainIDs = try #require(plainObject["ids"] as? [Int]).map(Int32.init)
        #expect(plainIDs.count == plainAll.count + 1)
        #expect(plainIDs.count <= 6000)

        // The logits of the 59 `logits_topk.json` positions plus the last one,
        // for the report-only top-1 and last-logit diagnostics.
        let goldenTop = try logitsTopKGolden("p6")
        var logitCapture = Set(goldenTop.positions)
        logitCapture.insert(last)

        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))
        let denseFlags = try #require(env.device.makeBuffer(
            length: runner.maxContext * MemoryLayout<UInt32>.size,
            options: .storageModeShared))

        // ---- Run 1: the full p6 with every capture. ----
        runner.debugQsaCaptureLayers = [3, 39]
        runner.debugQsaCapturePositions = Set(positions)
        runner.debugTapPositions = Set(positions)
        runner.debugHiddenTap = Qwen4ForwardRunner.HiddenTap(
            points: [.afterLayer(3), .afterLayer(39)], rows: positions.count)
        runner.debugDenseFlags = denseFlags

        let run1 = try await runP6Decode(
            runner, ids: ids, logits: logits, vocabSize: vocabSize,
            capture: logitCapture, score: true)
        #expect(runner.tappedHiddenCount == positions.count)
        #expect(runner.tappedQsaSamples.count == 2 * positions.count)
        print("S21 step 8 decode time per token over the last 100 positions " +
              "of p6 (test build, run 1 with captures): \(run1.lateMsPerToken) ms")

        // H_out: layer 3 asserted (C8 p6 ≥ 0.995), layer 39 reported only.
        let hWidth = runner.hWidth
        let rowBytes = hWidth * MemoryLayout<Float32>.size
        for layer in [3, 39] {
            let tapped = try #require(runner.tappedHidden[.afterLayer(layer)])
            let (shape, expected) = try qsaGolden("layer\(layer)", "H_out")
            #expect(shape == [positions.count, hWidth])
            var minCosine = 2.0
            var cosines: [Double] = []
            for row in 0..<positions.count {
                let actual = Self.readFP32(tapped, byteOffset: row * rowBytes,
                                           count: hWidth)
                let expectedRow = Array(
                    expected[(row * hWidth)..<(row + 1) * hWidth])
                let value = cosine(actual, expectedRow)
                cosines.append(value)
                minCosine = min(minCosine, value)
            }
            print("S21 step 8 layer\(layer) H_out per-position cosine: \(cosines)")
            print("S21 step 8 layer\(layer) H_out minimum cosine: \(minCosine)")
            if layer == 3 {
                #expect(minCosine >= 0.995,
                        "qsa_p6 layer3 H_out minimum cosine \(minCosine) < 0.995 (C8 p6)")
            }
        }

        // Blocks: layer 3 asserted (overlap ≥ 98%), layer 39 reported; the
        // 0.5% score rule is reported without a threshold (the golden's
        // `score_512th` is the score of the largest block id, not the minimum
        // selected, so the rule is not a sound discriminator on p6).
        var scoreRuleViolations = 0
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
            var minOverlap = 1.0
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
                let overlapRate = Double(goldenSet.intersection(runnerSet).count) / 512.0
                minOverlap = min(minOverlap, overlapRate)
                print("S21 step 8 layer\(layer) pos \(position): block overlap " +
                      "\(Int(overlapRate * 512))/512 (\(overlapRate))")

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
                let runnerFifty = try #require(scoreById[Int(runnerBlocks[511])])
                for block in runnerSet.subtracting(goldenSet) {
                    let score = try #require(scoreById[block])
                    if abs(score - runnerFifty) > 0.005 * abs(runnerFifty) {
                        scoreRuleViolations += 1
                    }
                }
                for (slot, block) in goldenBlocks[row].enumerated()
                where !runnerSet.contains(block) {
                    let score = scoresSel[row * 512 + slot]
                    if abs(score - fiftyGolden[row]) > 0.005 * abs(fiftyGolden[row]) {
                        scoreRuleViolations += 1
                    }
                }
            }
            print("S21 step 8 layer\(layer) minimum block overlap: \(minOverlap)")
            if layer == 3 {
                #expect(minOverlap >= 0.98,
                        "qsa_p6 layer3 minimum block overlap \(minOverlap) < 0.98 (C8 p6)")
            }
        }
        print("S21 step 8 0.5% score-rule violations (report only): \(scoreRuleViolations)")

        // Dense rule: the QSA path is active at every position past the dense
        // region. The merge kernel sets dense = 1 iff nc = (p+1)/4 ≤ 512, i.e.
        // p ≤ 2050, so QSA (dense = 0) runs from p = 2051 on; "QSA active past
        // 2048" is verified as the rule holding at every position.
        let dense = Self.readUInt32(denseFlags, count: ids.count)
        var denseMismatches = 0
        var qsaPast2048Violations = 0
        for (p, flag) in dense.enumerated() {
            let expected: UInt32 = ((p + 1) / 4 <= 512) ? 1 : 0
            if flag != expected { denseMismatches += 1 }
            if p > 2048 && expected == 0 && flag != 0 { qsaPast2048Violations += 1 }
        }
        #expect(denseMismatches == 0,
                "dense flag rule violated at \(denseMismatches) positions")
        #expect(qsaPast2048Violations == 0,
                "QSA not active at \(qsaPast2048Violations) positions past 2048")
        print("S21 step 8 dense rule: \(denseMismatches) mismatches; first sparse " +
              "position \(dense.firstIndex { $0 == 0 } ?? -1)")

        // Teacher-forced next-token NLL of the chat p6 (report only: the
        // chat user turn is a degenerate regime, see the doc comment).
        let beyondStart = 2049  // positions t > 2048
        func nllSummary(_ run: P6Decode) -> (all: Double, top1All: Double,
                                              beyond: Double, top1Beyond: Double,
                                              countAll: Int, countBeyond: Int) {
            let nllBeyond = Array(run.nll[beyondStart...])
            let hitBeyond = Array(run.hit[beyondStart...])
            return (Double(run.nll.reduce(0, +)) / Double(run.nll.count),
                    Double(run.hit.filter { $0 }.count) / Double(run.hit.count),
                    Double(nllBeyond.reduce(0, +)) / Double(nllBeyond.count),
                    Double(hitBeyond.filter { $0 }.count) / Double(hitBeyond.count),
                    run.nll.count, nllBeyond.count)
        }
        let chatNll = nllSummary(run1)
        #expect(chatNll.countAll == chatAll.count)
        #expect(chatNll.countBeyond == chatBeyond.count)
        print("S21 step 8 chat p6 NLL (report only) all: mean \(chatNll.all) " +
              "(mlx-lm \(chatAll.meanNll)), top-1 \(chatNll.top1All) (mlx-lm \(chatAll.top1))")
        print("S21 step 8 chat p6 NLL (report only) beyond 2048: mean " +
              "\(chatNll.beyond) (mlx-lm \(chatBeyond.meanNll)), top-1 " +
              "\(chatNll.top1Beyond) (mlx-lm \(chatBeyond.top1))")

        // Report-only diagnostics: top-1 against the golden and the
        // last-position logit cosine (chaos between numerical paths, no
        // threshold on p6).
        var top1Matches = 0
        for (row, position) in goldenTop.positions.enumerated() {
            let actual = try #require(run1.logits[position])
            let top = Self.topIndices(actual, k: 20)
            if top.first == goldenTop.topIds[row].first { top1Matches += 1 }
        }
        let goldenTop1Rate = Double(top1Matches) / Double(goldenTop.positions.count)
        print("S21 step 8 p6 top-1 vs golden (report only): \(goldenTop1Rate) " +
              "(\(top1Matches)/\(goldenTop.positions.count))")

        let actualLast = try #require(run1.logits[last])
        let (lastShape, expectedLast) = try goldenF16("logits_last", "p6")
        #expect(lastShape == [vocabSize])
        let lastCosine = cosine(actualLast, expectedLast)
        print("S21 step 8 logits_last p6 cosine (report only): \(lastCosine)")

        // State kept from run 1 for the determinism check of run 3.
        var qsaBlocks1: [Int: [Int32]] = [:]
        for position in positions {
            let sample = try #require(runner.tappedQsaSamples[
                Qwen4ForwardRunner.Qwen4QsaSampleKey(layer: 3, position: position)])
            qsaBlocks1[position] = Self.readInt32(sample.blockIds, count: 512)
        }
        let dense1 = Array(dense)

        runner.reset()
        #expect(runner.tappedHiddenCount == 0)
        #expect(runner.tappedQsaSamples.isEmpty)

        // ---- Run 2: the records of p6 as plain text, NLL asserted. ----
        runner.debugHiddenTap = nil
        runner.debugTapPositions = nil
        runner.debugQsaCaptureLayers = []
        runner.debugQsaCapturePositions = []
        runner.debugDenseFlags = nil
        let plainRun = try await runP6Decode(
            runner, ids: plainIDs, logits: logits, vocabSize: vocabSize,
            capture: [], score: true)
        let plainNll = nllSummary(plainRun)
        print("S21 step 8 decode time per token over the last 100 positions " +
              "of plain p6 (~5.800 tokens of context, test build, no captures): " +
              "\(plainRun.lateMsPerToken) ms")
        #expect(plainNll.countAll == plainAll.count)
        #expect(plainNll.countBeyond == plainBeyond.count)
        print("S21 step 8 plain p6 NLL all: mean \(plainNll.all) (mlx-lm " +
              "\(plainAll.meanNll)), top-1 \(plainNll.top1All) (mlx-lm \(plainAll.top1))")
        print("S21 step 8 plain p6 NLL beyond 2048: mean \(plainNll.beyond) " +
              "(mlx-lm \(plainBeyond.meanNll)), top-1 \(plainNll.top1Beyond) " +
              "(mlx-lm \(plainBeyond.top1))")
        #expect(abs(plainNll.all - plainAll.meanNll) <= 0.02,
                "plain p6 mean NLL (all) \(plainNll.all) differs from mlx-lm \(plainAll.meanNll) by more than 0.02 nat (C8 p6)")
        #expect(abs(plainNll.beyond - plainBeyond.meanNll) <= 0.02,
                "plain p6 mean NLL (beyond 2048) \(plainNll.beyond) differs from mlx-lm \(plainBeyond.meanNll) by more than 0.02 nat (C8 p6)")
        #expect(plainNll.top1All >= plainAll.top1 - 0.01,
                "plain p6 top-1 (all) \(plainNll.top1All) is more than 1 point below mlx-lm \(plainAll.top1) (C8 p6)")
        #expect(plainNll.top1Beyond >= plainBeyond.top1 - 0.01,
                "plain p6 top-1 (beyond 2048) \(plainNll.top1Beyond) is more than 1 point below mlx-lm \(plainBeyond.top1) (C8 p6)")

        // ---- Run 3: determinism, the first 2.200 tokens of p6 again. ----
        // 2.200 covers the dense region (≤ 2050), the QSA onset, the golden
        // QSA position 2100 and two of the captured logit positions.
        let prefixCount = 2200
        runner.reset()
        runner.debugQsaCaptureLayers = [3, 39]
        runner.debugQsaCapturePositions = Set(positions)
        runner.debugDenseFlags = denseFlags
        let prefixCapture = Set(logitCapture.filter { $0 < prefixCount })
        #expect(!prefixCapture.isEmpty)
        let run3 = try await runP6Decode(
            runner, ids: Array(ids.prefix(prefixCount)), logits: logits,
            vocabSize: vocabSize, capture: prefixCapture, score: false)
        let prefixPositions = positions.filter { $0 < prefixCount }
        #expect(prefixPositions == [2100])
        #expect(runner.tappedQsaSamples.count == 2 * prefixPositions.count)
        print("S21 step 8 decode time per token over positions 2100..2199 " +
              "of p6 (test build, run 3): \(run3.lateMsPerToken) ms")

        #expect(run3.argmax == Array(run1.argmax.prefix(prefixCount)),
                "p6 decode is not deterministic: the top-1 ids differ between runs")
        #expect(Set(run3.logits.keys) == prefixCapture)
        for (position, row3) in run3.logits {
            let row1 = try #require(run1.logits[position])
            #expect(row1 == row3,
                    "p6 decode is not deterministic: logits at position \(position) differ")
        }
        for position in prefixPositions {
            let sample = try #require(runner.tappedQsaSamples[
                Qwen4ForwardRunner.Qwen4QsaSampleKey(layer: 3, position: position)])
            #expect(Self.readInt32(sample.blockIds, count: 512) == qsaBlocks1[position],
                    "p6 decode is not deterministic: layer-3 blocks at position \(position) differ")
        }
        #expect(Array(Self.readUInt32(denseFlags, count: prefixCount))
                    == Array(dense1.prefix(prefixCount)),
                "p6 decode is not deterministic: the dense flags differ between runs")
    }

    /// S21 step 9: greedy continuation of p0–p5 (32 tokens, or up to an
    /// EOS / im_end argmax, the S9 recipe), the loop in the test. C8: identical
    /// for at least 4 prompts out of 6, every divergence explained as a
    /// near-tie with the two logits in play. The reference is the mlx-lm FP32
    /// continuation (`greedy_fp32.json`, S21 step-9 block resolution of
    /// 2026-12-11): at bf16 the continuation depends on the numerical route
    /// (mlx-lm itself, one token at a time, matches its own bf16 golden on 2
    /// of 6 prompts; in FP32 on 3 of 6), while in FP32 the prefill and the
    /// token-by-token routes agree on all six. The bf16 golden `greedy.json`
    /// is compared and printed without a threshold. The decoded text of every
    /// continuation and the decode time per token at short context are
    /// printed for the report (step 10).
    @Test("the greedy continuations of p0–p5 match the FP32 mlx-lm reference")
    func greedyContinuationsMatchGolden() async throws {
        let env = try makeEnvironment()
        let runner = env.runner
        let vocabSize = env.model.config.vocabSize
        let tokenizerFolder = try #require(Qwen4TestResources.tokenizerFolder)
        let tokenizer = try await Qwen4Tokenizer.load(from: tokenizerFolder)
        let logits = try #require(env.device.makeBuffer(
            length: vocabSize * MemoryLayout<Float16>.size,
            options: .storageModeShared))

        func fixture(_ name: String) throws -> [String: Any] {
            let data = try Data(contentsOf: Qwen4TestResources.fixtures
                .appendingPathComponent("model/\(name).json"))
            return try JSONSerialization.jsonObject(with: data) as! [String: Any]
        }
        let reference = try fixture("greedy_fp32")
        let bf16Golden = try fixture("greedy")
        let stopIDs: [Int: String] = [Int(tokenizer.endoftextID): "eos",
                                      Int(tokenizer.imEndID): "im_end"]

        let clock = ContinuousClock()
        var generatedSteps = 0
        var generatedTime = Duration.zero
        var identicalPrompts = 0
        var identicalToBF16 = 0
        for prompt in ["p0", "p1", "p2", "p3", "p4", "p5"] {
            let entry = try #require(reference[prompt] as? [String: Any])
            let refTokens = try #require(entry["tokens"] as? [Int])
            let refStop = try #require(entry["stop"] as? String)
            let refTop2IDs = try #require(entry["top2_ids"] as? [[Int]])
            let refTop2Logits = try #require(entry["top2_logits"] as? [[Double]])
            let routeIndependent = try #require(entry["route_independent"] as? Bool)
            #expect(routeIndependent)
            let golden = try #require(bf16Golden[prompt] as? [String: Any])
            let goldenTokens = try #require(golden["tokens"] as? [Int])
            let goldenStop = try #require(golden["stop"] as? String)
            let ids = try promptIDs(prompt)
            let promptLength = try #require(entry["prompt_len"] as? Int)
            #expect(ids.count == promptLength)

            runner.reset()
            for (position, id) in ids.enumerated() {
                try await runner.produce(token: id, position: position, into: logits)
            }
            // The S9 recipe: up to 32 steps; an EOS / im_end argmax stops.
            var generated: [Int] = []
            var stop = "length"
            var diverged = false
            for step in 0..<32 {
                let next = Self.scoreLogits(logits, vocabSize: vocabSize,
                                            target: nil).argmax
                if !diverged && step < refTop2IDs.count && next != refTop2IDs[step][0] {
                    diverged = true
                    let row = Self.readFP16(logits, byteOffset: 0, count: vocabSize)
                    let expected = refTop2IDs[step][0]
                    let rank = Self.topIndices(row, k: 50).firstIndex(of: expected)
                    print("S21 step 9 \(prompt) diverges from FP32 at generated index " +
                          "\(step): reference \(expected) vs ours \(next); our logits " +
                          "\(expected): \(row[expected]), \(next): \(row[next]) (gap " +
                          "\(row[next] - row[expected])); reference top-2 " +
                          "\(refTop2IDs[step]) logits \(refTop2Logits[step]) (gap " +
                          "\(refTop2Logits[step][0] - refTop2Logits[step][1])); reference " +
                          "token rank in ours: \(rank.map { "\($0 + 1)" } ?? ">50")")
                }
                if let kind = stopIDs[next] {
                    stop = kind
                    break
                }
                generated.append(next)
                if step == 31 { break }
                let start = clock.now
                try await runner.produce(token: Int32(next),
                                         position: ids.count + step, into: logits)
                generatedTime += clock.now - start
                generatedSteps += 1
            }
            let identical = generated == refTokens && stop == refStop
            let sameAsBF16 = generated == goldenTokens && stop == goldenStop
            if identical { identicalPrompts += 1 }
            if sameAsBF16 { identicalToBF16 += 1 }
            #expect(identical || diverged)
            let text = tokenizer.decode(generated.map(Int32.init))
            print("S21 step 9 \(prompt): identical to FP32 \(identical), to bf16 " +
                  "golden \(sameAsBF16); \(generated.count) tokens, stop \(stop); " +
                  "tokens \(generated); text: \(text.debugDescription)")
            if !identical {
                print("S21 step 9 \(prompt) FP32 reference text: " +
                      "\(tokenizer.decode(refTokens.map(Int32.init)).debugDescription)")
            }
        }
        let msPerToken = Double(generatedTime.components.seconds) * 1000
            + Double(generatedTime.components.attoseconds) / 1e15
        print("S21 step 9 identical continuations: \(identicalPrompts)/6 to the FP32 " +
              "reference, \(identicalToBF16)/6 to the bf16 golden (report only)")
        print("S21 step 9 decode time per token at short context (test build): " +
              "\(msPerToken / Double(max(generatedSteps, 1))) ms over \(generatedSteps) steps")
        #expect(identicalPrompts >= 4,
                "only \(identicalPrompts)/6 greedy continuations identical to the FP32 reference (C8: at least 4)")
    }
}
