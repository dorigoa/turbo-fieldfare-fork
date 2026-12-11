import Testing
import Foundation
import Metal
@testable import TurboFieldfare

/// S20 step 4: the real installed Qwen4 pack loads through the family branch
/// of `Model.load` (C9: the suite skips itself without `scratch/qwen4.gturbo`).
/// The resident figures are the plan's 3.4; the load time is printed for the
/// report.
@Suite(.enabled(if: Qwen4TestResources.hasModel))
struct Qwen4ModelLoadTests {

    @Test func realQwen4PackLoads() throws {
        let url = try #require(Qwen4TestResources.modelURL)
        let device = try #require(MTLCreateSystemDefaultDevice())

        var stats = ModelLoadStats()
        let start = Date()
        let model = try Model.load(directoryURL: url, device: device,
                                   loadStats: &stats)
        let elapsed = Date().timeIntervalSince(start)

        #expect(model.family == .qwen4Moe)
        #expect(model.quantProfile == .qwen4Affine4)
        #expect(model.config == .qwen4_35B_A3B)
        #expect(model.qwen4BlockConfig == .qwen4_35B_A3B)
        // 3.4: the resident payload is 1_621_875_968 B across 811 entries
        // (526 quantized + 285 BF16, S6).
        #expect(model.residentIndex.header.residentSize == 1_621_875_968)
        #expect(model.residentIndex.entries.count == 811)

        print("S20 load seconds:", elapsed)
        print("S20 manifestSha256Nanos:", stats.manifestSha256Nanos)
        print("S20 eagerSha256Nanos:", stats.eagerSha256Nanos)
    }

    /// The fail-closed n-gram probe ran inside `load`; the live accessor the
    /// runner (S21) will use reopens the same store.
    @Test func liveNgramStoreReopens() throws {
        let url = try #require(Qwen4TestResources.modelURL)
        let device = try #require(MTLCreateSystemDefaultDevice())
        let model = try Model.load(directoryURL: url, device: device)
        let store = try model.openQwen4NgramStore()
        #expect(store.layout.heads.count == 16)
        #expect(store.rowLimits.count == 16)
        // C5: head 0 holds the first prime after 9,999,999 rows.
        #expect(store.rowLimits[0] == 10_000_019)
    }
}