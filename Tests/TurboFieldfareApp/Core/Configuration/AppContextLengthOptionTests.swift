import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

@Suite struct AppContextLengthOptionTests {
    private let eightGigabyteHost: UInt64 = 8_589_934_592
    private let sixteenGigabyteHost: UInt64 = 17_179_869_184

    @Test func optionsUseSupportedContextLengthsInAscendingOrder() {
        #expect(AppContextLengthOption.allCases.map(\.tokens)
            == [4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576])
    }

    /// The ceiling is the checkpoint's `max_position_embeddings`, so no menu
    /// can offer a position the model was never trained to address — for any
    /// family (D13): the two Gemma variants and Qwen3.6 stop at 256K, Qwen4's
    /// checkpoint reaches 1M.
    @Test func thelargestOptionIsTheModelCeiling() {
        let hugeHost: UInt64 = 64 << 30
        for variant in AppModelVariant.allCases {
            let offered = AppContextLengthOption.available(on: hugeHost,
                                                           footprint: variant.modelFootprint,
                                                           config: variant.admissionArchConfig)
            #expect(offered.last?.tokens == variant.admissionArchConfig.maxPositionEmbeddings,
                    "\(variant.shortLabel) does not end at its checkpoint ceiling")
        }
    }

    @Test func optionsReportProductionFP16KVAllocation() {
        // The seven rungs the families share; the parameterless members
        // derive from Gemma's geometry, which is what these figures pin.
        let shared = AppContextLengthOption.allCases.filter { !$0.isLongContextRung }
        let mebibytes = shared.map { $0.fp16KVBytes / 1_048_576 }
        // 29 MiB above the older figures at every size, because the sliding
        // ring is sized for the widest prefill chunk the runtime may see — the
        // pooled image-token count — and the estimate had used the smaller text
        // chunk. The menu deltas are unchanged: every option grew equally.
        #expect(mebibytes == [334, 414, 574, 894, 1_534, 2_814, 5_374])
        #expect(shared.map(\.menuLabel) == [
            "4K, -85 MB",
            "8K, Default",
            "16K, +170 MB",
            "32K, +505 MB",
            "64K, +1.17 GB",
            "128K, +2.52 GB",
            "256K, +5.20 GB",
        ])
    }

    /// S27, D13: the two rungs above the shared ceiling are Qwen4's, and
    /// their labels come from Qwen4's own KV geometry — 20,480 bytes per
    /// token, linear to 1M (S23) — so these deltas are exact.
    @Test func theLongContextLabelsComeFromTheQwen4Geometry() {
        #expect(AppContextLengthOption.fiveHundredTwelveK.shortLabel == "512K")
        #expect(AppContextLengthOption.oneMillion.shortLabel == "1M")
        #expect(ContextAdmission.fp16KVBytes(config: .qwen4_35B_A3B, maxContext: 524_288) / 1_048_576 == 10_240)
        #expect(ContextAdmission.fp16KVBytes(config: .qwen4_35B_A3B, maxContext: 1_048_576) / 1_048_576 == 20_480)
        #expect(AppContextLengthOption.fiveHundredTwelveK.menuLabel(config: .qwen4_35B_A3B) == "512K, +10.57 GB")
        #expect(AppContextLengthOption.oneMillion.menuLabel(config: .qwen4_35B_A3B) == "1M, +21.31 GB")
    }

    /// S27, D13: the long-context rungs are offered with Qwen4 alone — a host
    /// large enough to back them still never sees them in a Gemma or Qwen3.6
    /// menu — and they are the rungs S27 keeps visible when disabled.
    @Test func theLongContextRungsAreOfferedWithQwen4Alone() {
        let hugeHost: UInt64 = 64 << 30
        for config in [ArchConfig.gemma4_26B_A4B, ArchConfig.qwen36_35B_A3B] {
            let offered = AppContextLengthOption.available(on: hugeHost, config: config)
            #expect(!offered.contains(.fiveHundredTwelveK))
            #expect(!offered.contains(.oneMillion))
        }
        let qwen4 = AppContextLengthOption.available(on: hugeHost,
                                                     footprint: .qwen4Provisional,
                                                     config: .qwen4_35B_A3B)
        #expect(qwen4.contains(.fiveHundredTwelveK))
        #expect(qwen4.contains(.oneMillion))
        #expect(qwen4.last == .oneMillion)
        #expect(!AppContextLengthOption.twoFiftySixK.isLongContextRung)
        #expect(AppContextLengthOption.fiveHundredTwelveK.isLongContextRung)
        #expect(AppContextLengthOption.oneMillion.isLongContextRung)
    }

    /// The option is only a face on `ContextAdmission`; if it ever computed its
    /// own figures the menu label and the loader's refusal would drift apart.
    @Test func everyFigureComesFromTheSharedAdmissionRule() {
        for option in AppContextLengthOption.allCases {
            let config = ArchConfig.gemma4_26B_A4B
            #expect(option.fp16KVBytes
                == ContextAdmission.fp16KVBytes(config: config, maxContext: option.tokens))
            #expect(option.projectedFootprintBytes
                == ContextAdmission.projectedFootprintBytes(config: config,
                                                            maxContext: option.tokens))
            #expect(option.minimumHostMemoryBytes
                == ContextAdmission.minimumHostMemoryBytes(config: config,
                                                           maxContext: option.tokens))
        }
    }

    @Test func aneightGigabyteMacIsOfferedEverythingUpTo128K() {
        #expect(AppContextLengthOption.available(on: eightGigabyteHost).map(\.tokens)
            == [4_096, 8_192, 16_384, 32_768, 65_536, 131_072])
        #expect(AppContextLengthOption.twoFiftySixK.availability(
            hostMemoryBytes: eightGigabyteHost)
            == .needsMemory(minimumHostBytes: 11_004_477_440))
        #expect(AppContextLengthOption.largestAvailable(on: eightGigabyteHost)
            == .oneTwentyEightK)
    }

    @Test func asixteenGigabyteMacIsOfferedEverySize() {
        // Every size the shared 256K ceiling admits; the 512K and 1M rungs
        // are Qwen4's alone (D13), so no host grows them into a Gemma menu.
        #expect(AppContextLengthOption.available(on: sixteenGigabyteHost)
            == AppContextLengthOption.allCases.filter { !$0.isLongContextRung })
        #expect(AppContextLengthOption.largestAvailable(on: sixteenGigabyteHost)
            == .twoFiftySixK)
    }

    /// The rule admits at exactly the minimum. One byte below it 128K has to
    /// disappear from the menu, or an 8 GB Mac whose margin the plan puts at
    /// 270 MB would be offered a context the loader then refuses.
    @Test func themenuBoundaryIsTheAdmissionBoundary() {
        let minimum = AppContextLengthOption.oneTwentyEightK.minimumHostMemoryBytes
        #expect(AppContextLengthOption.available(on: minimum - 1).map(\.tokens)
            == [4_096, 8_192, 16_384, 32_768, 65_536])
        #expect(AppContextLengthOption.available(on: minimum).map(\.tokens)
            == [4_096, 8_192, 16_384, 32_768, 65_536, 131_072])
        #expect(AppContextLengthOption.largestAvailable(on: minimum - 1) == .sixtyFourK)
    }

    @Test func theneedDescriptionNamesTheRequirementAndTheHost() {
        let message = AppContextLengthOption.twoFiftySixK
            .needDescription(hostMemoryBytes: eightGigabyteHost)
        #expect(message.contains("262,144"))
        #expect(message.contains("16 GB"))
        #expect(message.contains("8 GB"))
    }

    @Test func defaultOptionMatchesRuntimeDefault() {
        #expect(AppContextLengthOption.defaultOption.tokens
            == 8_192)
        #expect(MacAppSettings().contextTokens
            == AppContextLengthOption.defaultOption.tokens)
        #expect(AppContextLengthOption.defaultOption == .eightK)
        // Every Mac this app runs on has at least 8 GB, so the shipped default
        // is never one of the rows admission hides.
        for host in [eightGigabyteHost, sixteenGigabyteHost] {
            #expect(AppContextLengthOption.available(on: host)
                .contains(AppContextLengthOption.defaultOption),
                "the default context was hidden on a \(host)-byte host")
        }
    }
}
