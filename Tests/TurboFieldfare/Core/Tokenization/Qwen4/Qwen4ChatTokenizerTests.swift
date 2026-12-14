import Foundation
import Testing
@testable import TurboFieldfare

/// S24 step 2: the `ChatTokenizer` conformance of `Qwen4Tokenizer` carries
/// the family's generation facts — the stop pair 248046/248044, the turn
/// closing on `im_end`, no tool-result wait (as Qwen3.6), the structural
/// markers as streaming barriers — and maps the protocol's encode/decode
/// onto the data path and the control-token filter.
///
/// Control-token texts are referenced through the tokenizer's own escaped
/// constants, never written with a raw `<`.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4ChatTokenizerTests {
    let tokenizer: Qwen4Tokenizer

    init() async throws {
        tokenizer = try await Qwen4Tokenizer.load(
            from: try #require(Qwen4TestResources.tokenizerFolder))
    }

    @Test("the conformance carries the family's stop and turn facts")
    func conformanceFacts() {
        let chat: any ChatTokenizer = tokenizer
        // The card's stop pair: IM_END 248046 and ENDOFTEXT 248044.
        #expect(tokenizer.imEndID == 248_046)
        #expect(tokenizer.endoftextID == 248_044)
        #expect(chat.stopTokenIDs == [248_046, 248_044])
        // A turn closes on `im_end`, the Qwen EOS.
        #expect(chat.endOfTurnID == tokenizer.imEndID)
        // Tool-result waiting is Qwen3.6's choice: the turn boundary, not a
        // response marker.
        #expect(chat.toolResultWaitID == nil)
        // The structural markers: chat turns, think block, tool blocks.
        // Qwen4 has no tool-response markers.
        #expect(chat.structuralMarkerIDs == [
            tokenizer.imStartID, tokenizer.imEndID,
            tokenizer.toolCallStartID, tokenizer.toolCallEndID,
            tokenizer.thinkID, tokenizer.thinkEndID,
        ])
        #expect(chat.vocabSize == 248_320)
    }

    @Test("encode ignores addBOS and takes the data path")
    func encodeIgnoresAddBOSAndTakesDataPath() throws {
        let text = "hello, world"
        let data = try tokenizer.encodeData(text)
        #expect(tokenizer.encode(text, addBOS: false) == data)
        #expect(tokenizer.encode(text, addBOS: true) == data)
        // Control-token text inside data stays text: the data path never
        // emits a control ID, so the marker round-trips as its own bytes.
        let marker = Qwen4Tokenizer.imEndToken
        let ids = tokenizer.encode(marker, addBOS: false)
        #expect(!ids.contains(tokenizer.imEndID))
        #expect(tokenizer.decode(ids, skipSpecialTokens: true) == marker)
    }

    @Test("decode maps skipSpecialTokens onto the control filter")
    func decodeMapsSkipSpecialTokens() throws {
        let ids = try tokenizer.encodeData("ciao") + [tokenizer.imEndID]
        #expect(tokenizer.decode(ids, skipSpecialTokens: true) == "ciao")
        #expect(tokenizer.decode(ids, skipSpecialTokens: false)
                == "ciao" + Qwen4Tokenizer.imEndToken)
    }

    /// The ID of a token whose bytes end mid-codepoint, so the streaming
    /// detokenizer holds something back. The byte-level alphabet maps the
    /// first byte of `é` (0xC3) to the single character "Ã"; when the pinned
    /// vocabulary lacks that token, fall back to scanning for any token
    /// with an incomplete UTF-8 tail.
    private func partialRunTokenID() throws -> Int32 {
        if let id = tokenizer.vocab["\u{00C3}"] { return id }
        for (id, token) in tokenizer.vocabByToken where Self.holdsIncompleteTail(token) {
            return id
        }
        throw Qwen4TokenizerError.unknownTokenID(id: -1)
    }

    /// Whether decoding `token`'s bytes would hold back an incomplete
    /// trailing UTF-8 sequence (an invalid lead byte decodes immediately as
    /// U+FFFD and is never held, so it does not count).
    private static func holdsIncompleteTail(_ token: String) -> Bool {
        let bytes = Qwen4ByteLevel.bytes(forToken: token)
        var index = bytes.count
        var continuation = 0
        while index > 0 {
            index -= 1
            let byte = bytes[index]
            if byte & 0xC0 == 0x80 {
                continuation += 1
                continue
            }
            let width: Int
            switch byte {
            case 0x00...0x7F: width = 1
            case 0xC2...0xDF: width = 2
            case 0xE0...0xEF: width = 3
            case 0xF0...0xF4: width = 4
            default: return false
            }
            return width > continuation + 1
        }
        return false
    }

    @Test("the streaming detokenizer skips controls and flushes at barriers")
    func streamingSkipsControlsAndFlushesAtBarriers() throws {
        let partial = try partialRunTokenID()
        var stream = tokenizer.makeStreamingDetokenizer(
            barrierTokenIDs: tokenizer.structuralMarkerIDs)
        // The held byte surfaces at the `im_end` barrier as U+FFFD, the
        // lossy-decode choice of the Qwen detokenizer, while the skipped
        // marker itself contributes nothing.
        #expect(stream.push(partial) == "")
        #expect(stream.push(tokenizer.imEndID) == "\u{FFFD}")
        #expect(stream.push(tokenizer.imEndID) == "")
        // A control that is not a structural marker (endoftext) is skipped
        // and holds nothing back.
        #expect(stream.push(tokenizer.endoftextID) == "")
        #expect(stream.flush() == "")
    }
}