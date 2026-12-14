import Foundation

/// Streaming detokenizer for Qwen4 generation loops.
///
/// Decoding concatenates the bytes of the token strings (each a run of GPT-2
/// byte-level symbols) and reads them as UTF-8 — the pinned ByteLevel
/// decoder's behavior. A multi-byte codepoint can split across tokens, so
/// trailing bytes of an incomplete UTF-8 sequence are held until the token
/// that closes them; `flush()` emits what is left, with an incomplete tail
/// becoming U+FFFD like the library's lossy decode.
///
/// `barrierTokenIDs` flushes the held bytes at structural markers even when
/// the marker itself is skipped, so held text surfaces before the marker is
/// routed. Cost is O(1) per token, independent of how much was generated.
struct Qwen4Detokenizer {
    private let tokenizer: Qwen4Tokenizer
    private let skipControlTokens: Bool
    private let barrierTokenIDs: Set<Int32>
    /// Bytes of an incomplete UTF-8 sequence held back (at most 3).
    private var pendingBytes: [UInt8] = []

    init(tokenizer: Qwen4Tokenizer,
         skipControlTokens: Bool = false,
         barrierTokenIDs: Set<Int32> = []) {
        self.tokenizer = tokenizer
        self.skipControlTokens = skipControlTokens
        self.barrierTokenIDs = barrierTokenIDs
    }

    /// Text contributed by `id`, ready to append to the stream.
    ///
    /// Unknown IDs contribute nothing and leave the run open. Returns `""`
    /// while the trailing UTF-8 sequence is still incomplete.
    mutating func push(_ id: Int32) -> String {
        if skipControlTokens, tokenizer.controlTokenIDs.contains(id) {
            return barrierTokenIDs.contains(id) ? flush() : ""
        }
        guard let token = try? tokenizer.tokenString(id) else { return "" }
        pendingBytes.append(contentsOf: Qwen4ByteLevel.bytes(forToken: token))
        return drainCompleteUTF8()
    }

    /// Remainder held back at a stop boundary. An incomplete UTF-8 tail
    /// becomes U+FFFD.
    mutating func flush() -> String {
        guard !pendingBytes.isEmpty else { return "" }
        let text = String(decoding: pendingBytes, as: UTF8.self)
        pendingBytes.removeAll(keepingCapacity: true)
        return text
    }

    private static let replacement = UnicodeScalar(0xFFFD)!

    /// Emit the longest complete UTF-8 prefix of the pending bytes and hold
    /// back only the trailing incomplete sequence. Invalid bytes decode as
    /// U+FFFD with resynchronization at the next byte, matching
    /// `String(decoding:, as: UTF8.self)` over the whole stream.
    private mutating func drainCompleteUTF8() -> String {
        var output = ""
        let bytes = pendingBytes
        var index = 0
        while index < bytes.count {
            let lead = bytes[index]
            let width: Int
            switch lead {
            case 0x00...0x7F: width = 1
            case 0xC2...0xDF: width = 2
            case 0xE0...0xEF: width = 3
            case 0xF0...0xF4: width = 4
            default: width = 0
            }
            if width == 0 {  // invalid lead byte
                output.unicodeScalars.append(Self.replacement)
                index += 1
                continue
            }
            if index + width > bytes.count { break }  // incomplete tail: wait
            if width == 1 {
                output.append(Character(UnicodeScalar(lead)))
                index += 1
                continue
            }
            var value = UInt32(lead) & UInt32(0xFF >> (width + 1))
            var valid = true
            for byte in bytes[(index + 1)..<(index + width)] {
                guard byte & 0xC0 == 0x80 else { valid = false; break }
                value = (value << 6) | UInt32(byte & 0x3F)
            }
            if valid, let scalar = UnicodeScalar(value) {
                output.unicodeScalars.append(scalar)
                index += width
            } else {
                output.unicodeScalars.append(Self.replacement)
                index += 1
            }
        }
        if index > 0 { pendingBytes.removeFirst(index) }
        return output
    }
}