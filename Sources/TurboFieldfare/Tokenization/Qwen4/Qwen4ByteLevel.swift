import Foundation

/// GPT-2 byte-level alphabet shared by the Qwen4 tokenizer and detokenizer.
///
/// The pinned Qwen4 pipeline (S2, D10) pretokenizes with a regex, encodes
/// every pretoken as UTF-8 bytes, and maps each byte through GPT-2's
/// `bytes_to_unicode` table before BPE. Decoding runs the map backwards and
/// reads the recovered bytes as UTF-8.
enum Qwen4ByteLevel {
    /// Printable bytes map to themselves; the other 68 map, in byte order,
    /// to the codepoints 256...323 (Latin Extended-A, no surrogates).
    static let byteToUnicode: [Character] = {
        var table: [Character] = []
        table.reserveCapacity(256)
        var extra: UInt32 = 256
        for byte in UInt8(0)...UInt8(255) {
            let printable = (33...126).contains(byte)
                || (161...172).contains(byte)
                || (174...255).contains(byte)
            if printable {
                table.append(Character(UnicodeScalar(byte)))
            } else {
                table.append(Character(UnicodeScalar(extra)!))
                extra += 1
            }
        }
        return table
    }()

    static let unicodeToByte: [UnicodeScalar: UInt8] = {
        var map: [UnicodeScalar: UInt8] = [:]
        map.reserveCapacity(256)
        for (byte, character) in byteToUnicode.enumerated() {
            for scalar in character.unicodeScalars { map[scalar] = UInt8(byte) }
        }
        return map
    }()

    /// UTF-8 bytes of `text`, each mapped to its byte-level symbol.
    static func symbols(for text: String) -> [Character] {
        var symbols: [Character] = []
        symbols.reserveCapacity(text.utf8.count)
        for byte in text.utf8 {
            symbols.append(byteToUnicode[Int(byte)])
        }
        return symbols
    }

    /// The byte sequence a token string stands for. Unknown scalars cannot
    /// occur in the pinned vocabulary; their UTF-8 is routed through as-is
    /// so decoding stays total instead of trapping.
    static func bytes(forToken token: String) -> [UInt8] {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(token.unicodeScalars.count)
        for scalar in token.unicodeScalars {
            if let byte = unicodeToByte[scalar] {
                bytes.append(byte)
            } else {
                bytes.append(contentsOf: Array(String(scalar).utf8))
            }
        }
        return bytes
    }
}