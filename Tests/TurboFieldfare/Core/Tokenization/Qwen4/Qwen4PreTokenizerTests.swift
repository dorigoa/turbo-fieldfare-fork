import Foundation
import Testing
@testable import TurboFieldfare

/// S10 step 2: the pre-tokenizer built on `NSRegularExpression` with the
/// 3.6 regex. Targeted cases for `\p{M}`, the `(?!\S)` lookahead, and
/// uppercase contractions, per the card.
///
/// Expected splits verified against the reference `regex` engine in S10
/// (scratch prototype); the golden encode tests pin the end-to-end result.
@Suite(.enabled(if: Qwen4TestResources.hasTokenizer))
struct Qwen4PreTokenizerTests {
    let tokenizer: Qwen4Tokenizer
    let regex: NSRegularExpression

    init() throws {
        // The regex needs no tokenizer files; build a tokenizer-shaped
        // holder only where needed. The pretokenizer itself is pure.
        tokenizer = try Qwen4Tokenizer.pretokenizerOnly
        regex = try tokenizer.makePretokenizer()
    }

    private func splits(_ text: String) -> [String] {
        tokenizer.pretokens(text, using: regex)
    }

    @Test("contractions split off, in any case")
    func contractions() {
        // The letter run matches first, then the contraction branch takes
        // the apostrophe plus the following letters — in any case.
        #expect(splits("DON'T STOP") == ["DON", "'T", " STOP"])
        #expect(splits("it's") == ["it", "'s"])
        #expect(splits("I'LL GO") == ["I", "'LL", " GO"])
        #expect(splits("we've") == ["we", "'ve"])
        #expect(splits("they're") == ["they", "'re"])
        // Uppercase contractions: a lowercase-only alternation would miss
        // these, so the case-insensitive flag matters.
        #expect(splits("WHAT'S") == ["WHAT", "'S"])
    }

    @Test("combining marks stay with their letter via \\p{M}")
    func combiningMarks() {
        // "café" with the é as e + U+0301: the mark must not start a new
        // pretoken; the whole run is one \p{L}\p{M}+ match.
        let decomposed = "cafe\u{0301}"
        #expect(splits(decomposed) == [decomposed])
        // A leading mark joins the following letter run ([^\r\n\p{L}\p{N}]?
        // absorbs the mark, \p{L}\p{M}+ takes "x").
        #expect(splits("\u{0301}x") == ["\u{0301}x"])
    }

    @Test("trailing whitespace before end-of-text is held by the (?!)\\S lookahead")
    func lookahead() {
        // "a " at end: the space is \s+(?!\S) — a match of its own.
        #expect(splits("a ") == ["a", " "])
        // "a b": the space is absorbed by the " ?[^\s...]+" branch of " b".
        #expect(splits("a b") == ["a", " b"])
        // Whitespace runs before a newline follow \s*[\r\n]+.
        #expect(splits("a  \n") == ["a", "  \n"])
    }

    @Test("digits, punctuation, and CJK follow the pattern branches")
    func branches() {
        // \p{N} matches one digit at a time.
        #expect(splits("123") == ["1", "2", "3"])
        #expect(splits("Ciao, come stai?") == ["Ciao", ",", " come", " stai", "?"])
        #expect(splits("a\nb") == ["a", "\n", "b"])
        #expect(splits("a\r\nb") == ["a", "\r\n", "b"])
        #expect(splits("\ttab\t") == ["\ttab", "\t"])
        #expect(splits("你好world") == ["你好world"])
        #expect(splits("  ") == ["  "])
        #expect(splits("").isEmpty)
    }

    @Test("the pattern string equals the pinned 3.6 regex")
    func pinnedPattern() {
        #expect(Qwen4Tokenizer.pinnedPretokenizeRegex ==
                "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"
                + "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
    }
}

extension Qwen4Tokenizer {
    /// A tokenizer instance for pre-tokenizer tests only: the regex and the
    /// split logic do not touch the vocabulary, but the type carries the
    /// pinned pattern. Built lazily from the test folder when present.
    static var pretokenizerOnly: Qwen4Tokenizer {
        get throws {
            if let folder = Qwen4TestResources.tokenizerFolder {
                return try loadUncached(from: folder)
            }
            throw Qwen4TokenizerError.missingTokenizerConfig
        }
    }
}