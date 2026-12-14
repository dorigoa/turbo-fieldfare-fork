import Foundation
import Testing
@testable import TurboFieldfare

/// S11 step 2: `Qwen4ChatJSON` must reproduce Python's
/// `json.dumps(..., ensure_ascii=False)` — separators, key order, number and
/// escape spellings — on the shapes the chat format serializes (tool schemas,
/// non-string tool arguments, `_as_text` fallbacks).
@Suite
struct Qwen4ChatJSONTests {
    @Test("objects keep the document key order and the default separators")
    func objectOrder() throws {
        let value = try QwenChatValue.parseJSON(
            #"{"parameters": {"type": "object", "properties": {"citta": {"type": "string"}, "unita": {"type": "string", "enum": ["c", "f"]}}}, "name": "get_weather"}"#)
        #expect(Qwen4ChatJSON.dumps(value)
                == #"{"parameters": {"type": "object", "properties": {"citta": {"type": "string"}, "unita": {"type": "string", "enum": ["c", "f"]}}}, "name": "get_weather"}"#)
    }

    @Test("numbers follow Python: integers without a point, floats with repr")
    func numbers() throws {
        let value = try QwenChatValue.parseJSON(
            #"[5, 5.0, 1e2, 0.1, 1e16, 1e-05, -3, 9007199254740993, true, false, null]"#)
        #expect(Qwen4ChatJSON.dumps(value)
                == "[5, 5.0, 100.0, 0.1, 1e+16, 1e-05, -3, 9007199254740993, true, false, null]")
    }

    @Test("strings escape like json.dumps with ensure_ascii=False")
    func strings() {
        #expect(Qwen4ChatJSON.string(#"a"b\c"#) == #""a\"b\\c""#)
        #expect(Qwen4ChatJSON.string("a\nb\tc\rd") == #""a\nb\tc\rd""#)
        #expect(Qwen4ChatJSON.string("\u{08}\u{0C}\u{1}") == #""\b\f\u0001""#)
        // Non-ASCII passes through verbatim; DEL is not escaped.
        #expect(Qwen4ChatJSON.string("città è") == #""città è""#)
        #expect(Qwen4ChatJSON.string("\u{7F}") == "\"\u{7F}\"")
    }

    @Test("arrays and nesting use the ', ' separator")
    func arrays() throws {
        let value = try QwenChatValue.parseJSON(#"[[1, 2], {"a": [3]}, []]"#)
        #expect(Qwen4ChatJSON.dumps(value) == "[[1, 2], {\"a\": [3]}, []]")
    }

    @Test("Python type names for the argument-type errors")
    func typeNames() throws {
        #expect(Qwen4ChatJSON.typeName(.null) == "<class 'NoneType'>")
        #expect(Qwen4ChatJSON.typeName(.bool(true)) == "<class 'bool'>")
        #expect(Qwen4ChatJSON.typeName(.int(5)) == "<class 'int'>")
        #expect(Qwen4ChatJSON.typeName(.double(5.0)) == "<class 'float'>")
        #expect(Qwen4ChatJSON.typeName(.string("s")) == "<class 'str'>")
        #expect(Qwen4ChatJSON.typeName(.array([])) == "<class 'list'>")
        #expect(Qwen4ChatJSON.typeName(.object([])) == "<class 'dict'>")
    }
}
