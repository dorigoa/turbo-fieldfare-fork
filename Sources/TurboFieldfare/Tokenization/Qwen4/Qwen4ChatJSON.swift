import Foundation

/// Serialization of ``QwenChatValue`` the way the Qwen4 reference serializes
/// chat data: Python's `json.dumps(value, ensure_ascii=False)` with the
/// default separators (`, ` between items, `: ` after keys), object keys in
/// their received order, and numbers spelled like Python (`5` for an integer,
/// the `repr` for a float).
enum Qwen4ChatJSON {
    /// `json.dumps(value, ensure_ascii=False)`.
    static func dumps(_ value: QwenChatValue) -> String {
        switch value {
        case .null:
            return "null"
        case .bool(let flag):
            return flag ? "true" : "false"
        case .int(let integer):
            return String(integer)
        case .double(let double):
            return pythonFloat(double)
        case .string(let text):
            return string(text)
        case .array(let items):
            return "[" + items.map(dumps).joined(separator: ", ") + "]"
        case .object(let pairs):
            // The labeled-tuple array keeps the document key order.
            return "{" + pairs
                .map { string($0.key) + ": " + dumps($0.value) }
                .joined(separator: ", ") + "}"
        }
    }

    /// Quote a string the way `json.dumps(ensure_ascii=False)` does: only
    /// `"` and `\` are escaped, short escapes for the C0 controls, and
    /// `\u00xx` (lowercase hex) for the rest of them. Non-ASCII text passes
    /// through verbatim.
    static func string(_ text: String) -> String {
        var out = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"":
                out += "\\\""
            case "\\":
                out += "\\\\"
            case "\u{08}":
                out += "\\b"
            case "\u{0C}":
                out += "\\f"
            case "\n":
                out += "\\n"
            case "\r":
                out += "\\r"
            case "\t":
                out += "\\t"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out + "\""
    }

    /// Python's `repr` of a float as `json.dumps` emits it. Swift's `Double`
    /// description is also the shortest round-tripping form and agrees on the
    /// spellings that matter (`1.0`, `0.1`, `1e+16`, `1e-05`); the three
    /// non-finite values follow Python's `allow_nan` output.
    private static func pythonFloat(_ value: Double) -> String {
        if value.isNaN { return "NaN" }
        if value.isInfinite { return value > 0 ? "Infinity" : "-Infinity" }
        return String(value)
    }

    /// Python's `repr` for the values that appear in the reference's
    /// argument and tool-spec rejection messages.
    static func repr(_ value: QwenChatValue) -> String {
        switch value {
        case .null:
            return "None"
        case .bool(let flag):
            return flag ? "True" : "False"
        case .int(let integer):
            return String(integer)
        case .double(let double):
            if double.isNaN { return "nan" }
            if double.isInfinite { return double > 0 ? "inf" : "-inf" }
            return String(double)
        case .string(let text):
            return Qwen4PythonRepr.string(text)
        case .array(let items):
            return "[" + items.map(repr).joined(separator: ", ") + "]"
        case .object(let pairs):
            return "{" + pairs
                .map { repr(.string($0.key)) + ": " + repr($0.value) }
                .joined(separator: ", ") + "}"
        }
    }

    /// Python's `type(value)` spelling for the argument-type errors:
    /// `<class 'int'>`, `<class 'float'>`, …
    static func typeName(_ value: QwenChatValue) -> String {
        let name: String
        switch value {
        case .null: name = "NoneType"
        case .bool: name = "bool"
        case .int: name = "int"
        case .double: name = "float"
        case .string: name = "str"
        case .array: name = "list"
        case .object: name = "dict"
        }
        return "<class '\(name)'>"
    }
}
