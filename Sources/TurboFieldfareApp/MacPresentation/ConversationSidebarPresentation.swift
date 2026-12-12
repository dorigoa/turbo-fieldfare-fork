import Foundation
import TurboFieldfareAppCore

/// Which section of the sidebar a conversation belongs in.
///
/// Computed against an injected `now` rather than `Date()` so the day
/// boundaries are testable at all: a grouping that only works when the test
/// happens to run at midday is a grouping nobody has checked.
public enum ConversationDateGroup: String, CaseIterable, Sendable {
    case today = "Today"
    case yesterday = "Yesterday"
    case previousSevenDays = "Previous 7 Days"
    case older = "Older"

    public static func group(for date: Date,
                             now: Date,
                             calendar: Calendar = .current) -> ConversationDateGroup {
        if calendar.isDate(date, inSameDayAs: now) { return .today }
        guard let yesterday = calendar.date(byAdding: .day, value: -1, to: now) else {
            return .older
        }
        if calendar.isDate(date, inSameDayAs: yesterday) { return .yesterday }
        // Days apart, not hours: a conversation from four days ago belongs in
        // the same bucket whether it was morning or evening.
        let startOfToday = calendar.startOfDay(for: now)
        let startOfDate = calendar.startOfDay(for: date)
        let days = calendar.dateComponents(
            [.day], from: startOfDate, to: startOfToday).day ?? 0
        // A conversation dated in the future — a clock change, a restored
        // backup — is not "older". Today is the least surprising place for it.
        if days < 0 { return .today }
        return days <= 7 ? .previousSevenDays : .older
    }

    /// The stored conversations, grouped and ordered for the list.
    public static func sections(_ entries: [ConversationMeta], now: Date)
        -> [(group: ConversationDateGroup, entries: [ConversationMeta])] {
        var buckets: [ConversationDateGroup: [ConversationMeta]] = [:]
        for entry in entries.sorted(by: { $0.updatedAt > $1.updatedAt }) {
            buckets[group(for: entry.updatedAt, now: now), default: []].append(entry)
        }
        return allCases.compactMap { group in
            guard let entries = buckets[group], !entries.isEmpty else { return nil }
            return (group, entries)
        }
    }
}

/// One row of the sidebar.
public enum ConversationRowPresentation {
    public static func title(_ meta: ConversationMeta) -> String {
        meta.title.isEmpty ? ConversationTitle.untitled : meta.title
    }

    /// The line under the title.
    ///
    /// A row that cannot be continued says so here rather than being greyed
    /// out: a disabled row tells the user nothing, and the two reasons it can
    /// happen have completely different remedies.
    ///
    /// `recordedVariant` is the other catalog variant the chat was recorded
    /// with (`AppModel.recordedOtherVariant(of:)`); naming it tells the user
    /// which Model Variant setting would continue it.
    public static func subtitle(_ meta: ConversationMeta,
                                state: ConversationContinuability,
                                recordedVariant: AppModelVariant? = nil,
                                ceilingTokens: Int = AppContextLengthOption.twoFiftySixK.tokens) -> String {
        switch state {
        case .continuable:
            return meta.kvTokens.map { "\(decimal($0)) tokens" } ?? "\(meta.turnCount) turns"
        case .needsContext(let required):
            let held = meta.kvTokens.map(decimal) ?? "\(meta.turnCount) turns of"
            return "\(held) tokens \u{00B7} needs \(contextLabel(required, ceilingTokens: ceilingTokens)) context"
        case .cannotReplay(let reason):
            switch reason {
            case .newerFormat: return "recorded with a newer app version"
            case .differentModel:
                if let recordedVariant {
                    // Without "the … model": the row is one line in a narrow
                    // sidebar, and the bit width at the end is the part that
                    // tells the two Gemma variants apart.
                    return "recorded with \(recordedVariant.shortLabel)"
                }
                return "recorded with a different model"
            case .differentCheckpoint: return "recorded with a different checkpoint"
            case .differentTemplate: return "recorded with a different chat format"
            case .differentImageProcessing:
                return "recorded with different image processing"
            case .tokenCountUnknown: return "no replay record"
            case .imageRecordMissing: return "an image was not saved"
            }
        }
    }

    /// Rounded up to the next context the picker offers, because "needs 6,376
    /// tokens" is not something a user can select.
    ///
    /// `ceilingTokens` is the loaded family's maximum position (D13): the
    /// default is the 262,144 ceiling every family had before Qwen4, so a
    /// Gemma or Qwen3.6 chat is never pointed at a rung its model cannot
    /// address, and callers with Qwen4 open pass the variant's own ceiling.
    public static func contextLabel(_ requiredTokens: Int,
                                    ceilingTokens: Int = AppContextLengthOption.twoFiftySixK.tokens) -> String {
        let option = AppContextLengthOption.allCases.first {
            $0.tokens >= requiredTokens && $0.tokens <= ceilingTokens
        }
        guard let option else { return "a longer" }
        return option.shortLabel
    }

    static func decimal(_ value: Int) -> String {
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        return formatter.string(from: NSNumber(value: value)) ?? "\(value)"
    }
}

/// Copy for the sidebar's footer: Select, and the one Delete button whose
/// reach Select decides.
///
/// Out of selection the button deletes every chat the list is showing, so
/// with a search typed it deletes the matches and nothing the search hides;
/// in selection it deletes the ticked rows the list is showing. The alert
/// names the count either way, because a click that removes forty chats
/// should not read like one that removes one.
public enum ConversationBulkDeletePresentation {
    public static func selectTitle(isSelecting: Bool) -> String {
        isSelecting ? "Done" : "Select"
    }

    public static func selectAllTitle(allSelected: Bool) -> String {
        allSelected ? "Select None" : "Select All"
    }

    public static func deleteTitle(isSelecting: Bool, count: Int) -> String {
        guard isSelecting else { return "Delete All\u{2026}" }
        return count == 0 ? "Delete" : "Delete (\(count))\u{2026}"
    }

    public static func deleteHelp(isSelecting: Bool, isFiltered: Bool) -> String {
        if isSelecting { return "Delete the selected chats" }
        return isFiltered ? "Delete every chat that matches the search"
            : "Delete every chat"
    }

    public static func alertTitle(count: Int) -> String {
        count == 1 ? "Delete 1 chat?" : "Delete \(count) chats?"
    }

    public static func alertMessage(count: Int, isSelecting: Bool,
                                    query: String) -> String {
        let subject: String
        if isSelecting {
            subject = count == 1 ? "The selected chat" : "The \(count) selected chats"
        } else if !query.isEmpty {
            subject = count == 1
                ? "The chat whose title contains \u{201C}\(query)\u{201D}"
                : "All \(count) chats whose title contains \u{201C}\(query)\u{201D}"
        } else {
            subject = count == 1 ? "Your only chat" : "All \(count) chats"
        }
        return subject + " and everything in "
            + (count == 1 ? "it" : "them")
            + " will be deleted. This cannot be undone."
    }
}

/// The notice at the foot of a transcript that cannot be continued.
///
/// Not an alert: the guidelines are explicit that alerts are not for
/// information, and this is information about a conversation the user is
/// looking at. It names what is wrong, what it would take to fix, and what the
/// fix costs — a context change reloads the model and ends the open chat, which
/// is not something to discover afterwards.
public enum ConversationStateNotice {
    public struct Content: Equatable, Sendable {
        public let title: String
        public let message: String
        /// Nil when raising the context cannot help.
        public let requiredContext: Int?
        public let offersReread: Bool
    }

    /// `recordedVariant` is the other catalog variant the chat was recorded
    /// with, if that is why it cannot continue; the message then names it and
    /// the setting that would continue it. `ceilingTokens` is the loaded
    /// family's maximum position (D13), defaulting to the 262,144 ceiling
    /// every family had before Qwen4.
    public static func content(for state: ConversationContinuability,
                               currentContext: Int,
                               recordedVariant: AppModelVariant? = nil,
                               ceilingTokens: Int = AppContextLengthOption.twoFiftySixK.tokens) -> Content? {
        switch state {
        case .continuable:
            return nil
        case .needsContext(let required):
            let label = ConversationRowPresentation.contextLabel(required, ceilingTokens: ceilingTokens)
            return Content(
                title: "This chat can't continue at your current context length.",
                message: "It holds \(ConversationRowPresentation.decimal(required)) "
                    + "tokens with room to reply; your context is "
                    + "\(ConversationRowPresentation.decimal(currentContext)). "
                    + "Raising the context to \(label) reloads the model and ends "
                    + "the chat that's currently open.",
                requiredContext: required,
                offersReread: false)
        case .cannotReplay(let reason):
            return Content(
                title: "This chat can't be continued.",
                message: message(for: reason, recordedVariant: recordedVariant),
                requiredContext: nil,
                offersReread: reason != .newerFormat)
        }
    }

    private static func message(for reason: ConversationContinuability.Reason,
                                recordedVariant: AppModelVariant?) -> String {
        if reason == .differentModel, let recordedVariant {
            let label = recordedVariant.shortLabel
            return "It was recorded with \(label), and a chat continues "
                + "only on the model that recorded it. To continue it, set "
                + "Settings > Model Variant to \(label). You can also read it here, "
                + "or re-read it into a new chat, which starts a different "
                + "conversation from the same text."
        }
        switch reason {
        case .newerFormat:
            return "This chat uses a newer history format. Open it with a newer "
                + "version of the app to continue safely. Its saved files are unchanged."
        case .differentModel, .differentCheckpoint:
            return "It was recorded with a different model, so the tokens it "
                + "kept no longer mean the same thing. You can read it here, or "
                + "re-read it into a new chat, which starts a different "
                + "conversation from the same text."
        case .differentTemplate:
            return "It was recorded with a different chat format, so the tokens "
                + "it kept no longer line up. You can read it here, or re-read "
                + "it into a new chat, which starts a different conversation "
                + "from the same text."
        case .differentImageProcessing:
            return "Its images were prepared by an earlier build and would reach "
                + "the model differently now. You can read it here, or re-read "
                + "it into a new chat."
        case .tokenCountUnknown:
            return "It has no replay record, so there is nothing to put back "
                + "into the model's context. You can read it here, or re-read it "
                + "into a new chat."
        case .imageRecordMissing:
            return "One of its images could not be saved, so putting the chat "
                + "back would give the model a picture with nothing behind it. "
                + "You can read it here, or re-read it into a new chat."
        }
    }
}

/// Copy for the window controls in the status strip.
public enum WindowControlsPresentation {
    public static func sidebarToggleHelp(isVisible: Bool) -> String {
        isVisible ? "Hide Sidebar" : "Show Sidebar"
    }

    public static func sidebarToggleAccessibilityLabel(isVisible: Bool) -> String {
        sidebarToggleHelp(isVisible: isVisible)
    }

    public static func inspectorToggleHelp(isVisible: Bool) -> String {
        isVisible ? "Hide Inspector" : "Show Inspector"
    }

    public static func inspectorToggleAccessibilityLabel(isVisible: Bool) -> String {
        inspectorToggleHelp(isVisible: isVisible)
    }

    public static let newChatHelp = "New Chat"
    public static let newChatAccessibilityLabel = "New Chat"
}
