"""
src/tanvi/agent/permissions.py — Classifies a spoken reply to a pending permission request.

Pure function, no state: easy to unit-test and reuse from voice or text front-ends.
"""

import re
from typing import Optional


def classify_confirmation(text: str, pending_action_type: str = "") -> Optional[str]:
    """
    Returns 'affirmative', 'negative', or None (unrelated / ambiguous).
    Accepts short pure confirmations or denials, optionally naming the pending action's own
    verb ('yes delete it', 'no don't send it'); rejects questions and fresh commands.
    """
    clean_lower = (text or "").lower().strip()
    clean_no_apos = clean_lower.replace("'", "")
    words = re.findall(r"\b[a-z]+\b", clean_no_apos)
    word_set = set(words)

    if not words:
        return None

    act_key = (pending_action_type or "").strip().lower()
    action_verb_map = {
        "delete_file": {"delete", "trash", "recycle", "remove"},
        "recycle_file": {"delete", "trash", "recycle", "remove"},
        "trash_file": {"delete", "trash", "recycle", "remove"},
        "read_file": {"read", "open", "summarize"},
        "open_file": {"open", "launch"},
        "open_app": {"open", "launch", "start", "run"},
        "write_file": {"write", "save", "create"},
        "create_word_report": {"create", "write", "save", "open"},
        "run_command": {"run", "execute"},
        "command": {"run", "execute"},
        "whatsapp_draft": {"send", "hit", "message"},
        "type_enter": {"send", "hit", "message"},
        "hotkey": {"send", "press", "hit"},
        "click": {"click"},
        "uia_click": {"click", "press"},
        "grounded_click": {"click"},
        "desktop": {"sleep", "lock"},
    }
    pending_verbs = action_verb_map.get(act_key, set())

    question_or_topic_words = {
        "what", "whats", "why", "how", "when", "where", "who", "which",
        "weather", "time", "news", "tell", "open", "search", "read",
        "delete", "click", "explain", "check", "find", "remind", "draft",
        "type", "write", "look", "change", "instead", "edit", "update",
        "replace", "put", "play",
    } - pending_verbs

    pure_affirmatives = {
        "yes", "yeah", "yep", "sure", "proceed", "confirm", "confirmed",
        "approved", "approve", "ok", "okay", "execute", "grant", "granted",
        "yup", "alright", "absolutely", "definitely", "positive",
    }
    if not pending_verbs or "send" in pending_verbs:
        pure_affirmatives = pure_affirmatives | {"send"}

    pure_negatives = {
        "no", "nope", "cancel", "dont", "stop", "never", "abort",
        "reject", "negative", "deny", "denied", "wait", "hold", "mind",
    }
    allowed_fillers = {
        "it", "that", "this", "please", "go", "ahead", "do", "for",
        "the", "now", "you", "can", "fire", "away", "looks", "good",
        "save", "in", "to", "downloads", "download", "desktop", "from",
        "thing", "permission", "make", "happen", "on", "and",
    } | pending_verbs

    exact_idioms = {
        "do it", "go ahead", "go for it",
        "yes please", "looks good", "make it happen",
    }
    if not pending_verbs or "send" in pending_verbs:
        exact_idioms = exact_idioms | {"send it", "hit send"}
    if not pending_verbs or "run" in pending_verbs:
        exact_idioms = exact_idioms | {"run it"}
    if clean_lower.rstrip(".!?") in exact_idioms:
        return "affirmative"

    if len(words) > 7:
        return None
    if word_set & question_or_topic_words:
        return None

    has_neg = bool(word_set & pure_negatives)
    has_aff = bool(word_set & (pure_affirmatives | pending_verbs))

    # Explicit negatives (e.g. "no don't send it", "no, don't delete it") win cleanly unless mixed with contradictions like "yes wait"
    if has_neg:
        mixed_yes = bool(word_set & (pure_affirmatives - {"send"}))
        if mixed_yes:
            return None
        unknown = word_set - pure_negatives - allowed_fillers - {"send", "delete", "read", "open", "write", "save", "run"}
        if unknown:
            return None
        return "negative"

    if has_aff:
        unknown = word_set - pure_affirmatives - allowed_fillers
        if unknown:
            return None
        return "affirmative"

    return None
