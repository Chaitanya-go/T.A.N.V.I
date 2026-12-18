"""
src/tanvi/agent/permissions.py — Classifies a spoken reply to a pending permission request.

Pure function, no state: easy to unit-test and reuse from voice or text front-ends.
"""

import re
from typing import Optional

from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY


def classify_confirmation(text: str, pending_action_type: str = "") -> Optional[str]:
    """
    Returns 'affirmative', 'negative', or None (unrelated / ambiguous).
    Accepts short pure confirmations or denials, optionally naming the pending action's own
    verb ('yes delete it', 'no don't send it'); rejects cross-action verbs, questions, and fresh commands.
    """
    clean_lower = (text or "").lower().strip()
    if "?" in clean_lower:
        return None
    clean_no_apos = clean_lower.replace("'", "")
    # Preserve numbers and Unicode tokens instead of silently discarding them
    words = re.findall(r"\b\w+\b", clean_no_apos)
    word_set = set(words)

    if not words:
        return None

    interrogative_openers = {
        "can", "could", "would", "should", "will", "shall",
        "do", "does", "did", "is", "are", "was", "were",
        "have", "has", "may", "might",
    }
    if words[0] in interrogative_openers and not (len(words) == 2 and words[0] == "do" and words[1] == "it"):
        return None
    # Reject questions even after introductory words (e.g. "yes, can you delete it", "ok should I send it")
    # without rejecting imperative "do it" / "don't do it"
    if re.search(
        r"\b(?:(?:can|could|would|should|will|shall|does|did|is|are|was|were)\s+(?:you|i|we|they|it|that|this)|do\s+(?:you|i|we|they))\b",
        clean_no_apos,
    ):
        return None
    # Reject conflicting destination modifiers in one utterance
    if "download" in clean_lower and "desktop" in clean_lower:
        return None

    act_key = (pending_action_type or "").strip().lower()
    spec = GLOBAL_ACTION_REGISTRY.get(act_key) if act_key else None
    canonical_key = spec.name if spec else act_key

    action_verb_map = {
        "delete_file": {"delete", "trash", "recycle", "remove"},
        "read_file": {"read", "open", "summarize"},
        "open_file": {"open", "launch"},
        "open_app": {"open", "launch", "start", "run"},
        "close_app": {"close", "quit", "exit"},
        "open_url": {"open", "visit", "load", "browse"},
        "search": {"search", "look"},
        "whatsapp_open": {"open"},
        "draft_email": {"draft", "email", "open"},
        "write_file": {"write", "save", "create"},
        "create_word_report": {"create", "write", "save", "open"},
        "run_command": {"run", "execute"},
        "command": {"run", "execute"},
        "whatsapp_draft": {"send", "hit", "message", "draft"},
        "type_enter": {"send", "hit", "message"},
        "hotkey": {"send", "press", "hit"},
        "click": {"click"},
        "uia_click": {"click", "press"},
        "grounded_click": {"click"},
        "type": {"type", "enter"},
        "uia_type": {"type", "enter"},
        "desktop": {"sleep", "lock"},
    }
    pending_verbs = action_verb_map.get(canonical_key, set())

    question_or_topic_words = {
        "what", "whats", "why", "how", "when", "where", "who", "which",
        "weather", "time", "news", "tell", "open", "search", "read",
        "delete", "click", "explain", "check", "find", "remind", "draft",
        "type", "write", "look", "change", "instead", "edit", "update",
        "replace", "put", "play", "maybe", "probably", "perhaps", "possibly",
        "unsure", "later",
    } - pending_verbs

    pure_affirmatives = {
        "yes", "yeah", "yep", "sure", "proceed", "confirm", "confirmed",
        "approved", "approve", "ok", "okay", "execute", "grant", "granted",
        "yup", "alright", "absolutely", "definitely", "positive",
    }
    if not act_key or "send" in pending_verbs:
        pure_affirmatives = pure_affirmatives | {"send"}

    pure_negatives = {
        "no", "nope", "cancel", "dont", "stop", "never", "abort",
        "reject", "negative", "deny", "denied", "wait", "hold", "mind",
    }
    allowed_fillers = {
        "it", "that", "this", "please", "go", "ahead", "do", "for",
        "the", "now", "you", "can", "fire", "away", "looks", "good",
        "in", "to", "downloads", "download", "desktop", "from",
        "thing", "permission", "make", "happen", "on", "and",
    } | pending_verbs

    exact_idioms = {
        "do it", "go ahead", "go for it",
        "yes please", "looks good", "make it happen",
    }
    if not act_key or "send" in pending_verbs:
        exact_idioms = exact_idioms | {"send it", "hit send"}
    if not act_key or "run" in pending_verbs:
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
