"""
src/tanvi/agent/permissions.py — Classifies a spoken reply to a pending permission request.

Pure function, no state: easy to unit-test and reuse from voice or text front-ends.
"""

import re
from typing import Optional

from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY


RECIPIENT_CONFIRM_RULE = "whatsapp.confirm_recipient"
# Extra ways to say "yes, that contact" when TANVI asks "Is this the person you meant?"
_RECIPIENT_YES_IDIOMS = {
    "thats him", "thats her", "thats them", "thats the one", "thats right", "thats correct",
    "same person", "yes same person", "yes thats him", "yes thats her", "yes its him", "yes its her",
    "its him", "its her", "correct", "right", "yes correct", "yes right", "yes thats right",
    "yes the same person", "yes same one", "same one",
}
_RECIPIENT_FILLERS = {"same", "person", "him", "her", "them", "thats", "its", "one", "right", "correct", "contact", "chat", "draft"}


_PLURAL_SCOPE_WORDS = {"all", "them", "every", "everything", "both", "each", "of", "these", "those"}
_DOCUMENT_WORDS = {
    "document", "documents", "doc", "docs", "file", "files", "window", "windows", "tab", "tabs",
    "workbook", "workbooks", "presentation", "presentations", "microsoft", "ms", "one",
}


def document_close_context(approval_target: str, window_count: int) -> dict:
    """Context for confirming a document-closing approval: its app words and how many documents it covers."""
    from tanvi.actions.app_registry import resolve_app

    app = resolve_app(approval_target or "")
    app_words = set()
    for alias in ((app.key,) + app.aliases) if app else ((approval_target or "").lower(),):
        app_words.update(re.findall(r"\w+", alias.lower()))
    return {"context_words": frozenset(app_words | _DOCUMENT_WORDS), "plural_scope": window_count > 1}


def classify_unsaved_choice(text: str) -> Optional[str]:
    """'save' | 'dont_save' | 'cancel' for a Save / Don't Save / Cancel prompt, or None if unclear."""
    t = (text or "").lower().replace("\u2019", "'").strip()
    if not t or "?" in t:
        return None
    t = t.replace("'", "")
    if re.search(r"\b(?:dont|do not|no|without|not)\s+(?:\w+\s+)?sav", t) or re.search(r"\bdiscard\b|\bthrow (?:it|them) away\b", t):
        return "dont_save"
    if re.search(r"\bcancel\b|\bkeep (?:it|them)? ?open\b|\bnever ?mind\b|\bleave it\b|\bstop\b", t):
        return "cancel"
    if re.search(r"\bsave\b", t):
        return "save"
    return None


def classify_confirmation(
    text: str,
    pending_action_type: str = "",
    pending_rule_id: str = "",
    context_words: frozenset = frozenset(),
    plural_scope: Optional[bool] = None,
) -> Optional[str]:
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
    pending_verbs = set(spec.confirm_verbs) if (spec and spec.confirm_verbs) else set()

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
    if context_words:
        # Replies may repeat the approved app / action / scope ("yes, close all the Word documents")
        if plural_scope is False and word_set & _PLURAL_SCOPE_WORDS:
            return None  # never silently widen a one-document approval to "all"
        scope_words = _PLURAL_SCOPE_WORDS if plural_scope else set()
        allowed_fillers = allowed_fillers | set(context_words) | scope_words
        question_or_topic_words = question_or_topic_words - set(context_words)
    is_recipient_confirm = pending_rule_id == RECIPIENT_CONFIRM_RULE
    if is_recipient_confirm:
        phrase = " ".join(words)
        if phrase in _RECIPIENT_YES_IDIOMS:
            return "affirmative"
        allowed_fillers = allowed_fillers | _RECIPIENT_FILLERS
        question_or_topic_words = question_or_topic_words - _RECIPIENT_FILLERS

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
