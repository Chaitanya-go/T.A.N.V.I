"""
src/tanvi/tasks/confirm.py — Reads the user's spoken answer to a task approval with the approval's meaning.

A "yes" only counts when nothing in the same sentence contradicts what was asked:
  - "Yes, keep them local" to a Gemini request          -> no   (local-only intent always wins)
  - "Yes, copy them" to a MOVE request                  -> conflict (a different operation is never consent)
  - "Yes, move them" to a MOVE request                  -> yes
  - "No, keep it here"                                  -> no
Unclear replies return None and change nothing.
"""

import re
from typing import Optional, Tuple

from tanvi.agent.permissions import classify_confirmation

_LOCAL_INTENT = re.compile(
    r"\b(?:keep\s+(?:it|them|this|those|everything|all\s+of\s+them)?\s*(?:local(?:ly)?|here|offline|private|"
    r"on\s+(?:my|this|the)\s+(?:computer|pc|laptop|machine|device))|local\s+only|only\s+local(?:ly)?|"
    r"(?:don'?t|do\s+not|never|no)\s+(?:send|upload|share)|no\s+gemini|not\s+(?:to\s+)?gemini|"
    r"without\s+(?:gemini|the\s+cloud|cloud|sending|uploading)|no\s+cloud|stay(?:s)?\s+(?:local|here))\b",
    re.IGNORECASE,
)

OP_WORDS = {
    "move": ("move", "moving", "moved", "transfer"),
    "copy": ("copy", "copies", "copying", "duplicate"),
    "rename": ("rename", "renaming", "renamed"),
    "delete": ("delete", "deleting", "remove", "trash", "erase"),
    "undo": ("undo", "revert", "reverse", "restore"),
    "send": ("send", "upload", "share"),
    "read": ("read", "scan", "open"),
}
# Operations whose words may legitimately appear when confirming each approval kind
_ALLOWED_OPS = {
    "move": {"move"},
    "copy": {"copy"},
    "rename": {"rename"},
    "undo": {"undo"},
    "cloud": {"send", "read"},
    "read": {"read"},
    "read_one": {"read"},
}


def expected_operation(req) -> str:
    if req.kind == "transfer":
        return getattr(req.payload, "kind", "move")
    return req.kind


def mentioned_operations(text: str) -> set:
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return {op for op, forms in OP_WORDS.items() if words & set(forms)}


def has_local_intent(text: str) -> bool:
    return bool(_LOCAL_INTENT.search(text or ""))


_CONDITION_PATTERNS = (
    ("timing", r"\b(?:later|tomorrow|tonight|this\s+evening|not\s+now|after\s+(?:lunch|dinner|that|this|i\b|\d)|"
               r"in\s+(?:a|an|\d+)\s+(?:minute|hour|day|second)s?|wait\s+(?:until|till|for)|once\s+i|when\s+i|first\s+(?:let|i)\b)"),
    ("quantity", r"\b(?:only|first\s+\d+|some\s+of|half\s+of|a\s+few|one\s+of|two\s+of|three\s+of|\d+\s+of\s+them|"
                 r"just\s+(?:the|those|these|one|two|three|\d+))\b"),
    ("scope", r"\b(?:except|excluding|but\s+not|apart\s+from|other\s+than|instead|rather\s+than|skip|leave\s+out|not\s+the)\b"),
    ("condition", r"\b(?:if|unless|as\s+long\s+as|provided|in\s+case)\b"),
)


def conditions_in(text: str) -> list:
    """Restrictions the user attached to a reply (timing, quantity, scope, conditions): never silently dropped."""
    t = (text or "").lower()
    found = []
    for kind, rx in _CONDITION_PATTERNS:
        m = re.search(rx, t)
        if m:
            found.append((kind, m.group(0)))
    return found


def interpret_reply(text: str, req) -> Tuple[Optional[str], str]:
    """
    Returns (decision, message): decision is 'yes', 'no', 'conflict', 'condition' or None (unclear).
    'condition' means the user attached a restriction: nothing runs until it is settled.
    `message` explains a conflict or condition so TANVI can ask again precisely.
    """
    t = (text or "").strip()
    op = expected_operation(req)
    if req.kind == "cloud" and has_local_intent(t):
        return "no", ""
    if re.match(r"^\s*(?:no(?!\s+(?:problem|worries|issue|doubt))|nope|nah|don'?t|do\s+not|never)\b", t, re.IGNORECASE):
        return "no", ""  # a reply that starts as a refusal is a refusal: declining is always safe
    conds = conditions_in(t)
    if conds:
        said = ", ".join(f"'{c[1]}'" for c in conds[:3])
        return "condition", (f"I haven't started, because you added a condition ({said}). I'll take that into account. "
                             f"Say yes to go ahead exactly as I asked: {req.question} Or tell me what to change.")
    allowed = _ALLOWED_OPS.get(op, set())
    conflicting = mentioned_operations(t) - allowed
    if conflicting:
        other = sorted(conflicting)[0]
        return "conflict", (f"That doesn't match what I asked. I asked: {req.question} "
                            f"You said '{other}', so I haven't done anything. Say yes to go ahead as asked, or no.")
    words = set(req.context_words)
    for name in allowed:
        words |= set(OP_WORDS.get(name, ()))
    verdict = classify_confirmation(t, context_words=frozenset(words), plural_scope=True)
    if verdict == "affirmative":
        return "yes", ""
    if verdict == "negative":
        return "no", ""
    return None, ""
