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


def interpret_reply(text: str, req) -> Tuple[Optional[str], str]:
    """
    Returns (decision, message): decision is 'yes', 'no', 'conflict' or None (unclear).
    `message` explains a conflict so TANVI can ask again precisely.
    """
    t = (text or "").strip()
    op = expected_operation(req)
    if req.kind == "cloud" and has_local_intent(t):
        return "no", ""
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
