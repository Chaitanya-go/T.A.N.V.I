"""
src/tanvi/tasks/confirm.py — Reads the user's spoken answer to a task approval with the approval's meaning.

A "yes" only counts when nothing in the same sentence contradicts what was asked:
  - "Yes, keep them local" to a Gemini request          -> no   (local-only intent always wins)
  - "Yes, copy them" to a MOVE request                  -> conflict (a different operation is never consent)
  - "Yes, move them" to a MOVE request                  -> yes
  - "No, keep it here"                                  -> no
  - "Yes, but can you wait a minute?"                   -> condition (a yes with anything added is not a yes)
Only a plain, unconditional yes approves. Unclear replies return None and change nothing.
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
               r"in\s+(?:a|an|\d+)\s+(?:minute|hour|day|second|week)s?|wait(?:\s+(?:until|till|for|a|an|one))?\b|"
               r"hold\s+on|next\s+(?:week|month|time|day|year)|on\s+(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
               r"in\s+a\s+(?:bit|while|moment)|once\s+i|when\s+i|first\s+(?:let|i)\b)"),
    ("order", r"\b(?:first|before\s+(?:you|that|moving|reading|doing|sending))\b"),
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
        return "condition", f"I haven't started, because you added a condition ({said})."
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
    m = _AFFIRM_OPENER.match(t)
    if m and m.group(1).strip(" ,.!"):
        # A yes with something added ("yes, but can you show me the list?") is not an unconditional yes
        extra = m.group(1).strip(" ,.!?")
        return "condition", f"I haven't started, because you added something to your yes ('{extra[:60]}')."
    return None, ""


_AFFIRM_OPENER = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|alright|all\s+right|fine|go\s+ahead|do\s+it|of\s+course|"
    r"absolutely|please\s+do)\b(.*)$", re.IGNORECASE | re.DOTALL)

_TIME_QUESTION = re.compile(r"\b(?:how\s+long|how\s+much\s+time|eta|when\s+will\s+(?:it|you|this)\s+(?:be\s+)?(?:done|finish))",
                            re.IGNORECASE)
_NOT_JUST_A_QUESTION = re.compile(
    r"\b(?:but|wait|first|show|list|later|next|instead|before|hold|stop|pause|change|don'?t|not|only|except|"
    r"skip|send|move|copy|delete|rename|undo|let\s+me|check\s+with|after)\b", re.IGNORECASE)


def yes_with_time_question(text: str) -> bool:
    """'Yes, and how long will it take?': an unconditional yes plus a question about duration, nothing else."""
    if has_local_intent(text or "") or conditions_in(text or ""):
        return False
    m = _AFFIRM_OPENER.match(text or "")
    if not m:
        return False
    rest = m.group(1)
    return bool(_TIME_QUESTION.search(rest)) and not _NOT_JUST_A_QUESTION.search(rest)
