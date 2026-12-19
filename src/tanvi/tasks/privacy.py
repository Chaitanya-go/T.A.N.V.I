"""
src/tanvi/tasks/privacy.py — What may leave the computer, and in what form.

- sensitivity_reasons(text): why a document should stay local (identity documents, bank/card
  details, passwords, medical records...). Keyword + pattern together, so an ordinary receipt with a
  12-digit transaction number is not mistaken for an Aadhaar card.
- redact(text): removes emails, phone numbers, ID / PAN / Aadhaar / card / account-like numbers and
  URLs with parameters before any excerpt is sent to a cloud model.
- minimal_excerpt(text, signals, limit): only the opening lines plus the lines that carry evidence,
  never the whole document.
"""

import re
from typing import Dict, List, Sequence, Tuple

_REDACTIONS: Sequence[Tuple[str, re.Pattern]] = (
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("upi-id", re.compile(r"\b[\w.-]{2,}@(?:ok)?[a-z]{2,}\b", re.IGNORECASE)),
    ("url", re.compile(r"https?://\S+|www\.\S+|linkedin\.com/\S+", re.IGNORECASE)),
    ("card-number", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("phone", re.compile(r"(?:\+?91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b")),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("id-number", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("ifsc", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("long-number", re.compile(r"\b\d{9,18}\b")),
)

# (reason, keyword pattern, optional value pattern that must also be present)
_SENSITIVE_RULES: Sequence[Tuple[str, re.Pattern, "re.Pattern | None"]] = (
    ("an Aadhaar / national ID document", re.compile(r"\baadhaar\b|\buidai\b|unique identification authority", re.I), re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),
    ("a PAN card", re.compile(r"permanent account number|income tax department", re.I), re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("a passport", re.compile(r"\bpassport\s*(?:no|number)\b|republic of india.*passport", re.I), None),
    ("bank or card details", re.compile(r"\b(?:account\s*(?:no|number)|a/c\s*no|cvv|card\s*number|expiry\s*date|ifsc)\b", re.I), re.compile(r"\b\d{9,19}\b|\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("passwords or secret keys", re.compile(r"\bpassword\s*[:=]|\bapi[_ ]?key\s*[:=]|\bsecret\s*[:=]|\bpin\s*[:=]\s*\d|private key", re.I), None),
    ("medical information", re.compile(r"\b(?:diagnosis|prescription|patient\s*(?:name|id)|medical report|lab report|blood test)\b", re.I), None),
    ("salary or tax details", re.compile(r"\b(?:form\s*16|salary slip|payslip|gross salary|net pay|tds)\b", re.I), None),
)


def sensitivity_reasons(text: str) -> List[str]:
    """Reasons this document should not leave the computer ([] = nothing sensitive found)."""
    head = (text or "")[:20000]
    reasons = []
    for reason, kw, value in _SENSITIVE_RULES:
        if kw.search(head) and (value is None or value.search(head)):
            reasons.append(reason)
    return reasons


def redact(text: str) -> Tuple[str, Dict[str, int]]:
    counts: Dict[str, int] = {}
    out = text or ""
    for label, rx in _REDACTIONS:
        out, n = rx.subn(f"[{label}]", out)
        if n:
            counts[label] = counts.get(label, 0) + n
    return out, counts


def minimal_excerpt(text: str, signals: Sequence[str] = (), limit: int = 1200, head_chars: int = 500) -> str:
    """Opening of the document plus the lines that contain evidence (signal words), up to `limit` chars."""
    text = text or ""
    head = text[:head_chars]
    if len(text) <= limit:
        return text
    rest_lines = text[head_chars:].splitlines()
    sigs = [s.lower() for s in signals if s and len(s) >= 3]
    picked, total = [], len(head)
    for line in rest_lines:
        low = line.lower()
        if sigs and any(s in low for s in sigs):
            if total + len(line) + 1 > limit:
                break
            picked.append(line.strip())
            total += len(line) + 1
    if not picked:
        return text[:limit]
    return head + "\n…\n" + "\n".join(picked)


def cloud_safe_excerpt(text: str, signals: Sequence[str] = (), limit: int = 1200) -> Tuple[str, Dict[str, int]]:
    return redact(minimal_excerpt(text, signals, limit))
