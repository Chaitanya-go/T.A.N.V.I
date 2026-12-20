"""
src/tanvi/tasks/brief.py — The task brief: what the user actually wants, written BEFORE anything is done.

The planner fills it in from the user's words and its own knowledge (any task, any domain):
  objective        the outcome the user wants, restated precisely
  deliverable      what "done" looks like, concretely and checkably
  target           the things involved ("certificates", "the Spotify window", "receipts from 2026")
  likely_forms     the forms the target takes (for files: "pdf", "word", "photo", ".png" ...)
  unlikely_forms   forms it never takes (videos, programs, model files, raw datasets ...)
  scope            where to work (folders, apps, sites)
  constraints      what must not happen / limits
  success_checks   verifiable conditions that prove the goal is met (used by the goal check)
  strategy         cheapest reliable approach first, escalating only when needed
  open_questions   anything only the user can decide

Nothing here is specific to documents or to any category; forms are mapped to file extensions only
when the task is about files.
"""

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from tanvi.tasks.scope import DOCUMENT_EXTENSIONS, IMAGE_EXTENSIONS

READABLE = tuple(DOCUMENT_EXTENSIONS) + tuple(IMAGE_EXTENSIONS)

# Words people (and models) use for forms of a file -> extensions TANVI can actually read
_FORM_WORDS: Dict[str, Tuple[str, ...]] = {
    "pdf": (".pdf",),
    "word": (".docx", ".doc", ".odt", ".rtf"), "docx": (".docx", ".doc"), "doc": (".docx", ".doc"),
    "document": (".pdf", ".docx", ".doc", ".odt", ".rtf", ".txt"),
    "text": (".txt", ".md", ".rtf"), "markdown": (".md",),
    "spreadsheet": (".xlsx", ".csv"), "excel": (".xlsx", ".csv"), "csv": (".csv",),
    "presentation": (".pptx",), "slides": (".pptx",), "powerpoint": (".pptx",),
    "image": (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"),
    "photo": (".jpg", ".jpeg", ".png", ".webp"), "picture": (".jpg", ".jpeg", ".png", ".webp"),
    "screenshot": (".png", ".jpg", ".jpeg"),
    "scan": (".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"),
    "jpg": (".jpg", ".jpeg"), "jpeg": (".jpg", ".jpeg"), "png": (".png",), "bmp": (".bmp",),
    "tiff": (".tif", ".tiff"),
}


def forms_to_extensions(forms: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    for f in forms or ():
        f = str(f).strip().lower()
        if not f:
            continue
        if f.startswith("."):
            exts: Tuple[str, ...] = (f,)
        else:
            exts = tuple(e for word, es in _FORM_WORDS.items() if word in f for e in es)
        for e in exts:
            if e in READABLE and e not in out:
                out.append(e)
    return tuple(out)


@dataclass
class TaskBrief:
    objective: str
    deliverable: str = ""
    target: str = ""
    likely_forms: List[str] = field(default_factory=list)
    unlikely_forms: List[str] = field(default_factory=list)
    scope: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    success_checks: List[str] = field(default_factory=list)
    strategy: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)

    def extensions(self) -> Tuple[str, ...]:
        """Readable file extensions for this task (likely forms minus anything explicitly ruled out)."""
        likely = forms_to_extensions(self.likely_forms)
        explicit_no = {str(f).strip().lower() for f in self.unlikely_forms if str(f).strip().startswith(".")}
        exts = tuple(e for e in likely if e not in explicit_no)
        return exts or tuple(DOCUMENT_EXTENSIONS)

    @property
    def includes_images(self) -> bool:
        return any(e in IMAGE_EXTENSIONS for e in self.extensions())

    def target_words(self) -> List[str]:
        import re

        words = re.findall(r"[a-z]{4,}", (self.target or "").lower())
        stems = []
        for w in words:
            stems.append(w[:-1] if w.endswith("s") and len(w) > 4 else w)
        return list(dict.fromkeys(stems))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["TaskBrief"]:
        if not d:
            return None
        known = {k: d.get(k) for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)

    def problems(self) -> List[str]:
        """What makes this brief too vague to act on."""
        issues = []
        if len((self.objective or "").split()) < 3:
            issues.append("objective is too short: restate the outcome the user wants")
        if not self.deliverable:
            issues.append("deliverable is missing: say what 'done' looks like")
        if not self.success_checks:
            issues.append("success_checks are missing: give checkable conditions that prove the goal is met")
        return issues
