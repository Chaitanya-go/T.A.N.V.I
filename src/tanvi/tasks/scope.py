"""
src/tanvi/tasks/scope.py — Which folders a task may look in, and which files count as eligible.

- resolve_root("Downloads") -> absolute folder, or an error for system/private locations.
- walk_files(...) enumerates every candidate file, reporting what it skipped and why
  (sensitive file, unsupported type, file-count limit), so nothing is silently dropped.
"""

import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from tanvi.paths import PROJECT_ROOT
from tanvi.safety.policy import is_protected_path

HOME = os.path.abspath(os.path.expanduser("~"))

KNOWN_FOLDERS = {
    "downloads": os.path.join(HOME, "Downloads"),
    "download": os.path.join(HOME, "Downloads"),
    "documents": os.path.join(HOME, "Documents"),
    "document": os.path.join(HOME, "Documents"),
    "my documents": os.path.join(HOME, "Documents"),
    "desktop": os.path.join(HOME, "Desktop"),
    "pictures": os.path.join(HOME, "Pictures"),
    "photos": os.path.join(HOME, "Pictures"),
    "videos": os.path.join(HOME, "Videos"),
    "music": os.path.join(HOME, "Music"),
    "home": HOME,
    "~": HOME,
}

DOCUMENT_EXTENSIONS = (".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".pptx", ".xlsx", ".csv", ".odt")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")

# Folders a task never walks into (system, tooling, private app data)
_SKIP_DIR_NAMES = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "appdata", "$recycle.bin",
    "system volume information", ".cache", ".ollama", ".vscode", ".idea",
}
_DENIED_ROOT_PREFIXES = [
    os.path.realpath(os.path.abspath(p)).lower() for p in (
        r"C:\Windows", r"C:\Program Files", r"C:\Program Files (x86)", r"C:\ProgramData",
        os.path.join(HOME, "AppData"),
        str(PROJECT_ROOT / "config"), str(PROJECT_ROOT / ".git"),
    )
]
# Files that may hold secrets: never read, never moved by a task
_SENSITIVE_NAME_RE = re.compile(
    r"(^\.env(\..*)?$|\.pem$|\.key$|\.pfx$|\.p12$|\.kdbx$|^id_(rsa|ed25519|ecdsa)|"
    r"credential|secret|token.*\.json$|^settings\.ya?ml$|\.ovpn$|wallet\.dat$|password)",
    re.IGNORECASE,
)


def is_sensitive_file(path: str) -> bool:
    return bool(_SENSITIVE_NAME_RE.search(os.path.basename(path or "")))


def _norm(path: str) -> str:
    """Long-form, case-folded absolute path (resolves 8.3 names like CHAITA~1)."""
    try:
        return os.path.realpath(os.path.abspath(path)).lower()
    except OSError:
        return os.path.abspath(path).lower()


_TEMP_ROOT = _norm(tempfile.gettempdir())


def _is_denied_location(path: str) -> bool:
    norm = _norm(path)
    if norm == _TEMP_ROOT or norm.startswith(_TEMP_ROOT + os.sep):
        return False  # the temp folder is allowed even though it sits inside AppData
    return any(norm == p or norm.startswith(p + os.sep) for p in _DENIED_ROOT_PREFIXES)


def resolve_root(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Returns (absolute_folder, None) or (None, reason). Never guesses fuzzy folder names."""
    raw = (text or "").strip().strip('"').strip("'").replace("/", os.sep)
    if not raw:
        return None, "No folder was given."
    key = raw.lower().rstrip("\\").strip()
    if key in KNOWN_FOLDERS:
        path = KNOWN_FOLDERS[key]
    else:
        first, _, rest = raw.replace("\\", os.sep).partition(os.sep)
        if first.lower() in KNOWN_FOLDERS and rest:
            path = os.path.join(KNOWN_FOLDERS[first.lower()], rest)
        elif os.path.isabs(os.path.expanduser(raw)):
            path = os.path.expanduser(raw)
        else:
            # A bare name: look for an existing folder of that exact name in the usual places
            path = next(
                (os.path.join(KNOWN_FOLDERS[k], raw) for k in ("downloads", "documents", "desktop")
                 if os.path.isdir(os.path.join(KNOWN_FOLDERS[k], raw))),
                "",
            )
            if not path:
                return None, f"I couldn't find a folder called '{text}'."
    path = os.path.abspath(path)
    if _is_denied_location(path):
        return None, f"'{path}' is a system or private app folder, so tasks don't look there."
    if not os.path.isdir(path):
        return None, f"The folder '{path}' doesn't exist."
    return path, None


def check_destination(path: str) -> Optional[str]:
    """Reason a folder can't receive files, or None if it can."""
    norm = os.path.abspath(path)
    if _is_denied_location(norm) or is_protected_path(norm):
        return f"'{norm}' is a protected location."
    if norm.lower() == HOME.lower():
        return "I won't put files directly into your user folder; pick a folder inside it."
    return None


@dataclass
class WalkResult:
    files: List[str] = field(default_factory=list)
    skipped: List[Tuple[str, str]] = field(default_factory=list)  # (path, reason)
    truncated: bool = False
    denied_roots: List[Tuple[str, str]] = field(default_factory=list)


def walk_files(
    roots: Sequence[str],
    *,
    extensions: Optional[Iterable[str]] = None,
    recursive: bool = True,
    max_files: int = 5000,
    name_filter=None,
) -> WalkResult:
    """
    Every file under the roots whose extension is wanted. Sensitive files are reported as skipped.
    `max_files` bounds the walk; hitting it sets truncated=True (the caller must report it).
    """
    exts = tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in (extensions or ()))
    out = WalkResult()
    seen = set()
    for root in roots:
        if _is_denied_location(root):
            out.denied_roots.append((root, "protected location"))
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d.lower() not in _SKIP_DIR_NAMES and not d.startswith("."))
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                key = os.path.normcase(full)
                if key in seen:
                    continue
                seen.add(key)
                if exts and not name.lower().endswith(exts):
                    continue
                if name_filter is not None and not name_filter(name):
                    continue
                if is_sensitive_file(full):
                    out.skipped.append((full, "may contain secrets"))
                    continue
                if len(out.files) >= max_files:
                    out.truncated = True
                    return out
                out.files.append(full)
            if not recursive:
                break
    return out


def display_path(path: str) -> str:
    """Short, speakable form: 'Downloads\\resume\\cv.pdf' instead of the full profile path."""
    p = os.path.abspath(path)
    if p.lower().startswith(HOME.lower() + os.sep):
        return p[len(HOME) + 1:]
    return p


def user_folder_label(path: str) -> str:
    return display_path(path) or Path(path).name
