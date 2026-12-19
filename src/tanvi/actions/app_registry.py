"""
src/tanvi/actions/app_registry.py — Single application identity registry shared by opening,
locating, verifying and closing applications.

Each AppIdentity knows the names people use ("word", "microsoft word", "ms word"), the exact
process image names Windows reports (WINWORD.EXE), how to launch it, and whether it is
document-based (several documents may share one process, so closing works per document window).
"""

from dataclasses import dataclass
import os
import re
from typing import Optional, Tuple


@dataclass(frozen=True)
class AppIdentity:
    key: str
    display: str
    aliases: Tuple[str, ...]
    process_names: Tuple[str, ...]          # lowercase exact image names
    launch_candidates: Tuple[str, ...] = ()  # executables / URIs tried in order
    title_suffixes: Tuple[str, ...] = ()     # " - Word" style suffixes of document windows
    document_based: bool = False


_REGISTRY: Tuple[AppIdentity, ...] = (
    AppIdentity(
        key="word", display="Word",
        aliases=("word", "microsoft word", "ms word", "msword", "winword", "word document", "word documents"),
        process_names=("winword.exe",), launch_candidates=("winword",),
        title_suffixes=(" - Word", " - Microsoft Word"), document_based=True,
    ),
    AppIdentity(
        key="excel", display="Excel",
        aliases=("excel", "microsoft excel", "ms excel", "excel workbook", "excel workbooks", "spreadsheet"),
        process_names=("excel.exe",), launch_candidates=("excel",),
        title_suffixes=(" - Excel", " - Microsoft Excel"), document_based=True,
    ),
    AppIdentity(
        key="powerpoint", display="PowerPoint",
        aliases=("powerpoint", "microsoft powerpoint", "ms powerpoint", "ppt", "powerpnt", "presentation", "presentations"),
        process_names=("powerpnt.exe",), launch_candidates=("powerpnt",),
        title_suffixes=(" - PowerPoint", " - Microsoft PowerPoint"), document_based=True,
    ),
    AppIdentity(
        key="outlook", display="Outlook",
        aliases=("outlook", "microsoft outlook", "ms outlook"),
        process_names=("outlook.exe", "olk.exe"), launch_candidates=("outlook",),
    ),
    AppIdentity(
        key="notepad", display="Notepad", aliases=("notepad",),
        process_names=("notepad.exe",), launch_candidates=("notepad", r"C:\WINDOWS\system32\notepad.exe"),
    ),
    AppIdentity(
        key="notepad++", display="Notepad++", aliases=("notepad++", "notepad plus plus"),
        process_names=("notepad++.exe",), launch_candidates=("notepad++",),
    ),
    AppIdentity(
        key="chrome", display="Chrome", aliases=("chrome", "google chrome"),
        process_names=("chrome.exe",), launch_candidates=("chrome",),
    ),
    AppIdentity(
        key="edge", display="Edge", aliases=("edge", "microsoft edge", "msedge"),
        process_names=("msedge.exe",), launch_candidates=("msedge",),
    ),
    AppIdentity(
        key="whatsapp", display="WhatsApp", aliases=("whatsapp", "whats app"),
        process_names=("whatsapp.exe", "whatsapp.root.exe"), launch_candidates=("whatsapp:",),
    ),
    AppIdentity(
        key="vscode", display="VS Code", aliases=("vscode", "vs code", "visual studio code", "code"),
        process_names=("code.exe",), launch_candidates=("code",),
    ),
    AppIdentity(
        key="calculator", display="Calculator", aliases=("calculator", "calc"),
        process_names=("calculatorapp.exe", "calc.exe"), launch_candidates=("calc",),
    ),
    AppIdentity(
        key="spotify", display="Spotify", aliases=("spotify",),
        process_names=("spotify.exe",), launch_candidates=("spotify",),
    ),
    AppIdentity(
        key="terminal", display="Terminal", aliases=("terminal", "windows terminal"),
        process_names=("windowsterminal.exe", "wt.exe"), launch_candidates=("wt", "cmd"),
    ),
    AppIdentity(
        key="paint", display="Paint", aliases=("paint", "mspaint", "ms paint"),
        process_names=("mspaint.exe",), launch_candidates=("mspaint",),
    ),
    AppIdentity(
        key="antigravity", display="Antigravity", aliases=("antigravity", "anti-gravity", "antigravity ide"),
        process_names=("antigravity.exe", "antigravity ide.exe"),
    ),
)

_BY_ALIAS = {alias: app for app in _REGISTRY for alias in (app.key,) + app.aliases}

# Processes that make up Windows itself: never closed through close_app
NEVER_CLOSE_PROCESSES = frozenset({
    "explorer.exe", "dwm.exe", "winlogon.exe", "csrss.exe", "lsass.exe", "services.exe", "smss.exe",
})


def _norm(name: str) -> str:
    n = (name or "").strip().lower()
    n = re.sub(r"\.exe$", "", n)
    n = re.sub(r"^(?:the|my|all(?: the)?)\s+", "", n)
    return " ".join(n.split())


def resolve_app(name: str) -> Optional[AppIdentity]:
    """Finds the app for a spoken/typed name or an exact process name (e.g. 'Microsoft Word', 'WINWORD.EXE')."""
    n = _norm(name)
    if not n:
        return None
    if n in _BY_ALIAS:
        return _BY_ALIAS[n]
    for app in _REGISTRY:
        if f"{n}.exe" in app.process_names or n in app.process_names:
            return app
    return None


def process_names_for(name: str) -> Tuple[str, ...]:
    """Exact lowercase process image names for a name; unknown names map to '<name>.exe'."""
    app = resolve_app(name)
    if app is not None:
        return app.process_names
    base = os.path.basename(_norm(name))
    return (f"{base}.exe",) if base else ()


def document_name_from_title(title: str, app: Optional[AppIdentity]) -> str:
    """'notes [Compatibility Mode] - Word' -> 'notes'."""
    t = (title or "").strip()
    for suffix in (app.title_suffixes if app else ()):
        if t.lower().endswith(suffix.lower()):
            t = t[: -len(suffix)]
            break
    t = re.sub(r"\s*\[(?:Compatibility Mode|Read-Only|AutoRecovered)\]\s*", " ", t, flags=re.IGNORECASE)
    return " ".join(t.split()) or (title or "").strip()


def is_document_app_close(param: str) -> bool:
    """True when a close_app parameter targets a document-based app (closed per document window)."""
    app_part = (param or "").split("|", 1)[0]
    app = resolve_app(app_part)
    return bool(app and app.document_based)
