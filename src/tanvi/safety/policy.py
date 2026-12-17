"""
src/tanvi/safety/policy.py — Leaf module holding every safety rule as data + pure functions.

Both the action handlers (tanvi.actions) and the SafetyJudge read these rules, so the
policy lives here, below both of them, and imports nothing else from the project
except the path anchor.
"""

import os

from tanvi.paths import PROJECT_ROOT


# ──────────────────────── Anchored Safety Shield Paths ────────────────────────
PROTECTED_ROOT_PATHS = [
    str(PROJECT_ROOT).lower(),
    os.path.abspath(os.path.expanduser("~")).lower(),
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
]

PROTECTED_PROJECT_PREFIXES = [
    str(PROJECT_ROOT / "src").lower(),
    str(PROJECT_ROOT / "tests").lower(),
    str(PROJECT_ROOT / "config").lower(),
    str(PROJECT_ROOT / "models").lower(),
    str(PROJECT_ROOT / ".git").lower(),
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
]

PROTECTED_PROJECT_FILES = {
    "main.py", "requirements.txt", "readme.md", "project.md", "license",
    ".gitignore", "settings.yaml", "settings.example.yaml", "benchmark_suite.py",
    "pytest.ini",
}

DANGEROUS_SHELL_APPS = {
    "powershell", "powershell.exe", "pwsh", "pwsh.exe",
    "cmd", "cmd.exe", "wscript", "wscript.exe", "cscript", "cscript.exe",
    "mshta", "mshta.exe", "rundll32", "rundll32.exe", "regsvr32", "regsvr32.exe",
    "bash", "bash.exe", "wsl", "wsl.exe", "python", "python.exe", "node", "node.exe",
}

DANGEROUS_SHELL_FLAGS = {
    "-command", "-c", "-enc", "-encodedcommand", "/c", "/k",
    "-executionpolicy", "-ep", "--eval", "-e",
}

DANGEROUS_FILE_EXTENSIONS = {
    ".exe", ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe",
    ".js", ".jse", ".wsf", ".wsh", ".msc", ".msi", ".msp",
    ".lnk", ".url", ".scr", ".hta", ".reg", ".com", ".pif",
    ".py", ".pyw", ".pyc", ".jar", ".docm", ".xlsm", ".pptm", ".dotm",
}

SAFE_DOCUMENT_EXTENSIONS = {
    ".txt", ".md", ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".csv",
    ".pptx", ".ppt", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
    ".svg", ".mp3", ".wav", ".ogg", ".mp4", ".mkv", ".html", ".htm",
    ".json", ".yaml", ".yml", ".xml", ".log", ".ini", ".cfg",
}

DANGEROUS_HOTKEYS = {
    "win+r", "windows+r", "ctrl+enter", "ctrl+return", "control+enter",
    "control+return", "win+x", "windows+x", "ctrl+shift+esc", "control+shift+esc",
}


def normalize_hotkey(keys: str) -> str:
    """Normalizes hotkey combo strings cleanly (aliases + whitespace)."""
    alias = {"windows": "win", "control": "ctrl", "return": "enter", "escape": "esc"}
    parts = [alias.get(p.strip().lower(), p.strip().lower()) for p in (keys or "").split("+") if p.strip()]
    return "+".join(parts)


def is_protected_path(candidate_path: str) -> bool:
    """
    True if candidate_path targets the project root, core source/config directories,
    protected project root files, or protected Windows directories.
    Applies identically to both write_file and delete_file.
    """
    if not candidate_path:
        return False
    norm_path = os.path.abspath(candidate_path).lower()
    base = os.path.basename(norm_path)

    if norm_path in PROTECTED_ROOT_PATHS:
        return True
    for prefix in PROTECTED_PROJECT_PREFIXES:
        if norm_path == prefix or norm_path.startswith(prefix + os.sep):
            return True
    if base in PROTECTED_PROJECT_FILES:
        # Protect core project filenames everywhere in PROJECT_ROOT or when matched directly
        if norm_path.startswith(str(PROJECT_ROOT).lower()):
            return True
        if base in {"main.py", "settings.yaml", "settings.example.yaml", "requirements.txt", "readme.md"}:
            return True
    return False


def looks_like_shell_launch(app_name: str, arg_val: str = None) -> bool:
    raw_app = (app_name or "").strip().strip('"').strip("'")
    app_base = os.path.basename(raw_app.lower())
    if app_base in DANGEROUS_SHELL_APPS or (app_base.replace(".exe", "") in DANGEROUS_SHELL_APPS):
        return True
    ext = os.path.splitext(app_base)[1].lower()
    if ext in DANGEROUS_FILE_EXTENSIONS or ("\\" in raw_app or "/" in raw_app):
        return True
    if arg_val:
        lower_arg = arg_val.lower()
        if any(flag in lower_arg.split() for flag in DANGEROUS_SHELL_FLAGS):
            return True
        if any(tok in lower_arg for tok in ("&&", "||", ";", "`", "$(", "|")):
            return True
    return False
