"""
src/tanvi/safety/policy.py — Leaf module holding every safety rule as data + pure functions.

Both the action handlers (tanvi.actions) and the SafetyJudge read these rules, so the
policy lives here, below both of them, and imports nothing else from the project
except the path anchor.
"""

import os
import re
from typing import Any, Dict, Tuple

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

WINDOW_CLOSE_HOTKEYS = {"alt+f4", "ctrl+w", "ctrl+f4", "ctrl+q"}
PASTE_HOTKEYS = {"ctrl+v", "shift+insert", "ctrl+shift+v"}

TERMINAL_PROCESS_NAMES = {
    "windowsterminal.exe", "wt.exe", "powershell.exe", "pwsh.exe", "cmd.exe",
    "conhost.exe", "bash.exe", "wsl.exe", "mintty.exe", "alacritty.exe",
    "wezterm-gui.exe", "wezterm.exe", "kitty.exe", "hyper.exe", "tabby.exe",
}
_TERMINAL_TITLE_RE = re.compile(
    r"\b(?:windows\s+powershell|powershell|command\s+prompt|cmd\.exe|windows\s+terminal|git\s+bash|wsl|mingw\d*|bash|terminal)\b",
    re.IGNORECASE,
)

MESSAGING_PROCESS_NAMES = {
    "whatsapp.exe", "whatsapp.root.exe", "telegram.exe", "signal.exe",
    "slack.exe", "discord.exe", "teams.exe", "ms-teams.exe", "outlook.exe",
    "olk.exe", "thunderbird.exe",
}
_MESSAGING_TITLE_RE = re.compile(
    r"\b(?:whatsapp|telegram|signal|slack|discord|microsoft\s+teams|messenger|outlook|thunderbird|gmail)\b",
    re.IGNORECASE,
)

SENSITIVE_APP_PROCESS_NAMES = {
    "1password.exe", "bitwarden.exe", "keepass.exe", "keepassxc.exe",
    "lastpass.exe", "dashlane.exe", "enpass.exe", "roboform.exe",
    "regedit.exe", "taskmgr.exe", "mmc.exe", "authy.exe",
}
_SENSITIVE_APP_TITLE_RE = re.compile(
    r"\b(?:1password|bitwarden|keepassxc|keepass|lastpass|dashlane|enpass|roboform|"
    r"proton\s+pass|registry\s+editor|regedit|task\s+manager|credential\s+manager|"
    r"windows\s+security|device\s+manager|group\s+policy|certificate|secpol|gpedit|"
    r"certmgr|diskpart|authenticator|authy|metamask|user\s+account\s+control)\b",
    re.IGNORECASE,
)

_SENSITIVE_CONTROL_RE = re.compile(
    r"\b(?:password|passcode|passphrase|pin\s*code|secret\s*key|private\s*key|"
    r"recovery\s*phrase|seed\s*phrase|security\s*code|cvv|cvc|ssn)\b",
    re.IGNORECASE,
)


def normalize_hotkey(keys: str) -> str:
    """Normalizes hotkey combo strings cleanly (aliases + deterministic modifier order)."""
    alias = {
        "windows": "win",
        "lwin": "win",
        "rwin": "win",
        "control": "ctrl",
        "return": "enter",
        "escape": "esc",
        "ins": "insert",
        "del": "delete",
        "bksp": "backspace",
        "pgup": "pageup",
        "pgdn": "pagedown",
    }
    mod_order = {"ctrl": 0, "alt": 1, "shift": 2, "win": 3}
    parts = [alias.get(p.strip().lower(), p.strip().lower()) for p in (keys or "").split("+") if p.strip()]
    mods = []
    seen_mods = set()
    keys_rest = []
    for p in parts:
        if p in mod_order:
            if p not in seen_mods:
                seen_mods.add(p)
                mods.append(p)
        else:
            keys_rest.append(p)
    mods.sort(key=lambda m: mod_order[m])
    return "+".join(mods + keys_rest)


def is_terminal_window(title: str = "", process: str = "") -> bool:
    proc = os.path.basename((process or "").strip().lower())
    if proc in TERMINAL_PROCESS_NAMES or (proc and f"{proc}.exe" in TERMINAL_PROCESS_NAMES):
        return True
    return bool(_TERMINAL_TITLE_RE.search(title or ""))


def is_messaging_window(title: str = "", process: str = "") -> bool:
    proc = os.path.basename((process or "").strip().lower())
    if proc in MESSAGING_PROCESS_NAMES or (proc and f"{proc}.exe" in MESSAGING_PROCESS_NAMES):
        return True
    return bool(_MESSAGING_TITLE_RE.search(title or ""))


def is_sensitive_app_window(title: str = "", process: str = "") -> bool:
    proc = os.path.basename((process or "").strip().lower())
    if proc in SENSITIVE_APP_PROCESS_NAMES or (proc and f"{proc}.exe" in SENSITIVE_APP_PROCESS_NAMES):
        return True
    return bool(_SENSITIVE_APP_TITLE_RE.search(title or ""))


def is_sensitive_ui_control(name: str = "", automation_id: str = "", is_password: bool = False) -> bool:
    if is_password:
        return True
    combined = f"{name or ''} {automation_id or ''}".strip()
    return bool(combined and _SENSITIVE_CONTROL_RE.search(combined))


def resolve_foreground_identity(hands: Any) -> Dict[str, Any]:
    """
    Safely inspects foreground window identity ({hwnd, pid, title, process, uncertain})
    using the lightweight foreground probe without unnecessary window enumeration or handle leaks.
    """
    empty = {"hwnd": None, "pid": None, "title": "", "process": "", "uncertain": False}
    hands_dict = getattr(hands, "__dict__", None)
    prefer_active_override = isinstance(hands_dict, dict) and "get_active_window" in hands_dict
    probe = None if prefer_active_override else getattr(hands, "get_foreground_window_info", None)
    try:
        info = probe() if callable(probe) else None
    except Exception:
        return {**empty, "uncertain": True}
    if not isinstance(info, dict):
        alt = getattr(hands, "get_active_window", None)
        if not callable(alt):
            return empty
        try:
            info = alt()
        except Exception:
            return {**empty, "uncertain": True}
    if not isinstance(info, dict):
        return empty
    if info.get("success") is False:
        return {**empty, "uncertain": True}

    raw_title = info.get("active_title")
    raw_proc = info.get("active_process")
    raw_hwnd = info.get("active_hwnd")
    raw_pid = info.get("active_pid")
    title = raw_title if isinstance(raw_title, str) else ""
    proc = raw_proc if isinstance(raw_proc, str) else ""
    hwnd = raw_hwnd if (isinstance(raw_hwnd, int) and not isinstance(raw_hwnd, bool) and raw_hwnd > 0) else None
    pid = raw_pid if (isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0) else None
    uncertain = bool(info.get("uncertain")) or (not title and not proc and hwnd is None)
    return {"hwnd": hwnd, "pid": pid, "title": title, "process": proc, "uncertain": uncertain}


def resolve_foreground_context(hands: Any) -> Tuple[str, str]:
    """Safely extracts (active_window_title, active_process) from hands without trusting MagicMocks."""
    ident = resolve_foreground_identity(hands)
    return ident["title"], ident["process"]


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
