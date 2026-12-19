"""
src/tanvi/safety/policy.py — Leaf module holding every safety rule as data + pure functions.

Both the action handlers (tanvi.actions) and the SafetyJudge read these rules, so the
policy lives here, below both of them, and imports nothing else from the project
except the path anchor.
"""

import os
import re
from typing import Any, Dict, Optional, Tuple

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
# Enter variants that can submit a drafted message, and the gate rules that guard them as sends.
SEND_ENTER_HOTKEYS = frozenset({"enter", "ctrl+enter", "shift+enter", "alt+enter"})
SEND_APPROVAL_RULES = frozenset({
    "messaging.enter_after_type",
    "messaging.modified_enter_after_type",
    "foreground.messaging_shortcut",
})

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


_MOD_ORDER = {"ctrl": 0, "alt": 1, "shift": 2, "win": 3}
_KEY_ALIASES = {
    "windows": "win",
    "lwin": "win",
    "rwin": "win",
    "control": "ctrl",
    "ctrl": "ctrl",
    "alt": "alt",
    "menu": "alt",
    "shift": "shift",
    "win": "win",
    "return": "enter",
    "escape": "esc",
    "ins": "insert",
    "del": "delete",
    "bksp": "backspace",
    "pgup": "pageup",
    "pgdn": "pagedown",
}
_SUPPORTED_NAMED_KEYS = {
    "enter", "tab", "esc", "backspace", "space", "insert", "delete",
    "home", "end", "pageup", "pagedown", "printscreen", "prtsc",
    "up", "down", "left", "right",
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
}


def parse_hotkey(keys: str) -> Tuple[Optional[str], str]:
    """
    Canonical hotkey parser shared by ActionGate and DesktopController.press_hotkey.
    Requires one supported non-modifier key and rejects malformed/repeated keys.
    """
    if not isinstance(keys, str) or not keys.strip():
        return None, "No hotkey specified."
    raw_parts = [p.strip() for p in keys.split("+")]
    if any(not p for p in raw_parts):
        return None, f"Malformed hotkey '{keys}'."

    mods = []
    seen_mods = set()
    non_mods = []
    for raw in raw_parts:
        tok = _KEY_ALIASES.get(raw.lower(), raw.lower())
        if tok in _MOD_ORDER:
            if tok in seen_mods:
                return None, f"Duplicate modifier '{tok}' in hotkey '{keys}'."
            seen_mods.add(tok)
            mods.append(tok)
        elif tok in _SUPPORTED_NAMED_KEYS or (len(tok) == 1 and tok.isalnum()):
            if tok in non_mods:
                return None, f"Repeated non-modifier key '{tok}' in hotkey '{keys}'."
            non_mods.append(tok)
        else:
            return None, f"Unknown key '{raw}' in hotkey."

    if len(non_mods) != 1:
        return None, f"Hotkey must contain exactly one non-modifier key (got {len(non_mods)} in '{keys}')."

    mods.sort(key=lambda m: _MOD_ORDER[m])
    return "+".join(mods + non_mods), ""


def normalize_hotkey(keys: str) -> str:
    """Returns canonical normalized hotkey string, or '' if malformed."""
    norm, _ = parse_hotkey(keys)
    return norm or ""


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
    empty = {"hwnd": None, "pid": None, "title": "", "process": "", "conversation": "", "uncertain": False}
    hands_dict = getattr(hands, "__dict__", None)
    prefer_active_override = (
        isinstance(hands_dict, dict)
        and "get_active_window" in hands_dict
        and "get_foreground_window_info" not in hands_dict
    )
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
    raw_conv = info.get("active_conversation") or info.get("conversation") or info.get("detected_recipient")
    raw_hwnd = info.get("active_hwnd")
    raw_pid = info.get("active_pid")
    title = raw_title if isinstance(raw_title, str) else ""
    proc = raw_proc if isinstance(raw_proc, str) else ""
    conv = raw_conv if isinstance(raw_conv, str) else ""
    if not conv and is_messaging_window(title, proc):
        # Probe UIA active chat box only when inspect helper exists & UIA is available (avoid costly COM calls when unavailable)
        inspect_wa = getattr(hands, "_inspect_whatsapp_chat_box", None)
        uia_obj = getattr(hands, "uia", None)
        if callable(inspect_wa) and uia_obj is not None and callable(getattr(uia_obj, "is_available", None)) and uia_obj.is_available():
            try:
                _mc, rec, _el = inspect_wa()
                if isinstance(rec, str) and rec.strip():
                    conv = rec.strip()
            except Exception:
                pass
    hwnd = raw_hwnd if (isinstance(raw_hwnd, int) and not isinstance(raw_hwnd, bool) and raw_hwnd > 0) else None
    pid = raw_pid if (isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0) else None
    uncertain = bool(info.get("uncertain")) or (not title and not proc and hwnd is None)
    return {"hwnd": hwnd, "pid": pid, "title": title, "process": proc, "conversation": conv, "uncertain": uncertain}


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
