"""
modules/hands_pkg/common.py — Shared constants, Win32 primitives, FocusShield, and anchored Safety Shield paths.
"""

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import shutil
import time
from utils.logger import get_logger

logger = get_logger("Hands")

# Anchor project paths strictly to repository root, NEVER os.getcwd()
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ───────────────────────── Win32 Virtual Key Codes ──────────────────────────
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT = 0xB0
VK_MEDIA_PREV = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_EXTENDEDKEY = 0x0001

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120

VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_MENU = 0x12
VK_RETURN = 0x0D
VK_ESCAPE = 0x1B
VK_TAB = 0x09
VK_BACK = 0x08
VK_SPACE = 0x20
VK_DOWN = 0x28
VK_UP = 0x26
VK_LEFT = 0x25
VK_RIGHT = 0x27

# 64-bit safe Win32 API signatures for Unicode clipboard operations
_kernel32 = ctypes.windll.kernel32
_user32 = ctypes.windll.user32
_kernel32.GlobalAlloc.restype = ctypes.c_void_p
_kernel32.GlobalLock.restype = ctypes.c_void_p
_kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
_kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
_user32.SetClipboardData.restype = ctypes.c_void_p
_user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]


def set_clipboard(text: str) -> bool:
    """Sets unicode string to Windows clipboard (supports full emoji & international characters)."""
    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002
    opened = False
    for _ in range(6):
        if _user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.015)
    if not opened:
        return False
    try:
        _user32.EmptyClipboard()
        bytes_data = (text + "\0").encode("utf-16le")
        h_mem = _kernel32.GlobalAlloc(GMEM_MOVEABLE, len(bytes_data))
        if not h_mem:
            return False
        p_mem = _kernel32.GlobalLock(h_mem)
        if not p_mem:
            return False
        ctypes.memmove(p_mem, bytes_data, len(bytes_data))
        _kernel32.GlobalUnlock(h_mem)
        _user32.SetClipboardData(CF_UNICODETEXT, h_mem)
        return True
    except Exception as e:
        logger.error(f"Clipboard error: {e}")
        return False
    finally:
        _user32.CloseClipboard()


class _SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", ctypes.c_uint),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", ctypes.c_ushort),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


def send_to_recycle_bin(path: str) -> bool:
    """Safely sends a file to the Windows Recycle Bin instead of permanent deletion."""
    try:
        path = os.path.abspath(path) + "\0\0"
        fileop = _SHFILEOPSTRUCTW()
        fileop.hwnd = None
        fileop.wFunc = 0x0003  # FO_DELETE
        fileop.pFrom = path
        fileop.fFlags = 0x40 | 0x10 | 0x04  # FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT
        res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(fileop))
        return res == 0
    except Exception as e:
        logger.error(f"Failed to move '{path}' to Recycle Bin: {e}")
        return False


# ──────────────────────── Anchored Safety Shield Paths ────────────────────────
PROTECTED_ROOT_PATHS = [
    str(PROJECT_ROOT).lower(),
    os.path.abspath(os.path.expanduser("~")).lower(),
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
]

PROTECTED_PROJECT_PREFIXES = [
    str(PROJECT_ROOT / "core").lower(),
    str(PROJECT_ROOT / "modules").lower(),
    str(PROJECT_ROOT / "utils").lower(),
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


COMMON_DIRS = [
    str(PROJECT_ROOT),
    str(PROJECT_ROOT / "config"),
    os.path.expanduser("~/Downloads"),
    os.path.expanduser("~/Desktop"),
    os.path.expanduser("~/Documents"),
]
COMMON_EXTS = ["", ".txt", ".py", ".cpp", ".c", ".java", ".json", ".md", ".html", ".pdf", ".docx", ".csv", ".log"]

APP_LOOKUP = {
    "brave": [
        shutil.which("brave"),
        r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
        r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe"),
    ],
    "chrome": [
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ],
    "google chrome": [
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ],
    "firefox": ["firefox"],
    "edge": [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ],
    "antigravity": [
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Antigravity\Antigravity.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Antigravity IDE\Antigravity IDE.exe"),
        shutil.which("antigravity"),
    ],
    "anti-gravity": [
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Antigravity\Antigravity.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Antigravity IDE\Antigravity IDE.exe"),
    ],
    "antigravity ide": [
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Antigravity IDE\Antigravity IDE.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Antigravity\Antigravity.exe"),
    ],
    "vs code": ["code"],
    "vscode": ["code"],
    "visual studio code": ["code"],
    "terminal": ["wt", "cmd"],
    "cmd": ["cmd"],
    "powershell": ["powershell"],
    "git bash": ["git-bash"],
    "notepad": [
        shutil.which("notepad"),
        r"C:\WINDOWS\system32\notepad.exe",
    ],
    "word": ["winword"],
    "excel": ["excel"],
    "powerpoint": ["powerpnt"],
    "outlook": ["outlook"],
    "teams": ["ms-teams:"],
    "onenote": ["onenote:"],
    "spotify": ["spotify"],
    "vlc": ["vlc"],
    "whatsapp": ["whatsapp:"],
    "file explorer": ["explorer"],
    "explorer": ["explorer"],
    "files": ["explorer"],
    "calculator": ["calc"],
    "calc": ["calc"],
    "settings": ["ms-settings:"],
    "task manager": ["taskmgr"],
    "paint": ["mspaint"],
    "snipping tool": ["snippingtool"],
    "clock": ["ms-clock:"],
    "photos": ["ms-photos:"],
    "store": ["ms-windows-store:"],
    "camera": ["microsoft.windows.camera:"],
    "control panel": ["control"],
    "device manager": ["devmgmt.msc"],
    "disk management": ["diskmgmt.msc"],
}


class FocusShield:
    """
    Multitasking context manager that preserves the user's active window
    and physical mouse cursor position across automated desktop actions.
    """
    def __init__(self, user32, restore_cursor: bool = True, restore_focus: bool = False, delay: float = 0.05):
        self._user32 = user32
        self.restore_cursor = restore_cursor
        self.restore_focus = restore_focus
        self.delay = delay
        self.orig_cursor = None
        self.orig_hwnd = None

    def __enter__(self):
        if self.restore_cursor:
            pt = wintypes.POINT()
            if self._user32.GetCursorPos(ctypes.byref(pt)):
                self.orig_cursor = (pt.x, pt.y)
        if self.restore_focus:
            self.orig_hwnd = self._user32.GetForegroundWindow()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.delay > 0:
            time.sleep(self.delay)
        if self.restore_cursor and self.orig_cursor:
            self._user32.SetCursorPos(self.orig_cursor[0], self.orig_cursor[1])
        if self.restore_focus and self.orig_hwnd:
            try:
                self._user32.SetForegroundWindow(self.orig_hwnd)
            except Exception:
                pass
