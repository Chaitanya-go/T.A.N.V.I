"""
src/tanvi/actions/common.py — Win32 primitives, FocusShield, app lookup table and search folders.
Safety rules live in src/tanvi/safety/policy.py.
"""

import ctypes
from ctypes import wintypes
import os
import shutil
import time
from typing import Optional
from tanvi.utils.logger import get_logger

logger = get_logger("Hands")

# Anchor project paths strictly to repository root, NEVER os.getcwd()
from tanvi.paths import PROJECT_ROOT  # noqa: E402  (single anchor)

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
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

_kernel32 = ctypes.windll.kernel32
_user32 = ctypes.windll.user32
_kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
_kernel32.GlobalAlloc.restype = ctypes.c_void_p
_kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
_kernel32.GlobalFree.restype = ctypes.c_void_p
_kernel32.GlobalLock.restype = ctypes.c_void_p
_kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
_kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
_kernel32.GlobalUnlock.restype = ctypes.c_int
_user32.OpenClipboard.argtypes = [ctypes.c_void_p]
_user32.OpenClipboard.restype = ctypes.c_int
_user32.EmptyClipboard.argtypes = []
_user32.EmptyClipboard.restype = ctypes.c_int
_user32.CloseClipboard.argtypes = []
_user32.CloseClipboard.restype = ctypes.c_int
_user32.GetClipboardData.argtypes = [ctypes.c_uint]
_user32.GetClipboardData.restype = ctypes.c_void_p
_user32.SetClipboardData.restype = ctypes.c_void_p
_user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
_user32.GetClipboardSequenceNumber.argtypes = []
_user32.GetClipboardSequenceNumber.restype = ctypes.c_uint
_user32.OpenInputDesktop.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint]
_user32.OpenInputDesktop.restype = ctypes.c_void_p
_user32.CloseDesktop.argtypes = [ctypes.c_void_p]
_user32.CloseDesktop.restype = ctypes.c_int
_user32.SetThreadDesktop.argtypes = [ctypes.c_void_p]
_user32.SetThreadDesktop.restype = ctypes.c_int
_user32.RegisterClipboardFormatW.argtypes = [ctypes.c_wchar_p]
_user32.RegisterClipboardFormatW.restype = ctypes.c_uint
_user32.IsClipboardFormatAvailable.argtypes = [ctypes.c_uint]
_user32.IsClipboardFormatAvailable.restype = ctypes.c_int

# Private clipboard format carrying a per-write random token, so TANVI can tell its own clipboard
# content apart from anything the user copies afterwards (a user copy empties every format).
_OWNER_FORMAT_NAME = "TANVI.ClipboardOwnerToken"
_owner_format_id = 0


def _owner_format() -> int:
    global _owner_format_id
    if not _owner_format_id:
        try:
            _owner_format_id = int(_user32.RegisterClipboardFormatW(_OWNER_FORMAT_NAME) or 0)
        except Exception:
            _owner_format_id = 0
    return _owner_format_id


def _open_clipboard(retries: int = 6) -> bool:
    for _ in range(retries):
        if _user32.OpenClipboard(None):
            return True
        time.sleep(0.015)
    return False


def _put_clipboard_bytes(fmt: int, data: bytes) -> bool:
    """Places data in an already-open clipboard (ownership of the memory passes to the system on success)."""
    h_mem = _kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    if not h_mem:
        return False
    p_mem = _kernel32.GlobalLock(h_mem)
    if not p_mem:
        _kernel32.GlobalFree(h_mem)
        return False
    ctypes.memmove(p_mem, data, len(data))
    _kernel32.GlobalUnlock(h_mem)
    if not _user32.SetClipboardData(fmt, h_mem):
        _kernel32.GlobalFree(h_mem)
        return False
    return True


def _read_open_clipboard_text(fmt: int) -> Optional[str]:
    """Reads a UTF-16 string from an already-open clipboard, or None."""
    h_data = _user32.GetClipboardData(fmt)
    if not h_data:
        return None
    p_data = _kernel32.GlobalLock(h_data)
    if not p_data:
        return None
    try:
        return ctypes.wstring_at(p_data)
    finally:
        _kernel32.GlobalUnlock(h_data)


def _open_clipboard_owned(owner_token: str, expected_text: str) -> bool:
    """With the clipboard already open: True only if it still holds TANVI's token AND exact text."""
    fmt = _owner_format()
    if not fmt or not owner_token or not _user32.IsClipboardFormatAvailable(fmt):
        return False
    if _read_open_clipboard_text(fmt) != owner_token:
        return False
    return _read_open_clipboard_text(CF_UNICODETEXT) == expected_text


def set_clipboard(text: str, owner_token: Optional[str] = None) -> bool:
    """
    Sets unicode string to Windows clipboard (supports full emoji & international characters).
    With owner_token, TANVI's ownership marker is written in the SAME clipboard session as the text.
    """
    if not _open_clipboard():
        return False
    try:
        if not _user32.EmptyClipboard():
            return False
        if not _put_clipboard_bytes(CF_UNICODETEXT, (text + "\0").encode("utf-16le")):
            return False
        if owner_token is not None:
            fmt = _owner_format()
            if not fmt or not _put_clipboard_bytes(fmt, (owner_token + "\0").encode("utf-16le")):
                return False
        return True
    except Exception as e:
        logger.error(f"Clipboard error ({type(e).__name__})")
        return False
    finally:
        _user32.CloseClipboard()


def clipboard_owned_by(owner_token: str, expected_text: str) -> bool:
    """True only if the clipboard still holds TANVI's ownership token and exactly expected_text."""
    if not owner_token or not _open_clipboard(4):
        return False
    try:
        return _open_clipboard_owned(owner_token, expected_text)
    except Exception:
        return False
    finally:
        _user32.CloseClipboard()


def restore_clipboard_if_owned(owner_token: str, expected_text: str, previous_text: Optional[str]) -> bool:
    """
    Atomically (inside one clipboard session) verifies TANVI still owns the clipboard with its own
    text and only then restores previous_text. Never touches content the user copied meanwhile.
    """
    if previous_text is None or not owner_token or not _open_clipboard(4):
        return False
    try:
        if not _open_clipboard_owned(owner_token, expected_text):
            return False
        if not _user32.EmptyClipboard():
            return False
        return _put_clipboard_bytes(CF_UNICODETEXT, (previous_text + "\0").encode("utf-16le"))
    except Exception:
        return False
    finally:
        _user32.CloseClipboard()


def get_clipboard_sequence() -> int:
    """Returns the Win32 clipboard sequence number (0 if unavailable)."""
    try:
        val = _user32.GetClipboardSequenceNumber()
        return int(val) if val is not None else 0
    except Exception:
        return 0


def get_clipboard() -> Optional[str]:
    """Reads Unicode text from the Windows clipboard cleanly (returns None if unavailable/non-text)."""
    opened = False
    for _ in range(4):
        if _user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.01)
    if not opened:
        return None
    try:
        h_data = _user32.GetClipboardData(CF_UNICODETEXT)
        if not h_data:
            return None
        p_data = _kernel32.GlobalLock(h_data)
        if not p_data:
            return None
        try:
            return ctypes.wstring_at(p_data)
        finally:
            _kernel32.GlobalUnlock(h_data)
    except Exception:
        return None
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
