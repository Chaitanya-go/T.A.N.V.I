"""
modules/hands.py — Desktop Controller ("Hands") for T.A.N.V.I.
Gives TANVI the ability to execute real-world actions on the user's Windows
laptop: launch apps, directly play YouTube videos/streams (with optional browser
targeting), control media playback, adjust volume with exact percentages,
run background timers & alarms, perform desktop actions, and safely interact
with files & system commands under a strict Permission Gate ("Blockage").

PERMANENT SAFETY NET:
- All file deletions are NON-DESTRUCTIVE and sent directly to the Windows
  Recycle Bin via the Windows Shell API (SHFileOperationW). Files are NEVER
  permanently purged.
- Critical folders (the TANVI project directory, system directories, user root)
  are strictly protected from deletion.
"""

import os
import re
import time
import shutil
import ctypes
from ctypes import wintypes
import urllib.parse
import subprocess
import webbrowser
import threading
import requests
import psutil
import winsound
from utils.logger import get_logger

logger = get_logger("Hands")

# ───────────────────────── Win32 Virtual Key Codes ──────────────────────────
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP   = 0xAF
VK_MEDIA_NEXT  = 0xB0
VK_MEDIA_PREV  = 0xB1
VK_MEDIA_STOP  = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3

KEYEVENTF_KEYUP      = 0x0002
KEYEVENTF_EXTENDEDKEY = 0x0001

# Mouse and Key Codes for GUI Automation
MOUSEEVENTF_LEFTDOWN   = 0x0002
MOUSEEVENTF_LEFTUP     = 0x0004
MOUSEEVENTF_RIGHTDOWN  = 0x0008
MOUSEEVENTF_RIGHTUP    = 0x0010
MOUSEEVENTF_WHEEL      = 0x0800
WHEEL_DELTA            = 120
VK_CONTROL = 0x11
VK_SHIFT   = 0x10
VK_MENU    = 0x12  # Alt
VK_RETURN  = 0x0D
VK_ESCAPE  = 0x1B
VK_TAB     = 0x09
VK_BACK    = 0x08
VK_SPACE   = 0x20
VK_DOWN    = 0x28
VK_UP      = 0x26
VK_LEFT    = 0x25
VK_RIGHT   = 0x27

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
        bytes_data = (text + '\0').encode('utf-16le')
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
        logger.error(f"Failed to set clipboard: {e}")
        return False
    finally:
        _user32.CloseClipboard()

# ──────────────────────── Windows Shell Recycle Bin API ─────────────────────
class SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [
        ('hwnd', wintypes.HWND),
        ('wFunc', wintypes.UINT),
        ('pFrom', wintypes.LPCWSTR),
        ('pTo', wintypes.LPCWSTR),
        ('fFlags', ctypes.c_uint16),
        ('fAnyOperationsAborted', wintypes.BOOL),
        ('hNameMappings', wintypes.LPVOID),
        ('lpszProgressTitle', wintypes.LPCWSTR)
    ]

def send_to_recycle_bin(path: str) -> bool:
    """
    Safely moves a file or folder to the Windows Recycle Bin.
    Uses FO_DELETE (3) with FOF_ALLOWUNDO (0x40), FOF_NOCONFIRMATION (0x10), FOF_SILENT (0x04).
    Files can always be restored by the user from the Windows Recycle Bin.
    """
    try:
        path = os.path.abspath(path).replace('/', '\\') + '\0\0'
        fileop = SHFILEOPSTRUCTW()
        fileop.wFunc = 3  # FO_DELETE
        fileop.pFrom = path
        fileop.fFlags = 0x40 | 0x10 | 0x04  # FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT
        res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(fileop))
        return res == 0
    except Exception as e:
        logger.error(f"Failed to move '{path}' to Recycle Bin: {e}")
        return False

# ──────────────────────── Protected Safety Shield ───────────────────────────
PROTECTED_ROOT_PATHS = [
    os.path.abspath(os.getcwd()).lower(),
    os.path.abspath(os.path.expanduser("~")).lower(),
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
]

PROTECTED_PROJECT_FILES = {
    "main.py", "requirements.txt", "readme.md", ".gitignore",
    "settings.yaml", "settings.example.yaml", "benchmark_suite.py"
}

# Common directories and extensions for smart path resolution
COMMON_DIRS = [
    os.getcwd(),                                      # Priority 1: Current TANVI project workspace
    os.path.join(os.getcwd(), "config"),              # Priority 2: Config directory
    os.path.expanduser("~/Downloads"),                # Priority 3: Downloads
    os.path.expanduser("~/Desktop"),                  # Priority 4: Desktop
    os.path.expanduser("~/Documents"),                # Priority 5: Documents
]
COMMON_EXTS = ["", ".txt", ".py", ".cpp", ".c", ".java", ".json", ".md", ".html", ".pdf", ".docx", ".csv", ".log"]

# ───────────────────── Application Launch Lookup Table ──────────────────────
APP_LOOKUP = {
    # Browsers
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

    # Development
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
    "vs code":       ["code"],
    "vscode":        ["code"],
    "visual studio code": ["code"],
    "terminal":      ["wt", "cmd"],
    "cmd":           ["cmd"],
    "powershell":    ["powershell"],
    "git bash":      ["git-bash"],

    # Productivity
    "notepad": [
        shutil.which("notepad"),
        r"C:\WINDOWS\system32\notepad.exe",
    ],
    "word":          ["winword"],
    "excel":         ["excel"],
    "powerpoint":    ["powerpnt"],
    "outlook":       ["outlook"],
    "teams":         ["ms-teams:"],
    "onenote":       ["onenote:"],

    # Media
    "spotify":       ["spotify"],
    "vlc":           ["vlc"],

    # System / Utilities
    "whatsapp":       ["whatsapp:"],
    "file explorer":  ["explorer"],
    "explorer":       ["explorer"],
    "files":          ["explorer"],
    "calculator":     ["calc"],
    "calc":           ["calc"],
    "settings":       ["ms-settings:"],
    "task manager":   ["taskmgr"],
    "paint":          ["mspaint"],
    "snipping tool":  ["snippingtool"],
    "clock":          ["ms-clock:"],
    "photos":         ["ms-photos:"],
    "store":          ["ms-windows-store:"],
    "camera":         ["microsoft.windows.camera:"],
    "control panel":  ["control"],
    "device manager": ["devmgmt.msc"],
    "disk management":["diskmgmt.msc"],
}


class FocusShield:
    """
    Multitasking context manager that preserves the user's active window
    and physical mouse cursor position across automated desktop actions.
    Ensures that background tasks performed by TANVI do not hijack the user's
    active workflow (e.g. typing in an IDE, browsing, reading).
    """
    def __init__(self, user32, restore_cursor: bool = True, restore_focus: bool = False, delay: float = 0.05):
        self._user32 = user32
        self.restore_cursor = restore_cursor
        self.restore_focus = restore_focus
        self.delay = delay
        self.orig_cursor = None
        self.orig_hwnd = None

    def __enter__(self):
        try:
            # Ensure calling thread has access to interactive desktop
            h_desk = self._user32.OpenInputDesktop(0, False, 0x01FF) or self._user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                self._user32.SetThreadDesktop(h_desk)

            pt = wintypes.POINT()
            if self._user32.GetCursorPos(ctypes.byref(pt)):
                self.orig_cursor = (pt.x, pt.y)
            self.orig_hwnd = self._user32.GetForegroundWindow()
        except Exception:
            pass
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            time.sleep(self.delay)
            if self.restore_cursor and self.orig_cursor:
                self._user32.SetCursorPos(self.orig_cursor[0], self.orig_cursor[1])
            if self.restore_focus and self.orig_hwnd and self._user32.IsWindow(self.orig_hwnd):
                self._user32.SetForegroundWindow(self.orig_hwnd)
        except Exception:
            pass


class DesktopController:
    """Non-blocking, thread-safe desktop controller with UIA, Focus Shield, Local Vision & Recycle Bin safety net."""

    def __init__(self, notify_callback=None, local_vision=None, multitasking_shield: bool = True, uia=None, hud=None):
        self._user32 = ctypes.windll.user32
        self.notify_callback = notify_callback
        self.active_timers = {}
        self._timer_lock = threading.Lock()
        self.local_vision = local_vision
        self.multitasking_shield = multitasking_shield
        self.hud = hud

        # Windows UI Automation (Tier 2 Controller)
        if uia is not None:
            self.uia = uia
        else:
            try:
                from modules.uia_controller import WindowsUIAutomation
                self.uia = WindowsUIAutomation()
            except Exception as e:
                logger.warning(f"UIA controller not initialized: {e}")
                self.uia = None

        logger.info("Desktop Controller (Hands) online with UIA, Focus Shield, Local Vision & Recycle Bin Safety Net.")

    # ──────────────────────── Smart Path Resolution ────────────────────────
    def _resolve_folder_path(self, folder_path: str) -> str:
        """
        Resolves named folders and relative subfolders (e.g., 'Downloads', 'Downloads/da' -> 'Downloads/DAA',
        'Desktop', 'Documents', 'workspace') including case-insensitive & fuzzy subfolder matching.
        """
        import difflib
        if not folder_path:
            return os.getcwd()

        clean = folder_path.strip().strip('"').strip("'").replace("\\", "/")
        clean = re.sub(r'\bunderscore\b', '_', clean, flags=re.IGNORECASE).strip()
        clean = re.sub(r'^(?:tanvi|t\.a\.n\.v\.i)[/\\]?', '', clean, flags=re.IGNORECASE)

        if not clean or clean in (".", "workspace", "project", "tanvi"):
            return os.getcwd()

        expanded = os.path.expanduser(clean)
        if os.path.isdir(expanded):
            return os.path.abspath(expanded)

        # Map leading root aliases
        alias_roots = {
            "downloads": os.path.expanduser("~/Downloads"),
            "download": os.path.expanduser("~/Downloads"),
            "desktop": os.path.expanduser("~/Desktop"),
            "documents": os.path.expanduser("~/Documents"),
            "document": os.path.expanduser("~/Documents"),
        }

        parts = [p for p in clean.split("/") if p]
        first_lower = parts[0].lower()
        if first_lower in alias_roots:
            cur_dir = alias_roots[first_lower]
            sub_parts = parts[1:]
        elif os.path.isabs(expanded):
            parent_dir, trailing_seg = os.path.split(os.path.abspath(expanded))
            if trailing_seg and os.path.isdir(parent_dir):
                cur_dir = parent_dir
                sub_parts = [trailing_seg]
            else:
                return os.path.abspath(expanded)
        else:
            # Check if first part exists inside workspace or standard user roots
            cur_dir = os.getcwd()
            sub_parts = parts
            if not any(os.path.exists(os.path.join(cur_dir, parts[0])) for _ in [0]):
                for cand_root in [os.path.expanduser("~/Downloads"), os.path.expanduser("~/Desktop"), os.path.expanduser("~/Documents")]:
                    cand_sub = os.path.join(cand_root, parts[0])
                    if os.path.isdir(cand_sub):
                        cur_dir = cand_root
                        break

        # Walk segments with exact -> case-insensitive -> fuzzy directory matching
        for seg in sub_parts:
            exact = os.path.join(cur_dir, seg)
            if os.path.isdir(exact):
                cur_dir = os.path.abspath(exact)
                continue
            try:
                dirs = [d for d in os.listdir(cur_dir) if os.path.isdir(os.path.join(cur_dir, d))]
            except Exception:
                return os.path.abspath(os.path.join(cur_dir, seg))

            ci_match = next((d for d in dirs if d.lower() == seg.lower()), None)
            if ci_match:
                cur_dir = os.path.abspath(os.path.join(cur_dir, ci_match))
                continue

            prefix_match = next((d for d in dirs if seg.lower() in d.lower() or d.lower().startswith(seg.lower())), None)
            if prefix_match:
                cur_dir = os.path.abspath(os.path.join(cur_dir, prefix_match))
                continue

            fuzzy = difflib.get_close_matches(seg, dirs, n=1, cutoff=0.55)
            if fuzzy:
                cur_dir = os.path.abspath(os.path.join(cur_dir, fuzzy[0]))
                continue

            return os.path.abspath(os.path.join(cur_dir, seg))

        return cur_dir

    def _is_generic_pdf_query(self, clean_name: str) -> bool:
        """True only when the user asks generically for 'random/any/latest pdf' without a concrete filename."""
        lower_clean = clean_name.lower()
        if "pdf" not in lower_clean:
            return False
        generic_markers = ("random", "any ", "any_", "latest", "recent", "newest", "last ")
        return any(m in lower_clean for m in generic_markers)

    def resolve_filepath(self, filepath: str) -> str:
        """
        Intelligently resolves a filename, subfolder path, or directory across standard folders
        (workspace, Downloads, Desktop, Documents), common extensions, and fuzzy matching.
        """
        if not filepath:
            return None
        import difflib

        filepath = filepath.strip().strip('"').strip("'")
        # Handle spoken artifacts like "underscore"
        clean_name = re.sub(r'\bunderscore\b', '_', filepath, flags=re.IGNORECASE).strip()
        # Strip prefixes like "Tanvi/" or "T.A.N.V.I/" if referring to project directory
        clean_name = re.sub(r'^(?:tanvi|t\.a\.n\.v\.i)[\\/]', '', clean_name, flags=re.IGNORECASE)

        norm_slash = clean_name.replace("\\", "/")

        # 1. Generic "random/latest pdf" request (resolve inside target folder if specified, else Downloads)
        if self._is_generic_pdf_query(clean_name):
            target_dir = os.path.expanduser("~/Downloads")
            if "/" in norm_slash:
                dir_hint = norm_slash.rsplit("/", 1)[0]
                cand_dir = self._resolve_folder_path(dir_hint)
                if os.path.isdir(cand_dir):
                    target_dir = cand_dir
            if os.path.exists(target_dir):
                pdf_files = [
                    os.path.join(target_dir, f) for f in os.listdir(target_dir)
                    if f.lower().endswith(".pdf")
                ]
                if pdf_files:
                    pdf_files.sort(key=os.path.getmtime, reverse=True)
                    logger.info(f"📂 Resolved generic PDF request to latest: {pdf_files[0]}")
                    return pdf_files[0]

        # 2. Direct or alias folder resolution (e.g., "Downloads/DAA" or "Downloads/da")
        expanded = os.path.expanduser(clean_name)
        if os.path.exists(expanded):
            return os.path.abspath(expanded)

        if "/" in norm_slash or norm_slash.lower() in ("downloads", "desktop", "documents"):
            dir_part, file_part = (norm_slash.rsplit("/", 1) if "/" in norm_slash else (norm_slash, ""))
            resolved_dir = self._resolve_folder_path(dir_part)
            if not file_part and os.path.isdir(resolved_dir):
                return resolved_dir
            if os.path.isdir(resolved_dir) and file_part:
                for ext in COMMON_EXTS:
                    cand = os.path.join(resolved_dir, file_part + ext)
                    if os.path.exists(cand):
                        return os.path.abspath(cand)
                # Case-insensitive or fuzzy match inside the resolved directory
                try:
                    entries = os.listdir(resolved_dir)
                    ci = next((e for e in entries if e.lower() == file_part.lower()), None)
                    if ci:
                        return os.path.abspath(os.path.join(resolved_dir, ci))
                    matches = difflib.get_close_matches(file_part, entries, n=1, cutoff=0.55)
                    if matches:
                        matched_cand = os.path.abspath(os.path.join(resolved_dir, matches[0]))
                        logger.info(f"🔍 Fuzzy matched '{filepath}' inside '{resolved_dir}' -> '{matched_cand}'")
                        return matched_cand
                except Exception:
                    pass
                # Concrete path inside explicit folder was not found — do NOT cross-match into unrelated folders
                return None

        # 3. Check if relative to standard root folders
        for base in [os.getcwd(), os.path.expanduser("~")]:
            cand = os.path.join(base, clean_name)
            if os.path.exists(cand):
                return os.path.abspath(cand)

        # 4. Search in common folders with extension fallback
        base_name = os.path.basename(clean_name)
        for folder in COMMON_DIRS:
            if not os.path.exists(folder):
                continue
            for ext in COMMON_EXTS:
                cand = os.path.join(folder, base_name + ext)
                if os.path.exists(cand):
                    return os.path.abspath(cand)

        # 5. Fuzzy search across common folders (handles speech typos like text_delete vs test_delete)
        for folder in COMMON_DIRS:
            if not os.path.exists(folder):
                continue
            try:
                entries = os.listdir(folder)
                matches = difflib.get_close_matches(base_name, entries, n=1, cutoff=0.55)
                if matches:
                    matched_cand = os.path.abspath(os.path.join(folder, matches[0]))
                    logger.info(f"🔍 Fuzzy matched '{filepath}' -> '{matched_cand}'")
                    return matched_cand
                matches = difflib.get_close_matches(base_name + '.txt', entries, n=1, cutoff=0.55)
                if matches:
                    matched_cand = os.path.abspath(os.path.join(folder, matches[0]))
                    logger.info(f"🔍 Fuzzy matched '{filepath}' -> '{matched_cand}'")
                    return matched_cand
            except Exception:
                continue

        return None

    def list_files(self, folder_path: str = "Downloads") -> dict:
        """
        Safely lists files and subfolders inside Downloads, Desktop, Documents, or workspace
        so TANVI never has to guess filenames before reading or opening them.
        """
        resolved_dir = self._resolve_folder_path(folder_path or "Downloads")
        if not os.path.isdir(resolved_dir):
            return {"success": False, "message": f"Directory '{folder_path}' could not be found."}

        norm_dir = os.path.abspath(resolved_dir).lower()
        blocked_sys = (r"c:\windows", r"c:\program files", r"c:\program files (x86)")
        if any(norm_dir == b or norm_dir.startswith(b + "\\") for b in blocked_sys):
            return {"success": False, "message": "Safety Shield: Listing protected Windows system directories is restricted."}

        try:
            entries = sorted(os.listdir(resolved_dir))
            hidden_secrets = {".env", "settings.yaml"}
            items = []
            lines = []
            for name in entries:
                if name.startswith(".") or name.lower() in hidden_secrets or name.endswith(".key"):
                    continue
                full = os.path.join(resolved_dir, name)
                is_dir = os.path.isdir(full)
                size_bytes = 0 if is_dir else os.path.getsize(full)
                size_str = "[DIR]" if is_dir else (
                    f"{size_bytes / (1024*1024):.1f} MB" if size_bytes >= 1024 * 1024 else f"{max(1, size_bytes // 1024)} KB"
                )
                items.append({"name": name, "path": full, "is_dir": is_dir, "size_bytes": size_bytes})
                lines.append(f"- {name} ({size_str})")

            max_show = 50
            shown_lines = "\n".join(lines[:max_show])
            if len(lines) > max_show:
                shown_lines += f"\n... and {len(lines) - max_show} more items."

            summary = f"Directory '{resolved_dir}' contains {len(items)} items:\n{shown_lines}" if items else f"Directory '{resolved_dir}' is empty."
            logger.info(f"📁 Listed {len(items)} items in '{resolved_dir}'")
            return {
                "success": True,
                "directory": resolved_dir,
                "count": len(items),
                "files": items,
                "summary": summary,
                "message": f"Found {len(items)} items in {os.path.basename(resolved_dir) or resolved_dir}."
            }
        except Exception as e:
            logger.error(f"Error listing directory '{resolved_dir}': {e}")
            return {"success": False, "message": f"Could not list directory: {e}"}

    def _bring_window_to_foreground(self, title_substring: str) -> int:
        """Restores a minimized desktop window matching title_substring and brings it to focus."""
        try:
            h_desk = self._user32.OpenInputDesktop(0, False, 0x01FF) or self._user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                self._user32.SetThreadDesktop(h_desk)

            hwnd = None
            if self.uia and self.uia.is_available():
                hwnd = self.uia.find_window_handle(title_substring)
            if hwnd and self._user32.IsWindow(hwnd):
                if self._user32.IsIconic(hwnd):
                    self._user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                else:
                    self._user32.ShowWindow(hwnd, 5)  # SW_SHOW
                self._user32.SetForegroundWindow(hwnd)
                return hwnd
        except Exception as e:
            logger.debug(f"Could not bring '{title_substring}' to foreground: {e}")
        return 0

    def get_active_window(self) -> dict:
        """Returns the current foreground window title and list of visible open windows."""
        try:
            h_desk = self._user32.OpenInputDesktop(0, False, 0x01FF) or self._user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                self._user32.SetThreadDesktop(h_desk)
            fg_hwnd = self._user32.GetForegroundWindow()
            length = self._user32.GetWindowTextLengthW(fg_hwnd) if fg_hwnd else 0
            buff = ctypes.create_unicode_buffer(length + 1)
            if fg_hwnd and length > 0:
                self._user32.GetWindowTextW(fg_hwnd, buff, length + 1)
            fg_title = buff.value

            open_titles = []
            if self.uia and self.uia.is_available():
                open_titles = [w["title"] for w in self.uia.get_open_windows()[:15] if w.get("title")]

            summary = f"Active foreground window: '{fg_title or 'None'}'. Open windows: {', '.join(open_titles[:10])}"
            return {
                "success": True,
                "active_hwnd": fg_hwnd,
                "active_title": fg_title,
                "open_windows": open_titles,
                "summary": summary,
                "message": f"Active window is {fg_title or 'unknown'}."
            }
        except Exception as e:
            return {"success": False, "message": f"Could not inspect active window: {e}"}

    # ──────────────────────── Key Press Simulation ──────────────────────────
    def _press_key(self, vk_code: int):
        """Simulates a single key press and release using Win32 API with hardware scan codes."""
        scan = self._user32.MapVirtualKeyW(vk_code, 0)
        extended_keys = {
            VK_MEDIA_PLAY_PAUSE, VK_MEDIA_NEXT, VK_MEDIA_PREV, VK_MEDIA_STOP,
            VK_VOLUME_UP, VK_VOLUME_DOWN, VK_VOLUME_MUTE,
            VK_DOWN, VK_UP, VK_LEFT, VK_RIGHT
        }
        flags_down = KEYEVENTF_EXTENDEDKEY if vk_code in extended_keys else 0
        flags_up = (KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP) if vk_code in extended_keys else KEYEVENTF_KEYUP
        self._user32.keybd_event(vk_code, scan, flags_down, 0)
        time.sleep(0.04)
        self._user32.keybd_event(vk_code, scan, flags_up, 0)

    # ─────────────────────── 1. Application Launcher ───────────────────────
    def open_application(self, param: str) -> dict:
        """
        Finds and launches a Windows application by name, with optional file/URL arguments.
        Supports:
          - 'Chrome'
          - 'Notepad | mytest.txt'
          - 'Brave | https://youtube.com'
        """
        param = param.strip()
        app_name = param
        arg_val = None

        if "|" in param:
            app_name, arg_val = [x.strip() for x in param.split("|", 1)]

        key = app_name.strip().lower()
        candidates = APP_LOOKUP.get(key)
        if not candidates:
            candidates = [key, key.replace(" ", "")]

        candidates = [c for c in candidates if c]

        cmd_args = []
        if arg_val:
            resolved_file = self.resolve_filepath(arg_val)
            cmd_args = [resolved_file] if resolved_file else [arg_val]

        for candidate in candidates:
            try:
                if candidate.endswith(":") and not cmd_args:
                    os.startfile(candidate)
                    logger.info(f"🚀 Launched '{app_name}' via URI protocol: {candidate}")
                    return {"success": True, "message": f"Opened {app_name}."}

                exe_path = shutil.which(candidate) if not os.path.isabs(candidate) else candidate
                if exe_path and os.path.exists(exe_path):
                    cmd = [exe_path] + cmd_args
                    subprocess.Popen(
                        cmd,
                        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
                    )
                    arg_str = f" with {arg_val}" if arg_val else ""
                    logger.info(f"🚀 Launched '{app_name}'{arg_str} → {exe_path}")
                    return {"success": True, "message": f"Opened {app_name}{arg_str}."}

                try:
                    if not cmd_args:
                        os.startfile(candidate)
                        logger.info(f"🚀 Launched '{app_name}' via os.startfile: {candidate}")
                        return {"success": True, "message": f"Opened {app_name}."}
                except OSError:
                    continue

            except Exception as e:
                logger.debug(f"Failed to launch '{candidate}': {e}")
                continue

        # Fallback 1: Search %LOCALAPPDATA%\Programs\<app_name>\
        local_programs = os.path.expandvars(r"%LOCALAPPDATA%\Programs")
        if os.path.exists(local_programs):
            for d in os.listdir(local_programs):
                if key in d.lower() or d.lower() in key:
                    target_dir = os.path.join(local_programs, d)
                    if os.path.isdir(target_dir):
                        for f in os.listdir(target_dir):
                            if f.lower().endswith(".exe") and not f.lower().startswith("uninstall"):
                                exe_path = os.path.join(target_dir, f)
                                try:
                                    subprocess.Popen(
                                        [exe_path] + cmd_args,
                                        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
                                    )
                                    logger.info(f"🚀 Launched '{app_name}' from LocalAppData: {exe_path}")
                                    return {"success": True, "message": f"Opened {app_name}."}
                                except Exception as e:
                                    logger.debug(f"Failed to launch from LocalAppData: {e}")

        # Fallback 2: Search Start Menu shortcuts (.lnk)
        start_menu_dirs = [
            os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs"),
            os.path.expandvars(r"%PROGRAMDATA%\Microsoft\Windows\Start Menu\Programs"),
        ]
        for sdir in start_menu_dirs:
            if not os.path.exists(sdir):
                continue
            for root, _, files in os.walk(sdir):
                for f in files:
                    if f.lower().endswith(".lnk") and (key in f.lower() or f.lower().replace(".lnk", "") in key):
                        lnk_path = os.path.join(root, f)
                        try:
                            os.startfile(lnk_path)
                            logger.info(f"🚀 Launched '{app_name}' via Start Menu shortcut: {lnk_path}")
                            return {"success": True, "message": f"Opened {app_name}."}
                        except Exception as e:
                            logger.debug(f"Failed to launch shortcut: {e}")

        # Fallback 3: Check running processes to bring already-open window to focus
        for proc in psutil.process_iter(['name']):
            try:
                p_name = proc.info['name'].lower() if proc.info['name'] else ''
                if key in p_name:
                    logger.info(f"🚀 Application '{app_name}' is already running ({p_name}).")
                    return {"success": True, "message": f"{app_name} is already open and active."}
            except Exception:
                continue

        logger.warning(f"❌ Could not find application: '{app_name}'")
        return {"success": False, "message": f"Sorry, I couldn't find '{app_name}' on your system."}

    def close_application(self, param: str) -> dict:
        """
        Closes an application by name (terminating its processes) or closes the active window if no name is specified.
        Examples:
          - 'close_app: Notepad'
          - 'close_app: WhatsApp'
          - 'close_app: window' (presses Alt+F4)
        """
        app_name = param.strip() if param else ""
        clean_name = app_name.lower().replace(".exe", "").strip()

        if not clean_name or clean_name in ("window", "this", "active", "current", "this window"):
            logger.info("🖥️ Closing active window via Alt+F4")
            return self.press_hotkey("alt+f4")

        proc_aliases = {
            "antigravity": ["antigravity.exe", "antigravity ide.exe"],
            "anti-gravity": ["antigravity.exe", "antigravity ide.exe"],
            "whatsapp": ["whatsapp.exe", "whatsapp.root.exe"],
            "chrome": ["chrome.exe"],
            "edge": ["msedge.exe"],
            "notepad": ["notepad.exe"],
            "calc": ["calculatorapp.exe", "calc.exe"],
            "calculator": ["calculatorapp.exe", "calc.exe"],
            "vscode": ["code.exe"],
            "vs code": ["code.exe"],
            "spotify": ["spotify.exe"],
            "terminal": ["windowsterminal.exe", "wt.exe"],
        }
        target_names = proc_aliases.get(clean_name, [clean_name, f"{clean_name}.exe"])

        killed_count = 0
        for proc in psutil.process_iter(['name']):
            try:
                p_name = proc.info['name'].lower() if proc.info['name'] else ''
                if any(t in p_name for t in target_names):
                    proc.terminate()
                    killed_count += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if killed_count > 0:
            logger.info(f"🛑 Closed {killed_count} process(es) for '{app_name}'.")
            return {"success": True, "message": f"Closed {app_name}."}
        else:
            try:
                res = subprocess.run(["taskkill", "/F", "/IM", f"{clean_name}.exe"], capture_output=True)
                if res.returncode == 0:
                    return {"success": True, "message": f"Closed {app_name}."}
            except Exception:
                pass
            return {"success": False, "message": f"Could not find running process for '{app_name}'."}

    # ─────────────────────── 2. Direct YouTube Video Player ────────────────
    def play_youtube(self, query: str) -> dict:
        """
        Searches YouTube for a query, extracts top video ID, and directly
        opens the watch URL in default browser or a specifically requested browser (e.g. Brave, Chrome).
        """
        query = query.strip()
        if not query:
            return {"success": False, "message": "No video or song specified."}

        target_browser = None
        query_lower = query.lower()
        for b_name in ["brave", "chrome", "firefox", "edge"]:
            pattern = rf"\b(?:on|in|using|with)\s+{b_name}\b"
            if re.search(pattern, query_lower):
                target_browser = b_name
                query = re.sub(pattern, "", query, flags=re.IGNORECASE).strip()
                break

        try:
            encoded = urllib.parse.quote_plus(query)
            search_url = f"https://www.youtube.com/results?search_query={encoded}"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            resp = requests.get(search_url, headers=headers, timeout=5)
            video_ids = re.findall(r'/watch\?v=([a-zA-Z0-9_-]{11})', resp.text)
            watch_url = f"https://www.youtube.com/watch?v={video_ids[0]}" if video_ids else search_url

            if target_browser:
                cand_list = APP_LOOKUP.get(target_browser, [target_browser])
                for cand in cand_list:
                    if cand and (os.path.exists(cand) or shutil.which(cand)):
                        exe = shutil.which(cand) or cand
                        subprocess.Popen(
                            [exe, watch_url],
                            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
                        )
                        logger.info(f"▶️ Launched {target_browser.title()} with YouTube URL: {watch_url}")
                        return {"success": True, "message": f"Playing '{query}' on {target_browser.title()} right now."}

            webbrowser.open(watch_url)
            logger.info(f"▶️ Directly playing YouTube video: {watch_url} for '{query}'")
            return {"success": True, "message": f"Playing '{query}' on YouTube right now."}

        except Exception as e:
            logger.error(f"Failed to play YouTube video: {e}")
            fallback_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"
            webbrowser.open(fallback_url)
            return {"success": True, "message": f"Opening YouTube for '{query}'."}

    # ─────────────────────── 3. Media Playback Control ─────────────────────
    def control_media(self, action: str) -> dict:
        """Simulates Windows media keys: play/pause, next, previous, stop."""
        action = action.strip().lower()
        media_map = {
            "play":       VK_MEDIA_PLAY_PAUSE,
            "pause":      VK_MEDIA_PLAY_PAUSE,
            "play_pause": VK_MEDIA_PLAY_PAUSE,
            "play/pause": VK_MEDIA_PLAY_PAUSE,
            "toggle":     VK_MEDIA_PLAY_PAUSE,
            "next":       VK_MEDIA_NEXT,
            "skip":       VK_MEDIA_NEXT,
            "previous":   VK_MEDIA_PREV,
            "prev":       VK_MEDIA_PREV,
            "back":       VK_MEDIA_PREV,
            "stop":       VK_MEDIA_STOP,
        }

        vk = media_map.get(action)
        if not vk:
            return {"success": False, "message": f"Unknown media action '{action}'."}

        self._press_key(vk)
        action_labels = {
            VK_MEDIA_PLAY_PAUSE: "toggled play/pause",
            VK_MEDIA_NEXT: "skipped to next track",
            VK_MEDIA_PREV: "went back to previous track",
            VK_MEDIA_STOP: "stopped playback",
        }
        label = action_labels.get(vk, action)
        logger.info(f"🎵 Media control: {label}")
        return {"success": True, "message": f"Done, I've {label}."}

    # ─────────────────────── 4. Volume Control (Exact & Steps) ─────────────
    def _set_volume_percent(self, target_percent: int):
        """Sets Windows master volume to an exact percentage (0-100%)."""
        target_percent = max(0, min(100, int(target_percent)))
        for _ in range(50):
            self._user32.keybd_event(VK_VOLUME_DOWN, 0, KEYEVENTF_EXTENDEDKEY, 0)
            self._user32.keybd_event(VK_VOLUME_DOWN, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
        steps = target_percent // 2
        for _ in range(steps):
            self._user32.keybd_event(VK_VOLUME_UP, 0, KEYEVENTF_EXTENDEDKEY, 0)
            self._user32.keybd_event(VK_VOLUME_UP, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)

    def control_volume(self, action: str) -> dict:
        """Adjusts system volume: up, down, mute, or exact percentage (e.g. 50, 75%)."""
        action = action.strip().lower()

        digits = re.findall(r"\d+", action)
        if digits:
            pct = int(digits[0])
            self._set_volume_percent(pct)
            logger.info(f"🔊 Volume set to {pct}%")
            return {"success": True, "message": f"Volume set to {pct}%."}

        if action in ("up", "increase", "louder", "raise"):
            for _ in range(5):
                self._press_key(VK_VOLUME_UP)
            logger.info("🔊 Volume increased")
            return {"success": True, "message": "Turned the volume up."}

        elif action in ("down", "decrease", "softer", "lower", "quiet"):
            for _ in range(5):
                self._press_key(VK_VOLUME_DOWN)
            logger.info("🔉 Volume decreased")
            return {"success": True, "message": "Turned the volume down."}

        elif action in ("mute", "unmute", "toggle_mute", "silence"):
            self._press_key(VK_VOLUME_MUTE)
            logger.info("🔇 Volume mute toggled")
            return {"success": True, "message": "Toggled mute."}

        elif action in ("max", "full", "maximum", "100"):
            self._set_volume_percent(100)
            logger.info("🔊 Volume set to maximum")
            return {"success": True, "message": "Volume is now at maximum."}

        elif action in ("min", "minimum", "zero", "0"):
            self._set_volume_percent(0)
            logger.info("🔉 Volume set to zero")
            return {"success": True, "message": "Volume is now muted at zero."}

        else:
            return {"success": False, "message": f"Unknown volume action '{action}'."}

    # ─────────────────────── 5. Background Timers & Alarms ─────────────────
    def _parse_duration_seconds(self, duration_str: str) -> int:
        """Converts strings like '5 minutes', '10 seconds', '1 hour', '10s' to seconds."""
        duration_str = duration_str.lower().strip()
        if not duration_str or "-" in duration_str:
            return 0
        total_seconds = 0

        hours = re.findall(r'(\d+)\s*(?:hours?|hrs?|h)', duration_str)
        mins = re.findall(r'(\d+)\s*(?:minutes?|mins?|m)', duration_str)
        secs = re.findall(r'(\d+)\s*(?:seconds?|secs?|s)', duration_str)

        if hours:
            total_seconds += int(hours[0]) * 3600
        if mins:
            total_seconds += int(mins[0]) * 60
        if secs:
            total_seconds += int(secs[0])

        if total_seconds == 0:
            raw_nums = re.findall(r'\d+', duration_str)
            if raw_nums:
                val = int(raw_nums[0])
                if "min" in duration_str:
                    total_seconds = val * 60
                elif "hour" in duration_str:
                    total_seconds = val * 3600
                else:
                    total_seconds = val

        return total_seconds

    def start_timer(self, duration_str: str) -> dict:
        """Starts a background timer thread with audible alarm on expiry."""
        seconds = self._parse_duration_seconds(duration_str)
        if seconds <= 0:
            return {"success": False, "message": f"Could not determine duration from '{duration_str}'."}

        self.cancel_timer()
        timer_id = f"timer_{int(time.time())}"

        def _alarm_worker():
            time.sleep(seconds)
            with self._timer_lock:
                if timer_id not in self.active_timers:
                    return
                self.active_timers.pop(timer_id, None)

            logger.info(f"⏰ TIMER EXPIRED: {duration_str}")
            try:
                for _ in range(3):
                    winsound.Beep(1200, 200)
                    time.sleep(0.08)
            except Exception:
                pass

            if self.notify_callback:
                try:
                    self.notify_callback(f"Chaitanya, your {duration_str} timer is up!")
                except Exception as e:
                    logger.debug(f"Notify callback error: {e}")

        t = threading.Thread(target=_alarm_worker, daemon=True)
        with self._timer_lock:
            self.active_timers[timer_id] = t
        t.start()

        logger.info(f"⏳ Started background timer for {seconds}s ({duration_str})")
        return {"success": True, "message": f"I've started a {duration_str} timer for you."}

    def cancel_timer(self) -> dict:
        """Cancels all active background timers."""
        with self._timer_lock:
            count = len(self.active_timers)
            self.active_timers.clear()
        if count > 0:
            logger.info(f"⏹️ Cancelled {count} active timer(s).")
            return {"success": True, "message": "I've cancelled your timer."}
        return {"success": True, "message": "No active timers were running."}

    # ─────────────────────── 6. System Vitals ──────────────────────────────
    def get_system_vitals(self) -> dict:
        """Gathers real-time system stats: battery, CPU, RAM, disk."""
        vitals = {}
        battery = psutil.sensors_battery()
        if battery:
            vitals["battery_percent"] = battery.percent
            vitals["plugged_in"] = battery.power_plugged
            vitals["battery_time_left"] = (
                f"{battery.secsleft // 3600}h {(battery.secsleft % 3600) // 60}m"
                if battery.secsleft > 0 and battery.secsleft != psutil.POWER_TIME_UNLIMITED
                else "Calculating..." if not battery.power_plugged else "Charging"
            )
        else:
            vitals["battery_percent"] = None
            vitals["plugged_in"] = None
            vitals["battery_time_left"] = "No battery detected (desktop PC)"

        vitals["cpu_percent"] = psutil.cpu_percent(interval=0.4)
        vitals["cpu_cores"] = psutil.cpu_count(logical=True)

        mem = psutil.virtual_memory()
        vitals["ram_used_gb"] = round(mem.used / (1024**3), 1)
        vitals["ram_total_gb"] = round(mem.total / (1024**3), 1)
        vitals["ram_percent"] = mem.percent

        try:
            disk = psutil.disk_usage("C:\\")
            vitals["disk_free_gb"] = round(disk.free / (1024**3), 1)
            vitals["disk_total_gb"] = round(disk.total / (1024**3), 1)
            vitals["disk_percent"] = disk.percent
        except Exception:
            vitals["disk_free_gb"] = None

        summary_parts = []
        if vitals["battery_percent"] is not None:
            plug_status = "and plugged in" if vitals["plugged_in"] else f"with about {vitals['battery_time_left']} remaining"
            summary_parts.append(f"Battery is at {vitals['battery_percent']}% {plug_status}.")
        else:
            summary_parts.append(vitals["battery_time_left"])

        summary_parts.append(f"CPU usage is at {vitals['cpu_percent']}% across {vitals['cpu_cores']} logical cores.")
        summary_parts.append(f"RAM usage is {vitals['ram_used_gb']}GB out of {vitals['ram_total_gb']}GB ({vitals['ram_percent']}% used).")

        if vitals.get("disk_free_gb") is not None:
            summary_parts.append(f"C: drive has {vitals['disk_free_gb']}GB free out of {vitals['disk_total_gb']}GB ({vitals['disk_percent']}% used).")

        summary = " ".join(summary_parts)
        logger.info(f"📊 System vitals gathered: {summary}")
        return {"success": True, "vitals": vitals, "summary": summary}

    # ─────────────────────── 7. Desktop Actions ────────────────────────────
    def desktop_action(self, action: str, confirmed: bool = False) -> dict:
        """Performs desktop-level actions: show desktop, lock, sleep, minimize, maximize, screenshot."""
        action = action.strip().lower()

        if action in ("show", "show_desktop", "show desktop", "desktop"):
            VK_LWIN, VK_D = 0x5B, 0x44
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_D, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_D, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            logger.info("🖥️ Showing desktop (Win+D)")
            return {"success": True, "message": "Showing your desktop."}

        elif action in ("lock", "lock_screen", "lock screen"):
            self._user32.LockWorkStation()
            logger.info("🔒 Workstation locked")
            return {"success": True, "message": "Locked your laptop."}

        elif action in ("sleep", "suspend", "sleep_pc"):
            if not confirmed:
                logger.info("🛡️ Permission Gate: Blocked desktop sleep. Awaiting confirmation.")
                return {
                    "success": False,
                    "requires_permission": True,
                    "action_type": "desktop",
                    "target": "sleep_pc",
                    "param": "sleep",
                    "message": "I'm ready to put your laptop to sleep. Shall I go ahead?"
                }
            try:
                ctypes.windll.powrprof.SetSuspendState(0, 1, 0)
                logger.info("😴 Laptop suspended to sleep")
                return {"success": True, "message": "Putting your laptop to sleep now."}
            except Exception as e:
                logger.error(f"Sleep failed: {e}")
                return {"success": False, "message": f"Could not put laptop to sleep: {e}"}

        elif action in ("minimize", "minimize_all", "minimize all"):
            VK_LWIN, VK_D = 0x5B, 0x44
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_D, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_D, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            logger.info("🖥️ Minimized all windows")
            return {"success": True, "message": "All windows minimized."}

        elif action in ("maximize", "maximize_window", "maximize window"):
            VK_LWIN, VK_UP = 0x5B, 0x26
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_UP, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_UP, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            logger.info("🖥️ Maximized active window (Win+Up)")
            return {"success": True, "message": "Maximized active window."}

        elif action in ("screenshot", "screen_capture"):
            VK_LWIN, VK_SHIFT, VK_S = 0x5B, 0x10, 0x53
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_SHIFT, 0, 0, 0)
            self._user32.keybd_event(VK_S, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_S, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_SHIFT, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            logger.info("📸 Snipping tool opened")
            return {"success": True, "message": "Opened the snipping tool for you."}

        else:
            return {"success": False, "message": f"Unknown desktop action '{action}'."}

    # ─────────────────────── 8. GUI Automation (UIA Tier 2 & Vision Tier 3) ──
    def uia_click(self, param: str) -> dict:
        """
        Executes a background click on a named UI control via Windows UI Automation.
        Format: 'window | control' or 'control' (using active window)
        """
        if not self.uia or not self.uia.is_available():
            return {"success": False, "message": "Windows UI Automation is not available."}

        parts = [p.strip() for p in param.split("|", 1)]
        if len(parts) == 2:
            win_name, target = parts[0], parts[1]
        else:
            hwnd = self._user32.GetForegroundWindow()
            win_name = hwnd if hwnd else ""
            target = parts[0]

        res = self.uia.click_control(win_name, target)
        if not res.get("success"):
            return res

        if self.hud and "center" in res:
            cx, cy = res["center"]
            self.hud.show_target_highlight(cx, cy, label=res.get("control", target))

        # If UIA fell back to center coordinate click
        if res.get("method") == "center_click" and "center" in res:
            cx, cy = res["center"]
            return self.click_screen(f"raw: {cx}, {cy}", preserve_cursor=True)

        return res

    def uia_type(self, param: str) -> dict:
        """
        Directly sets text in an input/edit control via Windows UI Automation (ValuePattern).
        Format: 'window | control | text' or 'control | text'
        """
        if not self.uia or not self.uia.is_available():
            return {"success": False, "message": "Windows UI Automation is not available."}

        parts = [p.strip() for p in param.split("|")]
        if len(parts) >= 3:
            win_name, target, text = parts[0], parts[1], parts[2]
        elif len(parts) == 2:
            hwnd = self._user32.GetForegroundWindow()
            win_name = hwnd if hwnd else ""
            target, text = parts[0], parts[1]
        else:
            return {"success": False, "message": "UIA type requires target control and text."}

        res = self.uia.set_text(win_name, target, text)
        if not res.get("success"):
            return res

        if res.get("method") == "focus_fallback":
            return self.type_text(text)

        return res

    def uia_list_controls(self, window_name: str) -> dict:
        """Returns all interactive UI controls discovered in a given window with @eN snapshot refs."""
        if not self.uia or not self.uia.is_available():
            return {"success": False, "message": "Windows UI Automation is not available."}

        target_win = window_name.strip() if window_name else ""
        if not target_win:
            hwnd = self._user32.GetForegroundWindow()
            target_win = hwnd if hwnd else ""

        controls = self.uia.list_controls(target_win, max_items=40)
        items = [
            {
                "ref": c.get("ref", ""),
                "name": c["name"],
                "type": c["type"],
                "center": c["center"]
            }
            for c in controls
        ]
        return {
            "success": True,
            "window": str(target_win),
            "count": len(items),
            "controls": items,
            "message": f"Found {len(items)} controls in '{target_win}'."
        }

    def grounded_click(self, target_description: str) -> dict:
        """
        Uses Local Vision-Action model (e.g. moondream or tanvi-gui) to locate
        a target element on screen and click it with Focus Shield.
        """
        target = target_description.strip()
        if not target:
            return {"success": False, "message": "No target specified for grounded click."}

        if not self.local_vision:
            try:
                from modules.local_vision import LocalVisionEngine
                self.local_vision = LocalVisionEngine()
            except Exception as e:
                return {"success": False, "message": f"Local Vision engine unavailable: {e}"}

        if not self.local_vision.is_available():
            return {
                "success": False,
                "message": f"Local vision model '{self.local_vision.model_name}' is not ready in Ollama."
            }

        # 1. Capture screen
        try:
            from modules.vision import ScreenVision
            sv = ScreenVision()
            img_bytes = sv.capture_screen()
        except Exception as e:
            return {"success": False, "message": f"Failed to capture screen for grounding: {e}"}

        if not img_bytes:
            return {"success": False, "message": "Failed to capture desktop screenshot."}

        # 2. Locate element via Local Vision
        sw = self._user32.GetSystemMetrics(0)
        sh = self._user32.GetSystemMetrics(1)
        res = self.local_vision.locate_element(img_bytes, target, screen_size=(sw, sh))

        if not res.get("found"):
            return {
                "success": False,
                "message": f"Could not visually locate '{target}' on your screen."
            }

        nx, ny = res["normalized"]
        logger.info(f"🎯 Local Vision grounded '{target}' at normalized [{nx}, {ny}]")

        # 3. Perform click with Focus Shield
        click_res = self.click_screen(f"{nx}, {ny}", preserve_cursor=True)
        click_res["grounded_coords"] = [nx, ny]
        click_res["target"] = target
        return click_res

    def click_screen(self, param: str, preserve_cursor: bool = True) -> dict:
        """
        Moves the mouse and clicks at specified screen coordinates with Focus Shield.
        If non-coordinate text is provided, attempts Tier 2 UIA click first, then falls back
        to Tier 3 Local Vision visual grounding.
        Supports:
          - "500, 300" (normalized 0-1000 or raw pixels)
          - "500, 300, 2" (double click)
          - "500, 300, right" (right click)
          - "raw: 500, 300" (forces exact raw pixel coordinates)
          - "window | control" or "control_name" (UIA/Local Vision auto-routing)
        """
        try:
            param = param.strip()
            is_raw_forced = False
            if param.lower().startswith(("raw:", "pixel:", "pixels:")):
                is_raw_forced = True
                param = re.sub(r'^(?:raw|pixel|pixels):\s*', '', param, flags=re.IGNORECASE)

            parts = [p.strip() for p in param.split(",")]
            if len(parts) < 2:
                # If param has no comma, check if it's descriptive target
                if any(c.isalpha() for c in param) or "|" in param:
                    # 1. Try UIA first (Tier 2)
                    if self.uia and self.uia.is_available():
                        uia_res = self.uia_click(param)
                        if uia_res.get("success"):
                            return uia_res
                    # 2. Fall back to Local Vision (Tier 3)
                    return self.grounded_click(param)
                return {"success": False, "message": "Click requires at least x and y coordinates."}

            try:
                raw_x = float(parts[0])
                raw_y = float(parts[1])
            except ValueError:
                # Target like "search bar, top"
                if self.uia and self.uia.is_available():
                    uia_res = self.uia_click(param)
                    if uia_res.get("success"):
                        return uia_res
                return self.grounded_click(param)

            screen_w = self._user32.GetSystemMetrics(0)
            screen_h = self._user32.GetSystemMetrics(1)

            if is_raw_forced:
                x = int(raw_x)
                y = int(raw_y)
            # If 0.0 <= raw <= 1.0 (percentage), scale to screen dimensions
            elif 0.0 <= raw_x <= 1.0 and 0.0 <= raw_y <= 1.0:
                x = int(raw_x * screen_w)
                y = int(raw_y * screen_h)
            # Standard Gemini 0-1000 visual grounding coordinates
            elif 0 <= raw_x <= 1000 and 0 <= raw_y <= 1000:
                x = int((raw_x / 1000.0) * screen_w)
                y = int((raw_y / 1000.0) * screen_h)
            else:
                x = int(raw_x)
                y = int(raw_y)

            # Bounds check
            x = max(0, min(screen_w - 1, x))
            y = max(0, min(screen_h - 1, y))

            button = "left"
            clicks = 1
            if len(parts) >= 3:
                p3 = parts[2].lower()
                if p3 in ("right", "r"):
                    button = "right"
                elif p3.isdigit():
                    clicks = int(p3)
            if len(parts) >= 4:
                p4 = parts[3].lower()
                if p4 in ("right", "r"):
                    button = "right"

            clicks = max(1, min(3, clicks))

            # Preserve user's original cursor position if Focus Shield is active
            orig_cursor = None
            if preserve_cursor and self.multitasking_shield:
                pt = wintypes.POINT()
                if self._user32.GetCursorPos(ctypes.byref(pt)):
                    orig_cursor = (pt.x, pt.y)

            if self.hud:
                self.hud.show_target_highlight(x, y, label=f"Click ({x}, {y})")

            self._user32.SetCursorPos(x, y)
            time.sleep(0.05)

            down_event = MOUSEEVENTF_RIGHTDOWN if button == "right" else MOUSEEVENTF_LEFTDOWN
            up_event = MOUSEEVENTF_RIGHTUP if button == "right" else MOUSEEVENTF_LEFTUP

            for _ in range(clicks):
                self._user32.mouse_event(down_event, 0, 0, 0, 0)
                time.sleep(0.04)
                self._user32.mouse_event(up_event, 0, 0, 0, 0)
                if clicks > 1:
                    time.sleep(0.08)

            # Restore original cursor position so user workflow is uninterrupted
            if orig_cursor:
                time.sleep(0.04)
                self._user32.SetCursorPos(orig_cursor[0], orig_cursor[1])

            logger.info(f"🖱️ Clicked at ({x}, {y}) [button={button}, clicks={clicks}] (cursor restored={orig_cursor is not None})")
            return {"success": True, "message": f"Clicked at ({x}, {y}).", "button": button, "clicks": clicks}
        except Exception as e:
            logger.error(f"Error executing click at '{param}': {e}")
            return {"success": False, "message": f"Click failed: {e}"}

    def scroll_screen(self, param: str) -> dict:
        """
        Scrolls the mouse wheel up or down.
        Supports:
          - "down" (scrolls down standard amount)
          - "up" (scrolls up standard amount)
          - "down, 5" (scrolls down 5 notches)
          - "up, 3" (scrolls up 3 notches)
          - "down, 5, 250, 400" (moves mouse to x, y before scrolling)
        """
        try:
            param = param.strip()
            parts = [p.strip() for p in param.split(",")]
            direction = parts[0].lower() if parts else "down"

            steps = 3
            if len(parts) >= 2 and parts[1].isdigit():
                steps = int(parts[1])

            # Optional position to move mouse to before scrolling
            if len(parts) >= 4:
                try:
                    px = float(parts[2])
                    py = float(parts[3])
                    screen_w = self._user32.GetSystemMetrics(0)
                    screen_h = self._user32.GetSystemMetrics(1)
                    if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
                        mx, my = int(px * screen_w), int(py * screen_h)
                    elif 0 <= px <= 1000 and 0 <= py <= 1000:
                        mx, my = int((px / 1000.0) * screen_w), int((py / 1000.0) * screen_h)
                    else:
                        mx, my = int(px), int(py)
                    self._user32.SetCursorPos(mx, my)
                    time.sleep(0.05)
                except Exception:
                    pass

            if direction in ("down", "d", "scroll_down"):
                delta = -WHEEL_DELTA * steps
            elif direction in ("up", "u", "scroll_up"):
                delta = WHEEL_DELTA * steps
            else:
                try:
                    delta = int(direction)
                except ValueError:
                    delta = -WHEEL_DELTA * 3

            self._user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta, 0)
            logger.info(f"📜 Mouse scrolled: direction='{direction}', delta={delta}")
            return {"success": True, "message": f"Scrolled {direction}."}
        except Exception as e:
            logger.error(f"Error scrolling screen with '{param}': {e}")
            return {"success": False, "message": f"Scroll failed: {e}"}

    def type_text(self, text: str, press_enter: bool = False) -> dict:
        """
        Types text into the currently focused window using clipboard paste (Ctrl+V)
        for instant, reliable emoji and Unicode support. Optionally presses Enter afterwards.
        """
        text = text.strip()
        if not text:
            return {"success": False, "message": "No text provided to type."}

        try:
            if not set_clipboard(text):
                return {"success": False, "message": "Failed to set clipboard for typing."}

            time.sleep(0.05)
            # Simulate Ctrl + V
            VK_V = 0x56
            self._user32.keybd_event(VK_CONTROL, 0, 0, 0)
            self._user32.keybd_event(VK_V, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_V, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
            time.sleep(0.05)

            if press_enter:
                self._press_key(VK_RETURN)
                logger.info(f"⌨️ Typed text and pressed Enter: '{text[:50]}'")
                return {"success": True, "message": "Typed text and submitted."}
            else:
                logger.info(f"⌨️ Typed text: '{text[:50]}'")
                return {"success": True, "message": "Typed text."}
        except Exception as e:
            logger.error(f"Error typing text: {e}")
            return {"success": False, "message": f"Typing failed: {e}"}

    def press_hotkey(self, keys: str) -> dict:
        """
        Simulates keyboard hotkey combinations (e.g. 'enter', 'tab', 'ctrl+a', 'esc').
        """
        keys = keys.strip().lower()
        key_map = {
            "enter": VK_RETURN, "return": VK_RETURN,
            "tab": VK_TAB,
            "esc": VK_ESCAPE, "escape": VK_ESCAPE,
            "backspace": VK_BACK, "bksp": VK_BACK,
            "space": VK_SPACE,
            "ctrl": VK_CONTROL, "control": VK_CONTROL,
            "alt": VK_MENU,
            "shift": VK_SHIFT,
            "win": 0x5B, "windows": 0x5B,
            "delete": 0x2E, "del": 0x2E,
            "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
            "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
            "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
            "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
        }

        parts = [p.strip() for p in keys.split("+")]
        try:
            vk_list = []
            for p in parts:
                if p in key_map:
                    vk_list.append(key_map[p])
                elif len(p) == 1:
                    vk_list.append(ord(p.upper()))
                else:
                    return {"success": False, "message": f"Unknown key '{p}'."}

            for vk in vk_list:
                self._user32.keybd_event(vk, 0, 0, 0)
            time.sleep(0.04)
            for vk in reversed(vk_list):
                self._user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)

            logger.info(f"⌨️ Hotkey pressed: {keys}")
            return {"success": True, "message": f"Pressed hotkey {keys}."}
        except Exception as e:
            logger.error(f"Error pressing hotkey '{keys}': {e}")
            return {"success": False, "message": f"Hotkey failed: {e}"}

    def whatsapp_draft(self, param: str, confirmed: bool = False) -> dict:
        """
        Reliably navigates WhatsApp to search for a recipient, opens their chat,
        and drafts the message into the active text box WITHOUT sending it.
        Format: "recipient | message" or "recipient: message"
        """
        parts = [p.strip() for p in re.split(r'[|:]', param, maxsplit=1)]
        if len(parts) < 2:
            contact = ""
            message = param.strip()
        else:
            contact = parts[0]
            message = parts[1]

        is_pronoun_or_current = contact.lower() in (
            "him", "her", "them", "this person", "chat", "current", "active", "it", "", "you"
        )

        if not confirmed:
            logger.info(f"📱 Navigating WhatsApp to draft message for '{contact}'...")
            # 1. Launch / focus WhatsApp and restore window if minimized
            self.open_application("WhatsApp")
            time.sleep(0.4)
            self._bring_window_to_foreground("WhatsApp")
            time.sleep(0.3)

            # 2. If a specific new contact is requested (not 'him'/'her' when already in chat)
            if contact and not is_pronoun_or_current:
                # Ctrl+F to focus search bar
                self.press_hotkey("ctrl+f")
                time.sleep(0.3)
                # Clear any existing search query so it never concatenates
                self.press_hotkey("ctrl+a")
                time.sleep(0.1)
                self._press_key(VK_BACK)
                time.sleep(0.1)
                # Type the contact name into search
                self.type_text(contact, press_enter=False)
                time.sleep(0.7)
                # Press Down Arrow to highlight first result in dropdown
                self._press_key(VK_DOWN)
                time.sleep(0.25)
                # Press Enter to open the top matched chat
                self._press_key(VK_RETURN)
                time.sleep(0.4)

            # 3. Focus the message input field dynamically via high-speed COM FindFirst (<250ms!)
            focused_input = False
            detected_recipient = ""
            message_edit_el = None
            if self.uia and self.uia.is_available():
                wa_hwnd = self.uia.find_window_handle("WhatsApp")
                if wa_hwnd:
                    msg_ctrl = self.uia.find_first_control(
                        wa_hwnd,
                        control_type_id=50004,
                        exclude_names=["Search or start a new chat", ""]
                    )
                    if msg_ctrl:
                        cname = msg_ctrl.get("name", "")
                        cx, cy = msg_ctrl.get("center", (0, 0))
                        if cx > 300 and cy > 400:
                            if "type a message to " in cname.lower():
                                detected_recipient = cname.split("to ", 1)[-1].strip()
                            message_edit_el = msg_ctrl.get("element")
                            self.click_screen(f"raw: {cx}, {cy}")
                            time.sleep(0.2)
                            focused_input = True

            if not focused_input:
                self.click_screen("raw: 1000, 780")
                time.sleep(0.2)

            # 4. Type the draft message into the active message input box
            verified_draft = False
            if message:
                self.type_text(message, press_enter=False)
                logger.info(f"✍️ Drafted message in WhatsApp: '{message}'")
                if message_edit_el is not None and self.uia:
                    try:
                        # Check ONLY inside that single Edit element (instant <20ms)
                        cond_true = self.uia.uia.CreateTrueCondition()
                        sub_nodes = message_edit_el.FindAll(4, cond_true)  # 4 == TreeScope_Descendants
                        msg_snippet = message[:20].lower()
                        for i in range(min(sub_nodes.Length, 10)):
                            s_name = (sub_nodes.GetElement(i).CurrentName or "").lower()
                            if msg_snippet in s_name:
                                verified_draft = True
                                break
                    except Exception:
                        pass

            target_label = contact if contact else (detected_recipient or "recipient")
            recipient_note = f" (chat box reports: '{detected_recipient}')" if detected_recipient else ""
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "hotkey",
                "target": "send_message",
                "param": "enter",
                "verified": verified_draft,
                "detected_recipient": detected_recipient,
                "message": f"I've opened {target_label}'s chat{recipient_note} and drafted that message for you. Please check your screen—shall I hit send?"
            }
        else:
            self._press_key(VK_RETURN)
            logger.info("⌨️ Confirmed send in WhatsApp: pressed Enter.")
            return {"success": True, "message": "Message sent on WhatsApp."}

    def whatsapp_open(self, contact_name: str) -> dict:
        """
        Brings WhatsApp to foreground, searches for the contact/group name via Ctrl+F,
        and opens their chat by pressing Enter.
        """
        contact = contact_name.strip()
        if not contact:
            return self.open_application("WhatsApp")

        logger.info(f"📱 Opening WhatsApp chat for '{contact}'...")
        self.open_application("WhatsApp")
        time.sleep(0.4)
        self._bring_window_to_foreground("WhatsApp")
        time.sleep(0.3)
        self.press_hotkey("ctrl+f")
        time.sleep(0.3)
        # Clear any existing search query so it never concatenates
        self.press_hotkey("ctrl+a")
        time.sleep(0.1)
        self._press_key(VK_BACK)
        time.sleep(0.1)
        self.type_text(contact, press_enter=False)
        time.sleep(0.6)
        self._press_key(VK_DOWN)
        time.sleep(0.2)
        self._press_key(VK_RETURN)
        time.sleep(0.3)
        return {"success": True, "message": f"Opened {contact}'s chat in WhatsApp."}

    def _find_preferred_browser(self) -> tuple:
        """
        Finds the best desktop browser executable to open web apps (e.g. Gmail).
        Prefers currently running browsers (Chrome -> Brave -> Edge -> Firefox), then installed Chrome.
        Returns (browser_name, exe_path) or (None, None).
        """
        running_procs = set()
        for p in psutil.process_iter(["name"]):
            try:
                if p.info["name"]:
                    running_procs.add(p.info["name"].lower())
            except Exception:
                pass

        browser_order = [
            ("Google Chrome", "chrome.exe", APP_LOOKUP.get("chrome", [])),
            ("Brave", "brave.exe", APP_LOOKUP.get("brave", [])),
            ("Microsoft Edge", "msedge.exe", APP_LOOKUP.get("edge", [])),
        ]

        # Pass 1: Prefer an already-running browser (Chrome > Brave > Edge)
        for label, proc_name, cands in browser_order:
            if proc_name in running_procs:
                for c in cands:
                    exe = shutil.which(c) if c and not os.path.isabs(c) else c
                    if exe and os.path.exists(exe):
                        return label, exe

        # Pass 2: Any installed preferred browser
        for label, _, cands in browser_order:
            for c in cands:
                exe = shutil.which(c) if c and not os.path.isabs(c) else c
                if exe and os.path.exists(exe):
                    return label, exe

        return None, None

    def draft_email(self, param: str) -> dict:
        """
        Drafts an email in Gmail Compose using the user's active/preferred browser
        and verifies that the browser window came up cleanly.
        Format: "recipient | subject | body" or "recipient | body"
        """
        parts = [p.strip() for p in param.split("|", 2)]
        recipient = parts[0] if len(parts) > 0 else ""
        subject = parts[1] if len(parts) > 2 else "Message from Chaitanya"
        body = parts[2] if len(parts) > 2 else (parts[1] if len(parts) > 1 else "")

        if not recipient or "@" not in recipient:
            return {
                "success": False,
                "message": f"Please specify a valid recipient email address (received '{recipient}')."
            }

        gmail_url = (
            f"https://mail.google.com/mail/?view=cm&fs=1"
            f"&to={urllib.parse.quote(recipient)}"
            f"&su={urllib.parse.quote(subject)}"
            f"&body={urllib.parse.quote(body)}"
        )

        try:
            browser_name, browser_exe = self._find_preferred_browser()
            if browser_exe:
                subprocess.Popen(
                    [browser_exe, gmail_url],
                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
                )
                used_client = browser_name
            else:
                webbrowser.open(gmail_url)
                used_client = "default browser"

            time.sleep(0.8)
            if browser_name:
                self._bring_window_to_foreground("Chrome" if "Chrome" in browser_name else browser_name.split()[-1])

            win_state = self.get_active_window()
            active_title = win_state.get("active_title", "")
            open_titles = " | ".join(win_state.get("open_windows", []))
            verified = any(k in (active_title + " " + open_titles).lower() for k in ["gmail", "compose", "chrome", "brave", "edge"])

            logger.info(f"📧 Launched Gmail Compose for '{recipient}' in {used_client} (verified={verified}, active='{active_title}').")
            return {
                "success": True,
                "verified": verified,
                "browser": used_client,
                "url": gmail_url,
                "message": f"I've opened Gmail Compose in {used_client} with a draft to {recipient} about '{subject}'. Please review your screen before sending."
            }
        except Exception as e:
            logger.error(f"Failed to draft email: {e}")
            return {"success": False, "message": f"Could not launch Gmail compose window: {e}"}

    def _save_docx(self, filepath: str, title: str, content: str) -> str:
        """
        Shared helper that writes valid, formatted Word (.docx) documents using python-docx.
        Supports markdown headings (#, ##, ###), bullets (-, *, •), and paragraphs.
        """
        import docx
        doc = docx.Document()
        if title:
            doc.add_heading(title, level=0)

        text_body = (content or "").replace("\\n", "\n").strip()
        if text_body:
            for line in text_body.split("\n"):
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("### "):
                    doc.add_heading(stripped[4:].replace("**", "").strip(), level=3)
                elif stripped.startswith("## "):
                    doc.add_heading(stripped[3:].replace("**", "").strip(), level=2)
                elif stripped.startswith("#"):
                    doc.add_heading(stripped.lstrip("#").replace("**", "").strip(), level=1)
                elif stripped.startswith(("- ", "* ", "• ")):
                    item_txt = stripped[2:].replace("**", "").strip()
                    try:
                        doc.add_paragraph(item_txt, style="List Bullet")
                    except Exception:
                        doc.add_paragraph(f"• {item_txt}")
                else:
                    doc.add_paragraph(stripped.replace("**", ""))
        else:
            doc.add_paragraph(f"Document: {title or 'Untitled'} (prepared by TANVI).")

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        doc.save(filepath)
        return filepath

    def create_word_report(self, param: str) -> dict:
        """
        Creates a formatted Microsoft Word document (.docx) and opens it in Word.
        Formats:
          - "topic or title | content"
          - "Downloads/Folder/file.docx | title | content"
        """
        parts = [p.strip() for p in param.split("|")]
        if len(parts) >= 3 and parts[0].lower().endswith(".docx"):
            raw_path, title, content = parts[0], parts[1], parts[2]
            doc_path = self._resolve_target_write_path(raw_path)
        elif len(parts) >= 2:
            first, content = parts[0], parts[1]
            if first.lower().endswith(".docx") or "/" in first or "\\" in first:
                doc_path = self._resolve_target_write_path(first if first.lower().endswith(".docx") else first + ".docx")
                title = os.path.splitext(os.path.basename(doc_path))[0].replace("_", " ")
            else:
                title = first or "Report"
                safe_filename = re.sub(r'[^a-zA-Z0-9_\- ]', '', title).replace(" ", "_")[:40] or "Report"
                doc_path = os.path.join(os.path.expanduser("~/Documents"), f"{safe_filename}.docx")
        else:
            title = parts[0] if parts and parts[0] else "Report"
            content = ""
            safe_filename = re.sub(r'[^a-zA-Z0-9_\- ]', '', title).replace(" ", "_")[:40] or "Report"
            doc_path = os.path.join(os.path.expanduser("~/Documents"), f"{safe_filename}.docx")

        try:
            self._save_docx(doc_path, title, content)
            if not os.path.exists(doc_path) or os.path.getsize(doc_path) < 1000:
                return {"success": False, "message": "Generated Word document failed size verification."}

            logger.info(f"📄 Created Word document: {doc_path} ({os.path.getsize(doc_path)} bytes)")
            self.open_file(doc_path)
            return {
                "success": True,
                "target": doc_path,
                "message": f"Created '{os.path.basename(doc_path)}' and opened it in Word."
            }
        except Exception as e:
            logger.error(f"Failed to create Word report: {e}")
            return {"success": False, "message": f"Could not create Word document: {e}"}

    # ─────────────────────── 8. URL / Web Search Opener ────────────────────
    def open_url(self, url: str = None, search_query: str = None) -> dict:
        """Opens a URL or performs a Google search."""
        try:
            if url:
                if not url.startswith(("http://", "https://")):
                    url = "https://" + url
                webbrowser.open(url)
                logger.info(f"🌐 Opened URL: {url}")
                return {"success": True, "message": f"Opening {url} in your browser."}

            elif search_query:
                search_url = f"https://www.google.com/search?q={urllib.parse.quote_plus(search_query)}"
                webbrowser.open(search_url)
                logger.info(f"🔎 Web search opened: '{search_query}'")
                return {"success": True, "message": f"Searching Google for '{search_query}'."}

            else:
                return {"success": False, "message": "No URL or search query provided."}

        except Exception as e:
            logger.error(f"Failed to open URL/search: {e}")
            return {"success": False, "message": f"Couldn't open the browser: {e}"}

    # ─────────────────────── 9. File Operations (PERMISSION GATE) ──────────
    def open_file(self, param: str) -> dict:
        """
        Opens a file in its default program or in a specified application (e.g. Notepad, VS Code).
        Formats:
          - 'mytest.txt'
          - 'mytest' (fuzzy match across Downloads, Desktop, workspace)
          - 'mytest.txt | notepad'
          - 'notepad | mytest.txt'
        """
        param = param.strip()
        target_file = param
        app_name = None

        if "|" in param:
            p1, p2 = [x.strip() for x in param.split("|", 1)]
            if p1.lower() in APP_LOOKUP or shutil.which(p1):
                app_name = p1
                target_file = p2
            else:
                target_file = p1
                app_name = p2

        resolved_path = self.resolve_filepath(target_file)
        if not resolved_path:
            logger.warning(f"❌ Could not resolve file: '{target_file}'")
            return {
                "success": False,
                "message": f"I couldn't find '{target_file}' in your Downloads, Desktop, or workspace."
            }

        file_basename = os.path.basename(resolved_path)

        if app_name:
            app_key = app_name.lower().strip()
            candidates = APP_LOOKUP.get(app_key, [app_name])
            for cand in candidates:
                if not cand:
                    continue
                exe = shutil.which(cand) or (cand if os.path.exists(cand) else None)
                if exe:
                    try:
                        subprocess.Popen(
                            [exe, resolved_path],
                            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
                        )
                        logger.info(f"📂 Opened '{resolved_path}' with {app_name} ({exe})")
                        return {"success": True, "message": f"Opened {file_basename} in {app_name}."}
                    except Exception as e:
                        logger.debug(f"Failed to open with {cand}: {e}")

        try:
            os.startfile(resolved_path)
            logger.info(f"📂 Opened file via default association: {resolved_path}")
            return {"success": True, "message": f"Opened {file_basename} for you."}
        except Exception as e:
            logger.error(f"Error opening file '{resolved_path}': {e}")
            return {"success": False, "message": f"Could not open file: {e}"}

    @staticmethod
    def _clean_extracted_text(text: str) -> str:
        """Cleans null characters and spacing artifacts from PDF/document text extraction."""
        if not text:
            return ""
        # Replace stray null glyphs (common font-encoding artifact in PDFs) and normalize whitespace
        cleaned = text.replace("\x00", "")
        cleaned = re.sub(r'[ \t]{2,}', ' ', cleaned)
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        return cleaned.strip()

    def _get_ocr_engine(self):
        """Lazy-loads RapidOCR (ONNX CPU) only when a scanned/image PDF page is encountered."""
        if not hasattr(self, "_ocr_engine") or self._ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._ocr_engine = RapidOCR()
                logger.info("🔍 RapidOCR (ONNX CPU) engine initialized for scanned document pages.")
            except Exception as e:
                logger.warning(f"RapidOCR unavailable: {e}")
                self._ocr_engine = False
        return self._ocr_engine if self._ocr_engine is not False else None

    def _extract_pdf_smart(self, path: str, max_chars: int = 20000) -> str:
        """
        Extracts PDF text with PyMuPDF (fast, layout-clean), sampling across the full document
        for long books, and automatically falls back to RapidOCR on scanned/image-only pages.
        """
        try:
            import pymupdf
            doc = pymupdf.open(path)
            total_pages = len(doc)
            if total_pages == 0:
                return ""

            # Sample evenly across huge books (e.g. 78-page notes) so summary covers start, middle, and end
            if total_pages <= 30:
                page_indices = list(range(total_pages))
            else:
                step = total_pages / 30.0
                page_indices = sorted({min(total_pages - 1, int(i * step)) for i in range(30)})

            pdf_texts = []
            total_len = 0
            per_page_cap = max(600, max_chars // max(1, len(page_indices)))
            ocr_pages_done = 0

            for idx in page_indices:
                page = doc[idx]
                txt = self._clean_extracted_text(page.get_text("text") or "")

                # Scanned/image-only page fallback -> RapidOCR (cap OCR at 6 pages per call for speed)
                if len(txt) < 40 and ocr_pages_done < 6:
                    ocr = self._get_ocr_engine()
                    if ocr is not None:
                        try:
                            pix = page.get_pixmap(dpi=150)
                            ocr_res, _ = ocr(pix.tobytes("png"))
                            if ocr_res:
                                txt = self._clean_extracted_text("\n".join(line[1] for line in ocr_res if len(line) > 1))
                                ocr_pages_done += 1
                        except Exception as oe:
                            logger.debug(f"RapidOCR page {idx + 1} failed: {oe}")

                if txt:
                    snippet = txt[:per_page_cap] if total_pages > 30 else txt
                    pdf_texts.append(f"[Page {idx + 1}/{total_pages}]\n{snippet}")
                    total_len += len(snippet)
                    if total_len >= max_chars:
                        break

            doc.close()
            if pdf_texts:
                return "\n\n".join(pdf_texts)[:max_chars]
        except Exception as e:
            logger.debug(f"PyMuPDF extraction fallback to pypdf for '{path}': {e}")

        # Fallback to pypdf
        try:
            import pypdf
            reader = pypdf.PdfReader(path)
            pdf_texts = []
            total_len = 0
            for idx, page in enumerate(reader.pages[:25], start=1):
                t = self._clean_extracted_text(page.extract_text() or "")
                if t:
                    pdf_texts.append(f"[Page {idx}]\n{t}")
                    total_len += len(t)
                    if total_len >= max_chars:
                        break
            return "\n\n".join(pdf_texts)[:max_chars]
        except Exception as pe:
            logger.warning(f"pypdf extraction failed for '{path}': {pe}")
            return ""

    def _extract_single_file_text(self, path: str, max_chars: int = 20000) -> str:
        """Extracts readable text from .pdf (with OCR fallback), .docx/.doc, or plain-text files."""
        ext = os.path.splitext(path)[1].lower()
        content = ""
        if ext == ".pdf":
            content = self._extract_pdf_smart(path, max_chars=max_chars)
        elif ext in (".docx", ".doc"):
            try:
                import docx
                doc = docx.Document(path)
                content = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])[:max_chars]
            except Exception as de:
                logger.warning(f"docx extraction failed for '{path}': {de}")

        if not content:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(max_chars)
        return self._clean_extracted_text(content)

    def read_file(self, filepath: str, confirmed: bool = False) -> dict:
        """
        Reads content from a file (txt, code, PDF, DOCX) or batch-reads all documents
        inside a folder under permission blockage.
        """
        resolved_path = self.resolve_filepath(filepath)
        if not resolved_path:
            # Also try resolving as directory (e.g., "Downloads/DAA")
            cand_dir = self._resolve_folder_path(filepath)
            if os.path.isdir(cand_dir):
                resolved_path = cand_dir
            else:
                return {"success": False, "message": f"File or folder '{filepath}' could not be found."}

        file_basename = os.path.basename(resolved_path) or resolved_path
        is_dir = os.path.isdir(resolved_path)
        if not confirmed:
            kind_label = "all documents in folder" if is_dir else "file"
            logger.info(f"🛡️ Permission Gate: Blocked read_file for {kind_label} '{resolved_path}'. Awaiting user confirmation.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "read_file",
                "target": resolved_path,
                "param": resolved_path,
                "message": f"I need your permission before reading {kind_label} '{file_basename}'. Should I proceed?"
            }

        try:
            if is_dir:
                supported_exts = (".pdf", ".docx", ".txt", ".md")
                doc_files = sorted([
                    os.path.join(resolved_path, f) for f in os.listdir(resolved_path)
                    if os.path.isfile(os.path.join(resolved_path, f)) and f.lower().endswith(supported_exts)
                ])
                if not doc_files:
                    return {"success": False, "message": f"No readable PDF, Word, or text files found inside '{file_basename}'."}

                per_file_budget = max(900, min(2500, 14000 // len(doc_files)))
                sections = []
                for fpath in doc_files[:15]:
                    fname = os.path.basename(fpath)
                    extracted = self._extract_single_file_text(fpath, max_chars=per_file_budget)
                    sections.append(f"=== FILE: {fname} ===\n{extracted[:per_file_budget]}")
                content = "\n\n".join(sections)[:15000]
                logger.info(f"📚 Batch-read {len(sections)} files ({len(content)} chars) from folder: {resolved_path}")
                return {
                    "success": True,
                    "target": resolved_path,
                    "content": content,
                    "files_read": [os.path.basename(p) for p in doc_files[:15]],
                    "message": f"Successfully read {len(sections)} files from '{file_basename}'."
                }

            content = self._extract_single_file_text(resolved_path, max_chars=12000)
            logger.info(f"📖 Read {len(content)} chars from: {resolved_path}")
            return {"success": True, "target": resolved_path, "content": content, "message": f"Successfully read '{file_basename}'."}
        except Exception as e:
            logger.error(f"Error reading '{resolved_path}': {e}")
            return {"success": False, "message": f"Could not read file: {e}"}

    def _resolve_target_write_path(self, raw_path: str) -> str:
        """Resolves destination paths for writing files, supporting fuzzy subfolder aliases (e.g. Downloads/da -> Downloads/DAA)."""
        clean_path = re.sub(r'^(?:tanvi|t\.a\.n\.v\.i)[\\/]', '', raw_path.strip().strip('"').strip("'"), flags=re.IGNORECASE)
        clean_path = clean_path.replace("\\", "/")

        if "/" in clean_path and not os.path.isabs(clean_path):
            dir_part, fname = clean_path.rsplit("/", 1)
            resolved_dir = self._resolve_folder_path(dir_part)
            return os.path.abspath(os.path.join(resolved_dir, fname))

        if not os.path.isabs(clean_path) and not clean_path.startswith((".", "/")):
            return os.path.abspath(clean_path)
        return os.path.abspath(os.path.expanduser(clean_path))

    def write_file(self, param: str, confirmed: bool = False) -> dict:
        """Writes content to a file (automatically generating valid .docx for Word files) under permission blockage."""
        parts = param.split("|", 1)
        raw_path = parts[0].strip().strip('"').strip("'")
        content = parts[1].strip() if len(parts) > 1 else ""

        filepath = self._resolve_target_write_path(raw_path)

        file_basename = os.path.basename(filepath)
        if not confirmed:
            logger.info(f"🛡️ Permission Gate: Blocked write_file for '{filepath}'. Awaiting user confirmation.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "write_file",
                "target": filepath,
                "param": f"{filepath} | {content}",
                "content": content,
                "message": f"I need your permission before writing to '{file_basename}'. Do you approve?"
            }

        try:
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            if filepath.lower().endswith(".docx"):
                title = os.path.splitext(file_basename)[0].replace("_", " ")
                self._save_docx(filepath, title, content)
            else:
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)
            logger.info(f"✍️ Wrote {len(content)} chars to: {filepath}")
            return {"success": True, "target": filepath, "message": f"Successfully created and wrote to '{file_basename}'."}
        except Exception as e:
            logger.error(f"Error writing file '{filepath}': {e}")
            return {"success": False, "message": f"Could not write file: {e}"}

    def delete_file(self, filepath: str, confirmed: bool = False) -> dict:
        """
        Moves a file safely to the Windows Recycle Bin under permission blockage.
        Guarded by Project Protection Shield to prevent accidental deletion of TANVI or system files.
        """
        filepath = filepath.strip().strip('"').strip("'")
        norm_input = os.path.basename(filepath.replace('\\', '/')).lower()
        if norm_input in PROTECTED_PROJECT_FILES:
            logger.error(f"🛡️ SAFETY SHIELD BLOCKED: Attempted deletion of protected file: {filepath}")
            return {"success": False, "message": f"Safety Shield: I cannot delete core system file '{norm_input}'."}

        resolved_path = self.resolve_filepath(filepath)
        if not resolved_path or not os.path.exists(resolved_path):
            return {"success": False, "message": f"File '{filepath}' does not exist."}

        norm_path = os.path.abspath(resolved_path).lower()
        file_basename = os.path.basename(resolved_path)

        # ── SAFETY SHIELD: Refuse deletion of project root, user root, or core source files ──
        if norm_path in PROTECTED_ROOT_PATHS:
            logger.error(f"🛡️ SAFETY SHIELD BLOCKED: Attempted deletion of protected root: {resolved_path}")
            return {"success": False, "message": "Safety Shield: I am strictly blocked from deleting core directories or the TANVI folder itself."}

        ws_root = os.path.abspath(os.getcwd()).lower()
        if file_basename.lower() in PROTECTED_PROJECT_FILES or norm_path.startswith(os.path.join(ws_root, "config")):
            logger.error(f"🛡️ SAFETY SHIELD BLOCKED: Attempted deletion of core project file: {resolved_path}")
            return {"success": False, "message": f"Safety Shield: I cannot delete core system file '{file_basename}'."}

        if not confirmed:
            logger.info(f"🛡️ Permission Gate: Blocked delete_file for '{resolved_path}'. Awaiting user confirmation.")
            folder_hint = "from your TANVI folder" if os.path.dirname(resolved_path).lower() == os.getcwd().lower() else f"from {os.path.basename(os.path.dirname(resolved_path))}"
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "delete_file",
                "target": resolved_path,
                "param": resolved_path,
                "message": f"I'm about to move '{file_basename}' {folder_hint} to your Recycle Bin. Shall I go ahead?"
            }

        # Send to Windows Recycle Bin
        success = send_to_recycle_bin(resolved_path)
        if success:
            logger.info(f"🗑️ Moved to Windows Recycle Bin: {resolved_path}")
            return {"success": True, "message": f"Safely moved '{file_basename}' to your Recycle Bin."}
        else:
            logger.error(f"Failed to move '{resolved_path}' to Recycle Bin.")
            return {"success": False, "message": f"Could not move '{file_basename}' to the Recycle Bin."}

    def run_command(self, command: str, confirmed: bool = False) -> dict:
        """Runs a system command under permission blockage."""
        command = command.strip()
        if not confirmed:
            logger.info(f"🛡️ Permission Gate: Blocked run_command '{command}'. Awaiting user confirmation.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "run_command",
                "target": command,
                "param": command,
                "message": f"I need your confirmation before running that system command. Shall I execute it?"
            }

        try:
            res = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=15)
            output = (res.stdout or res.stderr or "Command executed successfully.").strip()
            logger.info(f"⚡ Executed command: '{command}'")
            return {"success": True, "output": output[:1000], "message": "Command executed."}
        except Exception as e:
            logger.error(f"Error running command '{command}': {e}")
            return {"success": False, "message": f"Could not execute command: {e}"}

    # ─────────────────────── Unified Action Router ─────────────────────────
    def execute_action(self, action_string: str, confirmed: bool = False) -> dict:
        """
        Parses an '<ACTION>type: parameter</ACTION>' payload and routes
        to the appropriate handler.
        """
        action_string = action_string.strip()

        if ":" in action_string:
            action_type, param = action_string.split(":", 1)
            action_type = action_type.strip().lower()
            param = param.strip()
        else:
            action_type = action_string.strip().lower()
            param = ""

        logger.info(f"🤖 Executing action: type='{action_type}', param='{param}', confirmed={confirmed}")

        if action_type in ("open_app", "launch", "start_app", "open"):
            return self.open_application(param)

        elif action_type in ("close_app", "close_application", "close", "quit_app", "kill_app"):
            return self.close_application(param)

        elif action_type in ("play_youtube", "youtube", "play_video", "play_stream", "play_song", "play_music"):
            return self.play_youtube(param)

        elif action_type == "media":
            return self.control_media(param)

        elif action_type == "volume":
            return self.control_volume(param)

        elif action_type in ("timer", "set_timer"):
            return self.start_timer(param)

        elif action_type in ("cancel_timer", "stop_timer"):
            return self.cancel_timer()

        elif action_type == "system_vitals":
            return self.get_system_vitals()

        elif action_type == "desktop":
            return self.desktop_action(param, confirmed=confirmed)

        elif action_type in ("list_files", "dir", "ls", "scan_folder", "list_dir"):
            return self.list_files(param)

        elif action_type in ("get_active_window", "active_window", "window_info", "check_window"):
            return self.get_active_window()

        elif action_type in ("click", "click_screen", "mouse_click"):
            return self.click_screen(param)

        elif action_type in ("uia_click", "click_ui", "ui_click", "control_click", "click_button"):
            return self.uia_click(param)

        elif action_type in ("uia_type", "type_ui", "ui_type", "set_ui_text"):
            return self.uia_type(param)

        elif action_type in ("uia_list", "list_controls", "inspect_window"):
            return self.uia_list_controls(param)

        elif action_type in ("grounded_click", "ground_click", "click_element", "click_target", "find_and_click"):
            return self.grounded_click(param)

        elif action_type in ("scroll", "scroll_screen", "mouse_scroll"):
            return self.scroll_screen(param)

        elif action_type in ("type", "type_text", "write_text", "input_text"):
            return self.type_text(param, press_enter=False)

        elif action_type in ("type_enter", "type_and_enter", "send_text", "send_message", "message"):
            if not confirmed:
                # Type the text as a draft in the focused window so user can visually inspect recipient
                type_res = self.type_text(param, press_enter=False)
                if not type_res.get("success"):
                    return type_res
                logger.info(f"🛡️ Messaging Safety Net: Drafted '{param[:40]}' without sending. Awaiting recipient confirmation.")
                return {
                    "success": False,
                    "requires_permission": True,
                    "action_type": "hotkey",
                    "target": "send_message",
                    "param": "enter",
                    "message": f"I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?"
                }
            else:
                self._press_key(VK_RETURN)
                logger.info("⌨️ Confirmed message send: pressed Enter.")
                return {"success": True, "message": "Message sent."}

        elif action_type in ("hotkey", "press_key", "key"):
            return self.press_hotkey(param)

        elif action_type in ("whatsapp_draft", "whatsapp_message", "whatsapp_send", "whatsapp"):
            return self.whatsapp_draft(param, confirmed=confirmed)

        elif action_type in ("whatsapp_open", "open_chat", "whatsapp_chat"):
            return self.whatsapp_open(param)

        elif action_type in ("draft_email", "email_draft", "email", "mail"):
            return self.draft_email(param)

        elif action_type in ("create_word_report", "word_report", "create_doc", "word_document"):
            return self.create_word_report(param)

        elif action_type == "open_url":
            return self.open_url(url=param)

        elif action_type == "search":
            return self.open_url(search_query=param)

        # File actions
        elif action_type == "open_file":
            return self.open_file(param)

        elif action_type == "read_file":
            return self.read_file(param, confirmed=confirmed)

        elif action_type == "write_file":
            return self.write_file(param, confirmed=confirmed)

        elif action_type in ("delete_file", "recycle_file", "trash_file"):
            return self.delete_file(param, confirmed=confirmed)

        elif action_type in ("run_command", "command", "run_script"):
            return self.run_command(param, confirmed=confirmed)

        else:
            return {"success": False, "message": f"Unknown action type '{action_type}'."}
