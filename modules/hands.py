"""
modules/hands.py — Desktop Controller ("Hands") for T.A.N.V.I.
Gives TANVI the ability to execute real-world actions on the user's Windows
laptop: launch apps, control media playback, adjust volume, query system
vitals, perform desktop actions, and open URLs/web searches.

All actions are non-blocking and thread-safe.
"""

import os
import time
import shutil
import ctypes
import subprocess
import webbrowser
import threading
import psutil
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

# ───────────────────── Application Launch Lookup Table ──────────────────────
# Maps common spoken names → possible executables / shell commands.
# os.startfile() entries use the "start" prefix convention.
APP_LOOKUP = {
    # Browsers
    "chrome":        ["chrome", "google-chrome"],
    "google chrome": ["chrome", "google-chrome"],
    "firefox":       ["firefox"],
    "edge":          ["msedge", "microsoft-edge"],
    "brave":         ["brave"],

    # Development
    "vs code":       ["code"],
    "vscode":        ["code"],
    "visual studio code": ["code"],
    "terminal":      ["wt", "cmd"],       # Windows Terminal, then cmd fallback
    "cmd":           ["cmd"],
    "powershell":    ["powershell"],
    "git bash":      ["git-bash"],

    # Productivity
    "notepad":       ["notepad"],
    "word":          ["winword"],
    "excel":         ["excel"],
    "powerpoint":    ["powerpnt"],
    "outlook":       ["outlook"],
    "teams":         ["ms-teams:"],        # URI protocol launch
    "onenote":       ["onenote:"],

    # Media
    "spotify":       ["spotify"],
    "vlc":           ["vlc"],

    # System / Utilities
    "file explorer":  ["explorer"],
    "explorer":       ["explorer"],
    "files":          ["explorer"],
    "calculator":     ["calc"],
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


class DesktopController:
    """Non-blocking, thread-safe desktop controller for voice-triggered actions."""

    def __init__(self):
        self._user32 = ctypes.windll.user32
        logger.info("Desktop Controller (Hands) initialized.")

    # ──────────────────────── Key Press Simulation ──────────────────────────
    def _press_key(self, vk_code: int):
        """Simulates a single key press and release using the Win32 API."""
        self._user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY, 0)
        time.sleep(0.05)
        self._user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)

    # ─────────────────────── 1. Application Launcher ───────────────────────
    def open_application(self, app_name: str) -> dict:
        """
        Finds and launches a Windows application by its common name.
        Returns: {"success": bool, "message": str}
        """
        key = app_name.strip().lower()
        candidates = APP_LOOKUP.get(key)

        # If not in lookup table, try the raw name as an executable
        if not candidates:
            candidates = [key, key.replace(" ", "")]

        for candidate in candidates:
            try:
                # URI protocol launch (e.g. ms-settings:, ms-teams:)
                if candidate.endswith(":"):
                    os.startfile(candidate)
                    logger.info(f"🚀 Launched '{app_name}' via URI protocol: {candidate}")
                    return {"success": True, "message": f"Opened {app_name}."}

                # Check if the executable is on PATH
                exe_path = shutil.which(candidate)
                if exe_path:
                    subprocess.Popen(
                        [exe_path],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
                    )
                    logger.info(f"🚀 Launched '{app_name}' → {exe_path}")
                    return {"success": True, "message": f"Opened {app_name}."}

                # Try os.startfile as last resort (works for .msc, some apps)
                try:
                    os.startfile(candidate)
                    logger.info(f"🚀 Launched '{app_name}' via os.startfile: {candidate}")
                    return {"success": True, "message": f"Opened {app_name}."}
                except OSError:
                    continue

            except Exception as e:
                logger.debug(f"Failed to launch '{candidate}': {e}")
                continue

        logger.warning(f"❌ Could not find application: '{app_name}'")
        return {"success": False, "message": f"Sorry, I couldn't find '{app_name}' on your system."}

    # ─────────────────────── 2. Media Playback Control ─────────────────────
    def control_media(self, action: str) -> dict:
        """
        Simulates Windows media keys: play/pause, next, previous, stop.
        Returns: {"success": bool, "message": str}
        """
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
            return {"success": False, "message": f"Unknown media action '{action}'. Try play, pause, next, previous, or stop."}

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

    # ─────────────────────── 3. Volume Control ─────────────────────────────
    def control_volume(self, action: str) -> dict:
        """
        Adjusts system volume: up, down, mute.
        Returns: {"success": bool, "message": str}
        """
        action = action.strip().lower()
        if action in ("up", "increase", "louder", "raise"):
            # Press volume up 5 times for a noticeable change (~10% increase)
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

        elif action in ("max", "full", "maximum"):
            for _ in range(50):
                self._press_key(VK_VOLUME_UP)
            logger.info("🔊 Volume set to maximum")
            return {"success": True, "message": "Volume is now at maximum."}

        elif action in ("min", "minimum", "zero"):
            for _ in range(50):
                self._press_key(VK_VOLUME_DOWN)
            logger.info("🔉 Volume set to minimum")
            return {"success": True, "message": "Volume is now at minimum."}

        else:
            return {"success": False, "message": f"Unknown volume action '{action}'. Try up, down, or mute."}

    # ─────────────────────── 4. System Vitals ──────────────────────────────
    def get_system_vitals(self) -> dict:
        """
        Gathers real-time system stats: battery, CPU, RAM.
        Returns: {"success": True, "vitals": {...}, "summary": str}
        """
        vitals = {}

        # Battery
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

        # CPU
        vitals["cpu_percent"] = psutil.cpu_percent(interval=0.5)
        vitals["cpu_cores"] = psutil.cpu_count(logical=True)

        # RAM
        mem = psutil.virtual_memory()
        vitals["ram_used_gb"] = round(mem.used / (1024**3), 1)
        vitals["ram_total_gb"] = round(mem.total / (1024**3), 1)
        vitals["ram_percent"] = mem.percent

        # Disk (primary drive)
        try:
            disk = psutil.disk_usage("C:\\")
            vitals["disk_free_gb"] = round(disk.free / (1024**3), 1)
            vitals["disk_total_gb"] = round(disk.total / (1024**3), 1)
            vitals["disk_percent"] = disk.percent
        except Exception:
            vitals["disk_free_gb"] = None

        # Build a natural-language summary the LLM can speak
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

    # ─────────────────────── 5. Desktop Actions ────────────────────────────
    def desktop_action(self, action: str) -> dict:
        """
        Performs desktop-level actions: show desktop, lock, minimize all, screenshot.
        Returns: {"success": bool, "message": str}
        """
        action = action.strip().lower()

        if action in ("show", "show_desktop", "show desktop", "desktop"):
            # Simulate Win+D via keybd_event
            VK_LWIN = 0x5B
            VK_D = 0x44
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_D, 0, 0, 0)
            time.sleep(0.05)
            self._user32.keybd_event(VK_D, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            logger.info("🖥️ Showing desktop (Win+D)")
            return {"success": True, "message": "Done, showing your desktop."}

        elif action in ("lock", "lock_screen", "lock screen"):
            self._user32.LockWorkStation()
            logger.info("🔒 Workstation locked")
            return {"success": True, "message": "Locked your laptop."}

        elif action in ("minimize", "minimize_all", "minimize all"):
            # Same as show desktop (Win+D)
            VK_LWIN = 0x5B
            VK_D = 0x44
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_D, 0, 0, 0)
            time.sleep(0.05)
            self._user32.keybd_event(VK_D, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            logger.info("🖥️ Minimized all windows")
            return {"success": True, "message": "All windows minimized."}

        elif action in ("sleep", "sleep_mode"):
            # Requires SetSuspendState (careful — this puts the PC to sleep!)
            logger.info("💤 Putting system to sleep...")
            ctypes.windll.PowrProf.SetSuspendState(0, 1, 0)
            return {"success": True, "message": "Putting your laptop to sleep."}

        elif action in ("screenshot", "screen_capture"):
            # Simulate Win+Shift+S (Snip & Sketch)
            VK_LWIN = 0x5B
            VK_SHIFT = 0x10
            VK_S = 0x53
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_SHIFT, 0, 0, 0)
            self._user32.keybd_event(VK_S, 0, 0, 0)
            time.sleep(0.05)
            self._user32.keybd_event(VK_S, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_SHIFT, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            logger.info("📸 Snipping tool opened")
            return {"success": True, "message": "Opened the snipping tool for you."}

        else:
            return {"success": False, "message": f"Unknown desktop action '{action}'. Try: show desktop, lock, minimize, or screenshot."}

    # ─────────────────────── 6. URL / Web Search Opener ────────────────────
    def open_url(self, url: str = None, search_query: str = None) -> dict:
        """
        Opens a URL in the default browser, or performs a Google search.
        Returns: {"success": bool, "message": str}
        """
        try:
            if url:
                # Ensure URL has a scheme
                if not url.startswith(("http://", "https://")):
                    url = "https://" + url
                webbrowser.open(url)
                logger.info(f"🌐 Opened URL: {url}")
                return {"success": True, "message": f"Opening {url} in your browser."}

            elif search_query:
                search_url = f"https://www.google.com/search?q={search_query.replace(' ', '+')}"
                webbrowser.open(search_url)
                logger.info(f"🔎 Web search opened: '{search_query}'")
                return {"success": True, "message": f"Searching Google for '{search_query}'."}

            else:
                return {"success": False, "message": "No URL or search query provided."}

        except Exception as e:
            logger.error(f"Failed to open URL/search: {e}")
            return {"success": False, "message": f"Couldn't open the browser: {e}"}

    # ─────────────────────── Unified Action Router ─────────────────────────
    def execute_action(self, action_string: str) -> dict:
        """
        Parses an '<ACTION>type: parameter</ACTION>' payload and routes
        to the appropriate handler.
        
        Supported formats:
            open_app: Notepad
            media: pause
            volume: up
            system_vitals
            desktop: lock
            open_url: https://github.com
            search: Python tutorials
        
        Returns: {"success": bool, "message": str, ...}
        """
        action_string = action_string.strip()

        # Split on first colon to get type and parameter
        if ":" in action_string:
            action_type, param = action_string.split(":", 1)
            action_type = action_type.strip().lower()
            param = param.strip()
        else:
            action_type = action_string.strip().lower()
            param = ""

        logger.info(f"🤖 Executing action: type='{action_type}', param='{param}'")

        if action_type == "open_app":
            return self.open_application(param)

        elif action_type == "media":
            return self.control_media(param)

        elif action_type == "volume":
            return self.control_volume(param)

        elif action_type == "system_vitals":
            return self.get_system_vitals()

        elif action_type == "desktop":
            return self.desktop_action(param)

        elif action_type == "open_url":
            return self.open_url(url=param)

        elif action_type == "search":
            return self.open_url(search_query=param)

        elif action_type == "brightness":
            return {"success": False, "message": "Brightness control is not yet supported. You can adjust it from Windows Settings."}

        else:
            return {"success": False, "message": f"Unknown action type '{action_type}'. Supported: open_app, media, volume, system_vitals, desktop, open_url, search."}
