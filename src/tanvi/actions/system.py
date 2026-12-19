"""
src/tanvi/actions/system.py — Media, Volume, Timers, System Vitals, Desktop Actions & Shell Commands.
"""

import ctypes
import re
import subprocess
import threading
import time
import psutil
import winsound

from tanvi.actions.registry import action
from tanvi.actions.common import (
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    VK_MEDIA_NEXT,
    VK_MEDIA_PLAY_PAUSE,
    VK_MEDIA_PREV,
    VK_MEDIA_STOP,
    VK_VOLUME_DOWN,
    VK_VOLUME_MUTE,
    VK_VOLUME_UP,
    logger,
)


class SystemMixin:
    @action(
        name="media",
        aliases=[],
        risk="low",
        read_only=False,
        description="Controls media playback ('play', 'pause', 'next', 'previous', 'stop').",
        param_description="'play', 'pause', 'next', 'previous', or 'stop'",
    )
    def control_media(self, action_str: str) -> dict:
        """Simulates Windows media keys: play/pause, next, previous, stop."""
        action_str = action_str.strip().lower()
        media_map = {
            "play": VK_MEDIA_PLAY_PAUSE,
            "pause": VK_MEDIA_PLAY_PAUSE,
            "play_pause": VK_MEDIA_PLAY_PAUSE,
            "play/pause": VK_MEDIA_PLAY_PAUSE,
            "toggle": VK_MEDIA_PLAY_PAUSE,
            "next": VK_MEDIA_NEXT,
            "skip": VK_MEDIA_NEXT,
            "previous": VK_MEDIA_PREV,
            "prev": VK_MEDIA_PREV,
            "back": VK_MEDIA_PREV,
            "stop": VK_MEDIA_STOP,
        }
        vk = media_map.get(action_str)
        if not vk:
            return {"success": False, "message": f"Unknown media action '{action_str}'."}

        self._press_key(vk)
        labels = {
            VK_MEDIA_PLAY_PAUSE: "toggled play/pause",
            VK_MEDIA_NEXT: "skipped to next track",
            VK_MEDIA_PREV: "went back to previous track",
            VK_MEDIA_STOP: "stopped playback",
        }
        label = labels.get(vk, action_str)
        logger.info(f"🎵 Media control: {label}")
        return {"success": True, "message": f"Done, I've {label}."}

    def _set_volume_percent(self, target_percent: int):
        target_percent = max(0, min(100, int(target_percent)))
        for _ in range(50):
            self._user32.keybd_event(VK_VOLUME_DOWN, 0, KEYEVENTF_EXTENDEDKEY, 0)
            self._user32.keybd_event(VK_VOLUME_DOWN, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
        for _ in range(target_percent // 2):
            self._user32.keybd_event(VK_VOLUME_UP, 0, KEYEVENTF_EXTENDEDKEY, 0)
            self._user32.keybd_event(VK_VOLUME_UP, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)

    @action(
        name="volume",
        aliases=[],
        risk="low",
        read_only=False,
        description="Adjusts Windows volume ('up', 'down', 'mute', 'max', 'min', or exact percentage '50').",
        param_description="'up', 'down', 'mute', or percentage '0'-'100'",
    )
    def control_volume(self, action_str: str) -> dict:
        action_str = action_str.strip().lower()
        digits = re.findall(r"\d+", action_str)
        if digits:
            pct = int(digits[0])
            self._set_volume_percent(pct)
            logger.info(f"🔊 Volume set to {pct}%")
            return {"success": True, "message": f"Volume set to {pct}%."}

        if action_str in ("up", "increase", "louder", "raise"):
            for _ in range(5):
                self._press_key(VK_VOLUME_UP)
            return {"success": True, "message": "Turned the volume up."}
        if action_str in ("down", "decrease", "softer", "lower", "quiet"):
            for _ in range(5):
                self._press_key(VK_VOLUME_DOWN)
            return {"success": True, "message": "Turned the volume down."}
        if action_str in ("mute", "unmute", "toggle_mute", "silence"):
            self._press_key(VK_VOLUME_MUTE)
            return {"success": True, "message": "Toggled mute."}
        if action_str in ("max", "full", "maximum", "100"):
            self._set_volume_percent(100)
            return {"success": True, "message": "Volume is now at maximum."}
        if action_str in ("min", "minimum", "zero", "0"):
            self._set_volume_percent(0)
            return {"success": True, "message": "Volume is now muted at zero."}
        return {"success": False, "message": f"Unknown volume action '{action_str}'."}

    def _parse_duration_seconds(self, duration_str: str) -> int:
        duration_str = duration_str.lower().strip()
        if not duration_str or "-" in duration_str:
            return 0
        total_seconds = 0
        hours = re.findall(r"(\d+)\s*(?:hours?|hrs?|h)", duration_str)
        mins = re.findall(r"(\d+)\s*(?:minutes?|mins?|m)", duration_str)
        secs = re.findall(r"(\d+)\s*(?:seconds?|secs?|s)", duration_str)
        if hours:
            total_seconds += int(hours[0]) * 3600
        if mins:
            total_seconds += int(mins[0]) * 60
        if secs:
            total_seconds += int(secs[0])

        if total_seconds == 0:
            raw_nums = re.findall(r"\d+", duration_str)
            if raw_nums:
                val = int(raw_nums[0])
                if "min" in duration_str:
                    total_seconds = val * 60
                elif "hour" in duration_str:
                    total_seconds = val * 3600
                else:
                    total_seconds = val
        return total_seconds

    @action(
        name="timer",
        aliases=["set_timer"],
        risk="low",
        read_only=False,
        description="Starts a background countdown timer with an audible alert.",
        param_description="Duration string like '5 minutes' or '30 seconds'",
    )
    def start_timer(self, duration_str: str) -> dict:
        seconds = self._parse_duration_seconds(duration_str)
        if seconds <= 0:
            return {"success": False, "message": f"Could not determine duration from '{duration_str}'."}

        self.cancel_timer()
        timer_id = f"timer_{int(time.time())}"
        user_prefix = f"{self.user_name}, your" if getattr(self, "user_name", "") else "Your"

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
                    self.notify_callback(f"{user_prefix} {duration_str} timer is up!")
                except Exception as e:
                    logger.debug(f"Notify callback error: {e}")

        t = threading.Thread(target=_alarm_worker, daemon=True)
        with self._timer_lock:
            self.active_timers[timer_id] = t
        t.start()

        logger.info(f"⏳ Started background timer for {seconds}s ({duration_str})")
        return {"success": True, "message": f"I've started a {duration_str} timer for you."}

    @action(
        name="cancel_timer",
        aliases=["stop_timer"],
        risk="low",
        read_only=False,
        description="Cancels all active background timers.",
        param_name="",
        param_required=False,
    )
    def cancel_timer(self, param: str = "") -> dict:
        with self._timer_lock:
            count = len(self.active_timers)
            self.active_timers.clear()
        if count > 0:
            logger.info(f"⏹️ Cancelled {count} active timer(s).")
            return {"success": True, "message": "I've cancelled your timer."}
        return {"success": True, "message": "No active timers were running."}

    @action(
        name="system_vitals",
        aliases=[],
        risk="low",
        read_only=True,
        description="Returns current Windows battery, CPU, RAM, and disk statistics.",
        param_name="",
        param_required=False,
    )
    def get_system_vitals(self, param: str = "") -> dict:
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
        vitals["ram_used_gb"] = round(mem.used / (1024 ** 3), 1)
        vitals["ram_total_gb"] = round(mem.total / (1024 ** 3), 1)
        vitals["ram_percent"] = mem.percent

        try:
            disk = psutil.disk_usage("C:\\")
            vitals["disk_free_gb"] = round(disk.free / (1024 ** 3), 1)
            vitals["disk_total_gb"] = round(disk.total / (1024 ** 3), 1)
            vitals["disk_percent"] = disk.percent
        except Exception:
            vitals["disk_free_gb"] = None

        parts = []
        if vitals["battery_percent"] is not None:
            plug_status = "and plugged in" if vitals["plugged_in"] else f"with about {vitals['battery_time_left']} remaining"
            parts.append(f"Battery is at {vitals['battery_percent']}% {plug_status}.")
        else:
            parts.append(vitals["battery_time_left"])

        parts.append(f"CPU usage is at {vitals['cpu_percent']}% across {vitals['cpu_cores']} logical cores.")
        parts.append(f"RAM usage is {vitals['ram_used_gb']}GB out of {vitals['ram_total_gb']}GB ({vitals['ram_percent']}% used).")
        if vitals.get("disk_free_gb") is not None:
            parts.append(f"C: drive has {vitals['disk_free_gb']}GB free out of {vitals['disk_total_gb']}GB ({vitals['disk_percent']}% used).")

        summary = " ".join(parts)
        logger.info(f"📊 System vitals gathered: {summary}")
        return {"success": True, "vitals": vitals, "summary": summary}

    @action(
        name="desktop",
        aliases=[],
        risk="medium",
        read_only=False,
        destructive=True,
        confirm_verbs=("sleep", "lock"),
        description="Performs desktop-level actions: 'show', 'lock', 'sleep' (confirmation required), 'minimize', 'maximize', 'screenshot'.",
        param_description="'show', 'lock', 'sleep', 'minimize', 'maximize', or 'screenshot'",
    )
    def desktop_action(self, action_str: str, confirmed: bool = False) -> dict:
        action_str = action_str.strip().lower()

        if action_str in ("show", "show_desktop", "show desktop", "desktop"):
            VK_LWIN, VK_D = 0x5B, 0x44
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_D, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_D, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            return {"success": True, "message": "Showing your desktop."}

        if action_str in ("lock", "lock_screen", "lock screen"):
            self._user32.LockWorkStation()
            return {"success": True, "message": "Locked your laptop."}

        if action_str in ("sleep", "suspend", "sleep_pc"):
            if not confirmed:
                logger.info("🛡️ Permission Gate: Blocked desktop sleep. Awaiting confirmation.")
                return {
                    "success": False,
                    "requires_permission": True,
                    "action_type": "desktop",
                    "target": "sleep_pc",
                    "param": "sleep",
                    "message": "I'm ready to put your laptop to sleep. Shall I go ahead?",
                }
            try:
                ctypes.windll.powrprof.SetSuspendState(0, 1, 0)
                return {"success": True, "message": "Putting your laptop to sleep now."}
            except Exception as e:
                logger.error(f"Sleep failed: {e}")
                return {"success": False, "message": f"Could not put laptop to sleep: {e}"}

        if action_str in ("minimize", "minimize_all", "minimize all"):
            VK_LWIN, VK_D = 0x5B, 0x44
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_D, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_D, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            return {"success": True, "message": "All windows minimized."}

        if action_str in ("maximize", "maximize_window", "maximize window"):
            VK_LWIN, VK_UP = 0x5B, 0x26
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_UP, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_UP, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            return {"success": True, "message": "Maximized active window."}

        if action_str in ("screenshot", "screen_capture"):
            VK_LWIN, VK_SHIFT, VK_S = 0x5B, 0x10, 0x53
            self._user32.keybd_event(VK_LWIN, 0, 0, 0)
            self._user32.keybd_event(VK_SHIFT, 0, 0, 0)
            self._user32.keybd_event(VK_S, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_S, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_SHIFT, 0, KEYEVENTF_KEYUP, 0)
            self._user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
            return {"success": True, "message": "Opened the snipping tool for you."}

        return {"success": False, "message": f"Unknown desktop action '{action_str}'."}

    @action(
        name="run_command",
        aliases=["command", "run_script"],
        risk="high",
        read_only=False,
        requires_confirmation=True,
        taint_sensitive=True,
        self_gated=True,
        destructive=True,
        open_world=True,
        confirm_verbs=("run", "execute"),
        description="Executes a Windows shell command after explicitly reading it aloud for user confirmation.",
        param_description="Exact shell command to execute",
    )
    def run_command(self, command: str, confirmed: bool = False) -> dict:
        """Runs a system command under explicit spoken confirmation."""
        command = command.strip()
        if not confirmed:
            logger.info(f"🛡️ Permission Gate: Blocked run_command (len={len(command)}). Awaiting confirmation.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "run_command",
                "target": command,
                "param": command,
                "message": f"I need your confirmation before running this command: '{command}'. Shall I execute it?",
            }

        try:
            res = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=15)
            output = (res.stdout or res.stderr or "").strip()
            rc = res.returncode
            if isinstance(rc, int) and rc != 0:
                logger.warning(f"⚠️ run_command exited non-zero: rc={rc}, len={len(command)}")
                return {
                    "success": False,
                    "status": "failed",
                    "exit_code": rc,
                    "output": output[:1000],
                    "message": f"Command exited with error status {rc}.",
                }
            logger.info(f"⚡ Executed command (len={len(command)}, rc=0)")
            return {
                "success": True,
                "status": "verified",
                "exit_code": 0,
                "output": (output or "Command executed successfully.")[:1000],
                "message": "Command executed.",
            }
        except Exception as e:
            logger.error(f"Error running command (len={len(command)}): {type(e).__name__}")
            return {"success": False, "status": "failed", "message": "Could not execute command due to an execution error."}
