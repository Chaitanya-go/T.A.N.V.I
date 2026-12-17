import time
import ctypes
import threading
import numpy as np
import sounddevice as sd
from tanvi.utils.logger import get_logger

try:
    import win32api
    import win32con
    HAS_WIN32 = True
except ImportError:
    HAS_WIN32 = False

logger = get_logger("Hotkey")

class HotkeyDetector:
    def __init__(self, key_combination="ctrl+alt", feedback_chimes=True, sample_rate=16000):
        self.key_combination = key_combination.lower().replace(" ", "")
        self.feedback_chimes = feedback_chimes
        self.sample_rate = sample_rate
        
        # Pre-generate chimes for zero-latency audio feedback
        self._start_chime = self._generate_tone(freq_start=660, freq_end=880, duration=0.07)
        self._stop_chime = self._generate_tone(freq_start=880, freq_end=440, duration=0.07)
        
        logger.info(f"Hotkey Detector initialized. Trigger: [{self.key_combination.upper()}] (Hold-to-Talk)")

    def _generate_tone(self, freq_start, freq_end, duration=0.07):
        """Generates a pleasant, soft sine wave chirp for instantaneous audio feedback."""
        num_samples = int(self.sample_rate * duration)
        t = np.linspace(0, duration, num_samples, endpoint=False)
        # Frequency chirp
        freqs = np.linspace(freq_start, freq_end, num_samples)
        phase = 2 * np.pi * np.cumsum(freqs) / self.sample_rate
        # Smooth envelope to avoid clicks (fade in/fade out)
        envelope = np.sin(np.pi * np.linspace(0, 1, num_samples))
        tone = np.sin(phase) * envelope * 0.12  # Subtle volume
        return tone.astype(np.float32)

    def play_start_chime(self):
        """Plays a subtle tone indicating TANVI is awake and listening (non-blocking)."""
        if self.feedback_chimes:
            try:
                sd.play(self._start_chime, samplerate=self.sample_rate)
            except Exception as e:
                logger.debug(f"Could not play start chime: {e}")

    def play_stop_chime(self):
        """Plays a subtle tone indicating TANVI stopped recording and is processing."""
        if self.feedback_chimes:
            try:
                sd.play(self._stop_chime, samplerate=self.sample_rate)
                sd.wait()
            except Exception as e:
                logger.debug(f"Could not play stop chime: {e}")

    def is_pressed(self) -> bool:
        """
        Checks if the configured key combination is currently held down.
        Uses low-overhead Win32 API to poll key state directly without keyboard hooking.
        """
        if not HAS_WIN32:
            return False

        if self.key_combination in ("ctrl+alt", "alt+ctrl"):
            ctrl = bool(win32api.GetAsyncKeyState(win32con.VK_CONTROL) & 0x8000)
            alt = bool(win32api.GetAsyncKeyState(win32con.VK_MENU) & 0x8000)
            return ctrl and alt

        elif self.key_combination in ("ctrl+space", "space+ctrl"):
            ctrl = bool(win32api.GetAsyncKeyState(win32con.VK_CONTROL) & 0x8000)
            space = bool(win32api.GetAsyncKeyState(win32con.VK_SPACE) & 0x8000)
            return ctrl and space

        elif self.key_combination in ("right_alt", "ralt"):
            return bool(win32api.GetAsyncKeyState(win32con.VK_RMENU) & 0x8000)

        elif self.key_combination in ("f8",):
            return bool(win32api.GetAsyncKeyState(win32con.VK_F8) & 0x8000)

        elif self.key_combination in ("caps_lock", "capslock"):
            return bool(win32api.GetAsyncKeyState(win32con.VK_CAPITAL) & 0x8000)

        else:
            # Fallback to ctrl+alt default
            ctrl = bool(win32api.GetAsyncKeyState(win32con.VK_CONTROL) & 0x8000)
            alt = bool(win32api.GetAsyncKeyState(win32con.VK_MENU) & 0x8000)
            return ctrl and alt

    def wait_for_press(self) -> bool:
        """
        Blocks smoothly until the key combination is pressed down.
        Returns True when pressed, or False if interrupted.
        """
        while True:
            try:
                if self.is_pressed():
                    return True
                time.sleep(0.015)  # 15ms sleep uses virtually 0% CPU
            except KeyboardInterrupt:
                return False


class PanicMonitor:
    """
    Freefall/Skydive-style Double-Esc Emergency Panic Switch.
    Detects two rapid Esc presses (<= 0.45s apart) anywhere on Windows,
    sets abort_event, releases stuck modifier keys, and fires on_panic().
    """

    def __init__(self, on_panic=None, double_tap_window: float = 0.45, key_state_fn=None):
        self.on_panic = on_panic
        self.double_tap_window = double_tap_window
        self._key_state_fn = key_state_fn
        self.abort_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread = None
        self._prev_down = False
        self._last_tap_time = 0.0

    def _is_esc_down(self) -> bool:
        if self._key_state_fn is not None:
            return bool(self._key_state_fn())
        if not HAS_WIN32:
            return False
        return bool(win32api.GetAsyncKeyState(win32con.VK_ESCAPE) & 0x8000)

    @staticmethod
    def release_stuck_modifiers():
        """Releases Ctrl/Shift/Alt/Win in case an automation turn was aborted mid-hotkey."""
        try:
            user32 = ctypes.windll.user32
            KEYEVENTF_KEYUP = 0x0002
            for vk in (0x11, 0x10, 0x12, 0x5B):  # Ctrl, Shift, Alt, LWin
                user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
        except Exception:
            pass

    def poll_once(self, now: float = None) -> bool:
        """
        Polls Esc edge state once. Returns True if a double-tap panic triggered.
        Exposed directly for deterministic unit testing.
        """
        ts = now if now is not None else time.monotonic()
        down = self._is_esc_down()
        triggered = False

        if down and not self._prev_down:
            if (ts - self._last_tap_time) <= self.double_tap_window and self._last_tap_time > 0:
                triggered = True
                self._last_tap_time = 0.0
                self.trigger_panic()
            else:
                self._last_tap_time = ts

        self._prev_down = down
        return triggered

    def trigger_panic(self):
        """Immediately signals abort, releases modifiers, and invokes callback."""
        self.abort_event.set()
        self.release_stuck_modifiers()
        logger.warning("⛔ PANIC SWITCH (Esc×2) triggered! Halting active workflow.")
        if self.on_panic:
            try:
                self.on_panic()
            except Exception as e:
                logger.debug(f"Panic callback error: {e}")

    def clear(self):
        """Clears abort_event before starting a fresh user turn."""
        self.abort_event.clear()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("🛡️ Double-Esc Panic Monitor armed.")

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception:
                pass
            time.sleep(0.025)
