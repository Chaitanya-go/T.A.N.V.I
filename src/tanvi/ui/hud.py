"""
src/tanvi/ui/hud.py — Floating Status Pill & Click-Through Visual Target Overlay for T.A.N.V.I.
Inspired by Wispr Flow's unobtrusive desktop indicator and Skydive/Freefall's visual
execution overlays.

Features:
- Thread-safe dedicated Tkinter UI loop driven by a queue (zero blocking of audio/LLM threads).
- Win32 WS_EX_NOACTIVATE + WS_EX_TOOLWINDOW flags so the pill NEVER steals window focus.
- Click-through (WS_EX_TRANSPARENT) neon target reticle highlighting click/UIA coordinates.
- Graceful headless mode for automated testing without spawning GUI windows.
"""

import ctypes
import math
import queue
import threading
import time
from typing import Optional, List, Tuple
from tanvi.utils.logger import get_logger

logger = get_logger("HUD")

try:
    import tkinter as tk
    HAS_TK = True
except Exception:
    HAS_TK = False

# Win32 Window Style Constants
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008

STATE_THEMES = {
    "ready":        {"dot": "#22c55e", "label": "T.A.N.V.I.",   "bg": "#0f172a", "compact": True},
    "listening":    {"dot": "#10b981", "label": "Listening...",  "bg": "#052e2b", "compact": False},
    "transcribing": {"dot": "#38bdf8", "label": "Transcribing",  "bg": "#0c1e36", "compact": False},
    "vision":       {"dot": "#06b6d4", "label": "Seeing Screen", "bg": "#082f49", "compact": False},
    "thinking":     {"dot": "#38bdf8", "label": "Thinking...",   "bg": "#0f172a", "compact": False},
    "acting":       {"dot": "#a855f7", "label": "Acting...",     "bg": "#24113d", "compact": False},
    "speaking":     {"dot": "#22d3ee", "label": "Speaking...",   "bg": "#0b253a", "compact": False},
    "permission":   {"dot": "#f59e0b", "label": "Confirm Action","bg": "#312006", "compact": False},
    "dry_run":      {"dot": "#eab308", "label": "Dry-Run Preview","bg": "#2b2104", "compact": False},
    "aborted":      {"dot": "#ef4444", "label": "Stopped (Esc×2)","bg": "#3b0a0a", "compact": False},
}


class TanviHUD:
    """
    Non-blocking floating desktop indicator pill + click-through visual target reticle.
    """

    def __init__(self, enabled: bool = True, headless: bool = False):
        self.enabled = enabled and HAS_TK and not headless
        self.headless = headless or not enabled or not HAS_TK
        self.current_state = "ready"
        self.current_detail = ""
        self.state_history: List[Tuple[str, str]] = []
        self.highlight_history: List[dict] = []
        self.cursor_position: Optional[Tuple[int, int]] = None

        self._cmd_q: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._ui_thread: Optional[threading.Thread] = None
        self._ready_event = threading.Event()

    def start(self):
        """Starts the floating HUD UI thread if GUI mode is enabled."""
        if self.headless:
            logger.info("HUD running in headless/stub mode.")
            return
        if self._ui_thread and self._ui_thread.is_alive():
            return

        self._stop_event.clear()
        self._ui_thread = threading.Thread(target=self._run_ui_loop, daemon=True)
        self._ui_thread.start()
        self._ready_event.wait(timeout=2.0)
        logger.info("✨ Floating Wispr-style HUD pill initialized.")

    def stop(self):
        """Shuts down the HUD cleanly."""
        self._stop_event.set()
        self._cmd_q.put(("stop",))
        if self._ui_thread and self._ui_thread.is_alive():
            self._ui_thread.join(timeout=1.0)

    def set_state(self, state: str, detail: str = ""):
        """Updates the pill indicator state & optional short subtitle safely from any thread."""
        state_key = (state or "ready").strip().lower()
        if state_key not in STATE_THEMES:
            state_key = "ready"
        short_detail = (detail or "").strip()
        if len(short_detail) > 34:
            short_detail = short_detail[:31] + "..."

        self.current_state = state_key
        self.current_detail = short_detail
        self.state_history.append((state_key, short_detail))
        if len(self.state_history) > 50:
            self.state_history = self.state_history[-50:]

        if not self.headless:
            self._cmd_q.put(("state", state_key, short_detail))

    def show_target_highlight(
        self,
        x: int,
        y: int,
        label: str = "",
        duration: float = 0.85,
        color: str = "#22d3ee",
        kind: str = "click",
    ):
        """
        Draws a brief, click-through TANVI virtual cursor + glowing target reticle around (x, y)
        so the user sees exactly where TANVI is acting independently of their physical cursor.
        """
        px, py = int(x), int(y)
        entry = {"x": px, "y": py, "label": label, "duration": duration, "color": color, "kind": kind}
        self.highlight_history.append(entry)
        if len(self.highlight_history) > 30:
            self.highlight_history = self.highlight_history[-30:]
        self.cursor_position = (px, py)

        if not self.headless:
            self._cmd_q.put(("highlight", px, py, (label or "")[:36], float(duration), color, kind))

    def show_cursor_action(
        self,
        x: int,
        y: int,
        kind: str = "click",
        label: str = "",
        duration: float = 1.4,
        color: str = "",
    ):
        """Displays TANVI's virtual cursor badge for clicks, UIA calls, typing, scrolls, and hotkeys."""
        palette = {
            "click": "#22d3ee",
            "uia_click": "#22d3ee",
            "grounded_click": "#06b6d4",
            "type": "#a855f7",
            "uia_type": "#a855f7",
            "scroll": "#38bdf8",
            "hotkey": "#f59e0b",
            "dry_run": "#eab308",
        }
        chosen_color = color or palette.get((kind or "click").lower(), "#22d3ee")
        self.show_target_highlight(x, y, label=label, duration=duration, color=chosen_color, kind=kind)

    # ──────────────────────── Win32 Non-Focus Styling ────────────────────────
    @staticmethod
    def _apply_win32_exstyle(widget, click_through: bool = False):
        """Applies WS_EX_NOACTIVATE + WS_EX_TOOLWINDOW (and optional click-through) on Windows."""
        try:
            user32 = ctypes.windll.user32
            widget.update_idletasks()
            hwnd = user32.GetParent(widget.winfo_id()) or widget.winfo_id()
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ex_style |= WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST
            if click_through:
                ex_style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex_style)
        except Exception:
            pass

    # ──────────────────────── Tkinter UI Main Loop ───────────────────────────
    def _run_ui_loop(self):
        try:
            root = tk.Tk()
        except Exception as e:
            logger.warning(f"HUD Tkinter startup failed ({e}); switching to headless mode.")
            self.headless = True
            self._ready_event.set()
            return

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", 0.90)
        except Exception:
            pass

        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()

        pill_w, pill_h = 156, 36
        pos_x = (screen_w - pill_w) // 2
        pos_y = screen_h - 86  # Just above Windows taskbar
        root.geometry(f"{pill_w}x{pill_h}+{pos_x}+{pos_y}")
        root.configure(bg="#0f172a")

        canvas = tk.Canvas(root, width=pill_w, height=pill_h, bg="#0f172a", highlightthickness=1, highlightbackground="#1e293b")
        canvas.pack(fill="both", expand=True)

        self._apply_win32_exstyle(root, click_through=False)

        # Allow user to drag the pill anywhere on screen
        drag_state = {"dx": 0, "dy": 0}
        def on_press(ev):
            drag_state["dx"] = ev.x
            drag_state["dy"] = ev.y
        def on_drag(ev):
            nx = root.winfo_x() + ev.x - drag_state["dx"]
            ny = root.winfo_y() + ev.y - drag_state["dy"]
            root.geometry(f"+{nx}+{ny}")
        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)

        # Secondary click-through highlight window
        hl_win = tk.Toplevel(root)
        hl_win.overrideredirect(True)
        hl_win.attributes("-topmost", True)
        trans_key = "#010101"
        hl_win.configure(bg=trans_key)
        try:
            hl_win.attributes("-transparentcolor", trans_key)
        except Exception:
            pass
        hl_w, hl_h = 280, 104
        tip_x, tip_y = 28, 28
        hl_canvas = tk.Canvas(hl_win, width=hl_w, height=hl_h, bg=trans_key, highlightthickness=0)
        hl_canvas.pack(fill="both", expand=True)
        hl_win.withdraw()
        self._apply_win32_exstyle(hl_win, click_through=True)

        ui_state = {
            "state": "ready",
            "detail": "",
            "tick": 0,
            "hl_hide_at": 0.0,
            "hl_payload": None,
        }

        def draw_tanvi_cursor():
            payload = ui_state["hl_payload"]
            if not payload:
                return
            label, color, kind = payload
            hl_canvas.delete("all")
            phase = (ui_state["tick"] % 12) / 12.0

            # Expanding click / action pulse rings centered on (tip_x, tip_y)
            r_outer = 10 + int(12 * phase)
            hl_canvas.create_oval(
                tip_x - r_outer, tip_y - r_outer, tip_x + r_outer, tip_y + r_outer,
                outline=color, width=2,
            )
            hl_canvas.create_oval(
                tip_x - 6, tip_y - 6, tip_x + 6, tip_y + 6,
                outline="#ffffff", width=1,
            )

            # Distinct TANVI virtual pointer arrow with hotspot at (tip_x, tip_y)
            arrow_pts = [
                tip_x, tip_y,
                tip_x, tip_y + 20,
                tip_x + 5, tip_y + 15,
                tip_x + 9, tip_y + 23,
                tip_x + 12, tip_y + 21,
                tip_x + 8, tip_y + 13,
                tip_x + 16, tip_y + 13,
            ]
            hl_canvas.create_polygon(arrow_pts, fill=color, outline="#ffffff", width=1.5)

            # Compact floating TANVI action badge next to the cursor
            badge_text = f"TANVI  {label}".strip() if label else f"TANVI  {kind}"
            bx1 = tip_x + 20
            by1 = tip_y + 2
            bx2 = min(hl_w - 6, bx1 + max(86, 18 + len(badge_text) * 6.4))
            by2 = by1 + 24
            hl_canvas.create_rectangle(bx1, by1, bx2, by2, fill="#0f172a", outline=color, width=1.5)
            hl_canvas.create_oval(bx1 + 6, by1 + 8, bx1 + 12, by1 + 14, fill=color, outline="")
            hl_canvas.create_text(
                bx1 + 17, (by1 + by2) // 2,
                text=badge_text, fill="#f8fafc", font=("Segoe UI", 8, "bold"), anchor="w",
            )

        def redraw():
            theme = STATE_THEMES.get(ui_state["state"], STATE_THEMES["ready"])
            text_label = ui_state["detail"] if ui_state["detail"] else theme["label"]
            target_w = 136 if (theme["compact"] and not ui_state["detail"]) else max(175, min(360, 56 + len(text_label) * 7))

            cur_x = root.winfo_x()
            cur_y = root.winfo_y()
            # Keep centered horizontally unless user dragged far away
            if abs((cur_x + root.winfo_width() // 2) - (screen_w // 2)) < 40:
                cur_x = (screen_w - target_w) // 2

            root.geometry(f"{target_w}x{pill_h}+{cur_x}+{cur_y}")
            root.configure(bg=theme["bg"])
            canvas.configure(width=target_w, height=pill_h, bg=theme["bg"], highlightbackground=theme["dot"])
            canvas.delete("all")

            t = ui_state["tick"] * 0.25
            st = ui_state["state"]
            dot_color = theme["dot"]

            if st in ("listening", "speaking"):
                # Animated equalizer bars (Wispr Flow style)
                for b in range(4):
                    amp = 4 + int(8 * abs(math.sin(t * 1.8 + b * 0.9)))
                    bx = 14 + b * 6
                    canvas.create_line(bx, 18 - amp // 2, bx, 18 + amp // 2, fill=dot_color, width=3, capstyle="round")
                text_x = 46
            elif st in ("thinking", "transcribing", "vision", "acting"):
                # Pulsing / breathing dot + ring
                r_pulse = 5 + 2.5 * math.sin(t * 1.6)
                canvas.create_oval(20 - r_pulse - 2, 18 - r_pulse - 2, 20 + r_pulse + 2, 18 + r_pulse + 2, outline=dot_color, width=1)
                canvas.create_oval(15, 13, 25, 23, fill=dot_color, outline="")
                text_x = 36
            else:
                # Subtle breathing dot
                r = 4.5 + 1.0 * math.sin(t * 0.7)
                canvas.create_oval(20 - r, 18 - r, 20 + r, 18 + r, fill=dot_color, outline="")
                text_x = 35

            canvas.create_text(
                text_x, 18,
                text=text_label,
                fill="#f8fafc",
                font=("Segoe UI Semibold", 9),
                anchor="w"
            )

        def poll_queue():
            if self._stop_event.is_set():
                root.destroy()
                return

            changed = False
            while not self._cmd_q.empty():
                try:
                    cmd = self._cmd_q.get_nowait()
                except queue.Empty:
                    break

                kind = cmd[0]
                if kind == "stop":
                    root.destroy()
                    return
                elif kind == "state":
                    ui_state["state"] = cmd[1]
                    ui_state["detail"] = cmd[2]
                    changed = True
                elif kind == "highlight":
                    _, hx, hy, label, dur, color, act_kind = cmd
                    wx = hx - tip_x
                    wy = hy - tip_y
                    hl_win.geometry(f"{hl_w}x{hl_h}{wx:+d}{wy:+d}")
                    ui_state["hl_payload"] = (label, color, act_kind)
                    draw_tanvi_cursor()
                    hl_win.deiconify()
                    self._apply_win32_exstyle(hl_win, click_through=True)
                    ui_state["hl_hide_at"] = time.time() + max(0.25, dur)

            if ui_state["hl_hide_at"]:
                if time.time() >= ui_state["hl_hide_at"]:
                    hl_win.withdraw()
                    ui_state["hl_hide_at"] = 0.0
                    ui_state["hl_payload"] = None
                else:
                    draw_tanvi_cursor()

            ui_state["tick"] += 1
            if changed or ui_state["state"] != "ready" or ui_state["tick"] % 4 == 0:
                redraw()

            root.after(45, poll_queue)

        redraw()
        self._ready_event.set()
        root.after(45, poll_queue)
        try:
            root.mainloop()
        except Exception:
            pass
