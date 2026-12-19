"""
src/tanvi/actions/input_ctrl.py — Mouse, Keyboard, Hotkey, Local Vision Grounding, and UIA Control Input.
Hardened against dangerous shortcut bypasses (`win+r`, `ctrl+enter`).
"""

import math
import re
import secrets
import time
from typing import Optional
from tanvi.actions.call import parse_ui_target_param
from tanvi.actions.registry import action
from tanvi.actions.common import (
    FocusShield,
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP,
    MOUSEEVENTF_WHEEL,
    VK_BACK,
    VK_CONTROL,
    VK_DOWN,
    VK_ESCAPE,
    VK_LEFT,
    VK_MEDIA_NEXT,
    VK_MEDIA_PLAY_PAUSE,
    VK_MEDIA_PREV,
    VK_MEDIA_STOP,
    VK_MENU,
    VK_RETURN,
    VK_RIGHT,
    VK_SHIFT,
    VK_SPACE,
    VK_TAB,
    VK_UP,
    VK_VOLUME_DOWN,
    VK_VOLUME_MUTE,
    VK_VOLUME_UP,
    WHEEL_DELTA,
    clipboard_owned_by,
    get_clipboard,
    get_clipboard_sequence,
    logger,
    restore_clipboard_if_owned,
    set_clipboard,
)
from tanvi.safety.policy import (
    DANGEROUS_HOTKEYS,
    is_sensitive_app_window,
    is_sensitive_ui_control,
    normalize_hotkey,
    parse_hotkey,
    resolve_foreground_context,
)


def get_display_bounds(user32) -> tuple:
    """
    Returns (primary_w, primary_h, virtual_left, virtual_top, virtual_w, virtual_h).
    Falls back cleanly to single-display 1920x1080 bounds if Win32 metrics are mocked or unavailable.
    """
    try:
        pw = user32.GetSystemMetrics(0)
        ph = user32.GetSystemMetrics(1)
    except Exception:
        pw, ph = 1920, 1080
    if not isinstance(pw, int) or pw <= 0:
        pw = 1920
    if not isinstance(ph, int) or ph <= 0:
        ph = 1080
    try:
        vx = user32.GetSystemMetrics(76)   # SM_XVIRTUALSCREEN
        vy = user32.GetSystemMetrics(77)   # SM_YVIRTUALSCREEN
        vw = user32.GetSystemMetrics(78)   # SM_CXVIRTUALSCREEN
        vh = user32.GetSystemMetrics(79)   # SM_CYVIRTUALSCREEN
    except Exception:
        vx, vy, vw, vh = 0, 0, pw, ph
    if not (
        isinstance(vx, int) and isinstance(vy, int)
        and isinstance(vw, int) and isinstance(vh, int)
        and vx <= 0 and vy <= 0 and vw >= pw and vh >= ph
    ):
        vx, vy, vw, vh = 0, 0, pw, ph
    return pw, ph, vx, vy, vw, vh


def get_dpi_scale(user32, hwnd: int = None) -> float:
    """Returns effective DPI scale factor (e.g. 1.0, 1.25, 1.5, 2.0), defaulting to 1.0."""
    try:
        if hwnd and callable(getattr(user32, "GetDpiForWindow", None)):
            dpi = user32.GetDpiForWindow(hwnd)
            if isinstance(dpi, int) and dpi >= 96:
                return dpi / 96.0
        if callable(getattr(user32, "GetDpiForSystem", None)):
            dpi = user32.GetDpiForSystem()
            if isinstance(dpi, int) and dpi >= 96:
                return dpi / 96.0
    except Exception:
        pass
    return 1.0


def transform_screen_coords(
    raw_x: float,
    raw_y: float,
    *,
    is_raw: bool = False,
    coord_space: str = "auto",
    image_size: Optional[tuple] = None,
    primary_size: tuple = (1920, 1080),
    virtual_bounds: tuple = None,
    monitor_rect: tuple = None,
    dpi_scale: float = 1.0,
    source_dpi_scale: float = None,
) -> tuple:
    """
    Transforms explicit coordinate spaces ('normalized', 'image_pixel', 'physical', or 'auto')
    into clamped physical screen coordinates across varying resolutions, DPI scaling, and displays.
    """
    if not (math.isfinite(float(raw_x)) and math.isfinite(float(raw_y))):
        raise ValueError("Screen coordinates must be finite numbers.")

    pw, ph = max(1, int(primary_size[0])), max(1, int(primary_size[1]))
    if virtual_bounds is not None:
        vx, vy, vw, vh = int(virtual_bounds[0]), int(virtual_bounds[1]), max(1, int(virtual_bounds[2])), max(1, int(virtual_bounds[3]))
    else:
        vx, vy, vw, vh = 0, 0, pw, ph

    if monitor_rect is not None:
        m_left, m_top, m_right, m_bottom = [int(v) for v in monitor_rect]
        target_ox, target_oy = m_left, m_top
        target_w, target_h = max(1, m_right - m_left), max(1, m_bottom - m_top)
    else:
        target_ox, target_oy = 0, 0
        target_w, target_h = pw, ph

    scale = float(dpi_scale) if dpi_scale and dpi_scale > 0 else 1.0
    src_scale = float(source_dpi_scale) if source_dpi_scale and source_dpi_scale > 0 else scale
    dpi_ratio = scale / src_scale
    space = (coord_space or "auto").strip().lower()
    if is_raw:
        space = "physical"

    if space == "physical":
        x = int(round(raw_x * dpi_ratio))
        y = int(round(raw_y * dpi_ratio))
    elif space == "image_pixel" and image_size and len(image_size) == 2 and image_size[0] > 0 and image_size[1] > 0:
        # Image-pixel coordinates map proportionally to the captured monitor without extra DPI scaling
        iw, ih = float(image_size[0]), float(image_size[1])
        x = target_ox + int(round((raw_x / iw) * target_w))
        y = target_oy + int(round((raw_y / ih) * target_h))
        x = max(target_ox, min(target_ox + target_w - 1, x))
        y = max(target_oy, min(target_oy + target_h - 1, y))
    elif space == "normalized" or (space == "auto" and 0.0 <= raw_x <= 1.0 and 0.0 <= raw_y <= 1.0):
        if 0.0 <= raw_x <= 1.0 and 0.0 <= raw_y <= 1.0:
            x = target_ox + int(raw_x * target_w)
            y = target_oy + int(raw_y * target_h)
        else:
            x = target_ox + int((raw_x / 1000.0) * target_w)
            y = target_oy + int((raw_y / 1000.0) * target_h)
        # Clamp normalized coords within the target monitor BEFORE virtual bounds so edges stay on-monitor
        x = max(target_ox, min(target_ox + target_w - 1, x))
        y = max(target_oy, min(target_oy + target_h - 1, y))
    elif space == "auto" and 0 <= raw_x <= 1000 and 0 <= raw_y <= 1000:
        x = target_ox + int((raw_x / 1000.0) * target_w)
        y = target_oy + int((raw_y / 1000.0) * target_h)
        x = max(target_ox, min(target_ox + target_w - 1, x))
        y = max(target_oy, min(target_oy + target_h - 1, y))
    else:
        x = int(round(raw_x * dpi_ratio))
        y = int(round(raw_y * dpi_ratio))

    x = max(vx, min(vx + vw - 1, x))
    y = max(vy, min(vy + vh - 1, y))
    return x, y


class InputMixin:
    def _emit_hud_cursor(self, x: int, y: int, kind: str, label: str = "", duration: float = 1.4):
        """Updates TANVI's visual virtual cursor overlay safely if a HUD is attached."""
        hud = getattr(self, "hud", None)
        if not hud:
            return
        fn = getattr(hud, "show_cursor_action", None)
        if callable(fn):
            fn(x, y, kind=kind, label=label, duration=duration)
        else:
            hud.show_target_highlight(x, y, label=label)

    def _get_visual_anchor(self) -> tuple:
        """Returns a safe screen coordinate for visual action overlays (foreground center, cursor, or screen center)."""
        try:
            fg = self._user32.GetForegroundWindow()
            if isinstance(fg, int) and fg > 0 and callable(getattr(self._user32, "GetWindowRect", None)):
                from ctypes import wintypes
                rect = wintypes.RECT()
                if self._user32.GetWindowRect(fg, __import__("ctypes").byref(rect)):
                    w = rect.right - rect.left
                    h = rect.bottom - rect.top
                    if w > 40 and h > 40:
                        return int(rect.left + w // 2), int(rect.top + min(80, h // 3))
        except Exception:
            pass
        try:
            from ctypes import wintypes
            pt = wintypes.POINT()
            if self._user32.GetCursorPos(__import__("ctypes").byref(pt)):
                if isinstance(pt.x, int) and isinstance(pt.y, int):
                    return pt.x, pt.y
        except Exception:
            pass
        pw, ph, *_ = get_display_bounds(self._user32)
        return pw // 2, ph // 2

    def _format_typed_preview(self, text: str, target_name: str = "") -> str:
        """Formats typed text cleanly for the on-screen overlay while redacting sensitive inputs."""
        fg_title, fg_proc = resolve_foreground_context(self)
        if is_sensitive_app_window(fg_title, fg_proc) or is_sensitive_ui_control(target_name, "", False):
            return "Typing: (redacted)"
        snippet = " ".join((text or "").split())
        if len(snippet) > 22:
            snippet = snippet[:19] + "..."
        return f"Typing: {snippet}"

    def _press_key(self, vk_code: int):
        """Simulates a single key press and release using Win32 API with hardware scan codes."""
        scan = self._user32.MapVirtualKeyW(vk_code, 0)
        extended_keys = {
            VK_MEDIA_PLAY_PAUSE, VK_MEDIA_NEXT, VK_MEDIA_PREV, VK_MEDIA_STOP,
            VK_VOLUME_UP, VK_VOLUME_DOWN, VK_VOLUME_MUTE,
            VK_DOWN, VK_UP, VK_LEFT, VK_RIGHT,
        }
        flags_down = KEYEVENTF_EXTENDEDKEY if vk_code in extended_keys else 0
        flags_up = (KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP) if vk_code in extended_keys else KEYEVENTF_KEYUP
        self._user32.keybd_event(vk_code, scan, flags_down, 0)
        time.sleep(0.04)
        self._user32.keybd_event(vk_code, scan, flags_up, 0)

    @action(
        name="uia_click",
        aliases=["click_ui", "ui_click", "control_click", "click_button"],
        risk="medium",
        read_only=False,
        confirm_verbs=("click", "press"),
        description="Clicks a UI element silently via Windows UI Automation by '@eN' ref or 'window | control'.",
        param_description="'@eN' reference ID or 'window_title | control_name'",
    )
    def _verify_cursor_position(self, x: int, y: int, label: str = "cursor") -> Optional[str]:
        """Strictly verifies cursor landing position via Win32 GetCursorPos; fails if unavailable or mismatched."""
        from ctypes import wintypes
        cur_pt = wintypes.POINT()
        get_pos_fn = getattr(self._user32, "GetCursorPos", None)
        if not callable(get_pos_fn) or not get_pos_fn(__import__("ctypes").byref(cur_pt)):
            return f"Could not verify {label} position after SetCursorPos({x}, {y})."
        if isinstance(cur_pt.x, int) and isinstance(cur_pt.y, int):
            if abs(cur_pt.x - x) > 2 or abs(cur_pt.y - y) > 2:
                return f"{label.capitalize()} position verification failed: expected ({x}, {y}), got ({cur_pt.x}, {cur_pt.y})."
        return None

    def uia_click(self, param: str) -> dict:
        """Executes a background click on a named UI control via Windows UI Automation."""
        if not self.uia or not self.uia.is_available():
            return {"success": False, "message": "Windows UI Automation is not available."}

        win_part, target, _ = parse_ui_target_param("uia_click", param)
        if win_part:
            win_name = win_part
        else:
            hwnd = self._user32.GetForegroundWindow()
            win_name = hwnd if hwnd else ""

        res = self.uia.click_control(win_name, target)
        if not res.get("success"):
            return res

        if res.get("method") == "center_click" and "center" in res:
            cx, cy = res["center"]
            return self.click_screen(f"raw: {cx}, {cy}", preserve_cursor=True)

        if "center" in res:
            cx, cy = res["center"]
            self._emit_hud_cursor(cx, cy, kind="uia_click", label=f"UIA: {res.get('control', target)}")

        return res

    @action(
        name="uia_type",
        aliases=["type_ui", "ui_type", "set_ui_text"],
        risk="medium",
        read_only=False,
        types_text=True,
        confirm_verbs=("type", "enter"),
        description="Sets text directly inside an input box via Windows UI Automation ('@eN | text' or 'window | control | text').",
        param_description="'@eN | text' or 'window | control | text'",
    )
    def uia_type(self, param: str) -> dict:
        """Sets text inside an input field via Windows UI Automation without physical key hijacking."""
        if not self.uia or not self.uia.is_available():
            return {"success": False, "message": "Windows UI Automation is not available."}

        # Bounded canonical UI target parse preserving any '|' characters inside text payload
        win_part, target, text = parse_ui_target_param("uia_type", param)
        if not target or not text:
            return {"success": False, "message": "UIA type requires target control and text."}
        if win_part:
            win_name = win_part
        else:
            hwnd = self._user32.GetForegroundWindow()
            win_name = hwnd if hwnd else ""

        res = self.uia.set_text(win_name, target, text)
        if not res.get("success"):
            return res

        if res.get("uncertain"):
            return res

        if res.get("method") == "focus_fallback":
            return self.type_text(text)

        if "center" in res:
            cx, cy = res["center"]
            self._emit_hud_cursor(cx, cy, kind="uia_type", label=self._format_typed_preview(text, res.get("control", target)))

        return res

    @action(
        name="uia_list",
        aliases=["list_controls", "inspect_window"],
        risk="low",
        read_only=True,
        description="Lists interactive UI elements in a window with '@eN' reference IDs.",
        param_description="Window title substring",
        param_required=False,
    )
    def uia_list_controls(self, window_name: str = "") -> dict:
        """Lists interactive UI elements in a window for transparent AI visibility."""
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
                "center": c["center"],
            }
            for c in controls
        ]
        return {
            "success": True,
            "window": str(target_win),
            "count": len(items),
            "controls": items,
            "message": f"Found {len(items)} controls in '{target_win}'.",
        }

    @action(
        name="grounded_click",
        aliases=["ground_click", "click_element", "click_target", "find_and_click"],
        risk="medium",
        read_only=False,
        confirm_verbs=("click",),
        description="Locates a UI element on screen with Local Vision and clicks it.",
        param_description="Natural-language target description (e.g. 'search bar')",
    )
    def grounded_click(self, target_description: str) -> dict:
        """Tier 3 Visual Grounding: locates a UI element via local Ollama VLM and clicks it."""
        if not self.local_vision:
            return {"success": False, "message": "Local Vision Engine is not initialized."}
        if not self.local_vision.is_available():
            return {
                "success": False,
                "message": f"Local vision model '{self.local_vision.model_name}' is not available in Ollama yet.",
            }

        logger.info(f"👁️ Grounding UI element with Local Vision ({self.local_vision.model_name}): '{target_description}'")
        from tanvi.perception.vision import ScreenVision
        temp_vision = ScreenVision()
        img_bytes = temp_vision.capture_screen()
        if not img_bytes:
            return {"success": False, "message": "Failed to capture desktop screen for visual grounding."}
        self.last_capture_meta = getattr(temp_vision, "last_capture_meta", None)

        res = self.local_vision.locate_element(img_bytes, target_description)
        if not res.get("success"):
            return res

        # LocalVisionEngine.locate_element returns {"normalized": [x, y], ...} on a 0-1000 scale
        coords = res.get("normalized")
        if not coords or len(coords) != 2:
            return {"success": False, "message": f"Local vision found '{target_description}' but returned no coordinates."}
        norm_x, norm_y = int(coords[0]), int(coords[1])
        logger.info(f"🎯 Local Vision grounded '{target_description}' at normalized [{norm_x}, {norm_y}]")

        with FocusShield(self._user32, restore_cursor=self.multitasking_shield, restore_focus=False):
            click_res = self.click_screen(f"{norm_x}, {norm_y}", preserve_cursor=False)

        if click_res.get("success"):
            click_res["target"] = target_description
            click_res["grounded_coords"] = [norm_x, norm_y]
        return click_res

    @action(
        name="click",
        aliases=["click_screen", "mouse_click"],
        risk="medium",
        read_only=False,
        confirm_verbs=("click",),
        description="Clicks coordinates ('x, y' or 'raw: x, y') or routes descriptive targets via UIA / Local Vision.",
        param_description="'x, y', 'raw: x, y', or 'window | control'",
    )
    def click_screen(self, param: str, preserve_cursor: bool = True, abort_check=None) -> dict:
        """Moves the mouse and clicks at specified screen coordinates with Focus Shield."""
        try:
            if abort_check and abort_check():
                return {"success": False, "aborted": True, "verified": False, "message": "Click cancelled before execution."}
            param = param.strip()
            is_raw_forced = False
            if param.lower().startswith(("raw:", "pixel:", "pixels:")):
                is_raw_forced = True
                param = re.sub(r"^(?:raw|pixel|pixels):\s*", "", param, flags=re.IGNORECASE)

            parts = [p.strip() for p in param.split(",")]
            if len(parts) < 2:
                if any(c.isalpha() for c in param) or "|" in param or param.startswith("@"):
                    if self.uia and self.uia.is_available():
                        uia_res = self.uia_click(param)
                        if uia_res.get("success"):
                            return uia_res
                        if uia_res.get("rejected") or uia_res.get("error_code") in ("ambiguous", "disabled", "sensitive", "stale_ref"):
                            return uia_res
                    return self.grounded_click(param)
                return {"success": False, "message": "Click requires at least x and y coordinates."}

            try:
                raw_x = float(parts[0])
                raw_y = float(parts[1])
            except ValueError:
                if self.uia and self.uia.is_available():
                    uia_res = self.uia_click(param)
                    if uia_res.get("success"):
                        return uia_res
                    if uia_res.get("rejected") or uia_res.get("error_code") in ("ambiguous", "disabled", "sensitive", "stale_ref"):
                        return uia_res
                return self.grounded_click(param)

            if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
                return {"success": False, "rejected": True, "error_code": "invalid_coords", "message": "Click coordinates must be finite numbers."}

            pw, ph, vx, vy, vw, vh = get_display_bounds(self._user32)
            capture_meta = getattr(self, "last_capture_meta", None)
            monitor_rect = (0, 0, pw, ph)
            dpi_scale = get_dpi_scale(self._user32)
            if isinstance(capture_meta, dict):
                cap_at = capture_meta.get("captured_at")
                stale = isinstance(cap_at, (int, float)) and (time.monotonic() - float(cap_at)) > 60.0
                cand_rect = capture_meta.get("monitor_rect")
                if (
                    not stale
                    and isinstance(cand_rect, (tuple, list))
                    and len(cand_rect) == 4
                    and int(cand_rect[0]) >= vx
                    and int(cand_rect[1]) >= vy
                    and int(cand_rect[2]) <= vx + vw
                    and int(cand_rect[3]) <= vy + vh
                    and int(cand_rect[2]) > int(cand_rect[0])
                    and int(cand_rect[3]) > int(cand_rect[1])
                ):
                    monitor_rect = tuple(int(v) for v in cand_rect)
                    if capture_meta.get("dpi_scale"):
                        dpi_scale = float(capture_meta["dpi_scale"])

            x, y = transform_screen_coords(
                raw_x,
                raw_y,
                is_raw=is_raw_forced,
                primary_size=(pw, ph),
                virtual_bounds=(vx, vy, vw, vh),
                monitor_rect=monitor_rect,
                dpi_scale=dpi_scale,
            )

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

            orig_cursor = None
            if preserve_cursor and self.multitasking_shield:
                from ctypes import wintypes
                pt = wintypes.POINT()
                if self._user32.GetCursorPos(__import__("ctypes").byref(pt)):
                    orig_cursor = (pt.x, pt.y)

            self._emit_hud_cursor(x, y, kind="click", label=f"Click ({x}, {y})")

            down_event = MOUSEEVENTF_RIGHTDOWN if button == "right" else MOUSEEVENTF_LEFTDOWN
            up_event = MOUSEEVENTF_RIGHTUP if button == "right" else MOUSEEVENTF_LEFTUP
            button_down = False
            try:
                move_ok = self._user32.SetCursorPos(x, y)
                if move_ok is False or move_ok == 0:
                    return {"success": False, "verified": False, "cursor_verified": False, "message": f"Cursor movement to ({x}, {y}) failed."}
                time.sleep(0.05)

                pos_err = self._verify_cursor_position(x, y, "cursor")
                if pos_err:
                    return {"success": False, "verified": False, "cursor_verified": False, "message": pos_err}

                for _ in range(clicks):
                    if abort_check and abort_check():
                        return {"success": False, "aborted": True, "verified": False, "message": "Click cancelled before mouse event."}
                    button_down = True
                    self._user32.mouse_event(down_event, 0, 0, 0, 0)
                    time.sleep(0.04)
                    self._user32.mouse_event(up_event, 0, 0, 0, 0)
                    button_down = False
                    if clicks > 1:
                        time.sleep(0.08)

                logger.info(f"🖱️ Clicked at ({x}, {y}) [button={button}, clicks={clicks}] (cursor restored={orig_cursor is not None})")
                return {
                    "success": True,
                    "dispatched": True,
                    "cursor_verified": True,
                    "effect_verified": False,
                    "verified": False,
                    "coords": (x, y),
                    "message": f"Clicked at ({x}, {y}).",
                    "button": button,
                    "clicks": clicks,
                }
            finally:
                if button_down:
                    try:
                        self._user32.mouse_event(up_event, 0, 0, 0, 0)
                    except Exception:
                        pass
                if orig_cursor:
                    try:
                        time.sleep(0.04)
                        self._user32.SetCursorPos(orig_cursor[0], orig_cursor[1])
                    except Exception:
                        pass
        except Exception as e:
            logger.error(f"Error executing click at '{param}': {e}")
            return {"success": False, "message": f"Click failed: {e}"}

    @action(
        name="scroll",
        aliases=["scroll_screen", "mouse_scroll"],
        risk="medium",
        read_only=False,
        description="Scrolls the mouse wheel ('up', 'down', 'down, 5', or 'down, 5, x, y').",
        param_description="Direction and optional steps/coords",
        param_required=False,
    )
    def scroll_screen(self, param: str) -> dict:
        """Scrolls the mouse wheel up or down."""
        try:
            param = param.strip()
            parts = [p.strip() for p in param.split(",")]
            direction = parts[0].lower() if parts else "down"

            steps = 3
            if len(parts) >= 2 and parts[1].isdigit():
                steps = int(parts[1])

            scroll_pos = None
            if len(parts) >= 4:
                try:
                    px, py = float(parts[2]), float(parts[3])
                except ValueError:
                    return {"success": False, "verified": False, "error_code": "invalid_coords", "message": "Scroll coordinates must be numeric."}
                if not (math.isfinite(px) and math.isfinite(py)):
                    return {"success": False, "verified": False, "error_code": "invalid_coords", "message": "Scroll coordinates must be finite numbers."}
                pw, ph, vx, vy, vw, vh = get_display_bounds(self._user32)
                capture_meta = getattr(self, "last_capture_meta", None)
                monitor_rect = (0, 0, pw, ph)
                dpi_scale = get_dpi_scale(self._user32)
                if isinstance(capture_meta, dict):
                    cap_at = capture_meta.get("captured_at")
                    stale = isinstance(cap_at, (int, float)) and (time.monotonic() - float(cap_at)) > 60.0
                    cand_rect = capture_meta.get("monitor_rect")
                    if (
                        not stale
                        and isinstance(cand_rect, (tuple, list))
                        and len(cand_rect) == 4
                        and int(cand_rect[0]) >= vx
                        and int(cand_rect[1]) >= vy
                        and int(cand_rect[2]) <= vx + vw
                        and int(cand_rect[3]) <= vy + vh
                        and int(cand_rect[2]) > int(cand_rect[0])
                        and int(cand_rect[3]) > int(cand_rect[1])
                    ):
                        monitor_rect = tuple(int(v) for v in cand_rect)
                        if capture_meta.get("dpi_scale"):
                            dpi_scale = float(capture_meta["dpi_scale"])
                mx, my = transform_screen_coords(
                    px,
                    py,
                    primary_size=(pw, ph),
                    virtual_bounds=(vx, vy, vw, vh),
                    monitor_rect=monitor_rect,
                    dpi_scale=dpi_scale,
                )
                scroll_pos = (mx, my)
                move_ok = self._user32.SetCursorPos(mx, my)
                if move_ok is False or move_ok == 0:
                    return {"success": False, "verified": False, "cursor_verified": False, "message": f"Failed to position cursor at ({mx}, {my}) for scroll."}
                time.sleep(0.05)
                pos_err = self._verify_cursor_position(mx, my, "scroll cursor")
                if pos_err:
                    return {"success": False, "verified": False, "cursor_verified": False, "message": pos_err}

            if direction in ("down", "d", "scroll_down"):
                delta = -WHEEL_DELTA * steps
            elif direction in ("up", "u", "scroll_up"):
                delta = WHEEL_DELTA * steps
            else:
                try:
                    delta = int(direction)
                except ValueError:
                    delta = -WHEEL_DELTA * 3

            sx, sy = scroll_pos if scroll_pos is not None else self._get_visual_anchor()
            self._emit_hud_cursor(sx, sy, kind="scroll", label=f"Scroll {direction}", duration=1.0)
            self._user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta, 0)
            logger.info(f"📜 Mouse scrolled: direction='{direction}', delta={delta}")
            return {
                "success": True,
                "dispatched": True,
                "cursor_verified": scroll_pos is not None,
                "effect_verified": False,
                "verified": False,
                "message": f"Scrolled {direction}.",
            }
        except Exception as e:
            logger.error(f"Error scrolling screen with '{param}': {e}")
            return {"success": False, "message": f"Scroll failed: {e}"}

    @action(
        name="type",
        aliases=["type_text", "write_text", "input_text"],
        risk="medium",
        read_only=False,
        types_text=True,
        confirm_verbs=("type", "enter"),
        description="Types Unicode/emoji text into the active input box without pressing Enter.",
        param_description="Text string to type",
    )
    def type_text(self, text: str, press_enter: bool = False, abort_check=None) -> dict:
        """Types text into the currently focused window via Unicode clipboard paste."""
        text = text.strip()
        if not text:
            return {"success": False, "message": "No text provided to type."}
        if abort_check and abort_check():
            return {"success": False, "aborted": True, "message": "Typing cancelled before execution."}

        prev_clipboard = None
        owner_token = None
        ctrl_down = False
        v_down = False
        try:
            fg_before = self._user32.GetForegroundWindow()
            try:
                prev_clipboard = get_clipboard()
            except Exception:
                prev_clipboard = None

            # Ownership is established inside the same clipboard session as the write (random token
            # in a private format); a later user copy replaces it, so it can never be mistaken for ours.
            owner_token = secrets.token_hex(16)
            if not set_clipboard(text, owner_token=owner_token):
                owner_token = None
                return {"success": False, "verified": False, "message": "Failed to set clipboard for typing."}
            if not clipboard_owned_by(owner_token, text):
                return {"success": False, "verified": False, "message": "Could not confirm TANVI owns the clipboard; aborted typing."}

            time.sleep(0.05)
            if abort_check and abort_check():
                return {"success": False, "aborted": True, "message": "Typing cancelled before paste."}
            if not clipboard_owned_by(owner_token, text):
                return {"success": False, "verified": False, "message": "Clipboard changed unexpectedly before paste; aborted typing."}

            fg_now = self._user32.GetForegroundWindow()
            if isinstance(fg_before, int) and fg_before > 0 and isinstance(fg_now, int) and fg_now != fg_before:
                return {"success": False, "verified": False, "message": "Active window changed before typing; aborted to prevent misdirected paste."}

            VK_V = 0x56
            ctrl_down = True
            self._user32.keybd_event(VK_CONTROL, 0, 0, 0)
            v_down = True
            self._user32.keybd_event(VK_V, 0, 0, 0)
            time.sleep(0.04)
            self._user32.keybd_event(VK_V, 0, KEYEVENTF_KEYUP, 0)
            v_down = False
            self._user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
            ctrl_down = False
            time.sleep(0.05)

            tx, ty = self._get_visual_anchor()
            self._emit_hud_cursor(tx, ty, kind="type", label=self._format_typed_preview(text))

            if press_enter:
                if abort_check and abort_check():
                    return {"success": False, "aborted": True, "message": "Cancelled before pressing Enter."}
                self._press_key(VK_RETURN)
                logger.info(f"⌨️ Typed text and pressed Enter (len={len(text)})")
                return {"success": True, "dispatched": True, "message": "Typed text and submitted."}
            logger.info(f"⌨️ Typed text (len={len(text)})")
            return {"success": True, "dispatched": True, "message": "Typed text."}
        except Exception as e:
            logger.error(f"Error typing text ({type(e).__name__})")
            return {"success": False, "message": f"Typing failed: {e}"}
        finally:
            if v_down:
                try:
                    self._user32.keybd_event(0x56, 0, KEYEVENTF_KEYUP, 0)
                except Exception:
                    pass
            if ctrl_down:
                try:
                    self._user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
                except Exception:
                    pass
            if prev_clipboard is not None and owner_token:
                try:
                    # Restores only if the clipboard still holds TANVI's token and text (checked atomically)
                    restore_clipboard_if_owned(owner_token, text, prev_clipboard)
                except Exception:
                    pass

    @action(
        name="hotkey",
        aliases=["press_key", "key"],
        risk="medium",
        read_only=False,
        confirm_verbs=("send", "press", "hit"),
        description="Presses a keyboard shortcut such as 'ctrl+c', 'alt+tab', 'enter'. Dangerous shortcuts like 'win+r' or 'ctrl+enter' require confirmation.",
        param_description="Hotkey combination like 'ctrl+c' or 'enter'",
    )
    def press_hotkey(self, keys: str, confirmed: bool = False, abort_check=None) -> dict:
        """Simulates keyboard hotkey combinations while gating dangerous combos."""
        if abort_check and abort_check():
            return {"success": False, "aborted": True, "message": "Hotkey cancelled before execution."}
        norm, parse_err = parse_hotkey(keys)
        if parse_err:
            if not (keys or "").strip():
                return {"success": False, "message": "No hotkey specified."}
            return {"success": False, "rejected": True, "error_code": "malformed_hotkey", "message": parse_err}
        if not norm:
            return {"success": False, "message": "No hotkey specified."}

        if norm in DANGEROUS_HOTKEYS and not confirmed:
            logger.info(f"🛡️ Permission Gate: Blocked dangerous hotkey '{norm}'.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "hotkey",
                "target": norm,
                "param": norm,
                "message": f"I need your confirmation before pressing the '{norm}' shortcut. Shall I press it?",
            }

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
            "insert": 0x2D, "ins": 0x2D,
            "delete": 0x2E, "del": 0x2E,
            "home": 0x24, "end": 0x23,
            "pageup": 0x21, "pgup": 0x21,
            "pagedown": 0x22, "pgdn": 0x22,
            "printscreen": 0x2C, "prtsc": 0x2C,
            "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
            "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
            "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
            "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
        }

        parts = [p.strip() for p in norm.split("+")]
        vk_list = []
        for p in parts:
            if p in key_map:
                vk_list.append(key_map[p])
            elif len(p) == 1 and p.isalnum():
                vk_list.append(ord(p.upper()))
            else:
                return {"success": False, "rejected": True, "error_code": "malformed_hotkey", "message": f"Unknown key '{p}'."}

        pressed_vks = []
        try:
            for vk in vk_list:
                self._user32.keybd_event(vk, 0, 0, 0)
                pressed_vks.append(vk)
            time.sleep(0.04)
            while pressed_vks:
                vk = pressed_vks.pop()
                self._user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)

            kx, ky = self._get_visual_anchor()
            self._emit_hud_cursor(kx, ky, kind="hotkey", label=f"Key: {norm}", duration=1.0)

            logger.info(f"⌨️ Hotkey pressed: {norm}")
            return {"success": True, "message": f"Pressed hotkey {norm}."}
        except Exception as e:
            logger.error(f"Error pressing hotkey '{keys}': {e}")
            return {"success": False, "message": f"Hotkey failed: {e}"}
        finally:
            while pressed_vks:
                vk = pressed_vks.pop()
                try:
                    self._user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
                except Exception:
                    pass
