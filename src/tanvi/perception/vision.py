import io
import re
import time
import ctypes
from typing import Optional
from PIL import Image, ImageGrab
from tanvi.utils.logger import get_logger

logger = get_logger("Vision")

class ScreenVision:
    def __init__(self, max_dimension: int = 1600, jpeg_quality: int = 80):
        self.max_dimension = max_dimension
        self.jpeg_quality = jpeg_quality
        self.last_capture_meta = None
        
        # Explicit visual-screen intent only (never trigger desktop screenshot capture on bare words like 'call'/'select'/'tap'/'scroll'/'click')
        self.visual_patterns = [
            r"\blook at (?:my|the|this)?\s*screen\b",
            r"\bwhat(?:'s| is) on (?:my|the)?\s*screen\b",
            r"\bwhat am i looking at\b",
            r"\bsee (?:my|the|this)\s*screen\b",
            r"\bcan you see (?:this|my screen|what I'm looking at)\b",
            r"\bread (?:my|the)?\s*screen\b",
            r"\blook at this (?:code|error|diagram|image|picture|graph|chart|page|website)\b",
            r"\bcheck (?:my|the)?\s*screen\b",
            r"\bexplain (?:what's on|this|the) screen\b",
            r"\berror on my screen\b",
            r"\bwhat does (?:this|the screen) say\b",
            r"\blook here\b",
            r"\b(?:click|tap|select|scroll)\b.*\bon (?:my|the|this) screen\b",
        ]
        self._compiled_regex = re.compile("|".join(self.visual_patterns), re.IGNORECASE)

    def is_visual_request(self, text: str) -> bool:
        """Determines if the user's spoken prompt is asking TANVI to inspect the screen."""
        if not text:
            return False
        return bool(self._compiled_regex.search(text))

    def _get_monitor_dpi_scale(self, monitor_rect: tuple) -> float:
        """Returns effective DPI scale for the given monitor rect (MDT_EFFECTIVE_DPI=0)."""
        user32 = ctypes.windll.user32
        try:
            cx = (int(monitor_rect[0]) + int(monitor_rect[2])) // 2
            cy = (int(monitor_rect[1]) + int(monitor_rect[3])) // 2
            pt = ctypes.wintypes.POINT(cx, cy) if hasattr(ctypes, "wintypes") else None
            if pt is not None and callable(getattr(user32, "MonitorFromPoint", None)):
                hmon = user32.MonitorFromPoint(pt, 2)  # MONITOR_DEFAULTTONEAREST
                shcore = getattr(ctypes.windll, "shcore", None)
                if hmon and shcore is not None and callable(getattr(shcore, "GetDpiForMonitor", None)):
                    dpi_x = ctypes.c_uint(0)
                    dpi_y = ctypes.c_uint(0)
                    hr = shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
                    if hr == 0 and dpi_x.value >= 96:
                        return dpi_x.value / 96.0
        except Exception:
            pass
        try:
            if callable(getattr(user32, "GetDpiForSystem", None)):
                dpi = user32.GetDpiForSystem()
                if isinstance(dpi, int) and dpi >= 96:
                    return dpi / 96.0
        except Exception:
            pass
        return 1.0

    def capture_screen(self, monitor_index: Optional[int] = None) -> bytes:
        """
        Captures the selected (or primary) monitor on Windows, records display/DPI metadata,
        resizes gracefully, and returns optimized JPEG bytes.
        """
        try:
            logger.info("📸 Capturing desktop screenshot...")

            user32 = ctypes.windll.user32
            h_desk = user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                try:
                    user32.SetThreadDesktop(h_desk)
                finally:
                    if callable(getattr(user32, "CloseDesktop", None)):
                        try:
                            user32.CloseDesktop(h_desk)
                        except Exception:
                            pass

            try:
                pw = int(user32.GetSystemMetrics(0) or 1920)
                ph = int(user32.GetSystemMetrics(1) or 1080)
            except Exception:
                pw, ph = 1920, 1080
            monitor_rect = (0, 0, pw, ph)
            chosen_idx = 1 if monitor_index is None else int(monitor_index)

            img = None
            if monitor_index is not None:
                try:
                    import mss
                    with mss.MSS() as sct:
                        idx = max(1, min(len(sct.monitors) - 1, chosen_idx)) if len(sct.monitors) > 1 else 0
                        mon = sct.monitors[idx]
                        monitor_rect = (int(mon["left"]), int(mon["top"]), int(mon["left"] + mon["width"]), int(mon["top"] + mon["height"]))
                        shot = sct.grab(mon)
                        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                        chosen_idx = idx
                except Exception:
                    img = None

            if img is None:
                try:
                    img = ImageGrab.grab()
                except Exception as grab_err:
                    logger.debug(f"ImageGrab failed ({type(grab_err).__name__}), falling back to mss...")
                    try:
                        import mss
                        with mss.MSS() as sct:
                            idx = 1 if len(sct.monitors) > 1 else 0
                            mon = sct.monitors[idx]
                            monitor_rect = (int(mon["left"]), int(mon["top"]), int(mon["left"] + mon["width"]), int(mon["top"] + mon["height"]))
                            shot = sct.grab(mon)
                            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                            chosen_idx = idx
                    except Exception as mss_err:
                        logger.error(f"Both ImageGrab and mss failed ({type(mss_err).__name__})")
                        return None

            orig_size = img.size
            dpi_scale = self._get_monitor_dpi_scale(monitor_rect)
            self.last_capture_meta = {
                "monitor_rect": monitor_rect,
                "monitor_index": chosen_idx,
                "dpi_scale": dpi_scale,
                "image_size": orig_size,
                "captured_at": time.monotonic(),
            }
            
            # Downscale proportionally if larger than max_dimension
            w, h = img.size
            if max(w, h) > self.max_dimension:
                img.thumbnail((self.max_dimension, self.max_dimension), Image.Resampling.LANCZOS)
                self.last_capture_meta["captured_size"] = img.size
                logger.debug(f"Downscaled screenshot from {w}x{h} to {img.size[0]}x{img.size[1]}")

            # Convert to RGB and encode as JPEG
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
                
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=self.jpeg_quality, optimize=True)
            jpeg_bytes = buffer.getvalue()
            
            logger.info(f"Screenshot captured ({len(jpeg_bytes)/1024:.1f} KB, {img.size[0]}x{img.size[1]}).")
            return jpeg_bytes
            
        except Exception as e:
            logger.error(f"Failed to capture screen: {e}")
            return None

    def locate_target(self, target_description: str, local_vision_engine=None) -> dict:
        """
        Captures the screen and uses the Local Vision engine to locate
        a UI element, returning normalized [0-1000] and absolute pixel coordinates.
        """
        if not local_vision_engine:
            try:
                from tanvi.perception.local_vision import LocalVisionEngine
                local_vision_engine = LocalVisionEngine()
            except Exception as e:
                return {"success": False, "found": False, "message": f"Could not load LocalVisionEngine: {e}"}

        img_bytes = self.capture_screen()
        if not img_bytes:
            return {"success": False, "found": False, "message": "Failed to capture screen."}

        meta = getattr(self, "last_capture_meta", None) or {}
        m_rect = meta.get("monitor_rect")
        if m_rect and len(m_rect) == 4:
            sw, sh = max(1, int(m_rect[2]) - int(m_rect[0])), max(1, int(m_rect[3]) - int(m_rect[1]))
        else:
            user32 = ctypes.windll.user32
            sw = user32.GetSystemMetrics(0)
            sh = user32.GetSystemMetrics(1)
        return local_vision_engine.locate_element(img_bytes, target_description, screen_size=(sw, sh))
