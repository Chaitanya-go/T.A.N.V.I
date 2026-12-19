import io
import re
import ctypes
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

    def capture_screen(self) -> bytes:
        """
        Captures the primary monitor on Windows, resizes it gracefully, 
        and returns optimized JPEG bytes for Gemini multimodal processing.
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
            dpi_scale = 1.0
            try:
                if callable(getattr(user32, "GetDpiForSystem", None)):
                    dpi = user32.GetDpiForSystem()
                    if isinstance(dpi, int) and dpi >= 96:
                        dpi_scale = dpi / 96.0
            except Exception:
                dpi_scale = 1.0

            # Capture desktop image with mss fallback
            img = None
            try:
                img = ImageGrab.grab()
            except Exception as grab_err:
                logger.debug(f"ImageGrab failed ({grab_err}), falling back to mss...")
                try:
                    import mss
                    with mss.MSS() as sct:
                        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                        monitor_rect = (int(mon["left"]), int(mon["top"]), int(mon["left"] + mon["width"]), int(mon["top"] + mon["height"]))
                        shot = sct.grab(mon)
                        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                except Exception as mss_err:
                    logger.error(f"Both ImageGrab and mss failed: {mss_err}")
                    return None

            self.last_capture_meta = {
                "monitor_rect": monitor_rect,
                "dpi_scale": dpi_scale,
                "image_size": img.size,
            }
            
            # Downscale proportionally if larger than max_dimension
            w, h = img.size
            if max(w, h) > self.max_dimension:
                img.thumbnail((self.max_dimension, self.max_dimension), Image.Resampling.LANCZOS)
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

        user32 = ctypes.windll.user32
        sw = user32.GetSystemMetrics(0)
        sh = user32.GetSystemMetrics(1)
        return local_vision_engine.locate_element(img_bytes, target_description, screen_size=(sw, sh))
