import io
import re
import ctypes
import logging
from PIL import Image, ImageGrab

logger = logging.getLogger(__name__)

class ScreenVision:
    def __init__(self, max_dimension: int = 1600, jpeg_quality: int = 80):
        self.max_dimension = max_dimension
        self.jpeg_quality = jpeg_quality
        
        # Regex patterns that indicate visual intent in spoken queries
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
            r"\bclick\b",
            r"\btap\b",
            r"\bvideo call\b",
            r"\bvoice call\b",
            r"\bcall\b",
            r"\bscroll\b",
            r"\bselect\b"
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
            
            # Ensure thread desktop handle has access to interactive desktop on Windows
            user32 = ctypes.windll.user32
            h_desk = user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                user32.SetThreadDesktop(h_desk)

            # Capture desktop image
            img = ImageGrab.grab()
            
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
