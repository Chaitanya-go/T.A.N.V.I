"""
src/tanvi/perception/local_vision.py — Local Vision-Action & Grounding Engine for T.A.N.V.I.
Leverages local Vision-Language Models running in Ollama (e.g., moondream, qwen2.5vl, tanvi-gui)
to achieve fast, zero-cloud-cost visual grounding, UI element localization, and screen analysis.

Enables hands-free autonomous GUI navigation by converting natural language targets
(e.g., "search bar", "contact name", "video call icon", "send button") into exact 
normalized screen coordinates (0-1000) for Tier 3 action execution.
"""

import io
import re
import json
import base64
import logging
import threading
from typing import Optional, Tuple, Dict, Any, List
from PIL import Image

try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False

from tanvi.utils.logger import get_logger

logger = get_logger("LocalVision")


class LocalVisionEngine:
    def __init__(
        self,
        model_name: str = "moondream",
        host: str = "http://localhost:11434",
        timeout: float = 15.0
    ):
        self.model_name = model_name
        self.host = host
        self.timeout = timeout
        self.client = None
        self._is_ready = False

        if HAS_OLLAMA:
            try:
                self.client = ollama.Client(host=self.host)
                # Probe Ollama in the background: the check can take ~2 s and must not block startup.
                # is_available() re-checks on demand if this has not finished yet.
                threading.Thread(target=self._check_model_availability, daemon=True).start()
            except Exception as e:
                logger.warning(f"Ollama client initialization warning: {e}")

    def _check_model_availability(self) -> bool:
        """Checks if Ollama is running and whether the requested model is downloaded."""
        if not self.client:
            self._is_ready = False
            return False
        try:
            res = self.client.list()
            # Handle both object attributes and dict entries from Ollama Python SDK
            available_models = []
            models_list = getattr(res, "models", []) or res.get("models", [])
            for m in models_list:
                name = getattr(m, "model", None) or m.get("model", "") or getattr(m, "name", None) or m.get("name", "")
                if name:
                    available_models.append(name.split(":")[0].lower())
                    available_models.append(name.lower())

            # Check if target model or any vision model is present
            target_base = self.model_name.split(":")[0].lower()
            if any(target_base in m for m in available_models):
                self._is_ready = True
                logger.info(f"👁️ Local Vision-Action Engine ready with model: '{self.model_name}'")
                return True
            else:
                logger.info(f"Local vision model '{self.model_name}' not yet found in Ollama models: {available_models}")
                self._is_ready = False
                return False
        except Exception as e:
            logger.debug(f"Ollama connection check failed: {e}")
            self._is_ready = False
            return False

    def is_available(self) -> bool:
        """Returns True if the local vision model is available and ready for inference."""
        if not self._is_ready:
            return self._check_model_availability()
        return self._is_ready

    def query_screen(self, image_bytes: bytes, prompt: str) -> str:
        """
        Sends an image and query prompt to the local Ollama vision model.
        Returns the raw textual response.
        """
        if not self.is_available():
            raise RuntimeError(f"Local vision model '{self.model_name}' is not available in Ollama.")

        try:
            # Encode image to base64 or pass raw bytes
            b64_img = base64.b64encode(image_bytes).decode("utf-8")
            
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [b64_img]
                    }
                ],
                options={"temperature": 0.1, "num_predict": 256}
            )

            content = response.message.content.strip()
            return content
        except Exception as e:
            logger.error(f"Error querying local vision model: {e}")
            return ""

    def locate_element(
        self,
        image_bytes: bytes,
        target_description: str,
        screen_size: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Any]:
        """
        Locates a target UI element (button, input, tab, icon, contact) in the image.
        Returns normalized coordinates (0-1000) and absolute pixel coordinates.
        
        Returns:
            {
                "success": bool,
                "found": bool,
                "target": str,
                "normalized": [nx, ny],   # 0 to 1000 scale
                "pixel": [px, py],         # Actual screen coordinates (if screen_size given)
                "raw_response": str,
                "model": str
            }
        """
        if not self.is_available():
            return {
                "success": False,
                "found": False,
                "target": target_description,
                "message": f"Local vision model '{self.model_name}' is not ready."
            }

        # Specialized prompt for GUI grounding
        prompt = (
            f"You are a GUI action grounding model. Locate the '{target_description}' on the screen.\n"
            f"Return ONLY the center coordinates of '{target_description}' on a normalized 0-1000 scale "
            f"where (0, 0) is top-left and (1000, 1000) is bottom-right.\n"
            f"Output format: [x, y]\n"
            f"Example: [450, 120]"
        )

        try:
            raw_output = self.query_screen(image_bytes, prompt)
            logger.info(f"🎯 Local vision grounding output for '{target_description}': '{raw_output}'")

            # Parse coordinates from output: [x, y] or {"point": [x, y]} or x, y
            coords = self._extract_coordinates(raw_output)
            if coords:
                nx, ny = coords
                # Clamp within [0, 1000]
                nx = max(0, min(1000, nx))
                ny = max(0, min(1000, ny))

                pixel_coords = None
                if screen_size:
                    sw, sh = screen_size
                    pixel_coords = [int((nx / 1000.0) * sw), int((ny / 1000.0) * sh)]

                return {
                    "success": True,
                    "found": True,
                    "target": target_description,
                    "normalized": [nx, ny],
                    "pixel": pixel_coords,
                    "raw_response": raw_output,
                    "model": self.model_name
                }
            else:
                return {
                    "success": False,
                    "found": False,
                    "target": target_description,
                    "raw_response": raw_output,
                    "message": f"Could not extract coordinates from output: '{raw_output}'"
                }

        except Exception as e:
            logger.error(f"Failed to locate element '{target_description}': {e}")
            return {
                "success": False,
                "found": False,
                "target": target_description,
                "message": str(e)
            }

    def _bbox_order(self) -> str:
        """
        Order of 4-number boxes in this model's answers. Moondream answers [x_min, y_min, x_max, y_max];
        Gemini/PaliGemma-style detection models answer [y_min, x_min, y_max, x_max].
        """
        name = (getattr(self, "model_name", "") or "").lower()
        return "xyxy" if "moondream" in name else "yxyx"

    def _bbox_center(self, v0: float, v1: float, v2: float, v3: float) -> Tuple[int, int]:
        """Center of a 4-number box as (x, y) on the 0-1000 scale, honoring the model's box order."""
        if self._bbox_order() == "xyxy":
            cx, cy = (v0 + v2) / 2.0, (v1 + v3) / 2.0
        else:
            cy, cx = (v0 + v2) / 2.0, (v1 + v3) / 2.0
        if all(0.0 <= v <= 1.0 for v in (v0, v1, v2, v3)):
            cx, cy = cx * 1000.0, cy * 1000.0
        return int(cx), int(cy)

    def _extract_coordinates(self, text: str) -> Optional[Tuple[int, int]]:
        """Parses [x, y], a 4-number bounding box (model-specific order), or a JSON point from model output."""
        if not text:
            return None

        # Clean markdown code blocks if wrapped
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        # 1. Try parsing JSON directly
        try:
            data = json.loads(text)
            if isinstance(data, list):
                if len(data) == 4:
                    v0, v1, v2, v3 = [float(x) for x in data]
                    return self._bbox_center(v0, v1, v2, v3)
                elif len(data) >= 2:
                    v0, v1 = float(data[0]), float(data[1])
                    if 0.0 <= v0 <= 1.0 and 0.0 <= v1 <= 1.0:
                        return int(v0 * 1000.0), int(v1 * 1000.0)
                    return int(v0), int(v1)
            elif isinstance(data, dict):
                for key in ("point", "coordinates", "coords", "center", "xy"):
                    if key in data and isinstance(data[key], (list, tuple)) and len(data[key]) >= 2:
                        p = [float(x) for x in data[key][:2]]
                        if 0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0:
                            return int(p[0] * 1000.0), int(p[1] * 1000.0)
                        return int(p[0]), int(p[1])
                if "x" in data and "y" in data:
                    px, py = float(data["x"]), float(data["y"])
                    if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
                        return int(px * 1000.0), int(py * 1000.0)
                    return int(px), int(py)
        except Exception:
            pass

        # 2. Regex for float or integer arrays: [0.42, 0.25, 0.58, 0.39]
        m4 = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", text)
        if m4:
            try:
                v0, v1, v2, v3 = [float(m4.group(i)) for i in range(1, 5)]
                return self._bbox_center(v0, v1, v2, v3)
            except Exception:
                pass

        # 3. Regex for 2-element tuples or arrays: [450, 120] or (0.45, 0.12)
        m2 = re.search(r"[\[\(]\s*([\d.]+)\s*,\s*([\d.]+)\s*[\]\)]", text)
        if m2:
            try:
                x = float(m2.group(1))
                y = float(m2.group(2))
                if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                    return int(x * 1000.0), int(y * 1000.0)
                return int(x), int(y)
            except ValueError:
                pass

        return None
