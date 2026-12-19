"""
test_vision_multitasking.py — Verification Suite for Local Vision & Multitasking Shield
Tests:
1. LocalVisionEngine initialization and Ollama model detection (moondream)
2. Coordinate extraction from model outputs (float bounding boxes, int pairs, JSON dicts)
3. Grounded click resolution and execution
4. FocusShield cursor position save & restore
5. Non-intrusive multitasking behavior
"""

import os
import sys
import time
import ctypes
from ctypes import wintypes
import unittest
import pytest

pytestmark = pytest.mark.live

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from tanvi.perception.local_vision import LocalVisionEngine
from tanvi.actions import DesktopController, FocusShield


class TestVisionMultitasking(unittest.TestCase):

    def setUp(self):
        self.local_vision = LocalVisionEngine()
        self.hands = DesktopController(local_vision=self.local_vision)

    def test_01_local_vision_engine_availability(self):
        """Verify LocalVisionEngine is online and detects moondream in Ollama."""
        self.assertTrue(self.local_vision.is_available(), "LocalVisionEngine should find moondream in Ollama")
        self.assertEqual(self.local_vision.model_name, "moondream")

    def test_02_coordinate_parser_float_bbox(self):
        """Moondream boxes are [x_min, y_min, x_max, y_max]; other detection models use [y_min, x_min, y_max, x_max]."""
        orig = self.local_vision.model_name
        try:
            self.local_vision.model_name = "moondream"
            # [0.42, 0.25, 0.58, 0.39] -> Center X = 0.50 (500), Center Y = 0.32 (320)
            self.assertEqual(self.local_vision._extract_coordinates("[0.42, 0.25, 0.58, 0.39]"), (500, 320))
            # The real moondream answer from the Send-button run: center x=0.615, y=0.23
            self.assertEqual(self.local_vision._extract_coordinates("[0.45, 0.12, 0.78, 0.34]"), (615, 230))
            self.local_vision.model_name = "paligemma"
            self.assertEqual(self.local_vision._extract_coordinates("[0.42, 0.25, 0.58, 0.39]"), (320, 500))
        finally:
            self.local_vision.model_name = orig

    def test_03_coordinate_parser_integer_pairs(self):
        """Verify extraction from [x, y] integer arrays (0-1000 scale)."""
        coords = self.local_vision._extract_coordinates("[450, 120]")
        self.assertIsNotNone(coords)
        self.assertEqual(coords, (450, 120))

    def test_04_coordinate_parser_json_point(self):
        """Verify extraction from JSON dict objects."""
        coords = self.local_vision._extract_coordinates('{"point": [0.65, 0.85]}')
        self.assertIsNotNone(coords)
        self.assertEqual(coords, (650, 850))

        coords_xy = self.local_vision._extract_coordinates('{"x": 300, "y": 700}')
        self.assertIsNotNone(coords_xy)
        self.assertEqual(coords_xy, (300, 700))

    def test_05_focus_shield_preserves_cursor(self):
        """Verify FocusShield saves cursor position and restores it after mouse movement."""
        user32 = ctypes.windll.user32
        h_desk = user32.OpenInputDesktop(0, False, 0x01FF) or user32.OpenInputDesktop(0, False, 0x10000000)
        if h_desk:
            user32.SetThreadDesktop(h_desk)
        
        test_x, test_y = 150, 150
        user32.SetCursorPos(test_x, test_y)
        time.sleep(0.02)

        pt_check = wintypes.POINT()
        if not user32.GetCursorPos(ctypes.byref(pt_check)):
            self.skipTest("Desktop station not interactive in this environment.")

        # Move mouse inside FocusShield
        with FocusShield(user32, restore_cursor=True, restore_focus=False, delay=0.01):
            user32.SetCursorPos(500, 500)
            time.sleep(0.02)

        # Verify cursor returned to original
        pt = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        self.assertEqual((pt.x, pt.y), (pt_check.x, pt_check.y))

    def test_06_grounded_click_synthetic(self):
        """Verify grounded_click parses target and dispatches click."""
        from tanvi.perception.vision import ScreenVision
        orig_capture = ScreenVision.capture_screen
        ScreenVision.capture_screen = lambda self: b"fake_jpeg_bytes"

        orig_locate = self.local_vision.locate_element
        self.local_vision.locate_element = lambda img, target, screen_size=None: {
            "success": True,
            "found": True,
            "target": target,
            "normalized": [320, 500],
            "pixel": [320, 500],
            "model": "moondream"
        }
        try:
            res = self.hands.execute_action("grounded_click: search bar")
            self.assertTrue(res["success"])
            self.assertEqual(res.get("grounded_coords"), [320, 500])
            self.assertEqual(res.get("target"), "search bar")
        finally:
            self.local_vision.locate_element = orig_locate
            ScreenVision.capture_screen = orig_capture

    def test_07_click_screen_fallback_to_grounded_click(self):
        """Verify click: descriptive_target seamlessly invokes grounded_click."""
        orig_grounded = self.hands.grounded_click
        self.hands.grounded_click = lambda target: {
            "success": True,
            "message": f"Grounded and clicked '{target}'.",
            "target": target
        }
        try:
            res = self.hands.execute_action("click: video call button")
            self.assertTrue(res["success"])
            self.assertIn("video call button", res["message"])
        finally:
            self.hands.grounded_click = orig_grounded


if __name__ == "__main__":
    unittest.main()
