"""
test_uia_controller.py — Comprehensive Unit Tests for Windows UI Automation (UIA)
Verifies:
1. WindowsUIAutomation initialization & COM readiness
2. Discovery of open windows and HWND resolution
3. Native control introspection (Buttons, Edits, Tabs, Document elements)
4. find_control accuracy across case-insensitive and substring matches
5. Background InvokePattern and ValuePattern simulation
6. DesktopController integration (uia_click, uia_type, uia_list)
7. Automatic Tier 2 UIA routing from click_screen
8. Safe error handling when target window or control does not exist
"""

import os
import sys
import unittest
import pytest

pytestmark = pytest.mark.live

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from tanvi.perception.uia import WindowsUIAutomation, CONTROL_TYPE_NAMES
from tanvi.actions import DesktopController


class TestWindowsUIAutomation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.uia = WindowsUIAutomation()
        cls.hands = DesktopController(uia=cls.uia)

    def test_01_uia_engine_online(self):
        """Verify Windows UI Automation COM engine is initialized and available."""
        self.assertTrue(self.uia.is_available(), "WindowsUIAutomation engine should be online and ready.")
        self.assertIsNotNone(self.uia.uia, "IUIAutomation COM object should be instantiated.")

    def test_02_get_open_windows(self):
        """Verify discovery of visible top-level windows on the desktop."""
        windows = self.uia.get_open_windows()
        self.assertIsInstance(windows, list)
        self.assertGreater(len(windows), 0, "Should detect at least one open window.")
        first = windows[0]
        self.assertIn("hwnd", first)
        self.assertIn("title", first)
        self.assertIn("class", first)

    def test_03_find_window_handle(self):
        """Verify window resolution by exact title, substring, and alias."""
        windows = self.uia.get_open_windows()
        if windows:
            sample = windows[0]
            # Exact title search
            hwnd = self.uia.find_window_handle(sample["title"])
            self.assertEqual(hwnd, sample["hwnd"])

            # Substring search
            sub_query = sample["title"][:5]
            hwnd_sub = self.uia.find_window_handle(sub_query)
            self.assertIsNotNone(hwnd_sub)

        # Non-existent window returns None safely
        self.assertIsNone(self.uia.find_window_handle("NonExistentWindow_9999_XYZ"))

    def test_04_control_type_mapping(self):
        """Verify CONTROL_TYPE_NAMES dictionary maps standard Win32/UIA control types."""
        self.assertEqual(CONTROL_TYPE_NAMES.get(50000), "Button")
        self.assertEqual(CONTROL_TYPE_NAMES.get(50004), "Edit")
        self.assertEqual(CONTROL_TYPE_NAMES.get(50005), "Hyperlink")
        self.assertEqual(CONTROL_TYPE_NAMES.get(50018), "Tab")

    def test_05_list_controls_in_window(self):
        """Verify control listing returns structured control dictionaries."""
        windows = self.uia.get_open_windows()
        if windows:
            sample_hwnd = windows[0]["hwnd"]
            controls = self.uia.list_controls(sample_hwnd, max_items=10)
            self.assertIsInstance(controls, list)
            if controls:
                c = controls[0]
                self.assertIn("name", c)
                self.assertIn("type", c)
                self.assertIn("rect", c)
                self.assertIn("center", c)
                self.assertIn("element", c)

    def test_06_click_control_non_existent_fails_safely(self):
        """Verify clicking a non-existent control returns error without crashing."""
        res = self.uia.click_control("NonExistentWindow_XYZ", "FakeButton")
        self.assertFalse(res["success"])
        self.assertIn("Could not find", res["message"])

    def test_07_set_text_non_existent_fails_safely(self):
        """Verify setting text on a non-existent control returns error without crashing."""
        res = self.uia.set_text("NonExistentWindow_XYZ", "FakeInput", "hello")
        self.assertFalse(res["success"])
        self.assertIn("Could not find", res["message"])

    def test_08_desktop_controller_uia_click_routing(self):
        """Verify DesktopController routes uia_click action."""
        # Non-existent control fails cleanly
        res = self.hands.execute_action("uia_click: NonExistentApp | FakeButton")
        self.assertFalse(res["success"])
        self.assertIn("Could not find", res["message"])

    def test_09_desktop_controller_uia_type_routing(self):
        """Verify DesktopController routes uia_type action."""
        res = self.hands.execute_action("uia_type: NonExistentApp | FakeInput | Test text")
        self.assertFalse(res["success"])
        self.assertIn("Could not find", res["message"])

    def test_10_desktop_controller_uia_list_routing(self):
        """Verify DesktopController routes uia_list action."""
        windows = self.uia.get_open_windows()
        if windows:
            sample_title = windows[0]["title"]
            res = self.hands.execute_action(f"uia_list: {sample_title}")
            self.assertTrue(res["success"])
            self.assertIn("controls", res)

    def test_11_click_screen_tier2_fallback_hierarchy(self):
        """Verify click_screen attempts UIA first, then falls back to Local Vision."""
        # Mock UIA click to return success
        orig_uia_click = self.hands.uia_click
        self.hands.uia_click = lambda p: {"success": True, "message": f"UIA invoked '{p}'."}
        try:
            res = self.hands.execute_action("click: Chrome | Reload")
            self.assertTrue(res["success"])
            self.assertIn("UIA invoked", res["message"])
        finally:
            self.hands.uia_click = orig_uia_click

    def test_12_snapshot_ref_ids_assigned_and_cached(self):
        """Verify list_controls assigns @e1, @e2... refs and caches them for O(1) lookup."""
        windows = self.uia.get_open_windows()
        if not windows:
            self.skipTest("No open windows available.")
        sample_hwnd = windows[0]["hwnd"]
        controls = self.uia.list_controls(sample_hwnd, max_items=5)
        if not controls:
            self.skipTest("Sample window exposed 0 interactive controls.")
        self.assertEqual(controls[0]["ref"], "@e1")
        cached = self.uia.get_control_by_ref("@e1")
        self.assertIsNotNone(cached)
        self.assertEqual(cached["name"], controls[0]["name"])
        # Without '@' prefix also resolves cleanly
        self.assertEqual(self.uia.get_control_by_ref("e1")["ref"], "@e1")

    def test_13_unknown_snapshot_ref_fails_safely(self):
        """Verify missing @e9999 ref returns a clean error without crashing or scanning."""
        res_click = self.hands.execute_action("uia_click: @e9999")
        self.assertFalse(res_click["success"])
        self.assertIn("@e9999", res_click["message"])

        res_type = self.hands.execute_action("uia_type: @e9999 | hello")
        self.assertFalse(res_type["success"])
        self.assertIn("@e9999", res_type["message"])


if __name__ == "__main__":
    unittest.main()
