"""
test_screen_control_brutal.py — Brutal Multi-Aspect Verification Suite
Tests DesktopController screen & OS control:
1. Open applications (built-in, LocalAppData, Antigravity)
2. Close applications (by process name, by alias, active window via Alt+F4)
3. Hardware key simulation & scan-code accuracy (VK_RETURN, VK_DOWN, standard vs extended)
4. Screen clicking (normalized 0-1000 scaling, pixel coords, multi-clicks, right-click)
5. Text typing (Unicode, emojis, multiline, rapid fire)
6. WhatsApp contact navigation (Ctrl+F -> text -> Down Arrow -> Return)
7. WhatsApp draft & permission barrier
8. Action router error handling & failure reporting
"""

import os
import sys
import time
import unittest
import psutil
import subprocess
import pytest

pytestmark = pytest.mark.live

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from tanvi.actions import (
    DesktopController,
    VK_RETURN,
    VK_DOWN,
    VK_ESCAPE,
    VK_TAB,
    APP_LOOKUP
)

class TestScreenControlBrutal(unittest.TestCase):

    def setUp(self):
        self.hands = DesktopController()

    # ── 1. App Launching & Discovery ──────────────────────────────────
    def test_01_antigravity_discovery(self):
        """Verify Antigravity is registered in APP_LOOKUP and exists on this system."""
        self.assertIn("antigravity", APP_LOOKUP)
        candidates = APP_LOOKUP["antigravity"]
        found_any = any(c and os.path.exists(c) for c in candidates)
        self.assertTrue(found_any, "Antigravity executable should exist in LocalAppData/Programs")

    def test_02_open_app_notepad_and_close(self):
        """Verify opening Notepad and closing it via close_application."""
        res_open = self.hands.execute_action("open_app: Notepad")
        self.assertTrue(res_open["success"])
        time.sleep(0.5)

        # Verify notepad process exists
        notepad_running = any("notepad" in p.name().lower() for p in psutil.process_iter(['name']))
        self.assertTrue(notepad_running, "Notepad should be running after open_app")

        # Close Notepad
        res_close = self.hands.execute_action("close_app: Notepad")
        self.assertTrue(res_close["success"])
        time.sleep(0.5)

        # Verify notepad process terminated
        notepad_still_running = any("notepad" in p.name().lower() for p in psutil.process_iter(['name']))
        self.assertFalse(notepad_still_running, "Notepad should be closed after close_app")

    def test_03_close_active_window(self):
        """Verify close_app: window routes to Alt+F4 hotkey."""
        res = self.hands.execute_action("close_app: window")
        self.assertTrue(res["success"])
        self.assertIn("alt+f4", res["message"].lower())

    def test_04_open_nonexistent_app_fails_gracefully(self):
        """Verify attempting to open a non-existent app returns success=False with clear error."""
        res = self.hands.execute_action("open_app: DefinitelyFakeApp99999XYZ")
        self.assertFalse(res["success"])
        self.assertIn("couldn't find", res["message"])

    def test_05_close_nonexistent_app_fails_gracefully(self):
        """Verify attempting to close a non-running app returns success=False."""
        res = self.hands.execute_action("close_app: DefinitelyFakeApp99999XYZ")
        self.assertFalse(res["success"])
        self.assertIn("Could not find", res["message"])

    # ── 2. Hardware Scan-Codes & Key Precision ────────────────────────
    def test_06_hardware_scan_code_return(self):
        """Verify VK_RETURN maps to hardware scan code 0x1C (standard keyboard Return)."""
        scan = self.hands._user32.MapVirtualKeyW(VK_RETURN, 0)
        self.assertEqual(scan, 0x1C, "Standard Return key must have scan code 0x1C")

    def test_07_hardware_scan_code_down_arrow(self):
        """Verify VK_DOWN maps to hardware scan code 0x50."""
        scan = self.hands._user32.MapVirtualKeyW(VK_DOWN, 0)
        self.assertEqual(scan, 0x50, "Down arrow must map to scan code 0x50")

    def test_08_press_key_does_not_crash(self):
        """Verify _press_key successfully issues key events without crashing."""
        try:
            self.hands._press_key(VK_ESCAPE)
            self.hands._press_key(VK_TAB)
            self.hands._press_key(VK_RETURN)
            self.hands._press_key(VK_DOWN)
        except Exception as e:
            self.fail(f"_press_key crashed: {e}")

    # ── 3. Screen Clicking & Coordinate Bounds ─────────────────────────
    def test_09_click_screen_normalized(self):
        """Verify clicking normalized coords (500, 500) hits exact screen center."""
        sw = self.hands._user32.GetSystemMetrics(0)
        sh = self.hands._user32.GetSystemMetrics(1)
        expected_x = int(500 / 1000.0 * sw)
        expected_y = int(500 / 1000.0 * sh)

        res = self.hands.execute_action("click: 500, 500")
        self.assertTrue(res["success"])
        self.assertIn(f"({expected_x}, {expected_y})", res["message"])

    def test_10_click_screen_raw_pixels(self):
        """Verify raw pixel coordinates pass through without rescaling."""
        res = self.hands.execute_action("click: raw: 120, 240")
        self.assertTrue(res["success"])
        self.assertIn("(120, 240)", res["message"])

    def test_11_click_right_button(self):
        """Verify right click executes."""
        res = self.hands.execute_action("click: 300, 300, right")
        self.assertTrue(res["success"])
        self.assertEqual(res.get("button"), "right")

    def test_12_click_clamping_extremes(self):
        """Verify adversarial out-of-bounds coordinates clamp safely within resolution."""
        sw = self.hands._user32.GetSystemMetrics(0)
        sh = self.hands._user32.GetSystemMetrics(1)

        res_max = self.hands.execute_action("click: raw: 999999, 999999")
        self.assertTrue(res_max["success"])
        self.assertIn(f"({sw-1}, {sh-1})", res_max["message"])

        res_min = self.hands.execute_action("click: raw: -9999, -9999")
        self.assertTrue(res_min["success"])
        self.assertIn("(0, 0)", res_min["message"])

    # ── 4. Typing Text (Unicode, Multiline, Paste) ────────────────────
    def test_13_type_text_unicode_and_emojis(self):
        """Verify typing Unicode and emojis via clipboard paste succeeds."""
        res = self.hands.execute_action("type: Hello World! 🚀🔥 नमस्ते")
        self.assertTrue(res["success"])
        self.assertEqual(res["message"], "Typed text.")

    def test_14_type_text_empty_fails_safely(self):
        """Verify typing empty string returns error without hanging."""
        res = self.hands.execute_action("type:    ")
        self.assertFalse(res["success"])
        self.assertIn("No text provided", res["message"])

    # ── 5. WhatsApp Navigation & Safe Draft ───────────────────────────
    # These drive the REAL WhatsApp and test_16 really SENDS a message. They run only when you name
    # a chat you own, e.g. your "Message yourself" chat:  $env:TANVI_LIVE_WA_CONTACT = "Your Name (You)"
    def _live_wa_contact(self) -> str:
        contact = os.environ.get("TANVI_LIVE_WA_CONTACT", "").strip()
        if not contact:
            self.skipTest("Set TANVI_LIVE_WA_CONTACT to your own WhatsApp chat to run live WhatsApp tests.")
        return contact

    def test_15_whatsapp_open_action(self):
        """Verify whatsapp_open executes search and list selection."""
        contact = self._live_wa_contact()
        orig_open = self.hands.open_application
        self.hands.open_application = lambda app: {"success": True, "message": f"Opened {app}"}
        try:
            res = self.hands.execute_action(f"whatsapp_open: {contact}")
            self.assertTrue(res["success"], res.get("message"))
        finally:
            self.hands.open_application = orig_open

    def test_16_whatsapp_draft_safety_gate(self):
        """Verify whatsapp_draft types draft text, holds Enter behind the permission gate, then sends."""
        contact = self._live_wa_contact()
        message = "TANVI live test - safe to ignore"
        orig_open = self.hands.open_application
        self.hands.open_application = lambda app: {"success": True, "message": f"Opened {app}"}
        try:
            res_draft = self.hands.execute_action(f"whatsapp_draft: {contact} | {message}", confirmed=False)
            self.assertFalse(res_draft["success"])
            self.assertTrue(res_draft.get("requires_permission"), res_draft.get("message"))
            self.assertEqual(res_draft["target"], "send_message")
            self.assertEqual(res_draft["param"], "enter")
            self.assertIn("drafted", res_draft["message"])

            res_conf = self.hands.execute_action(f"whatsapp_draft: {contact} | {message}", confirmed=True)
            self.assertTrue(res_conf["success"], res_conf.get("message"))
            self.assertIn("Sent", res_conf["message"])
        finally:
            self.hands.open_application = orig_open

    # ── 6. Mouse Scrolling ────────────────────────────────────────────
    def test_17_mouse_scrolling(self):
        """Verify scroll up and down execute cleanly."""
        res_down = self.hands.execute_action("scroll: down, 3")
        self.assertTrue(res_down["success"])
        self.assertEqual(res_down["message"], "Scrolled down.")

        res_up = self.hands.execute_action("scroll: up, 2")
        self.assertTrue(res_up["success"])
        self.assertEqual(res_up["message"], "Scrolled up.")

if __name__ == "__main__":
    unittest.main()
