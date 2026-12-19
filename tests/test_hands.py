"""
test_hands.py — Comprehensive Unit & Integration Test for DesktopController (Hands)
Tests path resolution, permission gate, recycle bin safety net, system vitals,
timer durations, action routing, and application lookup table.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from tanvi.actions import (
    DesktopController,
    send_to_recycle_bin,
    PROTECTED_ROOT_PATHS,
    PROTECTED_PROJECT_FILES,
    APP_LOOKUP
)

class TestHandsModule(unittest.TestCase):

    def setUp(self):
        self._clip_patcher = patch("tanvi.actions.input_ctrl.set_clipboard", return_value=True)
        self._clip_patcher.start()
        self.addCleanup(self._clip_patcher.stop)
        for target in ("tanvi.actions.input_ctrl.clipboard_owned_by", "tanvi.actions.input_ctrl.restore_clipboard_if_owned"):
            patcher = patch(target, return_value=True)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.hands = DesktopController(
            uia=MagicMock(is_available=lambda: False),
            local_vision=MagicMock(is_available=lambda: False),
        )
        fake_user32 = MagicMock()
        fake_user32.GetSystemMetrics.side_effect = lambda idx: 1536 if idx == 0 else 864
        _cur = [0, 0]

        def _set_pos(cx, cy):
            _cur[0], _cur[1] = cx, cy
            return True

        def _get_pos(ptr):
            ptr._obj.x, ptr._obj.y = _cur[0], _cur[1]
            return True

        fake_user32.SetCursorPos.side_effect = _set_pos
        fake_user32.GetCursorPos.side_effect = _get_pos
        fake_user32.MapVirtualKeyW.return_value = 0
        self.hands._user32 = fake_user32

    def test_01_init(self):
        """Verify DesktopController initializes with active timer dictionary and Win32 handles."""
        self.assertIsNotNone(self.hands._user32)
        self.assertEqual(len(self.hands.active_timers), 0)

    def test_02_parse_duration_seconds(self):
        """Verify duration string parser handles various time formats."""
        self.assertEqual(self.hands._parse_duration_seconds("10 seconds"), 10)
        self.assertEqual(self.hands._parse_duration_seconds("5 minutes"), 300)
        self.assertEqual(self.hands._parse_duration_seconds("1 hour"), 3600)
        self.assertEqual(self.hands._parse_duration_seconds("1 hour 30 mins"), 5400)
        self.assertEqual(self.hands._parse_duration_seconds("45s"), 45)
        self.assertEqual(self.hands._parse_duration_seconds("2m"), 120)

    def test_03_system_vitals(self):
        """Verify system vitals returns real-time hardware metrics without throwing."""
        res = self.hands.get_system_vitals()
        self.assertTrue(res["success"])
        vitals = res["vitals"]
        self.assertIn("cpu_percent", vitals)
        self.assertIn("ram_percent", vitals)
        self.assertIn("ram_used_gb", vitals)
        self.assertIn("disk_free_gb", vitals)
        self.assertTrue(len(res["summary"]) > 10)

    def test_04_resolve_filepath_existing(self):
        """Verify existing files are resolved to their full absolute path."""
        res = self.hands.resolve_filepath("main.py")
        self.assertIsNotNone(res)
        self.assertTrue(os.path.isabs(res))
        self.assertTrue(os.path.exists(res))

    def test_05_resolve_filepath_speech_normalization(self):
        """Verify 'underscore' in speech is converted to '_'."""
        with tempfile.NamedTemporaryFile(prefix="test_speech_", suffix=".txt", dir=os.getcwd(), delete=False) as f:
            temp_path = f.name
        
        try:
            basename = os.path.basename(temp_path)
            # simulate spoken artifact e.g. "test underscore speech"
            spoken_name = basename.replace("_", " underscore ")
            resolved = self.hands.resolve_filepath(spoken_name)
            self.assertIsNotNone(resolved)
            self.assertEqual(os.path.abspath(resolved).lower(), os.path.abspath(temp_path).lower())
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_06_permission_gate_unconfirmed(self):
        """Verify destructive/sensitive actions require permission when unconfirmed."""
        # read_file
        res_read = self.hands.read_file("main.py", confirmed=False)
        self.assertFalse(res_read["success"])
        self.assertTrue(res_read.get("requires_permission"))

        # write_file
        res_write = self.hands.write_file("temp_test.txt | Hello", confirmed=False)
        self.assertFalse(res_write["success"])
        self.assertTrue(res_write.get("requires_permission"))

        # delete_file
        res_del = self.hands.delete_file("main.py", confirmed=False)
        # Even though main.py is protected, safety shield catches it or permission blocks it
        self.assertFalse(res_del["success"])

        # run_command
        res_cmd = self.hands.run_command("dir", confirmed=False)
        self.assertFalse(res_cmd["success"])
        self.assertTrue(res_cmd.get("requires_permission"))

    def test_07_safety_shield_protects_core_files(self):
        """Verify Safety Shield blocks deletion of main.py and project root."""
        res = self.hands.delete_file("main.py", confirmed=True)
        self.assertFalse(res["success"])
        self.assertIn("Safety Shield", res["message"])

        res_root = self.hands.delete_file(os.getcwd(), confirmed=True)
        self.assertFalse(res_root["success"])
        self.assertIn("Safety Shield", res_root["message"])

    def test_08_recycle_bin_safety_net(self):
        """Verify deleting an allowed temporary file moves it to Windows Recycle Bin."""
        with tempfile.NamedTemporaryFile(prefix="recycle_test_", suffix=".txt", dir=os.getcwd(), delete=False) as f:
            f.write(b"Safe to delete into recycle bin")
            temp_path = f.name

        self.assertTrue(os.path.exists(temp_path))
        
        # Now execute delete with confirmed=True
        res = self.hands.delete_file(os.path.basename(temp_path), confirmed=True)
        self.assertTrue(res["success"])
        self.assertIn("Recycle Bin", res["message"])
        # Ensure file is removed from workspace
        self.assertFalse(os.path.exists(temp_path))

    def test_09_action_router(self):
        """Verify unified action router executes or blocks correctly."""
        # System vitals router
        res = self.hands.execute_action("system_vitals:")
        self.assertTrue(res["success"])

        # Timer parser
        res_timer = self.hands.execute_action("timer: 20 seconds")
        self.assertTrue(res_timer["success"])
        self.hands.cancel_timer()

        # Command blocked without confirmation
        res_cmd = self.hands.execute_action("command: dir", confirmed=False)
        self.assertTrue(res_cmd.get("requires_permission"))

        # Unknown action
        res_unknown = self.hands.execute_action("unsupported_action: foo")
        self.assertFalse(res_unknown["success"])

    def test_10_app_lookup_table(self):
        """Verify standard application lookups exist in APP_LOOKUP."""
        for app in ["notepad", "explorer", "calc", "calculator", "chrome", "edge", "whatsapp"]:
            self.assertIn(app, APP_LOOKUP)

    def test_11_desktop_maximize_action(self):
        """Verify desktop action parser recognizes maximize."""
        res = self.hands.desktop_action("maximize")
        self.assertTrue(res["success"])
        self.assertEqual(res["message"], "Maximized active window.")

    def test_12_gui_click_type_hotkey_routing(self):
        """Verify click, type, and hotkey actions route correctly."""
        # Normalized Click (100, 100 out of 1000 scale)
        res_norm = self.hands.execute_action("click: 100, 100")
        self.assertTrue(res_norm["success"])
        self.assertIn("Clicked at (153, 86)", res_norm["message"])

        # Raw Pixel Click
        res_raw = self.hands.execute_action("click: raw: 200, 200")
        self.assertTrue(res_raw["success"])
        self.assertIn("Clicked at (200, 200)", res_raw["message"])

        # Type text
        res_type = self.hands.execute_action("type: Hello TANVI")
        self.assertTrue(res_type["success"])
        self.assertEqual(res_type["message"], "Typed text.")

        # Hotkey
        res_hotkey = self.hands.execute_action("hotkey: ctrl+c")
        self.assertTrue(res_hotkey["success"])
        self.assertIn("Pressed hotkey ctrl+c", res_hotkey["message"])

    def test_13_mouse_scroll(self):
        """Verify mouse wheel scrolling action routes properly."""
        res_scroll_down = self.hands.execute_action("scroll: down, 3")
        self.assertTrue(res_scroll_down["success"])
        self.assertEqual(res_scroll_down["message"], "Scrolled down.")

        res_scroll_up = self.hands.execute_action("scroll: up, 2")
        self.assertTrue(res_scroll_up["success"])
        self.assertEqual(res_scroll_up["message"], "Scrolled up.")

    def test_14_messaging_safety_net(self):
        """Verify type_enter or send_message drafts text without pressing Enter when unconfirmed."""
        # Unconfirmed message draft
        res_draft = self.hands.execute_action("type_enter: Hey WhatsApp Bro", confirmed=False)
        self.assertFalse(res_draft["success"])
        self.assertTrue(res_draft["requires_permission"])
        self.assertEqual(res_draft["target"], "send_message")
        self.assertIn("drafted", res_draft["message"])

        # Even when confirmed past taint, type_enter MUST still draft first and require separate send confirmation
        res_sent = self.hands.execute_action("type_enter: Hey WhatsApp Bro", confirmed=True)
        self.assertFalse(res_sent["success"])
        self.assertTrue(res_sent["requires_permission"])
        self.assertEqual(res_sent["target"], "send_message")

    def test_15_whatsapp_draft_safety(self):
        """Verify whatsapp_draft verifies recipient via UIA, drafts without blind-clicking, and requires confirmation."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        orig_open = self.hands.open_application
        orig_uia = self.hands.uia
        orig_fg = self.hands._bring_window_to_foreground
        orig_win = self.hands.get_active_window

        self.hands.open_application = lambda app: {"success": True, "message": f"Opened {app}"}
        self.hands._bring_window_to_foreground = lambda title: 1234
        self.hands.get_active_window = lambda: {"success": True, "active_hwnd": 1234, "active_title": "WhatsApp", "active_process": "WhatsApp.exe"}
        mock_uia = MagicMock()
        mock_uia.is_available.return_value = True
        mock_uia.find_window_handle.return_value = 1234
        draft_box_el = SimpleNamespace(
            CurrentHasKeyboardFocus=True,
            GetCurrentPattern=lambda _pid: SimpleNamespace(CurrentValue="Hey, are you free?"),
        )
        mock_uia.find_first_control.return_value = {
            "name": "Type a message to Alex",
            "center": (900, 820),
            "element": draft_box_el,
        }
        self.hands.uia = mock_uia
        try:
            # Unconfirmed: drafts message and holds Enter behind permission gate
            res = self.hands.execute_action("whatsapp_draft: Alex | Hey, are you free?", confirmed=False)
            self.assertFalse(res["success"])
            self.assertTrue(res.get("requires_permission"))
            self.assertEqual(res["target"], "send_message")
            self.assertEqual(res["param"], "enter")
            self.assertIn("Alex", res["message"])
            self.assertIn("drafted", res["message"])

            # Send happens ONLY via confirm_whatsapp_send after explicit send confirmation
            res_conf = self.hands.confirm_whatsapp_send(
                expected_recipient="Alex",
                expected_draft="Hey, are you free?",
            )
            self.assertTrue(res_conf["success"])
            self.assertIn("Sent", res_conf["message"])
        finally:
            self.hands.open_application = orig_open
            self.hands.uia = orig_uia
            self.hands._bring_window_to_foreground = orig_fg
            self.hands.get_active_window = orig_win

    def test_16_whatsapp_open(self):
        """Verify whatsapp_open searches for contact and opens chat."""
        orig_open = self.hands.open_application
        orig_fg = self.hands._bring_window_to_foreground
        orig_win = self.hands.get_active_window
        self.hands.open_application = lambda app: {"success": True, "message": f"Opened {app}"}
        self.hands._bring_window_to_foreground = lambda name: 1234
        self.hands.get_active_window = lambda: {"active_hwnd": 1234, "active_title": "WhatsApp", "active_process": "WhatsApp.exe"}
        orig_inspect = self.hands._inspect_whatsapp_chat_box
        try:
            # Success is only reported when the open chat is verified to be the requested one
            self.hands._inspect_whatsapp_chat_box = lambda: (
                {"name": "Type a message to Jordan Smith", "center": (900, 900)}, "Jordan Smith", object(),
            )
            res = self.hands.execute_action("whatsapp_open: Jordan Smith")
            self.assertTrue(res["success"])
            self.assertTrue(res["verified"])
            self.assertIn("Jordan Smith", res["message"])

            # Unverifiable chat: honest failure instead of claiming the chat opened
            self.hands._inspect_whatsapp_chat_box = lambda: (None, "", None)
            res_unverified = self.hands.execute_action("whatsapp_open: Jordan Smith")
            self.assertFalse(res_unverified["success"])
            self.assertFalse(res_unverified["verified"])
        finally:
            self.hands._inspect_whatsapp_chat_box = orig_inspect
            self.hands.open_application = orig_open
            self.hands._bring_window_to_foreground = orig_fg
            self.hands.get_active_window = orig_win

    def test_17_grounded_click_reads_locate_element_result(self):
        """grounded_click must use LocalVisionEngine.locate_element's real result shape ('normalized')."""
        self.hands.local_vision = MagicMock(model_name="moondream")
        self.hands.local_vision.is_available.return_value = True
        # Exact shape LocalVisionEngine.locate_element returns on success (no screen_size given)
        self.hands.local_vision.locate_element.return_value = {
            "success": True, "found": True, "target": "search bar",
            "normalized": [320, 500], "pixel": None, "model": "moondream",
        }
        with patch("tanvi.perception.vision.ScreenVision.capture_screen", return_value=b"fake_jpeg"):
            res = self.hands.execute_action("grounded_click: search bar")
        self.assertTrue(res["success"], res.get("message"))
        self.assertEqual(res["grounded_coords"], [320, 500])
        self.assertEqual(res["target"], "search bar")

    def test_18_grounded_click_malformed_result_fails_cleanly(self):
        """A success result without coordinates must fail with a message, not raise."""
        self.hands.local_vision = MagicMock(model_name="moondream")
        self.hands.local_vision.is_available.return_value = True
        self.hands.local_vision.locate_element.return_value = {"success": True, "found": True}
        with patch("tanvi.perception.vision.ScreenVision.capture_screen", return_value=b"fake_jpeg"):
            res = self.hands.execute_action("grounded_click: search bar")
        self.assertFalse(res["success"])

if __name__ == "__main__":
    unittest.main()
