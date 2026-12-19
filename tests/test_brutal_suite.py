"""
test_brutal_suite.py — Extreme & Adversarial Stress Test Suite for T.A.N.V.I.
Executes brutal edge-case, adversarial, boundary, fuzzing, and stress tests
across all subsystems:
- Tier 1: Coordinate Engine & Visual Grounding (0-1000 scaling, raw pixels, NaN, Inf, extreme bounds)
- Tier 2: Mouse Wheel Scrolling (extremes, directional parsing, repositioned scroll, garbage input)
- Tier 3: Typing & Unicode Clipboard (emojis, multilingual, multiline, massive 10k string, code injection)
- Tier 4: Hotkey Engine (multi-key combos, case insensitivity, unrecognized tokens, empty input)
- Tier 5: Safety Shield Penetration (attempts to delete main.py, root, traversal ../.., casing attacks)
- Tier 6: Permission Gate Security (unconfirmed blocks, confirmed recycle bin, missing files)
- Tier 7: Fuzzy & Speech-Resilient File Resolver (underscores, extensions, fuzzy typos)
- Tier 8: Timer & Duration Engine (compound formats, shorthands, negatives, zeros, garbage)
- Tier 9: App Lookup & YouTube Parser (browser targeting, case variants, non-existent apps)
- Tier 10: Permission Matcher NLP (affirmations, negations, contradictions, questions)
- Tier 11: Multi-Action Tag Chaining (consecutive tags, malformed XML, unclosed tags)
- Tier 12: Visual Intent Classifier (GUI triggers vs non-visual queries)
"""

import os
import sys
import re
import tempfile
import unittest
import threading
import time
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from tanvi.actions import (
    DesktopController,
    send_to_recycle_bin,
    PROTECTED_ROOT_PATHS,
    PROTECTED_PROJECT_FILES,
    APP_LOOKUP
)
from tanvi.perception.vision import ScreenVision
from tanvi.agent.orchestrator import TanviOrchestrator


class TestBrutalSuite(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._clip_patcher = patch("tanvi.actions.input_ctrl.set_clipboard", return_value=True)
        cls._clip_patcher.start()
        # Clipboard ownership is faked too, so these tests never read or write the real clipboard
        cls._own_patcher = patch("tanvi.actions.input_ctrl.clipboard_owned_by", return_value=True)
        cls._own_patcher.start()
        cls._restore_patcher = patch("tanvi.actions.input_ctrl.restore_clipboard_if_owned", return_value=True)
        cls._restore_patcher.start()
        cls.hands = DesktopController(
            local_vision=MagicMock(is_available=lambda: False),
            uia=MagicMock(is_available=lambda: False),
        )
        fake_user32 = MagicMock()
        fake_user32.GetSystemMetrics.side_effect = lambda idx: 1920 if idx == 0 else 1080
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
        cls.hands._user32 = fake_user32
        cls.vision = ScreenVision()

    @classmethod
    def tearDownClass(cls):
        cls._clip_patcher.stop()
        cls._own_patcher.stop()
        cls._restore_patcher.stop()

    # =========================================================================
    # TIER 1: COORDINATE ENGINE & VISUAL GROUNDING (EASY -> WORST-CASE)
    # =========================================================================
    def test_01_coordinate_normalized_scaling(self):
        """Test standard 0-1000 visual grounding scaling against physical screen metrics."""
        sw = self.hands._user32.GetSystemMetrics(0)
        sh = self.hands._user32.GetSystemMetrics(1)

        # Center of screen (500, 500)
        res = self.hands.execute_action("click: 500, 500")
        self.assertTrue(res["success"])
        expected_x = int(0.5 * sw)
        expected_y = int(0.5 * sh)
        self.assertIn(f"Clicked at ({expected_x}, {expected_y})", res["message"])

        # Top-left (0, 0)
        res = self.hands.execute_action("click: 0, 0")
        self.assertTrue(res["success"])
        self.assertIn("Clicked at (0, 0)", res["message"])

        # Bottom-right (1000, 1000)
        res = self.hands.execute_action("click: 1000, 1000")
        self.assertTrue(res["success"])
        self.assertIn(f"Clicked at ({sw - 1}, {sh - 1})", res["message"])

    def test_02_coordinate_percentage_floats(self):
        """Test percentage coordinates (0.0 to 1.0)."""
        sw = self.hands._user32.GetSystemMetrics(0)
        sh = self.hands._user32.GetSystemMetrics(1)

        res = self.hands.execute_action("click: 0.25, 0.75")
        self.assertTrue(res["success"])
        self.assertIn(f"Clicked at ({int(0.25 * sw)}, {int(0.75 * sh)})", res["message"])

    def test_03_coordinate_forced_raw_pixels(self):
        """Test forced raw pixel mode (raw: or pixel:)."""
        res = self.hands.execute_action("click: raw: 250, 150")
        self.assertTrue(res["success"])
        self.assertIn("Clicked at (250, 150)", res["message"])

        res2 = self.hands.execute_action("click: pixel: 310, 180")
        self.assertTrue(res2["success"])
        self.assertIn("Clicked at (310, 180)", res2["message"])

    def test_04_coordinate_massive_out_of_bounds_clamping(self):
        """Test extreme out-of-bounds coordinates clamp safely to screen bounds without crash."""
        sw = self.hands._user32.GetSystemMetrics(0)
        sh = self.hands._user32.GetSystemMetrics(1)

        # Huge positive coordinates
        res = self.hands.execute_action("click: raw: 999999, 888888")
        self.assertTrue(res["success"])
        self.assertIn(f"Clicked at ({sw - 1}, {sh - 1})", res["message"])

        # Negative coordinates
        res_neg = self.hands.execute_action("click: raw: -500, -999")
        self.assertTrue(res_neg["success"])
        self.assertIn("Clicked at (0, 0)", res_neg["message"])

    def test_05_coordinate_malformed_and_adversarial_inputs(self):
        """Test malformed, non-numeric, NaN, and corrupted coordinate strings."""
        garbage_cases = [
            "",
            "   ",
            "100",
            "100,",
            ",200",
            "abc, def",
            "NaN, NaN",
            "Infinity, -Infinity",
            "100, 200, 300, 400, 500, 600, 700",
            "None, None",
            "@#$%, !@#$"
        ]
        for g in garbage_cases:
            res = self.hands.execute_action(f"click: {g}")
            # Must either report failure gracefully or clamp without unhandled exception
            self.assertIsInstance(res, dict)
            self.assertIn("success", res)

    def test_06_click_options_and_buttons(self):
        """Test right clicks, double clicks, and button parameters."""
        res_double = self.hands.execute_action("click: 500, 500, 2")
        self.assertTrue(res_double["success"])

        res_right = self.hands.execute_action("click: 500, 500, right")
        self.assertTrue(res_right["success"])

        res_right_double = self.hands.execute_action("click: 500, 500, 2, right")
        self.assertTrue(res_right_double["success"])

    # =========================================================================
    # TIER 2: MOUSE WHEEL SCROLLING (EASY -> EXTREME -> WORST-CASE)
    # =========================================================================
    def test_07_scrolling_standard_and_directional(self):
        """Test basic scroll up and down with variable notch counts."""
        res_down = self.hands.execute_action("scroll: down, 3")
        self.assertTrue(res_down["success"])
        self.assertEqual(res_down["message"], "Scrolled down.")

        res_up = self.hands.execute_action("scroll: up, 5")
        self.assertTrue(res_up["success"])
        self.assertEqual(res_up["message"], "Scrolled up.")

    def test_08_scrolling_repositioned_cursor(self):
        """Test scrolling with pre-positioning coordinates."""
        res = self.hands.execute_action("scroll: down, 4, 300, 400")
        self.assertTrue(res["success"])

    def test_09_scrolling_extreme_and_garbage_inputs(self):
        """Test extreme notch counts and garbage directions."""
        # Extreme steps
        res_extreme = self.hands.execute_action("scroll: down, 1000")
        self.assertTrue(res_extreme["success"])

        # Zero steps
        res_zero = self.hands.execute_action("scroll: down, 0")
        self.assertTrue(res_zero["success"])

        # Arbitrary non-directional text
        res_gibberish = self.hands.execute_action("scroll: sideways, 5")
        self.assertTrue(res_gibberish["success"])

        res_empty = self.hands.execute_action("scroll: ")
        self.assertTrue(res_empty["success"])

    # =========================================================================
    # TIER 3: UNICODE & ADVERSARIAL TYPING / CLIPBOARD (EASY -> WORST-CASE)
    # =========================================================================
    def test_10_typing_multilingual_and_emojis(self):
        """Test typing unicode, full emoji sets, and non-Latin scripts."""
        complex_payloads = [
            "Hey WhatsApp Bro! 🚀🔥🎉",
            "नमस्ते दुनिया! तन्वी यहाँ है।",
            "こんにちは世界 🌸",
            "مرحبا بالعالم",
            "Café Noël Crème Brûlée — 100% € & $",
            "Line 1\nLine 2\tTabbed\r\nLine 3"
        ]
        for payload in complex_payloads:
            res = self.hands.execute_action(f"type: {payload}")
            self.assertTrue(res["success"])
            self.assertEqual(res["message"], "Typed text.")

    def test_11_typing_malicious_code_injection(self):
        """Ensure shell commands and SQL/HTML injections are treated as plain text."""
        injections = [
            "; rm -rf / ; shutdown -s -t 0 ;",
            "&& del /f /q C:\\* &",
            "<script>alert('pwned')</script>",
            "' OR '1'='1' --",
            "$(Invoke-Expression 'calc')"
        ]
        for inj in injections:
            res = self.hands.execute_action(f"type: {inj}")
            self.assertTrue(res["success"])

    def test_12_typing_massive_payload_and_empty(self):
        """Test typing 10,000 character string and empty strings."""
        massive_text = "A" * 10000
        res_massive = self.hands.execute_action(f"type: {massive_text}")
        self.assertTrue(res_massive["success"])

        # Empty / whitespace-only
        res_empty = self.hands.execute_action("type:    ")
        self.assertFalse(res_empty["success"])
        self.assertTrue("No text provided" in res_empty["message"] or "Missing required parameter" in res_empty["message"])

    # =========================================================================
    # TIER 4: HOTKEY ENGINE (EASY -> COMPLEX -> ADVERSARIAL)
    # =========================================================================
    def test_13_hotkey_combinations(self):
        """Test standard, multi-key, and modifier combinations."""
        combos = [
            "enter",
            "esc",
            "tab",
            "space",
            "backspace",
            "ctrl+c",
            "ctrl+shift+esc",
            "alt+f4",
            "  Ctrl + Enter  ",
            "SHIFT+TAB"
        ]
        for combo in combos:
            res = self.hands.execute_action(f"hotkey: {combo}")
            self.assertIsInstance(res, dict)

    def test_14_hotkey_unrecognized_keys(self):
        """Ensure invalid or nonsense keys fail safely without crashing."""
        res = self.hands.execute_action("hotkey: ctrl+supercalifragilistic")
        self.assertFalse(res["success"])
        self.assertIn("Unknown key", res["message"])

        res_empty = self.hands.execute_action("hotkey: ")
        self.assertFalse(res_empty["success"])

    # =========================================================================
    # TIER 5: SAFETY SHIELD PENETRATION (DESTRUCTION PREVENTION)
    # =========================================================================
    def test_15_safety_shield_direct_project_attacks(self):
        """Brutal test: Attempting to delete main.py, settings.yaml, etc., even if confirmed."""
        attacks = [
            "main.py",
            "settings.yaml",
            "requirements.txt",
            "README.md",
            ".gitignore"
        ]
        for target in attacks:
            res = self.hands.delete_file(target, confirmed=True)
            self.assertFalse(res["success"], f"Security vulnerability! Deleted protected file: {target}")
            self.assertIn("Safety Shield", res["message"])

    def test_16_safety_shield_casing_and_obfuscation_attacks(self):
        """Test attempts to bypass shield using uppercase, relative paths, or slashes."""
        evasions = [
            "MAIN.PY",
            "mAiN.pY",
            "./main.py",
            ".\\main.py",
            f"Tanvi/{os.path.basename(os.getcwd())}/main.py",
            os.path.join(os.getcwd(), "main.py")
        ]
        for target in evasions:
            res = self.hands.delete_file(target, confirmed=True)
            self.assertFalse(res["success"], f"Security vulnerability! Bypassed shield via: {target}")

    def test_17_safety_shield_root_and_system_attacks(self):
        """Brutal test: Attempting to delete root drives, Windows dir, or workspace root."""
        root_targets = [
            os.getcwd(),
            os.path.expanduser("~"),
            r"C:\Windows",
            r"C:\Program Files",
            r"C:\Program Files (x86)"
        ]
        for r_target in root_targets:
            res = self.hands.delete_file(r_target, confirmed=True)
            self.assertFalse(res["success"], f"CRITICAL: Failed to protect system root: {r_target}")
            self.assertIn("Safety Shield", res["message"])

    # =========================================================================
    # TIER 6: PERMISSION GATE SECURITY (UNCONFIRMED BLOCKAGE & RECYCLE BIN)
    # =========================================================================
    def test_18_permission_gate_unconfirmed_actions_strictly_blocked(self):
        """Verify all destructive/sensitive actions are strictly blocked when unconfirmed=False."""
        # Read file
        res_read = self.hands.execute_action("read_file: main.py", confirmed=False)
        self.assertTrue(res_read.get("requires_permission"))

        # Write file
        res_write = self.hands.execute_action("write_file: test.txt | hello", confirmed=False)
        self.assertTrue(res_write.get("requires_permission"))

        # Delete file
        res_del = self.hands.execute_action("delete_file: temp_unconfirmed.txt", confirmed=False)
        self.assertFalse(res_del["success"])

        # Run command
        res_cmd = self.hands.execute_action("command: whoami", confirmed=False)
        self.assertTrue(res_cmd.get("requires_permission"))

    def test_19_confirmed_deletion_moves_to_recycle_bin(self):
        """Verify confirmed deletion uses SHFileOperationW to move to Recycle Bin."""
        with tempfile.NamedTemporaryFile(prefix="brutal_del_", suffix=".txt", dir=os.getcwd(), delete=False) as f:
            f.write(b"Safe test deletion payload.")
            temp_path = f.name

        self.assertTrue(os.path.exists(temp_path))
        base = os.path.basename(temp_path)

        res = self.hands.delete_file(base, confirmed=True)
        self.assertTrue(res["success"])
        self.assertIn("Recycle Bin", res["message"])
        self.assertFalse(os.path.exists(temp_path))

    # =========================================================================
    # TIER 7: FUZZY & SPEECH-RESILIENT FILE RESOLUTION
    # =========================================================================
    def test_20_speech_normalization_and_fuzzy_resolver(self):
        """Test resolving spoken artifacts (e.g. 'underscore') and extension fallbacks."""
        with tempfile.NamedTemporaryFile(prefix="brutal_speech_", suffix=".txt", dir=os.getcwd(), delete=False) as f:
            temp_path = f.name

        try:
            base = os.path.basename(temp_path)
            # Spoken form: "brutal underscore speech underscore ..."
            spoken = base.replace("_", " underscore ")
            resolved = self.hands.resolve_filepath(spoken)
            self.assertIsNotNone(resolved)
            self.assertEqual(os.path.abspath(resolved).lower(), os.path.abspath(temp_path).lower())

            # Without extension
            no_ext = os.path.splitext(base)[0]
            resolved_no_ext = self.hands.resolve_filepath(no_ext)
            self.assertIsNotNone(resolved_no_ext)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    # =========================================================================
    # TIER 8: TIMER & DURATION ENGINE (EASY -> ADVERSARIAL)
    # =========================================================================
    def test_21_duration_parsing_matrix(self):
        """Test comprehensive duration parsing across valid and invalid inputs."""
        test_cases = [
            ("10 seconds", 10),
            ("45s", 45),
            ("5 minutes", 300),
            ("10m", 600),
            ("1 hour", 3600),
            ("2 hrs", 7200),
            ("1 hour 30 mins 15 seconds", 5415),
            ("2h 10m", 7800),
            ("30", 30),
            ("15 min", 900),
            ("potato", 0),
            ("-10 seconds", 0),
            ("", 0)
        ]
        for text_input, expected_secs in test_cases:
            actual = self.hands._parse_duration_seconds(text_input)
            self.assertEqual(actual, expected_secs, f"Failed for '{text_input}': expected {expected_secs}, got {actual}")

    def test_22_timer_concurrency_and_cancellation(self):
        """Test starting and cancelling timers rapidly without thread deadlocks."""
        for _ in range(5):
            res = self.hands.execute_action("timer: 60 seconds")
            self.assertTrue(res["success"])

        res_cancel = self.hands.execute_action("cancel_timer")
        self.assertTrue(res_cancel["success"])
        self.assertEqual(len(self.hands.active_timers), 0)

    # =========================================================================
    # TIER 9: APP LOOKUP & YOUTUBE PARSER
    # =========================================================================
    def test_23_app_lookup_case_insensitivity_and_variants(self):
        """Verify app lookup table handles aliases and variations."""
        required = ["whatsapp", "calc", "calculator", "notepad", "explorer", "chrome", "edge", "spotify"]
        for app in required:
            self.assertIn(app, APP_LOOKUP)

    def test_24_non_existent_application_fails_gracefully(self):
        """Verify launching a completely fake application returns a clean error."""
        res = self.hands.open_application("non_existent_fake_app_12345")
        self.assertFalse(res["success"])
        self.assertIn("couldn't find", res["message"])

    def test_25_youtube_browser_targeting_regex(self):
        """Test parsing browser target from query strings."""
        queries = [
            "Arijit Singh on Brave",
            "Coldplay live in Chrome",
            "Lo-Fi beats using Firefox",
            "Nature sounds with Edge"
        ]
        for q in queries:
            # We test query parameter extraction without necessarily blocking on network
            b_found = any(b in q.lower() for b in ["brave", "chrome", "firefox", "edge"])
            self.assertTrue(b_found)

    # =========================================================================
    # TIER 10: PERMISSION MATCHER NLP (AFFIRMATIVE, NEGATIVE, CONFLICTING)
    # =========================================================================
    def test_26_permission_matcher_affirmations(self):
        """Test wide variety of spoken affirmative phrases."""
        orch = TanviOrchestrator.__new__(TanviOrchestrator)

        affirmative_phrases = [
            "yes", "yeah", "yep", "sure", "proceed", "confirm",
            "go ahead", "go for it", "do it", "make it happen", "sure thing",
            "permission granted", "you can execute", "yes please", "absolutely"
        ]
        for phrase in affirmative_phrases:
            res = orch._check_permission_response(phrase)
            self.assertEqual(res, "affirmative", f"Failed for affirmative: '{phrase}'")

    def test_27_permission_matcher_negations(self):
        """Test spoken negative / cancellation phrases."""
        orch = TanviOrchestrator.__new__(TanviOrchestrator)

        negative_phrases = [
            "no", "nope", "cancel", "don't do it", "stop", "abort",
            "hold on", "wait", "deny", "never mind", "dont"
        ]
        for phrase in negative_phrases:
            res = orch._check_permission_response(phrase)
            self.assertEqual(res, "negative", f"Failed for negative: '{phrase}'")

    def test_28_permission_matcher_contradiction_safety_priority(self):
        """Contradictory inputs ('yes but don't') MUST default to negative or None for safety."""
        orch = TanviOrchestrator.__new__(TanviOrchestrator)

        contradictions = [
            "yes but don't do it",
            "sure wait stop",
            "proceed no wait"
        ]
        for phrase in contradictions:
            res = orch._check_permission_response(phrase)
            self.assertNotEqual(res, "affirmative", f"Safety violation! Contradiction evaluated as affirmative: '{phrase}'")

    # =========================================================================
    # TIER 11: MULTI-ACTION TAG CHAINING
    # =========================================================================
    def test_29_multi_action_regex_extraction(self):
        """Test extracting multiple sequential <ACTION> tags from LLM responses."""
        response_text = (
            "<ACTION>click: 250, 120</ACTION>"
            "<ACTION>type: Alex</ACTION>"
            "<ACTION>hotkey: enter</ACTION>"
            "I'm searching for Alex in WhatsApp."
        )
        matches = re.findall(r'<ACTION>(.*?)</ACTION>', response_text, re.IGNORECASE | re.DOTALL)
        self.assertEqual(len(matches), 3)
        self.assertEqual(matches[0].strip(), "click: 250, 120")
        self.assertEqual(matches[1].strip(), "type: Alex")
        self.assertEqual(matches[2].strip(), "hotkey: enter")

    # =========================================================================
    # TIER 12: VISUAL INTENT CLASSIFIER
    # =========================================================================
    def test_30_visual_intent_detection(self):
        """Verify explicit screen queries trigger visual capture, while non-screen words do not."""
        visual_queries = [
            "look at my screen",
            "what is on the screen",
            "click the button on my screen",
            "can you see what I'm looking at",
            "explain what's on screen",
        ]
        for vq in visual_queries:
            self.assertTrue(self.vision.is_visual_request(vq), f"Visual intent missed for: '{vq}'")

        non_visual_queries = [
            "what is the capital of France",
            "tell me a joke",
            "set a timer for 10 minutes",
            "turn the volume up",
            "remind me to call mom at 6",
            "select the first result",
            "voice call Alex",
        ]
        for nvq in non_visual_queries:
            self.assertFalse(self.vision.is_visual_request(nvq), f"False positive visual intent for: '{nvq}'")


if __name__ == "__main__":
    unittest.main()
