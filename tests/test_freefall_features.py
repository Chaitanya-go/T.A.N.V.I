"""
tests/test_freefall_features.py — Automated Tests for Freefall / Skydive / Wispr-Flow Features:
1. Double-Esc Hardware Panic Switch (PanicMonitor)
2. Code-Enforced SafetyJudge & Dry-Run Mode
3. Floating Pill HUD & Target Highlight Overlay (TanviHUD headless + DesktopController wiring)
4. Orchestrator Closed-Loop Integration (Dry-Run runtime command, SafetyJudge permission gate, Panic abort)
"""

import inspect
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import yaml
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.actions import DesktopController
from tanvi.voice.hotkey import PanicMonitor
from tanvi.ui.hud import TanviHUD
from tanvi.safety.judge import SafetyJudge


def _make_orchestrator_with_freefall(dry_run: bool = False):
    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    orch.hud = TanviHUD(enabled=True, headless=True)
    orch.safety_judge = SafetyJudge(dry_run=dry_run)
    orch.panic_monitor = PanicMonitor()
    from tanvi.agent.approvals import ApprovalStore
    orch.approvals = ApprovalStore()
    orch.tts = MagicMock()
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = []
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.vision.capture_screen.return_value = b"FAKE_PNG_BYTES"
    orch.web_searcher = MagicMock()
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Done."}
    orch.llm = MagicMock()
    orch.llm.history = [{"role": "system", "content": "System prompt"}]
    orch.llm.system_instruction = "Base system prompt"
    orch.panic_monitor.on_panic = orch._on_panic
    return orch


class TestPanicMonitor(unittest.TestCase):
    def test_single_tap_and_hold_do_not_trigger(self):
        state = {"down": False}
        fired = []
        pm = PanicMonitor(
            on_panic=lambda: fired.append(True),
            double_tap_window=0.45,
            key_state_fn=lambda: state["down"],
        )

        with patch.object(PanicMonitor, "release_stuck_modifiers"):
            state["down"] = True
            self.assertFalse(pm.poll_once(now=1.0))
            # Holding key down continuously must NOT count as a second tap
            self.assertFalse(pm.poll_once(now=1.05))
            self.assertFalse(pm.poll_once(now=1.10))
            state["down"] = False
            self.assertFalse(pm.poll_once(now=1.15))

        self.assertFalse(pm.abort_event.is_set())
        self.assertEqual(fired, [])

    def test_slow_second_tap_does_not_trigger(self):
        state = {"down": False}
        pm = PanicMonitor(double_tap_window=0.45, key_state_fn=lambda: state["down"])

        with patch.object(PanicMonitor, "release_stuck_modifiers"):
            state["down"] = True
            self.assertFalse(pm.poll_once(now=10.0))
            state["down"] = False
            pm.poll_once(now=10.05)

            state["down"] = True
            self.assertFalse(pm.poll_once(now=10.80))  # 0.80s > 0.45s

        self.assertFalse(pm.abort_event.is_set())

    def test_rapid_double_esc_triggers_panic_and_clears(self):
        state = {"down": False}
        fired = []
        pm = PanicMonitor(
            on_panic=lambda: fired.append("PANIC"),
            double_tap_window=0.45,
            key_state_fn=lambda: state["down"],
        )

        with patch.object(PanicMonitor, "release_stuck_modifiers") as mock_release:
            state["down"] = True
            self.assertFalse(pm.poll_once(now=5.0))
            state["down"] = False
            pm.poll_once(now=5.10)

            state["down"] = True
            self.assertTrue(pm.poll_once(now=5.25))  # 0.25s <= 0.45s

        mock_release.assert_called_once()
        self.assertTrue(pm.abort_event.is_set())
        self.assertEqual(fired, ["PANIC"])

        pm.clear()
        self.assertFalse(pm.abort_event.is_set())


class TestSafetyJudge(unittest.TestCase):
    def test_readonly_observations_always_low_risk_even_in_dry_run(self):
        judge = SafetyJudge(dry_run=True)
        from tanvi.safety.verdict import Decision
        for act in ("list_files: ~/Downloads", "system_vitals", "uia_list: Notepad", "get_active_window"):
            verdict = judge.evaluate(act)
            self.assertEqual(verdict.risk, "low", msg=f"Failed for {act}")
            self.assertIsNot(verdict.decision, Decision.NEEDS_APPROVAL)
            self.assertFalse(verdict.dry_run_block)

    def test_high_risk_ui_click_intercepted(self):
        from tanvi.safety.verdict import Decision
        judge = SafetyJudge(dry_run=False)
        verdict = judge.evaluate("uia_click: Checkout | Buy Now")
        self.assertEqual(verdict.risk, "high")
        self.assertIs(verdict.decision, Decision.NEEDS_APPROVAL)
        self.assertFalse(verdict.dry_run_block)

        verdict_confirmed = judge.evaluate("uia_click: Checkout | Buy Now", confirmed=True)
        self.assertIsNot(verdict_confirmed.decision, Decision.NEEDS_APPROVAL)

    def test_dry_run_blocks_mutating_actions(self):
        judge = SafetyJudge(dry_run=True)
        verdict = judge.evaluate("click: 500, 300")
        self.assertTrue(verdict.dry_run_block)
        self.assertIn("Dry-Run", verdict.reason)


class TestTanviHUDAndHighlight(unittest.TestCase):
    def test_headless_hud_state_and_highlights(self):
        hud = TanviHUD(enabled=True, headless=True)
        hud.start()
        hud.set_state("listening", "This is a very long subtitle detail string that should truncate cleanly")
        self.assertEqual(hud.current_state, "listening")
        self.assertTrue(hud.current_detail.endswith("..."))
        self.assertLessEqual(len(hud.current_detail), 34)

        hud.set_state("unknown_state", "Ignored")
        self.assertEqual(hud.current_state, "ready")

        hud.show_target_highlight(640, 360, label="Test Target")
        self.assertEqual(len(hud.highlight_history), 1)
        self.assertEqual(hud.highlight_history[0]["x"], 640)
        self.assertEqual(hud.highlight_history[0]["y"], 360)
        self.assertEqual(hud.highlight_history[0]["label"], "Test Target")
        hud.stop()

    def test_desktop_controller_click_emits_hud_highlight(self):
        hud = TanviHUD(enabled=True, headless=True)
        ctrl = DesktopController.__new__(DesktopController)
        ctrl.hud = hud
        ctrl.multitasking_shield = False
        ctrl.uia = None
        ctrl._user32 = MagicMock()
        ctrl._user32.GetSystemMetrics.side_effect = [1920, 1080]
        _cur = [0, 0]

        def _set_pos(cx, cy):
            _cur[0], _cur[1] = cx, cy
            return True

        def _get_pos(ptr):
            ptr._obj.x, ptr._obj.y = _cur[0], _cur[1]
            return True

        ctrl._user32.SetCursorPos.side_effect = _set_pos
        ctrl._user32.GetCursorPos.side_effect = _get_pos

        res = ctrl.click_screen("raw: 420, 280")

        self.assertTrue(res["success"])
        self.assertEqual(len(hud.highlight_history), 1)
        self.assertEqual(hud.highlight_history[0]["x"], 420)
        self.assertEqual(hud.highlight_history[0]["y"], 280)


class TestOrchestratorFreefallIntegration(unittest.TestCase):
    def test_orchestrator_init_accepts_headless_hud_and_example_config_valid(self):
        sig = inspect.signature(TanviOrchestrator.__init__)
        self.assertIn("headless_hud", sig.parameters)
        self.assertFalse(sig.parameters["headless_hud"].default)

        example_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "config", "settings.example.yaml")
        )
        with open(example_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertTrue(cfg.get("hud_enabled"))
        self.assertIn("dry_run", cfg)

    def test_high_risk_ui_click_triggers_permission_gate_and_hud(self):
        orch = _make_orchestrator_with_freefall(dry_run=False)
        orch.vision.is_visual_request.return_value = True
        orch.llm.chat_stream.return_value = iter(["<ACTION>uia_click: Amazon | Pay Now</ACTION>Proceeding."])

        out = orch.process_text_turn("Click Pay Now")
        self.assertIsNotNone(orch.approvals.peek())
        self.assertEqual(orch.hud.current_state, "permission")
        self.assertIn("pay now", out["speech"].lower())
        orch.hands.execute_action.assert_not_called()

    def test_dry_run_runtime_toggle_and_preview_highlight(self):
        orch = _make_orchestrator_with_freefall(dry_run=False)

        res_on = orch.process_text_turn("Enable dry run")
        self.assertTrue(orch.safety_judge.dry_run)
        self.assertEqual(orch.hud.current_state, "dry_run")
        self.assertIn("enabled", res_on["speech"].lower())

        orch.vision.is_visual_request.return_value = True
        orch.llm.chat_stream.return_value = iter(["<ACTION>click: 320, 240</ACTION>Clicking now."])
        res_preview = orch.process_text_turn("Click the button at 320, 240")

        orch.hands.execute_action.assert_not_called()
        self.assertIn("dry-run preview", res_preview["speech"].lower())
        self.assertEqual(len(orch.hud.highlight_history), 1)
        self.assertEqual(orch.hud.highlight_history[0]["x"], 320)
        self.assertEqual(orch.hud.highlight_history[0]["y"], 240)

        res_off = orch.process_text_turn("Disable dry run")
        self.assertFalse(orch.safety_judge.dry_run)
        self.assertIn("disabled", res_off["speech"].lower())

    def test_panic_abort_halts_mid_stream(self):
        orch = _make_orchestrator_with_freefall(dry_run=False)

        def streaming_with_panic(*args, **kwargs):
            yield "Starting "
            with patch.object(PanicMonitor, "release_stuck_modifiers"):
                orch.panic_monitor.trigger_panic()
            yield "<ACTION>open_app: Notepad</ACTION>"

        orch.llm.chat_stream.side_effect = streaming_with_panic
        out = orch.process_text_turn("Open Notepad")

        self.assertEqual(out["status"], "aborted")
        self.assertEqual(orch.hud.current_state, "aborted")
        orch.tts.interrupt.assert_called()
        orch.hands.execute_action.assert_not_called()


if __name__ == "__main__":
    unittest.main()
