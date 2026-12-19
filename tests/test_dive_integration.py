"""
Tests for TANVI Dive Makeup integration patterns:
1. Foreground-aware ActionGate classification (terminal, messaging, sensitive apps, external paste, window closure)
2. Hardened UIA target resolution (ambiguity rejection, parent qualification, disabled/sensitive filtering)
3. Action-specific post-execution verification (files, docs, UIA state, process/window state)
4. Multi-resolution, DPI-scaling, and multi-display coordinate transformations
"""

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tanvi.actions import DesktopController
from tanvi.actions.input_ctrl import get_display_bounds, get_dpi_scale, transform_screen_coords
from tanvi.perception.uia import CONTROL_TYPE_NAMES, WindowsUIAutomation
from tanvi.safety.gate import ActionGate
from tanvi.safety.verdict import Decision, TurnContext


# ---------------------------------------------------------------------------
# 1. Foreground-Aware ActionGate Risk Classification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("action,title,process,expected_rule", [
    ("type: rm -rf ./build", "Windows PowerShell", "powershell.exe", "foreground.terminal_input"),
    ("uia_type: PowerShell | Command | dir", "Administrator: Command Prompt", "cmd.exe", "foreground.terminal_input"),
    ("hotkey: ctrl+v", "Windows Terminal", "WindowsTerminal.exe", "foreground.terminal_input"),
    ("hotkey: ctrl+c", "bash — MINGW64", "mintty.exe", "foreground.terminal_input"),
    ("hotkey: enter", "Slack | #general", "slack.exe", "foreground.messaging_shortcut"),
    ("hotkey: ctrl+enter", "Discord", "Discord.exe", "foreground.messaging_shortcut"),
    ("hotkey: ctrl+v", "WhatsApp", "WhatsApp.exe", "foreground.messaging_shortcut"),
    ("click: 400, 400", "1Password", "1Password.exe", "foreground.sensitive_app"),
    ("type: secret-master", "Bitwarden", "Bitwarden.exe", "foreground.sensitive_app"),
    ("uia_click: Task Manager | End task", "Task Manager", "Taskmgr.exe", "foreground.sensitive_app"),
    ("close_app: notepad", "", "", "window.close"),
    ("close_app: window", "", "", "window.close"),
    ("hotkey: alt+f4", "Notepad", "notepad.exe", "window.close"),
    ("hotkey: ctrl+w", "Chrome", "chrome.exe", "window.close"),
    ("hotkey: ctrl+f4", "Excel", "excel.exe", "window.close"),
])
def test_foreground_aware_and_window_closure_gating(action, title, process, expected_rule):
    gate = ActionGate(dry_run=False)
    ctx = TurnContext(active_window_title=title, active_process=process)
    verdict = gate.check(action, ctx)
    assert verdict.decision is Decision.NEEDS_APPROVAL
    assert verdict.rule_id == expected_rule
    assert verdict.risk == "high"

    confirmed = gate.check(action, TurnContext(confirmed=True, active_window_title=title, active_process=process))
    assert confirmed.decision is Decision.ALLOW


@pytest.mark.parametrize("hotkey", ["ctrl+v", "shift+insert", "ctrl+shift+v"])
def test_external_tainted_paste_gated_and_benign_notepad_typing_still_allowed(hotkey):
    gate = ActionGate(dry_run=False)
    v_ext = gate.check(f"hotkey: {hotkey}", TurnContext(external_tainted=True, active_window_title="Notepad", active_process="notepad.exe"))
    assert v_ext.decision is Decision.NEEDS_APPROVAL
    assert v_ext.rule_id == "taint.external_paste"

    # Untainted ordinary Notepad input remains allowed
    v_ok = gate.check("type: grocery list", TurnContext(active_window_title="Untitled - Notepad", active_process="notepad.exe"))
    assert v_ok.decision is Decision.ALLOW


def test_action_gate_execute_probes_foreground_window_before_dispatch():
    gate = ActionGate(dry_run=False)
    hands = MagicMock()
    hands.uia = None
    hands.get_active_window.return_value = {
        "success": True,
        "active_title": "Windows PowerShell",
        "active_process": "powershell.exe",
    }
    from tanvi.actions.call import parse_action

    res = gate.execute(parse_action("type: whoami"), hands=hands)
    assert res["success"] is False
    assert res["requires_permission"] is True
    assert res["rule_id"] == "foreground.terminal_input"
    hands.execute_action.assert_not_called()


# ---------------------------------------------------------------------------
# 2. UIA Target Resolution: Ambiguity, Parent Qualification & Filtering
# ---------------------------------------------------------------------------

def _make_uia_with_controls(controls):
    uia = WindowsUIAutomation.__new__(WindowsUIAutomation)
    uia.uia = MagicMock()
    uia._is_ready = True
    uia._ref_cache = {}
    uia.is_available = lambda: True
    uia.list_controls = MagicMock(return_value=controls)
    return uia


def test_uia_rejects_ambiguous_matches_and_resolves_parent_qualified_target():
    controls = [
        {"ref": "@e1", "name": "Save", "type": "Button", "automation_id": "btnToolbarSave", "enabled": True, "is_password": False, "is_sensitive": False, "parent": "Toolbar", "ancestors": ["Toolbar", "Editor"], "rect": (10, 10, 60, 40), "center": (35, 25), "element": MagicMock()},
        {"ref": "@e2", "name": "Save", "type": "Button", "automation_id": "btnDialogSave", "enabled": True, "is_password": False, "is_sensitive": False, "parent": "Export Dialog", "ancestors": ["Export Dialog", "Editor"], "rect": (200, 300, 260, 330), "center": (230, 315), "element": MagicMock()},
    ]
    uia = _make_uia_with_controls(controls)

    # Ambiguous bare target must fail cleanly
    res_ambig = uia.click_control("Editor", "Save")
    assert res_ambig["success"] is False
    assert "ambiguous" in res_ambig["message"].lower()

    # Parent-qualified target resolves unambiguously
    res_ok = uia.click_control("Editor", "Export Dialog > Save")
    assert res_ok["success"] is True
    assert res_ok["control"] == "Save"
    controls[1]["element"].GetCurrentPattern.assert_called()
    controls[0]["element"].GetCurrentPattern.assert_not_called()


def test_uia_excludes_disabled_and_sensitive_controls():
    controls = [
        {"ref": "@e1", "name": "Submit", "type": "Button", "automation_id": "btnSubmit", "enabled": False, "is_password": False, "is_sensitive": False, "parent": "Form", "ancestors": ["Form"], "rect": (10, 10, 80, 40), "center": (45, 25), "element": MagicMock()},
        {"ref": "@e2", "name": "Account Secret", "type": "Edit", "automation_id": "pwdBox", "enabled": True, "is_password": True, "is_sensitive": True, "parent": "Login", "ancestors": ["Login"], "rect": (10, 60, 180, 90), "center": (95, 75), "element": MagicMock()},
    ]
    uia = _make_uia_with_controls(controls)

    res_dis = uia.click_control("Form", "Submit")
    assert res_dis["success"] is False
    assert "disabled" in res_dis["message"].lower()

    res_sens = uia.get_text("Login", "Account Secret")
    assert res_sens["success"] is False
    assert "sensitive" in res_sens["message"].lower()

    # Cached ref gating also blocks disabled and sensitive refs fail-closed in ActionGate
    uia.get_control_by_ref = lambda ref: controls[0] if ref == "@e1" else controls[1]
    gate = ActionGate(dry_run=False)
    v_dis = gate.check("uia_click: @e1", TurnContext(), uia=uia)
    assert v_dis.decision is Decision.DENY
    assert v_dis.rule_id == "uia.disabled_control"

    v_pw = gate.check("uia_type: @e2 | hunter2", TurnContext(), uia=uia)
    assert v_pw.decision is Decision.DENY
    assert v_pw.rule_id == "uia.sensitive_control"


# ---------------------------------------------------------------------------
# 3. Action-Specific Post-Execution Verification
# ---------------------------------------------------------------------------

def test_action_verification_for_files_docs_processes_and_uia(tmp_path):
    hands = DesktopController(uia=None)

    # write_file verifies file presence on disk
    out_file = tmp_path / "verified.txt"
    w_res = hands.write_file(f"{out_file} | hello world", confirmed=True)
    assert w_res["success"] is True and w_res["verified"] is True

    # delete_file fails closed if target remains present after recycle call
    with patch("tanvi.actions.files.send_to_recycle_bin", return_value=True):
        d_fail = hands.delete_file(str(out_file), confirmed=True)
        assert d_fail["success"] is False
        assert "still present" in d_fail["message"].lower()

    # create_word_report verifies existence and size
    doc_target = tmp_path / "verified_report.docx"
    with patch.object(hands, "open_file", return_value={"success": True}):
        doc_res = hands.create_word_report(f"{doc_target} | Title | Summary", confirmed=True)
        assert doc_res["success"] is True and doc_res["verified"] is True

    # open_application fails if launched process exits immediately non-zero
    bad_proc = MagicMock()
    bad_proc.poll.return_value = 1
    with patch("shutil.which", return_value="C:\\Fake\\app.exe"), patch("os.path.exists", return_value=True), patch("subprocess.Popen", return_value=bad_proc):
        o_res = hands.open_application("FakeApp")
        assert o_res["success"] is False
        assert "exited immediately" in o_res["message"].lower()

    # close_application fails if process remains alive after terminate()
    stubborn = MagicMock()
    stubborn.info = {"name": "notepad.exe"}
    with patch("psutil.process_iter", return_value=[stubborn]), patch("psutil.wait_procs", return_value=([], [stubborn])):
        c_res = hands.close_application("notepad")
        assert c_res["success"] is False
        assert "still running" in c_res["message"].lower()

    # UIA set_text verifies ValuePattern readback matches
    mock_val_pat = MagicMock()
    mock_val_pat.CurrentValue = "wrong text"
    mock_el = MagicMock()
    mock_el.CurrentIsEnabled = True
    mock_el.CurrentIsPassword = False
    mock_el.GetCurrentPattern.return_value.QueryInterface.return_value = mock_val_pat
    uia = _make_uia_with_controls([
        {"ref": "@e1", "name": "Search", "type": "Edit", "automation_id": "search", "enabled": True, "is_password": False, "is_sensitive": False, "parent": "Top", "ancestors": ["Top"], "rect": (0, 0, 100, 30), "center": (50, 15), "element": mock_el},
    ])
    set_fail = uia.set_text("App", "Search", "expected query")
    assert set_fail["success"] is False
    assert "verification failed" in set_fail["message"].lower()


# ---------------------------------------------------------------------------
# 4. Coordinate Transformation Tests (Resolutions, DPI Scaling, Multi-Display)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("res_w,res_h,raw_x,raw_y,exp_x,exp_y", [
    (1280, 720, 500, 500, 640, 360),
    (1920, 1080, 0.25, 0.75, 480, 810),
    (2560, 1440, 500, 250, 1280, 360),
    (3840, 2160, 1000, 1000, 3839, 2159),
    (3440, 1440, 500, 500, 1720, 720),
    (1080, 1920, 500, 500, 540, 960),
])
def test_coordinate_transforms_across_resolutions(res_w, res_h, raw_x, raw_y, exp_x, exp_y):
    x, y = transform_screen_coords(raw_x, raw_y, primary_size=(res_w, res_h))
    assert (x, y) == (exp_x, exp_y)


@pytest.mark.parametrize("src_dpi,dst_dpi,raw_x,raw_y,bounds,exp_x,exp_y", [
    # 150% screenshot physical coords -> 100% logical coords
    (1.5, 1.0, 1500, 750, (0, 0, 1920, 1080), 1000, 500),
    # 125% screenshot -> 100% logical
    (1.25, 1.0, 1250, 625, (0, 0, 1920, 1080), 1000, 500),
    # 100% logical -> 200% high-DPI 4K surface
    (1.0, 2.0, 960, 540, (0, 0, 3840, 2160), 1920, 1080),
])
def test_coordinate_transforms_across_dpi_scaling(src_dpi, dst_dpi, raw_x, raw_y, bounds, exp_x, exp_y):
    x, y = transform_screen_coords(
        raw_x,
        raw_y,
        is_raw=True,
        primary_size=(bounds[2], bounds[3]),
        virtual_bounds=bounds,
        dpi_scale=dst_dpi,
        source_dpi_scale=src_dpi,
    )
    assert (x, y) == (exp_x, exp_y)


def test_coordinate_transforms_across_multiple_displays():
    # Dual-monitor: left secondary (-1920..0, 1080) + primary (0..1920, 1080)
    virtual = (-1920, 0, 3840, 1080)
    assert transform_screen_coords(-960, 540, is_raw=True, primary_size=(1920, 1080), virtual_bounds=virtual) == (-960, 540)
    # Clamping beyond outer multi-monitor edge
    assert transform_screen_coords(-5000, 5000, is_raw=True, primary_size=(1920, 1080), virtual_bounds=virtual) == (-1920, 1079)
    # Extended display to the right (0..3840)
    right_virtual = (0, 0, 3840, 1080)
    assert transform_screen_coords(2500, 500, is_raw=True, primary_size=(1920, 1080), virtual_bounds=right_virtual) == (2500, 500)
    # Normalized targeting on secondary monitor rect
    assert transform_screen_coords(
        500, 500,
        primary_size=(1920, 1080),
        virtual_bounds=virtual,
        monitor_rect=(-1920, 0, 0, 1080),
    ) == (-960, 540)


def test_get_display_bounds_and_dpi_scale_handle_virtual_desktop_and_mocks():
    user32 = MagicMock()
    metrics = {0: 1920, 1: 1080, 76: -1920, 77: 0, 78: 3840, 79: 1080}
    user32.GetSystemMetrics.side_effect = lambda idx: metrics[idx]
    user32.GetDpiForSystem.return_value = 144  # 150%

    assert get_display_bounds(user32) == (1920, 1080, -1920, 0, 3840, 1080)
    assert get_dpi_scale(user32) == 1.5


# ---------------------------------------------------------------------------
# 5. Virtual TANVI Cursor & Action Overlay Tests
# ---------------------------------------------------------------------------

def test_tanvi_virtual_cursor_visualizes_clicks_uia_typing_scroll_and_redaction():
    from tanvi.ui.hud import TanviHUD

    hud = TanviHUD(enabled=True, headless=True)
    fake_uia = MagicMock()
    fake_uia.is_available.return_value = True
    fake_uia.click_control.return_value = {
        "success": True,
        "method": "invoke_pattern",
        "control": "Send",
        "center": (1200, 820),
    }
    fake_uia.set_text.return_value = {
        "success": True,
        "method": "value_pattern",
        "control": "Message Box",
        "center": (900, 820),
    }

    ctrl = DesktopController.__new__(DesktopController)
    ctrl.hud = hud
    ctrl.uia = fake_uia
    ctrl.multitasking_shield = False
    ctrl._user32 = MagicMock()
    ctrl._user32.GetSystemMetrics.side_effect = lambda idx: {0: 1920, 1: 1080, 76: -1920, 77: 0, 78: 3840, 79: 1080}[idx]
    ctrl._user32.GetForegroundWindow.return_value = 0
    _cur = [0, 0]
    ctrl._user32.SetCursorPos.side_effect = lambda cx, cy: (_cur.__setitem__(0, cx), _cur.__setitem__(1, cy), True)[-1]
    ctrl._user32.GetCursorPos.side_effect = lambda ptr: (setattr(ptr._obj, "x", _cur[0]), setattr(ptr._obj, "y", _cur[1]), True)[-1]
    ctrl.get_active_window = lambda: {"success": True, "active_title": "Notepad", "active_process": "notepad.exe"}

    # Background UIA click renders virtual cursor at control center
    res_uia = ctrl.uia_click("WhatsApp | Send")
    assert res_uia["success"] is True
    assert hud.cursor_position == (1200, 820)
    assert hud.highlight_history[-1]["kind"] == "uia_click"
    assert "UIA: Send" in hud.highlight_history[-1]["label"]

    # Background UIA type renders virtual cursor + typed snippet
    res_utype = ctrl.uia_type("WhatsApp | Message Box | Hey bro see you at 5")
    assert res_utype["success"] is True
    assert hud.cursor_position == (900, 820)
    assert hud.highlight_history[-1]["kind"] == "uia_type"
    assert "Typing: Hey bro see you" in hud.highlight_history[-1]["label"]

    # Keyboard type / scroll / hotkey emit visual cursor badges
    with patch("tanvi.actions.input_ctrl.set_clipboard", return_value=True), \
         patch("tanvi.actions.input_ctrl.clipboard_owned_by", return_value=True), \
         patch("tanvi.actions.input_ctrl.restore_clipboard_if_owned", return_value=True):
        res_type = ctrl.type_text("hello world")
        assert res_type["success"] is True
        assert hud.highlight_history[-1]["kind"] == "type"
        assert hud.highlight_history[-1]["label"] == "Typing: hello world"

        # Sensitive foreground window redacts typed text in overlay
        ctrl.get_active_window = lambda: {"success": True, "active_title": "1Password", "active_process": "1Password.exe"}
        res_sens = ctrl.type_text("super-secret-master-password")
        assert res_sens["success"] is True
        assert hud.highlight_history[-1]["label"] == "Typing: (redacted)"

    ctrl.get_active_window = lambda: {"success": True, "active_title": "Notepad", "active_process": "notepad.exe"}
    ctrl.scroll_screen("down, 3, -960, 540")
    assert hud.cursor_position == (-960, 540)
    assert hud.highlight_history[-1]["kind"] == "scroll"

    ctrl.press_hotkey("ctrl+c")
    assert hud.highlight_history[-1]["kind"] == "hotkey"
    assert hud.highlight_history[-1]["label"] == "Key: ctrl+c"


# ---------------------------------------------------------------------------
# 6. Strict Review Regression Coverage (Findings 1–15)
# ---------------------------------------------------------------------------

def test_approval_cancelled_when_foreground_window_switches():
    from tanvi.agent.orchestrator import TanviOrchestrator
    from tanvi.agent.approvals import ApprovalStore
    from tanvi.safety.judge import SafetyJudge

    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    orch.config = MagicMock()
    orch.permission_ttl_seconds = 45.0
    orch.native_tools_enabled = False
    orch.hud = None
    orch.tts = MagicMock()
    orch.panic_monitor = None
    orch.approvals = ApprovalStore()
    orch.action_gate = ActionGate(dry_run=False, approval_store=orch.approvals)
    orch.safety_judge = SafetyJudge(gate=orch.action_gate)
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.hands = MagicMock()
    orch.hands.uia = None
    orch.hands.get_active_window.return_value = {
        "success": True,
        "active_hwnd": 1001,
        "active_pid": 4444,
        "active_title": "Untitled - Notepad",
        "active_process": "notepad.exe",
    }
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.llm.chat_stream.side_effect = [iter(["<ACTION>hotkey: alt+f4</ACTION>"])]

    t1 = orch.process_text_turn("close this window")
    assert t1["status"] == "awaiting_approval"
    pending = orch.approvals.peek()
    assert pending is not None
    assert pending.expected_hwnd == 1001
    assert pending.expected_pid == 4444

    # User switches to Chrome before saying "yes"
    orch.hands.get_active_window.return_value = {
        "success": True,
        "active_hwnd": 2002,
        "active_pid": 9999,
        "active_title": "Banking - Google Chrome",
        "active_process": "chrome.exe",
    }
    orch.process_text_turn("yes")
    orch.hands.execute_action.assert_not_called()


def test_uia_rejection_never_falls_back_to_visual_clicking():
    fake_uia = MagicMock()
    fake_uia.is_available.return_value = True
    ctrl = DesktopController(uia=fake_uia)
    ctrl.grounded_click = MagicMock(return_value={"success": True})

    for code in ("ambiguous", "disabled", "sensitive", "stale_ref"):
        fake_uia.click_control.return_value = {
            "success": False,
            "rejected": True,
            "error_code": code,
            "message": f"Rejected ({code})",
        }
        res = ctrl.execute_action("click: Editor | Save" if code != "stale_ref" else "click: @e1")
        assert res["success"] is False
        assert res["error_code"] == code
        ctrl.grounded_click.assert_not_called()


def test_uia_ref_window_binding_generation_invalidation_and_live_sensitivity():
    uia = WindowsUIAutomation.__new__(WindowsUIAutomation)
    uia.uia = MagicMock()
    uia._is_ready = True
    uia._ref_cache = {}
    uia._snapshot_generation = 0
    uia._last_snapshot_truncated = False
    uia.is_available = lambda: True
    uia.find_window_handle = lambda name: 101 if "win1" in name.lower() else 202

    live_el = MagicMock()
    live_el.CurrentName = "Save"
    live_el.CurrentAutomationId = "btnSave"
    live_el.CurrentControlType = 50000
    live_el.CurrentIsEnabled = True
    live_el.CurrentIsPassword = False
    live_el.CurrentBoundingRectangle = MagicMock(left=10, top=10, right=60, bottom=40)

    root1 = MagicMock()
    root1.CurrentName = "Win1"
    root1.FindAll.return_value = MagicMock(Length=1, GetElement=lambda _i: live_el)
    uia.get_window_element = lambda _w: root1

    controls = uia.list_controls("Win1")
    assert len(controls) == 1
    assert uia.get_control_by_ref("@e1", window_identifier="Win1") is not None
    # Cross-window usage rejected
    assert uia.get_control_by_ref("@e1", window_identifier="Win2") is None
    cross_res = uia.click_control("Win2", "@e1")
    assert cross_res["success"] is False and cross_res["error_code"] == "stale_ref"

    # Live element mutating to password field rejected
    live_el.CurrentIsPassword = True
    pw_res = uia.click_control("Win1", "@e1")
    assert pw_res["success"] is False and pw_res["error_code"] == "sensitive"

    # Snapshot generation bump invalidates old entry
    live_el.CurrentIsPassword = False
    old_entry = dict(uia._ref_cache["@e1"])
    uia.list_controls("Win1")
    uia._ref_cache["@e1"] = {**old_entry, "generation": old_entry["generation"]}
    assert uia.get_control_by_ref("@e1", window_identifier="Win1") is None


def test_uncertain_foreground_background_terminal_and_click_ref_gating():
    gate = ActionGate(dry_run=False)
    hands = MagicMock()
    hands.uia = None
    hands.get_active_window.side_effect = RuntimeError("desktop locked")
    res_uncertain = gate.execute(
        __import__("tanvi.actions.call", fromlist=["parse_action"]).parse_action("type: hello"),
        hands=hands,
    )
    assert res_uncertain["requires_permission"] is True
    assert res_uncertain["rule_id"] == "foreground.uncertain"

    # Background terminal targeted explicitly via UIA while Notepad is foreground
    v_bg_term = gate.check(
        "uia_type: Windows PowerShell | Prompt | dir",
        TurnContext(active_window_title="Notepad", active_process="notepad.exe"),
    )
    assert v_bg_term.decision is Decision.NEEDS_APPROVAL
    assert v_bg_term.rule_id == "foreground.terminal_input"

    # click: @e1 resolves cached Send control just like uia_click: @e1
    uia = MagicMock()
    uia.is_available.return_value = True
    uia.get_control_by_ref.return_value = {"ref": "@e1", "name": "Send", "enabled": True, "is_password": False}
    v_click_ref = gate.check("click: @e1", TurnContext(), uia=uia)
    assert v_click_ref.decision is Decision.NEEDS_APPROVAL
    assert v_click_ref.rule_id == "ui.high_risk_target"


def test_exact_process_matching_avoids_substring_false_close():
    ctrl = DesktopController(uia=None)
    p_npp = MagicMock()
    p_npp.pid = 7001
    p_npp.info = {"pid": 7001, "name": "notepad++.exe"}
    p_notepad = MagicMock()
    p_notepad.pid = 7002
    p_notepad.info = {"pid": 7002, "name": "notepad.exe"}

    # Closing "pad" must NOT match notepad++.exe or notepad.exe
    with patch("psutil.process_iter", return_value=[p_npp, p_notepad]):
        res_sub = ctrl.close_application("pad")
        assert res_sub["success"] is False
        p_npp.terminate.assert_not_called()
        p_notepad.terminate.assert_not_called()

    # Closing "notepad" without force=True prompts instead of forcefully terminating
    with patch("psutil.process_iter", return_value=[p_npp, p_notepad]):
        res_graceful = ctrl.close_application("notepad")
        assert res_graceful["success"] is False
        assert res_graceful.get("requires_permission") is True
        p_notepad.terminate.assert_not_called()
        p_npp.terminate.assert_not_called()

    # Closing "notepad" with a bound force approval terminates ONLY exact notepad.exe cleanly
    p_notepad.terminate.reset_mock()
    p_notepad.create_time.return_value = 1500.0
    with patch("psutil.process_iter", side_effect=[[p_npp, p_notepad], [p_npp]]), patch("psutil.wait_procs", return_value=([p_notepad], [])):
        res_exact = ctrl.close_application(
            "notepad", force=True, expected_process_pids=(7002,), expected_process_create_times=(1500.0,),
        )
        assert res_exact["success"] is True and res_exact["verified"] is True
        assert res_exact["closed_processes"] == ["notepad.exe"]
        p_notepad.terminate.assert_called_once()
        p_npp.terminate.assert_not_called()


def test_uia_set_text_never_retries_after_uncertain_readback_error():
    class FlakyValPat:
        def __init__(self):
            self.set_calls = 0

        def SetValue(self, _txt):
            self.set_calls += 1

        @property
        def CurrentValue(self):
            raise RuntimeError("UIA COM readback timeout")

    val_pat = FlakyValPat()
    mock_el = MagicMock()
    mock_el.CurrentIsEnabled = True
    mock_el.CurrentIsPassword = False
    mock_el.GetCurrentPattern.return_value.QueryInterface.return_value = val_pat

    uia = _make_uia_with_controls([
        {"ref": "@e1", "name": "Note", "type": "Edit", "automation_id": "note", "enabled": True, "is_password": False, "is_sensitive": False, "parent": "App", "ancestors": ["App"], "rect": (0, 0, 100, 40), "center": (50, 20), "element": mock_el},
    ])
    ctrl = DesktopController(uia=uia)
    ctrl.type_text = MagicMock()

    res = ctrl.uia_type("App | Note | Important payload")
    assert res["success"] is False
    assert res["uncertain"] is True
    assert val_pat.set_calls == 1
    ctrl.type_text.assert_not_called()


def test_window_closure_detects_save_dialog_and_open_hwnd():
    ctrl = DesktopController(uia=None)
    ctrl._user32 = MagicMock()
    # Target hwnd 111 stays open while Save dialog 222 takes foreground
    ctrl._user32.GetForegroundWindow.side_effect = [111, 222]
    ctrl._user32.IsWindow.return_value = True
    ctrl.press_hotkey = lambda _k: {"success": True, "message": "Pressed hotkey alt+f4."}

    res = ctrl.close_application("window")
    assert res["success"] is False
    assert res["verified"] is False
    assert res["pending_dialog"] is True


def test_mouse_click_verifies_cursor_movement_before_mouse_event():
    ctrl = DesktopController(uia=None, multitasking_shield=False)
    ctrl._user32 = MagicMock()
    ctrl._user32.GetSystemMetrics.side_effect = lambda idx: {0: 1920, 1: 1080, 76: 0, 77: 0, 78: 1920, 79: 1080}[idx]
    ctrl._user32.SetCursorPos.return_value = 0

    res = ctrl.click_screen("raw: 400, 400")
    assert res["success"] is False and res["verified"] is False
    ctrl._user32.mouse_event.assert_not_called()

    # Position mismatch when GetCursorPos reports pointer pinned at (0, 0)
    ctrl._user32.SetCursorPos.return_value = 1

    def pin_at_origin(ptr):
        ptr._obj.x = 0
        ptr._obj.y = 0
        return True

    ctrl._user32.GetCursorPos.side_effect = pin_at_origin
    res_pin = ctrl.click_screen("raw: 500, 500")
    assert res_pin["success"] is False and res_pin["verified"] is False
    ctrl._user32.mouse_event.assert_not_called()


def test_hotkey_canonical_ordering_ctrl_q_and_shift_insert_execution():
    from tanvi.safety.policy import normalize_hotkey

    assert normalize_hotkey("Shift+Ctrl+V") == "ctrl+shift+v"
    assert normalize_hotkey("CTRL+Q") == "ctrl+q"

    gate = ActionGate(dry_run=False)
    v_paste = gate.check("hotkey: Shift+Ctrl+V", TurnContext(external_tainted=True))
    assert v_paste.decision is Decision.NEEDS_APPROVAL
    assert v_paste.rule_id == "taint.external_paste"

    v_close = gate.check("hotkey: Ctrl+Q", TurnContext())
    assert v_close.decision is Decision.NEEDS_APPROVAL
    assert v_close.rule_id == "window.close"

    ctrl = DesktopController(uia=None)
    ctrl._user32 = MagicMock()
    ctrl.hud = None
    res_ins = ctrl.press_hotkey("shift+insert")
    assert res_ins["success"] is True


def test_multi_monitor_normalized_edge_stays_on_captured_monitor_in_click_and_scroll():
    ctrl = DesktopController(uia=None, multitasking_shield=False)
    ctrl._user32 = MagicMock()
    # Virtual screen spans two 1920x1080 monitors: 0..3840
    metrics = {0: 1920, 1: 1080, 76: 0, 77: 0, 78: 3840, 79: 1080}
    ctrl._user32.GetSystemMetrics.side_effect = lambda idx: metrics[idx]
    _cur = [0, 0]
    ctrl._user32.SetCursorPos.side_effect = lambda cx, cy: (_cur.__setitem__(0, cx), _cur.__setitem__(1, cy), True)[-1]
    ctrl._user32.GetCursorPos.side_effect = lambda ptr: (setattr(ptr._obj, "x", _cur[0]), setattr(ptr._obj, "y", _cur[1]), True)[-1]
    ctrl.last_capture_meta = {"monitor_rect": (0, 0, 1920, 1080), "dpi_scale": 1.0}

    res_click = ctrl.click_screen("1000, 1000")
    assert res_click["success"] is True
    assert res_click["coords"] == (1919, 1079)  # never crosses into x=1920 on monitor 2

    ctrl._user32.SetCursorPos.reset_mock()
    res_scroll = ctrl.scroll_screen("down, 3, 1000, 1000")
    assert res_scroll["success"] is True
    assert ctrl._user32.SetCursorPos.call_args[0] == (1919, 1079)


def test_truncated_uia_snapshot_rejects_unverified_uniqueness():
    uia = WindowsUIAutomation.__new__(WindowsUIAutomation)
    uia.uia = MagicMock()
    uia._is_ready = True
    uia._ref_cache = {}
    uia._snapshot_generation = 0
    uia._last_snapshot_truncated = True
    uia.is_available = lambda: True
    uia.list_controls = MagicMock(return_value=[
        {"ref": "@e1", "name": "Save", "type": "Button", "automation_id": "btn1", "enabled": True, "is_password": False, "is_sensitive": False, "parent": "Bar", "ancestors": ["Bar"], "rect": (0, 0, 50, 30), "center": (25, 15), "element": MagicMock()},
    ])

    assert uia.find_control("App", "Save") is None
    res = uia.click_control("App", "Save")
    assert res["success"] is False
    assert res["error_code"] == "ambiguous"


def test_file_partial_write_and_launch_readiness_verification(tmp_path):
    ctrl = DesktopController(uia=None)

    # Simulate a partial write: files are published through atomic_write_new_file (never an in-place
    # open("w")), and the post-write readback must catch a short file on every path.
    target = tmp_path / "partial.txt"
    expected_text = "A" * 200

    def short_atomic_write(path, _data):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("A")

    with patch("tanvi.actions.files.atomic_write_new_file", side_effect=short_atomic_write):
        w_res = ctrl.write_file(f"{target} | {expected_text}", confirmed=True, allow_overwrite=True)
        assert w_res["success"] is False and w_res["verified"] is False
        target.unlink()
        w_res_new = ctrl.write_file(f"{target} | {expected_text}", confirmed=True)
        assert w_res_new["success"] is False and w_res_new["verified"] is False

    # Running subprocess with no detectable process/window reports verified=False
    live_proc = MagicMock(pid=999999)
    live_proc.poll.return_value = None
    with patch("shutil.which", return_value="C:\\Fake\\app.exe"), patch("os.path.exists", return_value=True), patch("subprocess.Popen", return_value=live_proc), patch("psutil.pid_exists", return_value=False), patch("psutil.process_iter", return_value=[]):
        o_res = ctrl.open_application("FakeApp")
        assert o_res["success"] is True and o_res["verified"] is False


def test_typed_text_redacted_in_logs_and_lightweight_foreground_probe(caplog):
    import logging

    secret = "TopSecretPassword99!"
    ctrl = DesktopController(uia=None)
    ctrl.hud = None
    ctrl._user32 = MagicMock()
    ctrl._user32.GetForegroundWindow.return_value = 0

    with caplog.at_level(logging.INFO), patch("tanvi.actions.input_ctrl.set_clipboard", return_value=True), \
         patch("tanvi.actions.input_ctrl.clipboard_owned_by", return_value=True), \
         patch("tanvi.actions.input_ctrl.restore_clipboard_if_owned", return_value=True):
        ctrl.type_text(secret)

    # Lightweight foreground probe avoids OpenInputDesktop & window enumeration
    ctrl.uia = MagicMock()
    ctrl._user32.OpenInputDesktop.reset_mock()
    ctrl._user32.GetForegroundWindow.return_value = 4321
    ctrl._user32.GetWindowTextLengthW.return_value = 7
    info = ctrl.get_foreground_window_info()
    assert info["active_hwnd"] == 4321
    ctrl._user32.OpenInputDesktop.assert_not_called()
    ctrl.uia.get_open_windows.assert_not_called()

    log_blob = "\n".join(r.getMessage() for r in caplog.records)
    assert secret not in log_blob
    assert f"len={len(secret)}" in log_blob

