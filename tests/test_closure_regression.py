"""
tests/test_closure_regression.py — Consolidated regression suite covering Findings #01-#18
across DesktopController, ActionGate, ApprovalStore, ActionRunner, TanviOrchestrator,
ScreenVision, WindowsUIAutomation, STT, TTS, and Logger.
"""

import ctypes
import logging
import math
import os
import tempfile
import types
from unittest.mock import MagicMock, patch

import pytest

from tanvi.actions.call import from_native_call, parse_action, parse_ui_target_param
from tanvi.actions.common import get_clipboard, get_clipboard_sequence, set_clipboard
from tanvi.actions.controller import DesktopController
from tanvi.actions.input_ctrl import transform_screen_coords
from tanvi.actions.write_paths import get_file_identity
from tanvi.agent.approval_flow import handle_reply
from tanvi.agent.approvals import ApprovalStore, PendingApproval
from tanvi.agent.llm import LLMClient
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.perception.uia import WindowsUIAutomation
from tanvi.perception.vision import ScreenVision
from tanvi.safety.gate import ActionGate
from tanvi.safety.policy import parse_hotkey
from tanvi.safety.verdict import Decision, TurnContext
from tanvi.utils.logger import redact_sensitive_text


def _wire_cursor(user32_mock):
    """Wires Win32 SetCursorPos/GetCursorPos cursor position tracking onto a user32 MagicMock."""
    pos = [0, 0]

    def _set(cx, cy):
        pos[0], pos[1] = cx, cy
        return True

    def _get(ptr):
        ptr._obj.x, ptr._obj.y = pos[0], pos[1]
        return True

    user32_mock.SetCursorPos.side_effect = _set
    user32_mock.GetCursorPos.side_effect = _get


def _make_orchestrator(fg_state=None):
    """Creates a lightweight offline TanviOrchestrator with deterministic foreground fixtures."""
    orch = object.__new__(TanviOrchestrator)
    orch.config = {"safety": {"permission_timeout_seconds": 45}}
    orch.permission_timeout_seconds = 45
    orch.dry_run = False
    orch._turn_lock = __import__("threading").RLock()
    orch._interrupt_event = __import__("threading").Event()
    orch.hud = None
    orch.panic_monitor = None
    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()

    state = fg_state or {
        "hwnd": 1001,
        "pid": 2001,
        "title": "Notepad",
        "process": "notepad.exe",
        "conversation": "",
        "uncertain": False,
    }

    mock_uia = MagicMock()
    mock_uia.is_available.return_value = False
    hands = DesktopController(hud=None, uia=mock_uia, local_vision=MagicMock(is_available=lambda: False))
    hands._user32 = MagicMock()
    hands._user32.GetSystemMetrics.side_effect = lambda idx: 1920 if idx in (0, 78) else (1080 if idx in (1, 79) else 0)
    hands._user32.GetForegroundWindow.side_effect = lambda: state.get("hwnd", 1001)
    _wire_cursor(hands._user32)
    hands.get_foreground_window_info = lambda: {
        "active_hwnd": state.get("hwnd"),
        "active_pid": state.get("pid"),
        "active_title": state.get("title", ""),
        "active_process": state.get("process", ""),
        "active_conversation": state.get("conversation", ""),
        "uncertain": bool(state.get("uncertain", False)),
    }
    hands.get_active_window = lambda: {
        "active_hwnd": state.get("hwnd"),
        "active_pid": state.get("pid"),
        "active_title": state.get("title", ""),
        "active_process": state.get("process", ""),
    }
    orch.hands = hands

    orch.llm = MagicMock()
    orch.llm.system_prompt = "You are TANVI."
    orch.llm.history = [{"role": "system", "content": "You are TANVI."}]
    orch.llm.last_tool_calls = []
    orch.approvals = ApprovalStore()
    orch.action_gate = ActionGate(dry_run=False)
    orch._approval_store_obj = orch.approvals
    orch._action_gate = orch.action_gate
    return orch


# ---------------------------------------------------------------------------
# P0 #01 — Immutable UI Target Approval
# ---------------------------------------------------------------------------

def test_01_immutable_ui_target_approval():
    mock_uia = MagicMock()
    mock_uia.is_available.return_value = True
    snap_v1 = {
        "ref": "@e1",
        "name": "Send",
        "type": "Button",
        "automation_id": "btnSend",
        "enabled": True,
        "is_password": False,
        "is_sensitive": False,
        "hwnd": 101,
        "window_title": "Mail",
        "generation": 1,
    }
    mock_uia.get_control_by_ref.return_value = snap_v1
    mock_uia.click_control.return_value = {"success": True, "message": "Clicked Send"}

    hands = DesktopController(uia=mock_uia)
    hands.get_foreground_window_info = lambda: {
        "active_hwnd": 101,
        "active_pid": 500,
        "active_title": "Mail",
        "active_process": "mail.exe",
        "uncertain": False,
    }

    gate = ActionGate()
    store = ApprovalStore()
    call = parse_action("uia_click: Mail | @e1")
    ctx = TurnContext(
        tainted=True,
        active_hwnd=101,
        active_pid=500,
        active_window_title="Mail",
        active_process="mail.exe",
    )
    verdict = gate.check(call, ctx, uia=mock_uia)
    assert verdict.decision is Decision.NEEDS_APPROVAL

    pending = PendingApproval.from_verdict(
        verdict,
        expected_hwnd=101,
        expected_pid=500,
        active_window_title="Mail",
        active_process="mail.exe",
        expected_control_name="Send",
        expected_ui_ref="@e1",
        expected_automation_id="btnSend",
        expected_snapshot_generation=1,
    )
    store.set(pending)
    taken_p = store.take()
    assert taken_p is pending
    auth = store.authorize(pending, call, confirmed=True)

    # Simulate snapshot refresh reassigning @e1 from Send -> Delete!
    mock_uia.get_control_by_ref.return_value = {
        "ref": "@e1",
        "name": "Delete",
        "type": "Button",
        "automation_id": "btnDelete",
        "enabled": True,
        "is_password": False,
        "is_sensitive": False,
        "hwnd": 101,
        "window_title": "Mail",
        "generation": 2,
    }
    res = gate.execute(
        call,
        pending,
        authorization=auth,
        approval_store=store,
        hands=hands,
        ctx=ctx,
    )
    assert res["success"] is False
    mock_uia.click_control.assert_not_called()


# ---------------------------------------------------------------------------
# P0 #02 — Foreground Identity Enforcement
# ---------------------------------------------------------------------------

def test_02_foreground_identity_enforcement():
    gate = ActionGate()

    # Uncertain foreground rejects sensitive input
    uncertain_ctx = TurnContext(foreground_uncertain=True)
    v_unc = gate.check("type: hello", uncertain_ctx)
    assert v_unc.decision is Decision.NEEDS_APPROVAL
    assert v_unc.rule_id == "foreground.uncertain"

    # Missing or changed PID and conversation mismatch must block Gate execution
    store = ApprovalStore()
    call = parse_action("hotkey: alt+f4")
    ctx_ok = TurnContext(
        active_hwnd=202,
        active_pid=900,
        active_window_title="WhatsApp",
        active_process="WhatsApp.exe",
        active_conversation="Alex",
    )
    v = gate.check(call, ctx_ok)
    pending = PendingApproval.from_verdict(
        v,
        expected_hwnd=202,
        expected_pid=900,
        active_window_title="WhatsApp",
        active_process="WhatsApp.exe",
        active_conversation="Alex",
    )
    store.set(pending)
    store.take()
    auth = store.authorize(pending, call, confirmed=True)

    hands = MagicMock()
    hands.execute_action = MagicMock()
    # PID missing in live check even though HWND and title match
    hands.get_foreground_window_info.return_value = {
        "active_hwnd": 202,
        "active_pid": None,
        "active_title": "WhatsApp",
        "active_process": "WhatsApp.exe",
        "active_conversation": "Alex",
        "uncertain": False,
    }
    res_pid = gate.execute(
        call,
        pending,
        authorization=auth,
        approval_store=store,
        hands=hands,
        ctx=ctx_ok,
    )
    assert res_pid["success"] is False
    hands.execute_action.assert_not_called()

    # Same HWND + PID, different conversation
    pending2 = PendingApproval.from_verdict(
        v,
        expected_hwnd=202,
        expected_pid=900,
        active_window_title="WhatsApp",
        active_process="WhatsApp.exe",
        active_conversation="Alex",
    )
    store.set(pending2)
    store.take()
    auth2 = store.authorize(pending2, call, confirmed=True)
    hands.get_foreground_window_info.return_value = {
        "active_hwnd": 202,
        "active_pid": 900,
        "active_title": "WhatsApp",
        "active_process": "WhatsApp.exe",
        "active_conversation": "Bob",
        "uncertain": False,
    }
    res_conv = gate.execute(
        call,
        pending2,
        authorization=auth2,
        approval_store=store,
        hands=hands,
        ctx=ctx_ok,
    )
    assert res_conv["success"] is False
    hands.execute_action.assert_not_called()


# ---------------------------------------------------------------------------
# P0 #03 — All Message-Send Approval Paths
# ---------------------------------------------------------------------------

def test_03_all_message_send_approval_paths():
    fg = {
        "hwnd": 303,
        "pid": 3333,
        "title": "WhatsApp",
        "process": "WhatsApp.exe",
        "conversation": "Alex",
        "uncertain": False,
    }
    orch = _make_orchestrator(fg)
    orch.hands.uia.is_available.return_value = True
    orch.hands.uia.find_window_handle.return_value = 303
    draft_box = types.SimpleNamespace(
        CurrentHasKeyboardFocus=True,
        GetCurrentPattern=lambda _pid: types.SimpleNamespace(CurrentValue="hello Alex"),
    )
    orch.hands.uia.find_first_control.return_value = {
        "name": "Type a message to Alex",
        "center": (800, 900),
        "rect": (700, 880, 950, 920),
        "element": draft_box,
    }
    def _wa_rect(_hwnd, ptr):
        rect = ptr._obj
        rect.left, rect.top, rect.right, rect.bottom = 0, 0, 1920, 1080
        return True
    orch.hands._user32.GetWindowRect.side_effect = _wa_rect

    # Orchestrator synthetic Enter path drafts & arms send_message bound to HWND/PID/recipient/draft
    orch.llm.chat_stream.side_effect = [
        iter(['<ACTION>type: hello Alex</ACTION>Drafted for you.']),
        iter(['All done.']),
    ]
    t1 = orch.process_text_turn("Draft a WhatsApp message to Alex saying hello Alex")
    assert t1["status"] == "awaiting_approval"
    pending = orch._approval_store().peek()
    assert pending is not None
    assert pending.expected_hwnd == 303
    assert pending.expected_pid == 3333

    # User switches conversation / modifies draft before saying yes -> must refuse Enter
    orch.hands._user32.keybd_event.reset_mock()
    draft_box.GetCurrentPattern = lambda _pid: types.SimpleNamespace(CurrentValue="TOTALLY DIFFERENT DRAFT")
    fg["conversation"] = "Bob"
    t2 = orch.process_text_turn("yes")
    assert t2["status"] != "error"
    orch.hands._user32.keybd_event.assert_not_called()

    # confirm_whatsapp_send reports delivery_verified=False rather than claiming delivery succeeded
    draft_box.GetCurrentPattern = lambda _pid: types.SimpleNamespace(CurrentValue="hello Alex")
    fg["conversation"] = "Alex"
    orch.hands._bring_window_to_foreground = lambda _q: 303
    orch.hands._press_key = MagicMock()
    res_send = orch.hands.confirm_whatsapp_send(
        expected_recipient="Alex",
        expected_draft="hello Alex",
        expected_hwnd=303,
    )
    assert res_send["success"] is True
    assert res_send.get("dispatched") is True
    assert res_send.get("delivery_verified") is False
    assert "not independently confirmed" in res_send["message"]

    # Direct type_enter_safe path also binds foreground window, recipient, and draft without pressing Enter
    orch.hands._press_key.reset_mock()
    res_te = orch.hands.type_enter_safe("direct check msg", confirmed=False)
    assert res_te["success"] is False and res_te.get("requires_permission") is True
    assert res_te["expected_hwnd"] == 303
    assert res_te["expected_recipient"] == "Alex"
    assert res_te["expected_draft"] == "direct check msg"
    orch.hands._press_key.assert_not_called()


# ---------------------------------------------------------------------------
# P0 #04 — WhatsApp Compound Action Safety
# ---------------------------------------------------------------------------

def test_04_whatsapp_compound_action_safety():
    hands = DesktopController(uia=MagicMock(is_available=lambda: True))
    hands.open_application = lambda _a: {"success": False, "message": "WhatsApp missing"}
    hands.press_hotkey = MagicMock()
    hands.type_text = MagicMock()
    hands._press_key = MagicMock()

    res_fail = hands.whatsapp_draft("Alex | Hello")
    assert res_fail["success"] is False
    hands.press_hotkey.assert_not_called()
    hands.type_text.assert_not_called()
    hands._press_key.assert_not_called()

    # Mid-flow cancellation aborts before typing or pressing Enter
    hands.open_application = lambda _a: {"success": True}
    hands._bring_window_to_foreground = lambda _q: 123
    hands.get_active_window = lambda: {"active_hwnd": 123, "active_title": "WhatsApp", "active_process": "WhatsApp.exe"}
    calls = {"n": 0}

    def _abort_after_first():
        calls["n"] += 1
        return calls["n"] >= 3

    hands.press_hotkey = MagicMock(return_value={"success": True})
    res_abort = hands.whatsapp_draft("Alex | Secret", abort_check=_abort_after_first)
    assert res_abort["success"] is False
    assert res_abort.get("aborted") is True
    hands.type_text.assert_not_called()

    # _inspect_whatsapp_chat_box uses window rect proportions rather than hardcoded pixels (works at 800x600)
    hands.uia.find_window_handle.return_value = 456
    hands.uia.find_first_control.return_value = {
        "name": "Type a message to Alex",
        "type": "Edit",
        "center": (520, 560),
        "element": MagicMock(),
    }

    def _fill_rect(_hwnd, ptr):
        rect = ptr._obj
        rect.left, rect.top, rect.right, rect.bottom = 0, 0, 800, 600
        return True

    hands._user32 = MagicMock()
    hands._user32.GetWindowRect.side_effect = _fill_rect
    mc, rec, _el = hands._inspect_whatsapp_chat_box()
    assert mc is not None and rec == "Alex"


# ---------------------------------------------------------------------------
# P0 #05 — File Approval Identity & Directory Rejection
# ---------------------------------------------------------------------------

def test_05_file_approval_identity_and_dir_rejection():
    with tempfile.TemporaryDirectory() as tmpdir:
        f1 = os.path.join(tmpdir, "abc_report_1.txt")
        f2 = os.path.join(tmpdir, "abc_report_2.txt")
        subdir = os.path.join(tmpdir, "folder_target")
        os.makedirs(subdir, exist_ok=True)
        with open(f1, "w", encoding="utf-8") as fp:
            fp.write("one")
        with open(f2, "w", encoding="utf-8") as fp:
            fp.write("two")

        hands = DesktopController(uia=None)
        # Directory deletion must be rejected outright
        res_dir = hands.delete_file(subdir, confirmed=True)
        assert res_dir["success"] is False
        assert os.path.isdir(subdir)

        # Unconfirmed delete binds exact path and file identity
        res_ask = hands.delete_file(f1, confirmed=False)
        assert res_ask.get("requires_permission") is True
        ident_f1 = res_ask["expected_file_identity"]
        assert ident_f1 == get_file_identity(f1)

        # Rename abc_report_1 -> away, leave only abc_report_2: confirmed execute on fuzzy/missing rejects
        os.remove(f1)
        gate = ActionGate()
        store = ApprovalStore()
        call = parse_action(f"delete_file: {f1}")
        pending = PendingApproval.from_handler_result(res_ask, call=call)
        assert pending.expected_file_identity == ident_f1
        store.set(pending)
        store.take()
        auth = store.authorize(pending, call, confirmed=True)

        res_exec = gate.execute(
            call,
            pending,
            authorization=auth,
            approval_store=store,
            hands=hands,
            ctx=TurnContext(),
        )
        assert res_exec["success"] is False
        assert os.path.exists(f2)

        # Confirmed open_file must NOT fuzzy-match to f2 when original name is missing
        res_open = hands.open_file(os.path.join(tmpdir, "abc_report_1.txt"), confirmed=True)
        assert res_open["success"] is False


# ---------------------------------------------------------------------------
# P0 #06 — Safe Application Closure
# ---------------------------------------------------------------------------

def test_06_safe_application_closure():
    ctrl = DesktopController(uia=None)
    p1 = MagicMock(pid=101, info={"pid": 101, "name": "notepad.exe"})
    p2 = MagicMock(pid=102, info={"pid": 102, "name": "notepad.exe"})

    # Multiple instances prompt for disambiguation without terminating either
    with patch("psutil.process_iter", return_value=[p1, p2]):
        res_multi = ctrl.close_application("notepad")
        assert res_multi["success"] is False
        assert res_multi.get("requires_permission") is True
        assert res_multi.get("multiple_instances") is True
        p1.terminate.assert_not_called()
        p2.terminate.assert_not_called()

    # Graceful UIA pending dialog prevents forced termination
    mock_uia = MagicMock()
    mock_uia.is_available.return_value = True
    mock_uia.get_open_windows.return_value = [{"hwnd": 777, "process": "notepad.exe", "title": "Untitled - Notepad"}]
    mock_uia.close_window.return_value = {"success": False, "verified": False, "message": "Save prompt open."}
    ctrl_uia = DesktopController(uia=mock_uia)
    p1.create_time.return_value = 1000.0
    with patch("psutil.process_iter", return_value=[p1]):
        res_dialog = ctrl_uia.close_application(
            "notepad", force=True, expected_process_pids=(101,), expected_process_create_times=(1000.0,),
        )
        assert res_dialog["success"] is False
        assert res_dialog.get("pending_dialog") is True
        p1.terminate.assert_not_called()


# ---------------------------------------------------------------------------
# P0 #07 — Physical Input Cleanup on Error
# ---------------------------------------------------------------------------

def test_07_physical_input_cleanup_on_error():
    hands = DesktopController(uia=None)
    hands._user32 = MagicMock()
    hands._user32.GetSystemMetrics.side_effect = lambda idx: 1920 if idx in (0, 78) else (1080 if idx in (1, 79) else 0)
    _wire_cursor(hands._user32)

    def _boom_mouse(ev, *a):
        if ev == 0x0002:  # LEFTDOWN
            return 1
        if ev == 0x0004:  # LEFTUP fails first? simulate error right after LEFTDOWN
            return 1
        return 1

    # Inject error during sleep between LEFTDOWN and LEFTUP -> finally must still fire LEFTUP & restore cursor
    hands._user32.mouse_event.side_effect = _boom_mouse
    with patch("tanvi.actions.input_ctrl.time.sleep", side_effect=[None, RuntimeError("abort mid-click"), None]):
        res_clk = hands.click_screen("500, 500")
    assert res_clk["success"] is False
    events = [c.args[0] for c in hands._user32.mouse_event.call_args_list]
    assert 0x0002 in events and 0x0004 in events

    # Error mid-hotkey must release already-pressed modifiers in finally
    hands._user32.keybd_event.reset_mock()
    hands._user32.keybd_event.side_effect = [None, RuntimeError("boom"), None]
    res_hk = hands.press_hotkey("ctrl+a")
    assert res_hk["success"] is False
    calls = hands._user32.keybd_event.call_args_list
    assert any(c.args[0] == 0x11 and c.args[2] == 0x0002 for c in calls)


# ---------------------------------------------------------------------------
# P1 #08 — UIA Mutation Uncertain / No Retry
# ---------------------------------------------------------------------------

def test_08_uia_invoke_uncertain_no_center_click_retry():
    uia = WindowsUIAutomation.__new__(WindowsUIAutomation)
    uia._is_ready = True
    uia.uia = MagicMock()
    inv_pat = MagicMock()
    inv_pat.Invoke.side_effect = RuntimeError("COM Invoke timed out after dispatch")
    punk = MagicMock()
    punk.QueryInterface.return_value = inv_pat
    el = MagicMock()
    el.CurrentIsEnabled = True
    el.CurrentIsPassword = False
    el.GetCurrentPattern.return_value = punk

    uia._resolve_target_control_with_status = lambda win, tgt: (
        {"name": "Pay", "type": "Button", "automation_id": "payBtn", "center": (500, 500), "element": el},
        "",
        "",
    )
    res = uia.click_control(123, "Pay")
    assert res["success"] is False
    assert res.get("uncertain") is True
    assert res.get("method") == "invoke_pattern"


# ---------------------------------------------------------------------------
# P1 #09 — UIA Window Ambiguity, Truncation & Offscreen Rejection
# ---------------------------------------------------------------------------

def test_09_uia_ambiguity_truncation_and_offscreen():
    uia = WindowsUIAutomation.__new__(WindowsUIAutomation)
    uia._is_ready = True
    uia._user32 = MagicMock()
    uia._last_snapshot_truncated = False
    uia._snapshot_generation = 1
    uia._ref_cache = {}
    uia.uia = MagicMock()

    uia.get_open_windows = lambda: [
        {"hwnd": 11, "title": "Doc1 - Notepad", "class": "Notepad", "process": "notepad.exe"},
        {"hwnd": 12, "title": "Doc2 - Notepad", "class": "Notepad", "process": "notepad.exe"},
    ]
    hwnd, _err, code = uia.find_window_detailed("notepad")
    assert hwnd is None and code == "ambiguous"

    # Incomplete snapshot with 0 controls must still return ambiguous rather than not_found
    def _empty_truncated_list(*args, **kwargs):
        uia._last_snapshot_truncated = True
        return []

    uia.list_controls = _empty_truncated_list
    ctrl, _msg, c_code = uia._find_control_with_status(11, "Save")
    assert ctrl is None and c_code == "ambiguous"

    # Offscreen live element rejected in get_control_by_ref
    el_off = MagicMock()
    el_off.CurrentName = "HiddenBtn"
    el_off.CurrentAutomationId = "hbtn"
    el_off.CurrentIsEnabled = True
    el_off.CurrentIsOffscreen = True
    el_off.CurrentIsPassword = False
    uia._ref_cache = {
        "@e1": {
            "ref": "@e1",
            "name": "HiddenBtn",
            "automation_id": "hbtn",
            "enabled": True,
            "hwnd": 11,
            "generation": 1,
            "element": el_off,
        }
    }
    assert uia.get_control_by_ref("@e1", window_identifier=11) is None


# ---------------------------------------------------------------------------
# P1 #10 & #15 — Verification Honesty & Dependent Workflow Halting
# ---------------------------------------------------------------------------

def test_10_15_open_app_honesty_and_command_exit_code():
    hands = DesktopController(uia=None)
    # Non-zero exit code reports failure cleanly
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=2, stdout="", stderr="fatal error")
        res_cmd = hands.run_command("dir /invalid", confirmed=True)
    assert res_cmd["success"] is False

    # open_application reports verified=False when readiness poll finds nothing
    hands._poll_launch_readiness = lambda *a, **kw: (True, False, "")
    with patch("tanvi.actions.apps.APP_LOOKUP", {"calc": "calc.exe"}), \
         patch("subprocess.Popen", return_value=MagicMock(poll=lambda: None)), \
         patch("os.startfile", return_value=None):
        res_app = hands.open_application("calc")
    assert res_app["success"] is True and res_app["verified"] is False

    # Orchestrator / ActionRunner stops dependent typing after open_app returns verified=False
    orch = _make_orchestrator()
    orch.hands._poll_launch_readiness = lambda *a, **kw: (True, False, "")
    orch.hands.execute_action = MagicMock(
        side_effect=[{"success": True, "status": "dispatched", "verified": False, "message": "Dispatched calc (unverified)."}]
    )
    orch.llm.chat_stream.side_effect = [
        iter(['<ACTION>open_app: calc</ACTION><ACTION>type: 1+1</ACTION>Opening calc.']),
        iter(['Calc did not become ready.']),
    ]
    res_chain = orch.process_text_turn("Open calc and type 1+1")
    assert res_chain["status"] != "error"
    assert orch.hands.execute_action.call_count == 1


# ---------------------------------------------------------------------------
# P1 #11 — Coordinate NaN/Inf & Scroll Failure Handling
# ---------------------------------------------------------------------------

def test_11_coords_nan_and_scroll_failure():
    with pytest.raises(ValueError):
        transform_screen_coords(float("nan"), 100.0)

    hands = DesktopController(uia=None)
    hands._user32 = MagicMock()
    hands._user32.GetSystemMetrics.side_effect = lambda idx: 1920 if idx in (0, 78) else (1080 if idx in (1, 79) else 0)
    assert hands.click_screen("nan, 100")["success"] is False
    assert hands.click_screen("inf, 100")["success"] is False

    hands._user32.SetCursorPos.return_value = False
    res_scroll = hands.scroll_screen("down, 3, 500, 500")
    assert res_scroll["success"] is False
    hands._user32.mouse_event.assert_not_called()


# ---------------------------------------------------------------------------
# P1 #12 — Malformed & Duplicate Hotkeys
# ---------------------------------------------------------------------------

def test_12_hotkey_canonicalization_and_rejection():
    for bad in ("", "ctrl", "ctrl+ctrl", "ctrl+a+b", "ctrl++a", "ctrl+boguskey"):
        norm, err = parse_hotkey(bad)
        assert norm is None and err

    norm_paste, err_p = parse_hotkey("shift+ctrl+v")
    assert norm_paste == "ctrl+shift+v" and not err_p
    norm_ins, err_i = parse_hotkey("shift+insert")
    assert norm_ins == "shift+insert" and not err_i

    gate = ActionGate(dry_run=False)
    for bad_call in ("hotkey: ctrl+ctrl", "hotkey: ctrl+a+b", "hotkey: ctrl"):
        v = gate.check(bad_call)
        assert v.decision is Decision.DENY
        assert v.rule_id == "hotkey.malformed"


# ---------------------------------------------------------------------------
# P1 #13 — Clipboard Failure & Sequence Race Detection
# ---------------------------------------------------------------------------

def test_13_clipboard_failure_and_sequence_race():
    mock_k32 = MagicMock()
    mock_u32 = MagicMock()
    mock_u32.OpenClipboard.return_value = 1
    mock_u32.EmptyClipboard.return_value = 1
    mock_k32.GlobalAlloc.return_value = 12345
    mock_k32.GlobalLock.return_value = 0  # Lock failed -> must call GlobalFree and return False!
    with patch("tanvi.actions.common._kernel32", mock_k32), patch("tanvi.actions.common._user32", mock_u32):
        assert set_clipboard("secret") is False
    mock_k32.GlobalFree.assert_called_once_with(12345)
    mock_u32.CloseClipboard.assert_called_once()

    # type_text aborts if TANVI's clipboard ownership is lost before the paste (user copied meanwhile)
    hands = DesktopController(uia=None)
    hands._user32 = MagicMock()
    res_race = None
    with patch("tanvi.actions.input_ctrl.set_clipboard", return_value=True), \
         patch("tanvi.actions.input_ctrl.get_clipboard", return_value="old"), \
         patch("tanvi.actions.input_ctrl.clipboard_owned_by", side_effect=[True, False]), \
         patch("tanvi.actions.input_ctrl.restore_clipboard_if_owned", return_value=False):
        res_race = hands.type_text("secret message")
    assert res_race["success"] is False
    hands._user32.keybd_event.assert_not_called()

    # type_text also aborts if foreground window changes between clipboard set and paste
    hands._user32.GetForegroundWindow.side_effect = [111, 222]
    with patch("tanvi.actions.input_ctrl.set_clipboard", return_value=True), \
         patch("tanvi.actions.input_ctrl.get_clipboard", return_value="old"), \
         patch("tanvi.actions.input_ctrl.clipboard_owned_by", return_value=True), \
         patch("tanvi.actions.input_ctrl.restore_clipboard_if_owned", return_value=True):
        res_fg_shift = hands.type_text("secret message")
    assert res_fg_shift["success"] is False
    hands._user32.keybd_event.assert_not_called()


# ---------------------------------------------------------------------------
# P1 #14 — Parameter Delimiters & Non-Scalar Native Arguments
# ---------------------------------------------------------------------------

def test_14_native_scalar_validation_and_uia_type_pipes():
    with pytest.raises(ValueError):
        from_native_call({"name": "type", "args": {"text": ["nested", "list"]}})
    with pytest.raises(ValueError):
        from_native_call({"name": "click", "args": {"target": {"bad": 1}}})
    with pytest.raises(ValueError):
        from_native_call({"name": "hotkey", "args": {"keys": True}})

    mock_uia = MagicMock()
    mock_uia.is_available.return_value = True
    mock_uia.set_text.return_value = {"success": True, "method": "value_pattern", "control": "Edit", "center": (10, 10)}
    hands = DesktopController(uia=mock_uia)
    hands.uia_type("@e1 | left | middle | right")
    mock_uia.set_text.assert_called_once()
    assert mock_uia.set_text.call_args.args[2] == "left | middle | right"


# ---------------------------------------------------------------------------
# P1 #16 — Multi-Monitor, DPI, Image Pixel & Stale Capture Metadata
# ---------------------------------------------------------------------------

def test_16_multimonitor_dpi_and_stale_capture():
    # Image pixels on a 1600x900 downscaled capture of a secondary 3840x2160 monitor at (-3840, 0)
    x, y = transform_screen_coords(
        800.0,
        450.0,
        coord_space="image_pixel",
        image_size=(1600, 900),
        primary_size=(1920, 1080),
        virtual_bounds=(-3840, 0, 5760, 2160),
        monitor_rect=(-3840, 0, 0, 2160),
        dpi_scale=2.0,
    )
    assert (x, y) == (-1920, 1080)

    # Stale last_capture_meta (>60s) must be ignored in click_screen
    hands = DesktopController(uia=None)
    hands._user32 = MagicMock()
    hands._user32.GetSystemMetrics.side_effect = lambda idx: 1920 if idx in (0, 78) else (1080 if idx in (1, 79) else 0)
    _wire_cursor(hands._user32)
    hands.last_capture_meta = {
        "monitor_rect": (-1920, 0, 0, 1080),
        "dpi_scale": 1.0,
        "captured_at": __import__("time").monotonic() - 120.0,
    }
    res_clk = hands.click_screen("0.5, 0.5")
    assert res_clk["success"] is True
    assert res_clk["coords"] == (960, 540)
    assert res_clk["dispatched"] is True
    assert res_clk["cursor_verified"] is True
    assert res_clk["effect_verified"] is False
    assert res_clk["verified"] is False


# ---------------------------------------------------------------------------
# P1 #17 — Log Redaction by Default & Opt-In Diagnostic Flag
# ---------------------------------------------------------------------------

def test_17_log_redaction_and_diagnostic_opt_in(caplog, monkeypatch):
    monkeypatch.delenv("TANVI_DIAGNOSTIC_LOGGING", raising=False)
    assert "TOP_SECRET_123" not in redact_sensitive_text("TOP_SECRET_123", "prompt")

    llm = object.__new__(LLMClient)
    llm.provider = "ollama"
    llm.model = "qwen2.5:3b"
    llm.fallback_model = "qwen2.5:3b"
    llm.history = [{"role": "system", "content": "sys"}]
    llm.options = {}
    llm._save_to_persistent_log = MagicMock()
    llm._chat_stream_ollama = lambda **kw: iter(["ok"])
    with caplog.at_level(logging.INFO):
        list(llm.chat_stream("MY_PRIVATE_BANK_PIN_9988"))
    assert "MY_PRIVATE_BANK_PIN_9988" not in caplog.text

    monkeypatch.setenv("TANVI_DIAGNOSTIC_LOGGING", "1")
    assert redact_sensitive_text("TOP_SECRET_123", "prompt") == "TOP_SECRET_123"


# ---------------------------------------------------------------------------
# P2 #18 — Desktop Handle Cleanup on Error
# ---------------------------------------------------------------------------

def test_18_desktop_handle_always_closed():
    uia = WindowsUIAutomation.__new__(WindowsUIAutomation)
    uia._user32 = MagicMock()
    uia._user32.OpenInputDesktop.return_value = 9999
    with patch("win32gui.EnumDesktopWindows", side_effect=RuntimeError("enum error")):
        wins = uia.get_open_windows()
    assert wins == []
    assert uia._user32.CloseDesktop.call_count == uia._user32.OpenInputDesktop.call_count == 2
    uia._user32.CloseDesktop.assert_any_call(9999)

    mock_u32 = MagicMock()
    mock_u32.OpenInputDesktop.return_value = 8888
    mock_u32.SetThreadDesktop.side_effect = RuntimeError("desk error")
    vis = ScreenVision()
    with patch("tanvi.perception.vision.ctypes.windll", types.SimpleNamespace(user32=mock_u32)):
        assert vis.capture_screen() is None
    mock_u32.CloseDesktop.assert_called_once_with(8888)


# ---------------------------------------------------------------------------
# FINAL CORRECTION BATCH (#1-#11) — Independent Regression Tests
# ---------------------------------------------------------------------------

def test_19_canonical_uia_type_ref_binding_and_pipe_payload():
    assert parse_ui_target_param("uia_type", "@e1 | hello") == ("", "@e1", "hello")
    assert parse_ui_target_param("uia_type", "@e1 | a | b | c") == ("", "@e1", "a | b | c")
    assert parse_ui_target_param("uia_type", "Notepad | @e2 | x | y") == ("Notepad", "@e2", "x | y")

    fg = {"hwnd": 700, "pid": 7070, "title": "Windows PowerShell", "process": "powershell.exe", "conversation": "", "uncertain": False}
    orch = _make_orchestrator(fg)
    orch.hands.uia.is_available.return_value = True
    snap = {
        "ref": "@e1",
        "name": "Editor",
        "type": "Edit",
        "automation_id": "ed1",
        "enabled": True,
        "is_password": False,
        "is_sensitive": False,
        "hwnd": 700,
        "window_title": "Windows PowerShell",
        "generation": 5,
    }
    orch.hands.uia.get_control_by_ref.return_value = snap
    orch.hands.uia.set_text.return_value = {"success": True, "method": "value_pattern", "control": "Editor", "center": (100, 100)}

    # Unconfirmed under taint via ActionRunner binds @e1 + generation + HWND + control identity
    t1 = orch._execute_action_sequence([parse_action("uia_type: @e1 | hello | world")], "type in @e1", None, 1, tainted=True)
    assert t1["status"] == "permission"
    armed = orch.approvals.peek()
    assert armed is not None
    assert armed.expected_ui_ref == "@e1"
    assert armed.expected_snapshot_generation == 5
    assert armed.expected_automation_id == "ed1"
    assert armed.expected_control_name == "Editor"

    # Mutate @e1 to another control/generation after approval -> must cancel without typing!
    orch.hands.uia.get_control_by_ref.return_value = {**snap, "name": "Delete All", "automation_id": "delBtn", "generation": 6}
    assert orch._execute_pending_permission("yes") is True
    orch.hands.uia.set_text.assert_not_called()


def test_20_draft_only_change_and_unidentified_fg_block_every_send_path():
    fg = {"hwnd": 303, "pid": 3333, "title": "WhatsApp", "process": "WhatsApp.exe", "conversation": "Alex", "uncertain": False}
    orch = _make_orchestrator(fg)
    orch.hands.uia.is_available.return_value = True
    orch.hands.uia.find_window_handle.return_value = 303
    draft_box = types.SimpleNamespace(
        CurrentHasKeyboardFocus=True,
        GetCurrentPattern=lambda _pid: types.SimpleNamespace(CurrentValue="exact draft A"),
    )
    orch.hands.uia.find_first_control.return_value = {
        "name": "Type a message to Alex",
        "center": (800, 900),
        "rect": (700, 880, 950, 920),
        "element": draft_box,
    }
    def _wa_rect(_hwnd, ptr):
        ptr._obj.left, ptr._obj.top, ptr._obj.right, ptr._obj.bottom = 0, 0, 1920, 1080
        return True
    orch.hands._user32.GetWindowRect.side_effect = _wa_rect

    # 1. Synthetic Enter binds exact draft & blocks when ONLY draft changes (recipient & HWND stay identical!)
    orch.llm.chat_stream.side_effect = [
        iter(['<ACTION>type: exact draft A</ACTION>Drafted.']),
        iter(['Done.']),
    ]
    t1 = orch.process_text_turn("Send Alex exact draft A")
    assert t1["status"] == "awaiting_approval"
    pending = orch.approvals.peek()
    assert pending.expected_draft == "exact draft A"
    assert pending.expected_recipient == "Alex"
    assert pending.expected_hwnd == 303
    assert pending.expected_pid == 3333

    orch.hands._user32.keybd_event.reset_mock()
    draft_box.GetCurrentPattern = lambda _pid: types.SimpleNamespace(CurrentValue="TAMPERED DRAFT B")
    orch.process_text_turn("yes")
    # Enter key (VK_RETURN = 13) must NOT have been pressed!
    assert not any(c.args[0] == 0x0D for c in orch.hands._user32.keybd_event.call_args_list)

    # 2. Same draft, ONLY recipient changes -> must ALSO block Enter!
    orch2 = _make_orchestrator(dict(fg))
    orch2.hands.uia = orch.hands.uia
    orch2.hands._user32.GetWindowRect.side_effect = _wa_rect
    draft_box.GetCurrentPattern = lambda _pid: types.SimpleNamespace(CurrentValue="exact draft A")
    orch2.llm.chat_stream.side_effect = [iter(['<ACTION>type: exact draft A</ACTION>Drafted.']), iter(['Done.'])]
    assert orch2.process_text_turn("Send Alex exact draft A")["status"] == "awaiting_approval"
    orch2.hands._user32.keybd_event.reset_mock()
    orch2.hands.uia.find_first_control.return_value["name"] = "Type a message to Bob"
    orch2.process_text_turn("yes")
    assert not any(c.args[0] == 0x0D for c in orch2.hands._user32.keybd_event.call_args_list)

    # 3. Unidentified foreground (hwnd=None, pid=None on real/configured foreground probe) blocks Enter after approval
    fg_missing = {"hwnd": None, "pid": None, "title": "", "process": "", "conversation": "", "uncertain": True}
    orch3 = _make_orchestrator(fg_missing)
    gate = orch3.action_gate
    store = orch3.approvals
    send_call = parse_action("hotkey: enter", source="approval")
    v = gate.check(send_call, TurnContext(has_typed=True, is_messaging_turn=True))
    p = PendingApproval.from_verdict(v, bind_foreground=False)
    store.set(p)
    store.take()
    auth = store.authorize(p, send_call, confirmed=True)
    res_unid = gate.execute(send_call, p, authorization=auth, approval_store=store, hands=orch3.hands, ctx=TurnContext(confirmed=True))
    assert res_unid["success"] is False and res_unid["denied"] is True


def test_21_same_path_file_replacement_blocks_txt_docx_and_reroute_overwrite():
    with tempfile.TemporaryDirectory() as tmpdir:
        txt_p = os.path.join(tmpdir, "note.txt")
        with open(txt_p, "w", encoding="utf-8") as f:
            f.write("original txt")
        orig_txt_id = get_file_identity(txt_p)
        reroute_src = os.path.join(tmpdir, "reroute.txt")
        with open(reroute_src, "w", encoding="utf-8") as f:
            f.write("reroute source")

        hands = DesktopController(uia=None)
        gate = ActionGate()
        store = ApprovalStore()
        call_txt = parse_action(f"write_file: {txt_p} | attacker overwrite")
        verdict_txt = gate.check(call_txt, TurnContext(tainted=True))
        pending_txt = PendingApproval.from_verdict(
            verdict_txt,
            target=txt_p,
            overwrite_confirmed_path=txt_p,
            expected_file_identity=orig_txt_id,
        )
        store.set(pending_txt)
        store.take()
        auth_txt = store.authorize(pending_txt, call_txt, confirmed=True)

        # Simulate external replacement at the EXACT same path after approval!
        with open(txt_p, "w", encoding="utf-8") as f:
            f.write("NEW USER DATA AT SAME PATH")
        res_txt = gate.execute(call_txt, pending_txt, authorization=auth_txt, approval_store=store, hands=hands)
        assert res_txt["success"] is False
        with open(txt_p, "r", encoding="utf-8") as f:
            assert f.read() == "NEW USER DATA AT SAME PATH"

        # DOCX same-path atomic overwrite check directly in _save_docx
        docx_p = os.path.join(tmpdir, "report.docx")
        hands._save_docx(docx_p, "Title", "First version body content", allow_overwrite=False)
        docx_id = get_file_identity(docx_p)
        # The file is replaced at the same path after approval (a bound, legitimate overwrite here)
        hands._save_docx(docx_p, "Title", "Replacement body content", allow_overwrite=True, expected_file_identity=docx_id)
        res_docx = hands.create_word_report(f"{docx_p} | Title | Evil overwrite", confirmed=True, allow_overwrite=True, expected_file_identity=docx_id)
        assert res_docx["success"] is False

        # Downloads reroute binds destination file identity on prompt & rejects replacement
        dl_dir = os.path.join(tmpdir, "Downloads")
        os.makedirs(dl_dir, exist_ok=True)
        dl_file = os.path.join(dl_dir, "reroute.txt")
        with open(dl_file, "w", encoding="utf-8") as f:
            f.write("existing download")
        def _fake_home(p):
            return os.path.join(tmpdir, p[2:]) if p.startswith(("~/", "~\\")) else p

        with patch("tanvi.agent.approval_flow.os.path.expanduser", side_effect=_fake_home), \
             patch("tanvi.agent.approvals.os.path.expanduser", side_effect=_fake_home), \
             patch("tanvi.actions.write_paths.os.path.expanduser", side_effect=_fake_home):
            orch = _make_orchestrator()
            orch.hands = hands
            c_dl = parse_action(f"write_file: {reroute_src} | new body")
            orch._set_pending_permission({"action_type": "write_file", "target": reroute_src, "param": f"{reroute_src} | new body", "call": c_dl})
            assert orch._execute_pending_permission("yes, save it in downloads") is True
            armed_dl = orch.approvals.peek()
            assert armed_dl is not None and armed_dl.expected_file_identity == get_file_identity(dl_file)
            # Replace Downloads file before final yes -> must cancel!
            with open(dl_file, "w", encoding="utf-8") as f:
                f.write("REPLACED DOWNLOAD")
            orch.llm.chat_stream.return_value = iter(["Cancelled."])
            assert orch._execute_pending_permission("yes") is True
            with open(dl_file, "r", encoding="utf-8") as f:
                assert f.read() == "REPLACED DOWNLOAD"


def test_22_close_application_respects_selected_pid_create_time_and_force_gate():
    mock_uia = MagicMock()
    mock_uia.is_available.return_value = True
    mock_uia.get_open_windows.return_value = [
        {"hwnd": 1001, "pid": 10, "process": "notepad.exe", "title": "A - Notepad"},
        {"hwnd": 2002, "pid": 20, "process": "notepad.exe", "title": "B - Notepad"},
    ]
    mock_uia.close_window.return_value = {"success": True, "verified": True}

    p10 = MagicMock(pid=10, info={"pid": 10, "name": "notepad.exe"})
    p10.create_time.return_value = 1000.0
    p20 = MagicMock(pid=20, info={"pid": 20, "name": "notepad.exe"})
    p20.create_time.return_value = 2000.0

    ctrl = DesktopController(uia=mock_uia)
    # Selecting pid=10 must close ONLY hwnd 1001 (NOT hwnd 2002 belonging to PID 20!)
    with patch("psutil.process_iter", side_effect=[[p10, p20], [p20]]), patch("psutil.wait_procs", return_value=([p10], [])):
        res = ctrl.close_application("notepad | pid=10", confirmed=True)
    assert res["success"] is True
    mock_uia.close_window.assert_called_once_with(1001)
    p20.terminate.assert_not_called()

    # Generic confirmed=True with 2 instances and no pid/all STILL refuses to kill both cleanly
    with patch("psutil.process_iter", return_value=[p10, p20]):
        res_amb = ctrl.close_application("notepad", confirmed=True)
    assert res_amb["success"] is False and res_amb.get("multiple_instances") is True
    p10.terminate.assert_not_called()
    p20.terminate.assert_not_called()

    # Mismatched create_time (PID reused by newer process) refuses termination!
    p10_reused = MagicMock(pid=10, info={"pid": 10, "name": "notepad.exe"})
    p10_reused.create_time.return_value = 9999.0
    ctrl_no_uia = DesktopController(uia=None)
    with patch("psutil.process_iter", return_value=[p10_reused]):
        res_ct = ctrl_no_uia.close_application(
            "notepad | pid=10", confirmed=True, force=True,
            expected_process_pids=(10,), expected_process_create_times=(1000.0,),
        )
    assert res_ct["success"] is False
    p10_reused.terminate.assert_not_called()


def test_23_emergency_cancel_halts_between_individual_whatsapp_operations():
    hands = DesktopController(uia=MagicMock(is_available=lambda: True))
    hands.open_application = lambda _a: {"success": True}
    hands._bring_window_to_foreground = lambda _q: 123
    hands.get_active_window = lambda: {"active_hwnd": 123, "active_title": "WhatsApp", "active_process": "WhatsApp.exe"}

    panicked = {"flag": False}

    def _press_hk_panic(keys, **kw):
        if keys == "ctrl+f":
            panicked["flag"] = True  # Panic triggered RIGHT during Ctrl+F!
        return {"success": True}

    hands.press_hotkey = MagicMock(side_effect=_press_hk_panic)
    hands._press_key = MagicMock()
    hands.type_text = MagicMock(return_value={"success": True})

    res_draft = hands.whatsapp_draft("Alex | Hello", abort_check=lambda: panicked["flag"])
    assert res_draft["success"] is False and res_draft.get("aborted") is True
    # Only ctrl+f ran; ctrl+a, VK_BACK, type_text, VK_DOWN, VK_RETURN were ALL stopped!
    assert [c.args[0] for c in hands.press_hotkey.call_args_list] == ["ctrl+f"]
    hands._press_key.assert_not_called()
    hands.type_text.assert_not_called()

    panicked["flag"] = False
    hands.press_hotkey.reset_mock()
    res_open = hands.whatsapp_open("Alex", abort_check=lambda: panicked["flag"])
    assert res_open["success"] is False and res_open.get("aborted") is True
    assert [c.args[0] for c in hands.press_hotkey.call_args_list] == ["ctrl+f"]
    hands._press_key.assert_not_called()
    hands.type_text.assert_not_called()


def test_24_uncertain_uia_set_value_timeout_never_falls_back_or_retries():
    uia = WindowsUIAutomation.__new__(WindowsUIAutomation)
    uia._is_ready = True
    uia.uia = MagicMock()
    val_pat = MagicMock()
    val_pat.SetValue.side_effect = RuntimeError("COM timeout after SetValue")
    punk = MagicMock()
    punk.QueryInterface.return_value = val_pat
    el = MagicMock()
    el.CurrentIsEnabled = True
    el.CurrentIsPassword = False
    el.GetCurrentPattern.return_value = punk

    uia._resolve_target_control_with_status = lambda win, tgt, control_type=None: (
        {"name": "Input", "type": "Edit", "automation_id": "in1", "center": (100, 100), "element": el},
        "",
        "",
    )
    hands = DesktopController(uia=uia)
    hands.type_text = MagicMock()
    res = hands.uia_type("App | Input | secret")
    assert res["success"] is False
    assert res.get("uncertain") is True
    el.SetFocus.assert_not_called()
    hands.type_text.assert_not_called()


def test_25_approved_unverified_launch_blocks_resumed_typing_in_approval_flow():
    orch = _make_orchestrator()
    orch.hands.open_application = MagicMock(return_value={"success": True, "verified": False, "status": "dispatched", "message": "Unverified"})
    # Execute remaining queue after approved unverified open_app: [open_app, type]
    c_open = parse_action("open_app: notepad")
    c_type = parse_action("type: sensitive text")
    v_open = ActionGate().check(c_open, TurnContext(tainted=True))
    orch._set_pending_permission(
        v_open,
        user_goal="open notepad and type",
        remaining_actions=(c_type,),
        tainted=True,
    )
    orch.hands._user32.keybd_event.reset_mock()
    orch.llm.chat_stream.return_value = iter(["Stopped."])
    assert orch._execute_pending_permission("yes") is True
    orch.hands._user32.keybd_event.assert_not_called()


def test_26_mouse_fails_when_getcursorpos_unavailable_no_mock_bypass():
    hands = DesktopController(uia=None, multitasking_shield=False)
    hands._user32 = MagicMock()
    hands._user32.GetSystemMetrics.side_effect = lambda idx: 1920 if idx in (0, 78) else (1080 if idx in (1, 79) else 0)
    hands._user32.SetCursorPos.return_value = True
    hands._user32.GetCursorPos.return_value = False  # Simulate GetCursorPos failure!

    res_click = hands.click_screen("raw: 400, 400")
    assert res_click["success"] is False and res_click["verified"] is False
    hands._user32.mouse_event.assert_not_called()

    res_scroll = hands.scroll_screen("down, 3, 400, 400")
    assert res_scroll["success"] is False and res_scroll["verified"] is False
    hands._user32.mouse_event.assert_not_called()


def test_27_clipboard_module_constant_and_sequence_owned_restore():
    # 1. get_clipboard reads Unicode text without CF_UNICODETEXT NameError
    mock_u32 = MagicMock()
    mock_k32 = MagicMock()
    mock_u32.OpenClipboard.return_value = 1
    mock_u32.GetClipboardData.return_value = 555
    mock_k32.GlobalLock.return_value = 777
    with patch("tanvi.actions.common._user32", mock_u32), \
         patch("tanvi.actions.common._kernel32", mock_k32), \
         patch("tanvi.actions.common.ctypes.wstring_at", return_value="user_prior_clip"):
        assert get_clipboard() == "user_prior_clip"
    mock_u32.GetClipboardData.assert_called_once_with(13)  # CF_UNICODETEXT == 13

    # 2. Restores the prior clipboard ONLY through the ownership-checked restore (token + exact text);
    #    an intervening user copy is never overwritten (behaviour covered end-to-end in
    #    tests/test_remaining_corrections.py::test_06*).
    hands = DesktopController(uia=None)
    hands._user32 = MagicMock()
    hands._user32.GetForegroundWindow.return_value = 100
    with patch("tanvi.actions.input_ctrl.get_clipboard", return_value="user_prior_clip"), \
         patch("tanvi.actions.input_ctrl.set_clipboard", return_value=True) as mock_set, \
         patch("tanvi.actions.input_ctrl.clipboard_owned_by", return_value=True), \
         patch("tanvi.actions.input_ctrl.restore_clipboard_if_owned", return_value=False) as mock_restore:
        res = hands.type_text("hello")
    assert res["success"] is True
    assert mock_set.call_count == 1  # only the initial owned write; restore never uses a blind set
    token = mock_set.call_args.kwargs["owner_token"]
    assert token
    mock_restore.assert_called_once_with(token, "hello", "user_prior_clip")


def test_28_missing_required_tool_arguments_rejected_everywhere():
    with pytest.raises(ValueError):
        from_native_call({"name": "delete_file", "args": {}})
    with pytest.raises(ValueError):
        from_native_call({"name": "type", "args": {"param": "   "}})

    gate = ActionGate()
    v = gate.check("delete_file:")
    assert v.decision is Decision.DENY
    assert v.rule_id == "fail_closed.missing_required_arg"

    hands = DesktopController(uia=None)
    res = hands.execute_action("click: ")
    assert res["success"] is False


def test_29_action_gate_execute_no_missing_tuple_annotation():
    src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src", "tanvi", "safety", "gate.py")
    src = open(src_path, "r", encoding="utf-8").read()
    assert "from typing import " in src and "Tuple" in src.splitlines()[15]
