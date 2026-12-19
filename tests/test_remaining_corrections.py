"""
tests/test_remaining_corrections.py — Regression tests for the "TANVI remaining corrections" list:
P0 #1 UI approval binding, #2 message confirmation, #3 forced termination, #4 wrong-window input,
#5 overwrite safety; P1 #6 clipboard ownership, #7 unreadable UIA readback, #8 CI foreground fixture.
All desktop, process, and clipboard I/O is mocked.
"""

import os
import tempfile
import threading
from unittest.mock import MagicMock, patch

import pytest

from tanvi.actions.call import parse_action
from tanvi.actions.controller import DesktopController
from tanvi.agent.approvals import ApprovalStore, PendingApproval
from tanvi.agent.action_runner import StepStatus
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.safety.gate import ActionGate
from tanvi.safety.verdict import Decision, TurnContext


def _fg(hwnd=101, pid=500, title="Mail", process="mail.exe", conversation=""):
    return {
        "success": True,
        "active_hwnd": hwnd,
        "active_pid": pid,
        "active_title": title,
        "active_process": process,
        "active_conversation": conversation,
        "uncertain": False,
    }


def _make_orchestrator(hands):
    orch = object.__new__(TanviOrchestrator)
    orch.permission_ttl_seconds = 45.0
    orch.native_tools_enabled = True
    orch.hud = None
    orch.panic_monitor = None
    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()
    orch.hands = hands
    orch.approvals = ApprovalStore()
    orch.action_gate = ActionGate(dry_run=False, hands=hands, approval_store=orch.approvals)
    return orch


def _authorize(store, approval, call):
    store.set(approval)
    assert store.take() is approval
    auth = store.authorize(approval, call, confirmed=True)
    assert auth is not None
    return auth


# ---------------------------------------------------------------------------
# P0 #1 — UI approval binding fails open
# ---------------------------------------------------------------------------

_DELETE_BTN = {
    "ref": "@e1", "name": "Delete", "type": "Button", "automation_id": "btnDelete",
    "enabled": True, "is_password": False, "is_sensitive": False,
    "hwnd": 101, "window_title": "Mail", "generation": 3,
}


def test_01a_runner_refuses_approval_when_second_ref_lookup_fails():
    uia = MagicMock()
    uia.is_available.return_value = True
    calls = {"n": 0}

    def lookup(ref, window_identifier=None):
        calls["n"] += 1
        return dict(_DELETE_BTN) if calls["n"] == 1 else None  # gate lookup OK, binding lookup fails

    uia.get_control_by_ref.side_effect = lookup
    hands = DesktopController(uia=uia)
    hands.get_foreground_window_info = lambda: _fg()
    hands.execute_action = MagicMock(return_value={"success": True})
    orch = _make_orchestrator(hands)

    res = orch._get_runner().run([parse_action("uia_click: Mail | @e1")], "delete that mail", b"img", 1)

    assert res.status is StepStatus.ERROR
    assert orch.approvals.peek() is None
    hands.execute_action.assert_not_called()


def test_01b_runner_refuses_approval_when_ref_lookup_raises_or_lacks_generation():
    for bad in (RuntimeError("COM"), {**_DELETE_BTN, "generation": None}):
        uia = MagicMock()
        uia.is_available.return_value = True
        calls = {"n": 0}

        def lookup(ref, window_identifier=None, _bad=bad):
            calls["n"] += 1
            if calls["n"] == 1:
                return dict(_DELETE_BTN)
            if isinstance(_bad, Exception):
                raise _bad
            return _bad

        uia.get_control_by_ref.side_effect = lookup
        hands = DesktopController(uia=uia)
        hands.get_foreground_window_info = lambda: _fg()
        orch = _make_orchestrator(hands)
        res = orch._get_runner().run([parse_action("uia_click: Mail | @e1")], "delete that mail", b"img", 1)
        assert res.status is StepStatus.ERROR
        assert orch.approvals.peek() is None


def test_01c_execute_never_reconstructs_missing_ui_identity():
    uia = MagicMock()
    uia.is_available.return_value = True
    uia.get_control_by_ref.return_value = dict(_DELETE_BTN)
    uia.click_control.return_value = {"success": True}
    hands = DesktopController(uia=uia)
    hands.get_foreground_window_info = lambda: _fg()
    hands.execute_action = MagicMock(return_value={"success": True})

    gate = ActionGate()
    store = ApprovalStore()
    call = parse_action("uia_click: Mail | @e1")
    ctx = TurnContext(active_hwnd=101, active_pid=500, active_window_title="Mail", active_process="mail.exe")
    verdict = gate.check(call, ctx, uia=uia)
    assert verdict.decision is Decision.NEEDS_APPROVAL

    # Approval created WITHOUT element identity (the old fail-open path)
    pending = PendingApproval.from_verdict(
        verdict, expected_hwnd=101, expected_pid=500, active_window_title="Mail", active_process="mail.exe",
    )
    auth = _authorize(store, pending, call)

    # The snapshot refreshes and @e1 now names a different control
    uia.get_control_by_ref.return_value = {**_DELETE_BTN, "name": "Archive", "automation_id": "btnArchive", "generation": 4}
    res = gate.execute(call, pending, authorization=auth, approval_store=store, hands=hands, ctx=ctx)

    assert res["success"] is False
    assert res.get("rule_id") == "fail_closed.ui_identity_unbound"
    hands.execute_action.assert_not_called()


# ---------------------------------------------------------------------------
# P0 #2 — Message confirmation must verify focus, recipient, conversation, draft, control
# ---------------------------------------------------------------------------

def _whatsapp_hands(state):
    uia = MagicMock()
    uia.is_available.side_effect = lambda: state["uia"]
    hands = DesktopController(uia=uia)
    hands.get_foreground_window_info = lambda: _fg(hwnd=900, pid=77, title="WhatsApp", process="whatsapp.exe")
    class _MsgBox:
        @property
        def CurrentHasKeyboardFocus(self):
            return state["focus"]

    el = _MsgBox()
    hands._inspect_whatsapp_chat_box = lambda: (
        {"name": "Type a message to Alex Kumar", "center": (900, 900)}, state["recipient"], el,
    )
    hands._read_element_text = lambda _el: state["text"]
    hands.execute_action = MagicMock(return_value={"success": True, "message": "pressed"})
    return hands


def _arm_send(state, hotkey):
    hands = _whatsapp_hands(state)
    orch = _make_orchestrator(hands)
    res = orch._get_runner().run(
        [parse_action(f"hotkey: {hotkey}")], "message Alex hi there", b"img", 1, turn_has_typed=True,
    )
    return orch, hands, res


def _approve_and_execute(orch, hands):
    approval = orch.approvals.take()
    assert approval is not None
    orch.approvals.set(approval)
    taken = orch.approvals.take()
    call = taken.call
    auth = orch.approvals.authorize(taken, call, confirmed=True)
    assert auth is not None
    return orch.action_gate.execute(call, taken, authorization=auth, approval_store=orch.approvals, hands=hands)


@pytest.mark.parametrize("hotkey", ["enter", "ctrl+enter"])
def test_02a_send_approval_binds_full_identity_and_executes_when_unchanged(hotkey):
    state = {"uia": True, "focus": True, "recipient": "Alex Kumar", "text": "hi there"}
    orch, hands, res = _arm_send(state, hotkey)
    assert res.status is StepStatus.PERMISSION
    pending = orch.approvals.peek()
    assert pending.expected_draft == "hi there"
    assert pending.expected_recipient == "Alex Kumar"
    assert pending.expected_control_name == "Type a message to Alex Kumar"
    out = _approve_and_execute(orch, hands)
    assert out.get("success") is True
    hands.execute_action.assert_called_once()


@pytest.mark.parametrize("hotkey", ["enter", "ctrl+enter"])
@pytest.mark.parametrize("change,expected_rules", [
    ({"focus": False}, {"fail_closed.focus_lost"}),
    ({"text": "hi there, also send my password"}, {"fail_closed.draft_changed"}),
    # The live conversation probe may catch a recipient switch (or unreadable UIA) before the chat-box check
    ({"recipient": "Boss"}, {"fail_closed.recipient_changed", "fail_closed.conversation_changed"}),
    ({"uia": False}, {"fail_closed.send_unverifiable", "fail_closed.conversation_changed"}),
])
def test_02b_send_cancelled_when_focus_draft_recipient_or_uia_changes(hotkey, change, expected_rules):
    state = {"uia": True, "focus": True, "recipient": "Alex Kumar", "text": "hi there"}
    orch, hands, res = _arm_send(state, hotkey)
    assert res.status is StepStatus.PERMISSION
    state.update(change)
    out = _approve_and_execute(orch, hands)
    assert out.get("success") is False
    assert out.get("rule_id") in expected_rules
    hands.execute_action.assert_not_called()


def test_02c_send_approval_refused_when_draft_cannot_be_verified():
    state = {"uia": False, "focus": True, "recipient": "Alex Kumar", "text": "hi there"}
    orch, hands, res = _arm_send(state, "enter")
    assert res.status is StepStatus.ERROR
    assert orch.approvals.peek() is None
    hands.execute_action.assert_not_called()


def test_02d_unbound_send_approval_is_cancelled_at_execution():
    state = {"uia": True, "focus": True, "recipient": "Alex Kumar", "text": "hi there"}
    hands = _whatsapp_hands(state)
    gate = ActionGate()
    store = ApprovalStore()
    call = parse_action("hotkey: ctrl+enter")
    verdict = gate.check(call, TurnContext(has_typed=True, active_window_title="WhatsApp", active_process="whatsapp.exe"))
    assert verdict.rule_id == "messaging.modified_enter_after_type"
    pending = PendingApproval.from_verdict(verdict, expected_hwnd=900, expected_pid=77, bind_foreground=True)
    auth = _authorize(store, pending, call)
    out = gate.execute(call, pending, authorization=auth, approval_store=store, hands=hands)
    assert out.get("rule_id") == "fail_closed.send_binding_incomplete"
    hands.execute_action.assert_not_called()


# ---------------------------------------------------------------------------
# P0 #3 — Forced application termination needs its own bound approval
# ---------------------------------------------------------------------------

def _notepad_procs():
    p1 = MagicMock(pid=101, info={"pid": 101, "name": "notepad.exe"})
    p1.create_time.return_value = 1000.0
    p2 = MagicMock(pid=102, info={"pid": 102, "name": "notepad.exe"})
    p2.create_time.return_value = 2000.0
    return p1, p2


def test_03a_force_in_model_text_never_terminates_after_one_confirmation():
    p1, p2 = _notepad_procs()
    ctrl = DesktopController(uia=None)
    gate = ActionGate()
    store = ApprovalStore()
    call = parse_action("close_app: notepad | all | force")
    verdict = gate.check(call, TurnContext())
    assert verdict.decision is Decision.NEEDS_APPROVAL
    pending = PendingApproval.from_verdict(verdict)
    assert pending.force_close is False
    auth = _authorize(store, pending, call)
    with patch("psutil.process_iter", return_value=[p1, p2]), patch("psutil.wait_procs", return_value=([], [p1, p2])):
        res = gate.execute(call, pending, authorization=auth, approval_store=store, hands=ctrl)
    p1.terminate.assert_not_called()
    p2.terminate.assert_not_called()
    assert res.get("success") is False
    assert res.get("needs_force_close") is True
    assert "force" not in res.get("param", "").lower()
    assert res.get("expected_process_pids") == (101, 102)


def test_03b_handler_force_kwarg_without_bound_identity_terminates_nothing():
    p1, p2 = _notepad_procs()
    ctrl = DesktopController(uia=None)
    with patch("psutil.process_iter", return_value=[p1, p2]), patch("psutil.wait_procs", return_value=([], [p1, p2])):
        res = ctrl.close_application("notepad | all", confirmed=True, force=True)
        res_pid_only = ctrl.close_application(
            "notepad | all", confirmed=True, force=True, expected_process_pids=(101, 102),
        )
    for r in (res, res_pid_only):
        assert r["success"] is False and r.get("rejected") is True
    p1.terminate.assert_not_called()
    p2.terminate.assert_not_called()


def test_03c_separate_force_approval_terminates_only_bound_processes():
    p1, p2 = _notepad_procs()
    ctrl = DesktopController(uia=None)
    gate = ActionGate()
    store = ApprovalStore()
    call = parse_action("close_app: notepad | all")
    with patch("psutil.process_iter", return_value=[p1, p2]):
        force_req = ctrl.close_application("notepad | all", confirmed=True)
    assert force_req.get("needs_force_close") is True
    force_appr = PendingApproval.from_handler_result(force_req, call)
    assert force_appr.force_close is True
    assert force_appr.expected_process_create_times == (1000.0, 2000.0)
    force_call = force_appr.call
    auth = _authorize(store, force_appr, force_call)
    with patch("psutil.process_iter", side_effect=[[p1, p2], []]), patch("psutil.wait_procs", return_value=([p1, p2], [])):
        res = gate.execute(force_call, force_appr, authorization=auth, approval_store=store, hands=ctrl)
    assert res.get("success") is True
    p1.terminate.assert_called_once()
    p2.terminate.assert_called_once()


def test_03d_force_refused_when_process_identity_or_windows_changed():
    p1, p2 = _notepad_procs()
    reused = MagicMock(pid=102, info={"pid": 102, "name": "notepad.exe"})
    reused.create_time.return_value = 9999.0
    ctrl = DesktopController(uia=None)
    # PID 102 was reused by a different process: it is never terminated (only exact bound identities are)
    with patch("psutil.process_iter", return_value=[p1, reused]), patch("psutil.wait_procs", return_value=([p1], [])):
        ctrl.close_application(
            "notepad | all", confirmed=True, force=True,
            expected_process_pids=(101, 102), expected_process_create_times=(1000.0, 2000.0),
        )
    reused.terminate.assert_not_called()
    p1.terminate.reset_mock()

    uia = MagicMock()
    uia.is_available.return_value = True
    uia.get_open_windows.return_value = [{"hwnd": 555, "pid": 101, "process": "notepad.exe", "title": "new - Notepad"}]
    ctrl_uia = DesktopController(uia=uia)
    with patch("psutil.process_iter", return_value=[p1]):
        res_win = ctrl_uia.close_application(
            "notepad | pid=101", confirmed=True, force=True,
            expected_process_pids=(101,), expected_process_create_times=(1000.0,), expected_window_handles=(444,),
        )
    assert res_win["success"] is False
    p1.terminate.assert_not_called()
    uia.close_window.assert_not_called()


# ---------------------------------------------------------------------------
# P0 #4 — Physical input must stay bound to the intended window
# ---------------------------------------------------------------------------

from tanvi.actions.common import VK_DOWN, VK_RETURN  # noqa: E402


class _Box:
    def __init__(self, focused=True):
        self.CurrentHasKeyboardFocus = focused


def _whatsapp_nav_hands(focus=True):
    fg = {"hwnd": 900, "pid": 77, "title": "WhatsApp", "process": "WhatsApp.exe"}
    uia = MagicMock()
    uia.is_available.return_value = True
    uia.find_window_handle.return_value = 900
    hands = DesktopController(uia=uia)
    hands.open_application = lambda app: {"success": True}
    hands._bring_window_to_foreground = lambda title: 900
    hands.get_foreground_window_info = lambda: {
        "success": True, "active_hwnd": fg["hwnd"], "active_pid": fg["pid"],
        "active_title": fg["title"], "active_process": fg["process"], "uncertain": False,
    }
    hands.get_active_window = hands.get_foreground_window_info
    hands.press_hotkey = MagicMock(return_value={"success": True})
    hands.type_text = MagicMock(return_value={"success": True})
    hands.click_screen = MagicMock(return_value={"success": True})
    box = _Box(focus)
    hands._inspect_whatsapp_chat_box = lambda: ({"name": "Type a message to Alex", "center": (900, 900)}, "Alex", box)
    hands._read_element_text = lambda _el: "hi"
    pressed = []

    def press(vk):
        pressed.append(vk)
        if vk == VK_DOWN:
            # Another application grabs the foreground right after the contact selection key
            fg.update(hwnd=555, pid=556, title="Untitled - Notepad", process="notepad.exe")

    hands._press_key = press
    return hands, fg, pressed


@pytest.mark.parametrize("action", ["whatsapp_draft: Alex | hi", "whatsapp_open: Alex"])
def test_04a_enter_not_sent_after_foreground_switch_during_whatsapp_navigation(action):
    hands, _fg_state, pressed = _whatsapp_nav_hands()
    res = hands.execute_action(action)
    assert res["success"] is False
    assert VK_DOWN in pressed
    assert VK_RETURN not in pressed
    typed = [c.args[0] for c in hands.type_text.call_args_list]
    assert "hi" not in typed


def test_04b_draft_not_typed_when_message_box_lacks_focus():
    hands, fg_state, pressed = _whatsapp_nav_hands(focus=False)
    hands._press_key = lambda vk: pressed.append(vk)  # no foreground switch in this case
    res = hands.execute_action("whatsapp_draft: Alex | hi")
    assert res["success"] is False
    typed = [c.args[0] for c in hands.type_text.call_args_list]
    assert "hi" not in typed


def test_04c_running_process_alone_is_not_launch_readiness():
    hands = DesktopController(uia=None)
    hands.get_foreground_window_info = lambda: {
        "success": True, "active_hwnd": 555, "active_pid": 556, "active_title": "notes.txt - Code",
        "active_process": "code.exe", "uncertain": False,
    }
    out = hands._confirm_launch_foreground("notepad", {"success": True, "verified": True, "message": "Opened notepad."})
    assert out["verified"] is False
    assert "window_hwnd" not in out

    hands.get_foreground_window_info = lambda: {
        "success": True, "active_hwnd": 4242, "active_pid": 4343, "active_title": "Untitled - Notepad",
        "active_process": "Notepad.exe", "uncertain": False,
    }
    out_ok = hands._confirm_launch_foreground("notepad", {"success": True, "verified": True, "message": "Opened notepad."})
    assert out_ok["verified"] is True
    assert out_ok["window_hwnd"] == 4242 and out_ok["window_pid"] == 4343


def test_04d_dependent_typing_blocked_when_launched_window_is_not_in_front():
    from tanvi.agent.action_runner import dependent_input_blocked_reason, launch_binding_from_result

    hands = MagicMock()
    hands.get_foreground_window_info = lambda: {
        "success": True, "active_hwnd": 555, "active_pid": 556, "active_title": "notes.txt - Code",
        "active_process": "code.exe", "uncertain": False,
    }
    open_call = parse_action("open_app: notepad")
    verified = {"success": True, "verified": True, "window_hwnd": 4242, "window_pid": 4343, "window_process": "notepad.exe"}
    remaining = [parse_action("type: hello")]
    assert dependent_input_blocked_reason(open_call, verified, remaining, hands=hands)
    # Unverified / identity-less launches never allow dependent typing either
    assert dependent_input_blocked_reason(open_call, {"success": True}, remaining, hands=hands)
    assert dependent_input_blocked_reason(open_call, {"success": True, "verified": True}, remaining, hands=hands)

    # Resumed runs re-check the bound launch window immediately before each input action
    hands.execute_action = MagicMock(return_value={"success": True})
    orch = _make_orchestrator(hands)
    res = orch._get_runner().run(
        remaining, "type hello", b"img", 1, launch_binding=launch_binding_from_result(open_call, verified),
    )
    assert res.status is StepStatus.ERROR
    hands.execute_action.assert_not_called()


# ---------------------------------------------------------------------------
# P0 #5 — Overwrite must never destroy the original
# ---------------------------------------------------------------------------

from tanvi.actions.write_paths import atomic_overwrite_if_unchanged, get_file_identity  # noqa: E402


def _no_temp_files(folder):
    return not [n for n in os.listdir(folder) if n.startswith(".tanvi_tmp_")]


def test_05a_disk_full_during_overwrite_preserves_original():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "notes.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("ORIGINAL IMPORTANT DATA")
        ident = get_file_identity(path)
        disk_full = OSError(28, "No space left on device")
        with patch("os.write", side_effect=disk_full), patch("os.fsync", side_effect=disk_full):
            ok, msg = atomic_overwrite_if_unchanged(path, "new content " * 100, ident)
        assert ok is False
        with open(path, encoding="utf-8") as f:
            assert f.read() == "ORIGINAL IMPORTANT DATA"
        assert _no_temp_files(d)


def test_05b_identity_revalidated_immediately_before_replace():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "notes.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("ORIGINAL")
        ident = get_file_identity(path)
        changed = (ident[0], ident[1], ident[2] + 1, ident[3] + 1)
        with patch("tanvi.actions.write_paths.get_file_identity", side_effect=[ident, changed]):
            ok, _ = atomic_overwrite_if_unchanged(path, "REPLACED", ident)
        assert ok is False
        with open(path, encoding="utf-8") as f:
            assert f.read() == "ORIGINAL"
        assert _no_temp_files(d)

        ok2, _ = atomic_overwrite_if_unchanged(path, "REPLACED", ident)
        assert ok2 is True
        with open(path, encoding="utf-8") as f:
            assert f.read() == "REPLACED"
        assert _no_temp_files(d)


def test_05c_overwrite_without_approved_identity_is_rejected():
    ctrl = DesktopController(uia=None)
    ctrl.open_file = lambda *a, **k: {"success": True}
    with tempfile.TemporaryDirectory() as d:
        txt = os.path.join(d, "keep.txt")
        with open(txt, "w", encoding="utf-8") as f:
            f.write("KEEP ME")
        res = ctrl.write_file(f"{txt} | overwritten", confirmed=True, allow_overwrite=True)
        assert res["success"] is False
        with open(txt, encoding="utf-8") as f:
            assert f.read() == "KEEP ME"

        docx = os.path.join(d, "keep.docx")
        ctrl._save_docx(docx, "Title", "Original body text " * 20, allow_overwrite=False)
        before = get_file_identity(docx)
        with pytest.raises(ValueError):
            ctrl._save_docx(docx, "Title", "Replacement body " * 20, allow_overwrite=True)
        assert get_file_identity(docx) == before
        assert _no_temp_files(d)


# ---------------------------------------------------------------------------
# P1 #6 — Clipboard ownership is established during the write and checked before paste/restore
# ---------------------------------------------------------------------------

import ctypes  # noqa: E402

from tanvi.actions import common as common_mod  # noqa: E402

VK_V = 0x56
CF_TEXT_U = 13


class _FakeClipboard:
    """In-memory model of the Win32 clipboard driving the real common.py clipboard functions."""

    def __init__(self, initial):
        self.formats = {CF_TEXT_U: (initial + "\0").encode("utf-16le")}
        self.mem = {}
        self.next_handle = 1000
        self.is_open = False
        self.on_close = None

    def text(self):
        raw = self.formats.get(CF_TEXT_U)
        return raw.decode("utf-16le").split("\0")[0] if raw else None

    def user_copy(self, text):
        self.formats = {CF_TEXT_U: (text + "\0").encode("utf-16le")}

    # user32
    def OpenClipboard(self, _h):
        if self.is_open:
            return 0
        self.is_open = True
        return 1

    def CloseClipboard(self):
        self.is_open = False
        hook, self.on_close = self.on_close, None
        if hook:
            hook()
        return 1

    def EmptyClipboard(self):
        self.formats = {}
        return 1

    def SetClipboardData(self, fmt, h):
        self.formats[fmt] = bytes(self.mem[h])
        return h

    def GetClipboardData(self, fmt):
        if fmt not in self.formats:
            return 0
        h = self._alloc(len(self.formats[fmt]))
        self.mem[h][:] = self.formats[fmt]
        return h

    def IsClipboardFormatAvailable(self, fmt):
        return int(fmt in self.formats)

    def RegisterClipboardFormatW(self, _name):
        return 0xC123

    # kernel32
    def _alloc(self, n):
        self.next_handle += 1
        self.mem[self.next_handle] = bytearray(n)
        return self.next_handle

    def GlobalAlloc(self, _flags, n):
        return self._alloc(n)

    def GlobalLock(self, h):
        return h

    def GlobalUnlock(self, _h):
        return 1

    def GlobalFree(self, _h):
        return 0

    def memmove(self, dst, src, n):
        self.mem[dst][:n] = bytes(src)[:n]

    def wstring_at(self, p):
        return bytes(self.mem[p]).decode("utf-16le").split("\0")[0]


def _typing_hands():
    hands = DesktopController(uia=None)
    hands._user32 = MagicMock()
    hands._user32.GetForegroundWindow.return_value = 100
    hands._emit_hud_cursor = lambda *a, **k: None
    return hands


def _patched_clipboard(fake):
    return [
        patch.object(common_mod, "_user32", fake),
        patch.object(common_mod, "_kernel32", fake),
        patch.object(common_mod, "_owner_format_id", 0),
        patch.object(ctypes, "memmove", fake.memmove),
        patch.object(ctypes, "wstring_at", fake.wstring_at),
    ]


def _run_typing(fake, hands, text="TANVI DRAFT"):
    patches = _patched_clipboard(fake)
    for p in patches:
        p.start()
    try:
        return hands.type_text(text)
    finally:
        for p in reversed(patches):
            p.stop()


def _paste_presses(hands):
    return [c for c in hands._user32.keybd_event.call_args_list if c.args[0] == VK_V]


def test_06a_user_copy_right_after_tanvi_write_is_never_pasted_or_erased():
    fake = _FakeClipboard("PREVIOUS")
    hands = _typing_hands()
    state = {"armed": False}
    orig_set = common_mod.set_clipboard

    def set_then_user_copies(text, owner_token=None):
        ok = orig_set(text, owner_token=owner_token)
        if owner_token is not None:
            fake.user_copy("USER SECRET")  # user copies the instant TANVI releases the clipboard
        return ok

    with patch("tanvi.actions.input_ctrl.set_clipboard", side_effect=set_then_user_copies):
        res = _run_typing(fake, hands)
    assert res["success"] is False
    assert _paste_presses(hands) == []
    assert fake.text() == "USER SECRET"


def test_06b_user_copy_after_paste_is_not_overwritten_by_restore():
    fake = _FakeClipboard("PREVIOUS")
    hands = _typing_hands()

    def keybd(vk, _scan, flags, _extra):
        if vk == VK_V and flags:  # V key-up: paste done, user copies before TANVI restores
            fake.user_copy("USER COPY AFTER PASTE")

    hands._user32.keybd_event.side_effect = keybd
    res = _run_typing(fake, hands)
    assert res["success"] is True
    assert fake.text() == "USER COPY AFTER PASTE"


def test_06c_clipboard_restored_when_tanvi_still_owns_it():
    fake = _FakeClipboard("PREVIOUS")
    hands = _typing_hands()
    res = _run_typing(fake, hands)
    assert res["success"] is True
    assert len(_paste_presses(hands)) == 2  # key-down + key-up
    assert fake.text() == "PREVIOUS"


# ---------------------------------------------------------------------------
# P1 #7 — Unreadable UIA readback is uncertain, halts dependents, never retries
# ---------------------------------------------------------------------------

from tanvi.perception.uia import WindowsUIAutomation  # noqa: E402


class _NoneReadbackValuePattern:
    def __init__(self):
        self.set_calls = 0

    def SetValue(self, _txt):
        self.set_calls += 1

    CurrentValue = None


def _uia_with_edit(val_pat):
    el = MagicMock()
    el.CurrentIsEnabled = True
    el.CurrentIsPassword = False
    el.GetCurrentPattern.return_value.QueryInterface.return_value = val_pat
    uia = WindowsUIAutomation.__new__(WindowsUIAutomation)
    uia.uia = MagicMock()
    uia._is_ready = True
    uia._ref_cache = {}
    uia.is_available = lambda: True
    uia.list_controls = MagicMock(return_value=[{
        "ref": "@e1", "name": "Note", "type": "Edit", "automation_id": "note", "enabled": True,
        "is_password": False, "is_sensitive": False, "parent": "App", "ancestors": ["App"],
        "rect": (0, 0, 100, 40), "center": (50, 20), "element": el,
    }])
    return uia


def test_07a_none_readback_is_uncertain_failure():
    val_pat = _NoneReadbackValuePattern()
    uia = _uia_with_edit(val_pat)
    res = uia.set_text("App", "Note", "Important payload")
    assert res["success"] is False
    assert res["uncertain"] is True
    assert res.get("verified") is False
    assert val_pat.set_calls == 1


def test_07b_uncertain_uia_type_halts_dependent_actions_without_retry():
    val_pat = _NoneReadbackValuePattern()
    uia = _uia_with_edit(val_pat)
    hands = DesktopController(uia=uia)
    hands.get_foreground_window_info = lambda: _fg(hwnd=300, pid=301, title="App", process="app.exe")
    hands.type_text = MagicMock(return_value={"success": True})
    hands.press_hotkey = MagicMock(return_value={"success": True})
    orch = _make_orchestrator(hands)
    res = orch._get_runner().run(
        [parse_action("uia_type: App | Note | Important payload"), parse_action("hotkey: ctrl+s")],
        "fill the note and save", b"img", 1,
    )
    assert res.status is StepStatus.ERROR
    assert val_pat.set_calls == 1
    hands.type_text.assert_not_called()
    hands.press_hotkey.assert_not_called()


def test_03e_force_approval_window_binding_reaches_handler_through_gate():
    p1, _ = _notepad_procs()
    uia = MagicMock()
    uia.is_available.return_value = True
    windows = [{"hwnd": 444, "pid": 101, "process": "notepad.exe", "title": "a - Notepad"}]
    uia.get_open_windows.side_effect = lambda: list(windows)
    uia.close_window.return_value = {"success": True}
    ctrl = DesktopController(uia=uia)
    call = parse_action("close_app: notepad")
    with patch("psutil.process_iter", return_value=[p1]), patch("psutil.wait_procs", return_value=([], [p1])):
        force_req = ctrl.close_application("notepad", confirmed=True)
    assert force_req.get("needs_force_close") is True
    force_appr = PendingApproval.from_handler_result(force_req, call)
    assert force_appr.expected_window_handles == (444,)

    # A new window (possibly unsaved work) appears for the same process after the approval
    windows.append({"hwnd": 555, "pid": 101, "process": "notepad.exe", "title": "new - Notepad"})
    store = ApprovalStore()
    auth = _authorize(store, force_appr, force_appr.call)
    with patch("psutil.process_iter", return_value=[p1]), patch("psutil.wait_procs", return_value=([], [p1])):
        res = ActionGate().execute(force_appr.call, force_appr, authorization=auth, approval_store=store, hands=ctrl)
    assert res.get("success") is False
    p1.terminate.assert_not_called()
