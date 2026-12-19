"""
tests/test_app_closing.py — Shared app registry, document-level Word closing, contextual confirmations,
unsaved-changes prompts, outcome reports, and the test-suite safety net. All windows, processes and
UI Automation are faked; nothing real is opened or closed.
"""

import logging
import os
from unittest.mock import MagicMock, patch

import pytest

from tanvi.actions.app_registry import is_document_app_close, process_names_for, resolve_app
from tanvi.actions.controller import DesktopController
from tanvi.agent.approvals import ApprovalStore
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.agent.permissions import classify_confirmation, classify_unsaved_choice, document_close_context
from tanvi.safety.gate import ActionGate
from tanvi.safety.verdict import Decision, TurnContext


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["Word", "word", "Microsoft Word", "MS Word", "WINWORD.EXE", "word documents", "all the Word documents"])
def test_word_aliases_resolve_to_winword(name):
    app = resolve_app(name)
    assert app is not None and app.key == "word"
    assert process_names_for(name) == ("winword.exe",)
    assert app.document_based


@pytest.mark.parametrize("name,proc", [("PowerPoint", "powerpnt.exe"), ("ppt", "powerpnt.exe"), ("Microsoft Excel", "excel.exe")])
def test_office_aliases(name, proc):
    assert proc in process_names_for(name)


def test_unknown_app_falls_back_to_exe_name():
    assert process_names_for("FooBar") == ("foobar.exe",)


def test_launch_uses_registry_for_alias_not_in_lookup(blocked_launches):
    ctrl = DesktopController(uia=None)
    with patch("tanvi.actions.apps.shutil.which", side_effect=lambda c: r"C:\Office\WINWORD.EXE" if c == "winword" else None), \
         patch("tanvi.actions.apps.os.path.exists", return_value=True):
        ctrl._launch_application("Microsoft Word")
    assert blocked_launches and "WINWORD.EXE" in str(blocked_launches[0][1])


def test_explorer_is_never_closed():
    ctrl = DesktopController(uia=None)
    p = MagicMock(pid=10, info={"pid": 10, "name": "explorer.exe"})
    with patch("psutil.process_iter", return_value=[p]):
        res = ctrl.close_application("explorer", confirmed=True)
    assert res["success"] is False
    p.terminate.assert_not_called()


def test_document_closes_are_self_gated_and_others_still_gated():
    gate = ActionGate()
    assert is_document_app_close("Word | all")
    assert gate.check("close_app: Word | all", TurnContext()).decision is Decision.ALLOW  # handler asks with the list
    assert gate.check("close_app: Word", TurnContext(tainted=True)).decision is Decision.ALLOW
    assert gate.check("close_app: notepad", TurnContext()).decision is Decision.NEEDS_APPROVAL


# ---------------------------------------------------------------------------
# Fake Word
# ---------------------------------------------------------------------------

class FakeWord:
    """Document windows {hwnd: (pid, title)}, unsaved set, one modal save prompt at a time."""

    DIALOG = 900

    def __init__(self, docs, unsaved=(), ctimes=None):
        self.docs = dict(docs)
        self.unsaved = set(unsaved)
        self.dialog_for = None
        self.ctimes = ctimes or {}
        self.clicks = []
        self.uia = MagicMock()
        self.uia.is_available.return_value = True
        self.uia.get_open_windows.side_effect = self.windows
        self.uia.close_window.side_effect = self.close_window
        self.uia.list_controls.side_effect = self.list_controls
        self.uia.click_control.side_effect = self.click

    def windows(self):
        out = [{"hwnd": h, "pid": pid, "title": t, "process": "WINWORD.EXE"} for h, (pid, t) in self.docs.items()]
        if self.dialog_for is not None:
            pid = self.docs[self.dialog_for][0]
            out.append({"hwnd": self.DIALOG, "pid": pid, "title": "Microsoft Word", "process": "WINWORD.EXE"})
        return out

    def close_window(self, hwnd):
        if hwnd in self.unsaved:
            self.dialog_for = hwnd
            return {"success": False, "message": "remained open"}
        self.docs.pop(hwnd, None)
        return {"success": True}

    def list_controls(self, hwnd, *a, **k):
        if hwnd == self.DIALOG and self.dialog_for is not None:
            return [{"name": "Save"}, {"name": "Don't Save"}, {"name": "Cancel"}]
        return []

    def click(self, hwnd, label):
        self.clicks.append(label)
        doc = self.dialog_for
        self.dialog_for = None
        if label in ("Save", "Don't Save"):
            self.docs.pop(doc, None)
            self.unsaved.discard(doc)
        return {"success": True}

    def exists(self, hwnd):
        return hwnd in self.docs or (hwnd == self.DIALOG and self.dialog_for is not None)

    def pid_of(self, hwnd):
        if hwnd == self.DIALOG and self.dialog_for is not None:
            return self.docs[self.dialog_for][0]
        return self.docs[hwnd][0] if hwnd in self.docs else 0


@pytest.fixture
def word_env():
    envs = []

    def make(docs, unsaved=(), ctimes=None):
        fw = FakeWord(docs, unsaved, ctimes)
        hands = DesktopController(uia=fw.uia)
        hands._user32 = MagicMock()
        hands._user32.IsWindow.side_effect = fw.exists
        hands.get_foreground_window_info = lambda: {
            "success": True, "active_hwnd": 1, "active_pid": 1, "active_title": "Terminal",
            "active_process": "WindowsTerminal.exe", "uncertain": False,
        }
        p1 = patch("tanvi.actions.apps.win32process.GetWindowThreadProcessId", side_effect=lambda h: (1, fw.pid_of(h)))
        p2 = patch("tanvi.actions.apps.psutil.Process")
        p1.start()
        proc_cls = p2.start()
        proc_cls.side_effect = lambda pid: MagicMock(create_time=MagicMock(return_value=fw.ctimes.get(pid, 1000.0)))
        envs.extend([p1, p2])
        return fw, hands

    yield make
    for p in envs:
        p.stop()


def _orch(hands):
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
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.chat_stream.side_effect = lambda *a, **k: iter([])
    orch._handle_runtime_command = lambda _t: None
    return orch


def _ask_close(orch, param="Word | all"):
    orch.llm.last_tool_calls = [{"name": "close_app", "args": {"param": param}, "id": "c1"}]
    res = orch.process_text_turn("close the word documents")
    orch.llm.last_tool_calls = []
    return res


THREE_DOCS = {101: (500, "notes [Compatibility Mode] - Word"), 102: (500, "report - Word"), 103: (500, "plan - Word")}


# ---------------------------------------------------------------------------
# Document-level closing
# ---------------------------------------------------------------------------

def test_multiple_documents_sharing_one_pid_bound_and_closed_individually(word_env):
    fw, hands = word_env(THREE_DOCS)
    orch = _orch(hands)
    t1 = _ask_close(orch)
    assert t1["status"] == "awaiting_approval"
    pending = orch.approvals.peek()
    assert pending.reason == "Close all 3 Word documents: 'notes', 'report' and 'plan'?"
    assert pending.expected_window_handles == (101, 102, 103)
    assert pending.expected_process_pids == (500,)
    fw.uia.close_window.assert_not_called()  # nothing closed before approval

    orch.process_text_turn("Yes, close all the Word documents")
    assert fw.docs == {}
    assert [c.args[0] for c in fw.uia.close_window.call_args_list] == [101, 102, 103]
    spoken = [c.args[0] for c in orch.tts.speak.call_args_list]
    assert any("Closed 3 Word documents ('notes', 'report' and 'plan')." in s for s in spoken)


def test_multiple_word_processes_each_bound(word_env):
    docs = {201: (600, "a - Word"), 202: (700, "b - Word")}
    fw, hands = word_env(docs, ctimes={600: 10.0, 700: 20.0})
    orch = _orch(hands)
    _ask_close(orch)
    pending = orch.approvals.peek()
    assert pending.expected_process_pids == (600, 700)
    assert pending.expected_process_create_times == (10.0, 20.0)
    orch.process_text_turn("yes")
    assert fw.docs == {}


def test_word_still_running_after_documents_close_is_success_and_never_killed(word_env):
    fw, hands = word_env({101: (500, "notes - Word")})
    orch = _orch(hands)
    word_proc = MagicMock(pid=500, info={"pid": 500, "name": "WINWORD.EXE"})
    with patch("psutil.process_iter", return_value=[word_proc]):
        _ask_close(orch, "Word")
        assert orch.approvals.peek().reason == "Close the Word document 'notes'?"
        orch.process_text_turn("yes")
    word_proc.terminate.assert_not_called()
    word_proc.kill.assert_not_called()
    assert any("Closed 1 Word document ('notes')." in c.args[0] for c in orch.tts.speak.call_args_list)


def test_document_filter_closes_only_named_document(word_env):
    fw, hands = word_env(THREE_DOCS)
    orch = _orch(hands)
    _ask_close(orch, "Word | report")
    assert orch.approvals.peek().expected_window_handles == (102,)
    orch.process_text_turn("yes")
    assert set(fw.docs) == {101, 103}


def test_changed_window_identity_after_approval_is_skipped(word_env):
    fw, hands = word_env(THREE_DOCS)
    orch = _orch(hands)
    _ask_close(orch)
    fw.docs[102] = (999, "someone else - Word")  # handle now belongs to a different process
    orch.process_text_turn("yes")
    assert 102 in fw.docs
    assert any("skipped 'report'" in c.args[0] or "skipped" in c.args[0] for c in orch.tts.speak.call_args_list)


# ---------------------------------------------------------------------------
# Confirmations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    "Yes, close all the Word documents", "yes", "close them", "yes close all of them", "Yes, close all the documents",
])
def test_natural_confirmations_for_multi_document_approval(reply):
    ctx = document_close_context("Word", 3)
    assert classify_confirmation(reply, "close_app", "close_app.documents", **ctx) == "affirmative"


@pytest.mark.parametrize("reply", ["yes close all of them", "close all the Word documents", "yes, both"])
def test_single_document_approval_never_widened_to_all(reply):
    ctx = document_close_context("Word", 1)
    assert classify_confirmation(reply, "close_app", "close_app.documents", **ctx) != "affirmative"


def test_single_document_approval_accepts_plain_and_repeated_confirmation():
    ctx = document_close_context("Word", 1)
    assert classify_confirmation("yes, close the Word document", "close_app", "close_app.documents", **ctx) == "affirmative"


def test_repeated_confirmation_executes_once(word_env):
    fw, hands = word_env(THREE_DOCS)
    orch = _orch(hands)
    _ask_close(orch)
    orch.process_text_turn("yes")
    calls = fw.uia.close_window.call_count
    orch.process_text_turn("yes")
    assert fw.uia.close_window.call_count == calls
    assert orch.approvals.peek() is None


def test_only_one_question_before_closing(word_env):
    fw, hands = word_env(THREE_DOCS)
    orch = _orch(hands)
    t1 = _ask_close(orch)
    assert t1["status"] == "awaiting_approval"
    t2 = orch.process_text_turn("yes")
    assert t2["status"] == "permission_handled"
    assert orch.approvals.peek() is None  # no second confirmation for the same decision


# ---------------------------------------------------------------------------
# Unsaved documents
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reply,expected", [
    ("save it", "save"), ("yes save", "save"), ("don't save", "dont_save"), ("do not save it", "dont_save"),
    ("discard the changes", "dont_save"), ("cancel", "cancel"), ("keep it open", "cancel"),
    ("hmm", None), ("should I save?", None),
])
def test_unsaved_choice_parsing(reply, expected):
    assert classify_unsaved_choice(reply) == expected


def _run_until_prompt(word_env):
    fw, hands = word_env(THREE_DOCS, unsaved={102})
    orch = _orch(hands)
    _ask_close(orch)
    orch.process_text_turn("yes")
    pending = orch.approvals.peek()
    assert pending is not None and pending.rule_id == "close_app.unsaved_changes"
    assert pending.reason == "Closed 1 Word document ('notes'). 'report' has unsaved changes. Should I save it, not save it, or cancel?"
    assert pending.dialog_hwnd == FakeWord.DIALOG
    assert pending.expected_window_handles == (102, 103)
    return fw, orch


@pytest.mark.parametrize("reply,click", [("save it", "Save"), ("don't save", "Don't Save")])
def test_unsaved_prompt_resolved_by_user_then_resumes(word_env, reply, click):
    fw, orch = _run_until_prompt(word_env)
    orch.process_text_turn(reply)
    assert fw.clicks == [click]
    assert fw.docs == {}
    assert any("Closed 2 Word documents ('report' and 'plan')." in c.args[0] for c in orch.tts.speak.call_args_list)


def test_unsaved_prompt_cancel_keeps_remaining_open(word_env):
    fw, orch = _run_until_prompt(word_env)
    orch.process_text_turn("cancel")
    assert fw.clicks == ["Cancel"]
    assert set(fw.docs) == {102, 103}
    assert any("kept 'report' open and left 'plan' open too" in c.args[0] for c in orch.tts.speak.call_args_list)


def test_unclear_reply_to_unsaved_prompt_never_discards(word_env):
    fw, orch = _run_until_prompt(word_env)
    orch.process_text_turn("hmm what")
    assert fw.clicks == []
    assert 102 in fw.docs


def test_plain_yes_is_not_a_save_decision(word_env):
    fw, orch = _run_until_prompt(word_env)
    orch.process_text_turn("yes")
    assert fw.clicks == []


# ---------------------------------------------------------------------------
# Cancellation halfway
# ---------------------------------------------------------------------------

def test_cancellation_halfway_reports_partial_outcome(word_env):
    fw, hands = word_env(THREE_DOCS)
    closes = {"n": 0}
    orig = fw.close_window

    def counting_close(hwnd):
        closes["n"] += 1
        return orig(hwnd)

    fw.uia.close_window.side_effect = counting_close
    res = hands.close_application(
        "Word | all", confirmed=True,
        expected_window_handles=(101, 102, 103), expected_process_pids=(500,), expected_process_create_times=(1000.0,),
        abort_check=lambda: closes["n"] >= 1,
    )
    assert res.get("aborted") is True
    assert set(fw.docs) == {102, 103}
    assert res["message"] == "Closed 1 Word document ('notes'). Stopped before closing 'report' and 'plan'."


# ---------------------------------------------------------------------------
# Test-suite safety net
# ---------------------------------------------------------------------------

def test_suite_never_opens_real_files_or_apps(blocked_launches, tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("x")
    os.startfile(str(doc))
    import subprocess
    import webbrowser

    webbrowser.open("https://example.com")
    subprocess.Popen(["notepad.exe"], creationflags=subprocess.DETACHED_PROCESS)
    kinds = [k for k, _ in blocked_launches]
    assert kinds == ["startfile", "browser", "popen"]


def test_suite_logs_go_to_a_temporary_file():
    from tanvi.utils.logger import DEFAULT_LOG_FILE, _get_shared_file_handler

    handler = _get_shared_file_handler()
    assert os.path.abspath(handler.baseFilename) != os.path.abspath(str(DEFAULT_LOG_FILE))
    assert "tanvi_test_logs_" in handler.baseFilename
    logging.getLogger("x")  # noqa: smoke
