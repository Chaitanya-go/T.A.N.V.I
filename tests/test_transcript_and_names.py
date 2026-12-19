"""
tests/test_transcript_and_names.py — Terminal transcript (console only), WhatsApp name normalization
(invisible marks, '~', emoji, '(You)'), and the "Did you mean ...?" confirmation for partial names.
All desktop, WhatsApp and console I/O is mocked.
"""

import io
import logging
from unittest.mock import MagicMock

import pytest

import tanvi.utils.logger as logger_mod
from tanvi.actions.common import VK_DOWN, VK_RETURN
from tanvi.actions.controller import DesktopController
from tanvi.actions.messaging import _clean_display_name, _partial_name_match, _recipients_match
from tanvi.agent.approvals import ApprovalStore
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.safety.gate import ActionGate


# ---------------------------------------------------------------------------
# Terminal transcript
# ---------------------------------------------------------------------------

@pytest.fixture
def transcript_stream(monkeypatch):
    stream = io.StringIO()
    lg = logger_mod._get_transcript_logger()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    lg.addHandler(handler)
    monkeypatch.delenv("TANVI_HIDE_TRANSCRIPT", raising=False)
    yield stream
    lg.removeHandler(handler)


def test_transcript_shows_full_text_in_terminal(transcript_stream):
    logger_mod.show_transcript("You", "message Chaitanya Joshi hello")
    logger_mod.show_transcript("TANVI", "Did you mean Chaitanya Joshi?")
    out = transcript_stream.getvalue()
    assert "message Chaitanya Joshi hello" in out
    assert "Did you mean Chaitanya Joshi?" in out


def test_transcript_never_reaches_the_log_file():
    lg = logger_mod._get_transcript_logger()
    assert lg.propagate is False
    assert logger_mod._get_shared_file_handler() not in lg.handlers
    assert all(not isinstance(h, logging.FileHandler) for h in lg.handlers)


def test_transcript_can_be_hidden(transcript_stream, monkeypatch):
    monkeypatch.setenv("TANVI_HIDE_TRANSCRIPT", "1")
    logger_mod.show_transcript("You", "private words")
    assert "private words" not in transcript_stream.getvalue()


def test_log_file_stays_redacted_without_diagnostic_flag(monkeypatch):
    monkeypatch.delenv("TANVI_DIAGNOSTIC_LOGGING", raising=False)
    assert logger_mod.redact_sensitive_text("secret words", "prompt") == "<prompt: redacted len=12>"


def test_barge_in_interruption_is_shown_in_transcript(monkeypatch):
    shown = []
    monkeypatch.setattr("tanvi.agent.orchestrator.show_transcript", lambda who, text: shown.append((who, text)))
    orch = object.__new__(TanviOrchestrator)
    orch.tts = MagicMock()
    orch.tts.interrupt.return_value = {"spoken": ["a"], "unspoken_remaining": []}
    orch.hotkey = MagicMock()
    orch.stt = MagicMock()
    orch.stt.record_push_to_talk.return_value = [0.1] * 10
    orch.stt.transcribe.return_value = "wait, send it to Rahul instead"
    orch._execute_pending_permission = lambda _t: False
    orch._capture_barge_in_prompt()
    assert ("You", "wait, send it to Rahul instead") in shown


# ---------------------------------------------------------------------------
# Name normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reported", [
    "Chaitanya Joshi",
    "\u202aChaitanya Joshi\u202c",          # LTR embedding marks
    "\u200eChaitanya Joshi\u200e",          # LTR marks
    "~\u202fChaitanya Joshi",               # unsaved-number tilde + narrow no-break space
    "Chaitanya\u200b Joshi",                # zero-width space
    "Chaitanya Joshi (You)",                # self chat
    "\uff23haitanya Joshi",                 # full-width letter (NFKC)
])
def test_invisible_and_decorative_characters_do_not_break_exact_match(reported):
    assert _recipients_match("Chaitanya Joshi", reported)
    assert _clean_display_name(reported) == "Chaitanya Joshi"


def test_emoji_in_contact_name_is_ignored_but_different_people_still_differ():
    assert _recipients_match("Mom", "Mom \u2764\ufe0f")
    assert not _recipients_match("Alex Shah", "Alex Kumar")
    assert not _recipients_match("Ann", "Joanne")
    assert not _recipients_match("Alex", "Alex Kumar")  # exact check stays exact
    assert not _recipients_match("Alex", "")


def test_partial_name_match_rules():
    assert _partial_name_match("Chaitanya", "\u202aChaitanya Joshi\u202c")
    assert _partial_name_match("Chaitanya Joshi", "Chaitanya")
    assert not _partial_name_match("Alex Shah", "Alex Kumar")
    assert not _partial_name_match("Ann", "Joanne")
    assert not _partial_name_match("Chaitanya", "")
    assert not _partial_name_match("Chaitanya", "unknown recipient")


# ---------------------------------------------------------------------------
# "Did you mean ...?" confirmation flow
# ---------------------------------------------------------------------------

class _Box:
    CurrentHasKeyboardFocus = True


def _whatsapp_world(chat_name):
    """A fake WhatsApp whose search always opens `chat_name`, with a focused, readable message box."""
    state = {"draft": ""}
    uia = MagicMock()
    uia.is_available.return_value = True
    uia.find_window_handle.return_value = 900
    hands = DesktopController(uia=uia)
    fg = {
        "success": True, "active_hwnd": 900, "active_pid": 77,
        "active_title": "WhatsApp", "active_process": "WhatsApp.exe", "uncertain": False,
    }
    hands.get_foreground_window_info = lambda: dict(fg)
    hands.get_active_window = lambda: dict(fg)
    hands.open_application = lambda app: {"success": True}
    hands._bring_window_to_foreground = lambda title: 900
    hands.press_hotkey = MagicMock(return_value={"success": True})
    hands.click_screen = MagicMock(return_value={"success": True})
    pressed = []
    hands._press_key = lambda vk: pressed.append(vk)
    searched = []

    def type_text(text, press_enter=False, **_kw):
        if not state.get("box_clicked"):
            searched.append(text)
        else:
            state["draft"] = text
        return {"success": True}

    hands.type_text = MagicMock(side_effect=type_text)

    def click(_coords):
        state["box_clicked"] = True
        return {"success": True}

    hands.click_screen = MagicMock(side_effect=click)
    box = _Box()
    hands._inspect_whatsapp_chat_box = lambda: (
        {"name": f"Type a message to {chat_name}", "center": (900, 900)}, chat_name, box,
    )
    hands._read_element_text = lambda _el: state["draft"]

    def reset_nav():
        state["box_clicked"] = False

    return hands, state, searched, pressed, reset_nav


def _orchestrator(hands):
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


def test_partial_name_asks_did_you_mean_then_drafts_to_exact_chat_on_yes():
    hands, state, searched, pressed, reset_nav = _whatsapp_world("\u202aChaitanya Joshi\u202c")
    orch = _orchestrator(hands)
    orch.llm.last_tool_calls = [{"name": "whatsapp_draft", "args": {"param": "Chaitanya | hello there"}, "id": "w1"}]

    t1 = orch.process_text_turn("message Chaitanya hello there")
    assert t1["status"] == "awaiting_approval"
    pending = orch.approvals.peek()
    assert "Did you mean Chaitanya Joshi?" in pending.reason
    assert pending.call.param == "Chaitanya Joshi | hello there"
    assert state["draft"] == ""  # nothing typed into the chat yet
    assert searched == ["Chaitanya"]

    orch.llm.last_tool_calls = []
    reset_nav()
    orch.process_text_turn("yes")
    assert searched == ["Chaitanya", "Chaitanya Joshi"]  # re-searched by the exact confirmed name
    assert state["draft"] == "hello there"
    send_pending = orch.approvals.peek()
    assert send_pending is not None and send_pending.is_send_message
    assert VK_RETURN in pressed and VK_DOWN in pressed  # chat opened; Enter in the message box NOT pressed yet
    assert pressed.count(VK_RETURN) == 2  # one per chat-open, never a send


def test_partial_name_declined_cancels_without_typing():
    hands, state, searched, pressed, reset_nav = _whatsapp_world("Chaitanya Joshi")
    orch = _orchestrator(hands)
    orch.llm.last_tool_calls = [{"name": "whatsapp_draft", "args": {"param": "Chaitanya | hello"}, "id": "w1"}]
    orch.process_text_turn("message Chaitanya hello")
    assert orch.approvals.peek() is not None
    orch.llm.last_tool_calls = []
    orch.process_text_turn("no")
    assert orch.approvals.peek() is None
    assert state["draft"] == ""


def test_different_person_is_still_refused_without_a_question():
    hands, state, searched, pressed, reset_nav = _whatsapp_world("Alex Kumar")
    orch = _orchestrator(hands)
    orch.llm.last_tool_calls = [{"name": "whatsapp_draft", "args": {"param": "Alex Shah | hi"}, "id": "w1"}]
    t1 = orch.process_text_turn("message Alex Shah hi")
    assert t1["status"] != "awaiting_approval"
    assert orch.approvals.peek() is None
    assert state["draft"] == ""
