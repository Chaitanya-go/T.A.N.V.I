"""
tests/test_whatsapp_recipients.py — WhatsApp recipient resolution and conversational recovery:
handle-aware matching, "Is this the person you meant?" clarification (resume without re-searching),
conversation continuity, honest whatsapp_open, uncertain-speech clarification, and separate send approval.
All WhatsApp, desktop, network and audio I/O is mocked.
"""

import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tanvi.actions.common import VK_DOWN, VK_RETURN
from tanvi.actions.controller import DesktopController
from tanvi.actions.messaging import _partial_name_match, _recipients_match, _spoken_to_handle
from tanvi.agent.approvals import ApprovalStore
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.agent.permissions import classify_confirmation
from tanvi.safety.gate import ActionGate
from tanvi.voice.stt import SpeechToText


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("requested,reported", [
    ("Chaitanya_joshi31", "@Chaitanya_Joshi31"),        # without @ vs with @
    ("@chaitanya_joshi31", "Chaitanya_Joshi31"),        # with @ vs without, case differences
    ("CHAITANYA_JOSHI31", "@chaitanya_joshi31"),
    ("at Chaitanya underscore Joshi 31", "@Chaitanya_Joshi31"),          # spoken username
    ("at the rate chaitanya underscore joshi 31", "@Chaitanya_Joshi31"),
    ("Chaitanya underscore Joshi 31", "\u202a@Chaitanya_Joshi31\u202c"),  # invisible marks
    ("john.doe", "@John.Doe"),
])
def test_username_variants_match_exactly(requested, reported):
    assert _recipients_match(requested, reported)


@pytest.mark.parametrize("requested,reported", [
    ("Chaitanya_Joshi3", "@Chaitanya_Joshi31"),   # digits are meaningful
    ("Chaitanya_Joshi31", "@Chaitanya_Joshi32"),
    ("Rahul Sharma", "Rahul Verma"),              # duplicate first names are different people
])
def test_different_handles_and_people_never_match(requested, reported):
    assert not _recipients_match(requested, reported)
    assert not _partial_name_match(requested, reported)


def test_punctuation_difference_is_never_accepted_only_asked():
    # Punctuation is meaningful inside handles: never an automatic match, at most a clarification question
    assert not _recipients_match("Chaitanya.Joshi31", "@Chaitanya_Joshi31")


def test_spoken_username_conversion_only_in_username_context():
    assert _spoken_to_handle("at Chaitanya underscore Joshi 31") == "@Chaitanya_Joshi31"
    assert _spoken_to_handle("Chaitanya Joshi") == "Chaitanya Joshi"
    assert _spoken_to_handle("meet me at the park") == "meet me at the park"


@pytest.mark.parametrize("requested,reported", [
    ("Chaitanya", "Chaitanya Joshi"),
    ("Chaitanya Joshi", "@Chaitanya_Joshi31"),
    ("Rahul", "Rahul Sharma"),
])
def test_partial_names_are_never_accepted_automatically(requested, reported):
    assert not _recipients_match(requested, reported)
    assert _partial_name_match(requested, reported)  # -> clarification question, never auto-accept


@pytest.mark.parametrize("reply", ["Yes, same person.", "That's him.", "Yes, draft it.", "yes", "that's her"])
def test_recipient_confirmation_phrases(reply):
    assert classify_confirmation(reply, "whatsapp_draft", "whatsapp.confirm_recipient") == "affirmative"


@pytest.mark.parametrize("reply", ["Is it him?", "no", "no, the other one", "what?"])
def test_recipient_non_confirmations(reply):
    assert classify_confirmation(reply, "whatsapp_draft", "whatsapp.confirm_recipient") != "affirmative"


def test_recipient_idioms_do_not_leak_into_other_approvals():
    assert classify_confirmation("That's him.", "delete_file") is None
    assert classify_confirmation("Yes, same person.", "whatsapp_draft") is None


# ---------------------------------------------------------------------------
# Fake WhatsApp world (mutable chat and foreground)
# ---------------------------------------------------------------------------

class _Box:
    CurrentHasKeyboardFocus = True


def _world(chat_name):
    st = {"chat": chat_name, "draft": "", "box_clicked": False, "hwnd": 900, "searched": [], "pressed": []}
    uia = MagicMock()
    uia.is_available.return_value = True
    uia.find_window_handle.side_effect = lambda _t: st["hwnd"]
    hands = DesktopController(uia=uia)

    def fg():
        return {
            "success": True, "active_hwnd": st["hwnd"], "active_pid": 77,
            "active_title": "WhatsApp", "active_process": "WhatsApp.exe", "uncertain": False,
        }

    hands.get_foreground_window_info = fg
    hands.get_active_window = fg
    hands.open_application = lambda app: {"success": True}
    hands._bring_window_to_foreground = lambda title: st["hwnd"]
    hands.press_hotkey = MagicMock(return_value={"success": True})
    hands._press_key = lambda vk: st["pressed"].append(vk)

    def type_text(text, press_enter=False, **_kw):
        if st["box_clicked"]:
            st["draft"] = text
        else:
            st["searched"].append(text)
        return {"success": True}

    hands.type_text = MagicMock(side_effect=type_text)

    def click(_coords):
        st["box_clicked"] = True
        return {"success": True}

    hands.click_screen = MagicMock(side_effect=click)
    box = _Box()
    hands._inspect_whatsapp_chat_box = lambda: (
        {"name": f"Type a message to {st['chat']}", "center": (900, 900)}, st["chat"], box,
    )
    hands._read_element_text = lambda _el: st["draft"]
    return hands, st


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


def _say(orch, text, tool_param=None, tool="whatsapp_draft"):
    orch.llm.last_tool_calls = [{"name": tool, "args": {"param": tool_param}, "id": "t1"}] if tool_param else []
    return orch.process_text_turn(text)


# ---------------------------------------------------------------------------
# Clarification flow
# ---------------------------------------------------------------------------

def test_same_person_clarification_resumes_without_searching_and_send_stays_separate():
    hands, st = _world("\u202a@Chaitanya_Joshi31\u202c")
    orch = _orch(hands)
    t1 = _say(orch, "message Chaitanya Joshi hi", "Chaitanya Joshi | hi")
    assert t1["status"] == "awaiting_approval"
    pending = orch.approvals.peek()
    assert pending.reason == "I found @Chaitanya_Joshi31. Is this the person you meant?"
    assert pending.expected_hwnd == 900 and pending.expected_recipient == "@Chaitanya_Joshi31"
    assert st["draft"] == ""

    st["box_clicked"] = False
    _say(orch, "Yes, same person.")
    assert st["searched"] == ["Chaitanya Joshi"]   # no second search
    assert st["draft"] == "hi"
    send = orch.approvals.peek()
    assert send is not None and send.is_send_message      # recipient "yes" did NOT authorize sending
    enters_before_send = st["pressed"].count(VK_RETURN)

    _say(orch, "yes, send it")
    assert st["pressed"].count(VK_RETURN) == enters_before_send + 1  # sent only after the separate yes


def test_thats_him_also_confirms_the_recipient():
    hands, st = _world("Chaitanya Joshi")
    orch = _orch(hands)
    _say(orch, "message Chaitanya hi", "Chaitanya | hi")
    st["box_clicked"] = False
    _say(orch, "That's him.")
    assert st["draft"] == "hi"


def test_changed_chat_after_clarification_cancels_without_typing():
    hands, st = _world("Chaitanya Joshi")
    orch = _orch(hands)
    _say(orch, "message Chaitanya hi", "Chaitanya | hi")
    st["chat"] = "Boss"
    st["box_clicked"] = False
    _say(orch, "yes")
    assert st["draft"] == ""
    assert orch.approvals.peek() is None


def test_changed_window_after_clarification_cancels_without_typing():
    hands, st = _world("Chaitanya Joshi")
    orch = _orch(hands)
    _say(orch, "message Chaitanya hi", "Chaitanya | hi")
    st["hwnd"] = 901  # a different WhatsApp window
    st["box_clicked"] = False
    _say(orch, "yes")
    assert st["draft"] == ""


def test_expired_clarification_does_nothing():
    hands, st = _world("Chaitanya Joshi")
    orch = _orch(hands)
    _say(orch, "message Chaitanya hi", "Chaitanya | hi")
    later = time.monotonic() + 120
    st["box_clicked"] = False
    with patch("tanvi.agent.approval_flow.time.monotonic", return_value=later):
        _say(orch, "yes")
    assert st["draft"] == ""
    assert orch.approvals.peek() is None


def test_fuzzy_handle_is_refused_without_a_question():
    hands, st = _world("@Chaitanya_Joshi31")
    orch = _orch(hands)
    t = _say(orch, "message chaitanya joshi 3", "Chaitanya_Joshi3 | hi")
    assert t["status"] != "awaiting_approval"
    assert orch.approvals.peek() is None and st["draft"] == ""


def test_exact_username_drafts_directly():
    hands, st = _world("@Chaitanya_Joshi31")
    orch = _orch(hands)
    _say(orch, "message at chaitanya underscore joshi 31 hi", "at chaitanya underscore joshi 31 | hi")
    assert st["searched"] == ["@chaitanya_joshi31"]
    assert st["draft"] == "hi"
    assert orch.approvals.peek().is_send_message


# ---------------------------------------------------------------------------
# Conversation continuity & honest whatsapp_open
# ---------------------------------------------------------------------------

def test_open_then_draft_uses_verified_chat_without_new_search():
    hands, st = _world("Chaitanya Joshi")
    orch = _orch(hands)
    _say(orch, "open Chaitanya Joshi's chat", "Chaitanya Joshi", tool="whatsapp_open")
    assert st["searched"] == ["Chaitanya Joshi"]

    orch._build_system_context("")
    assert "[ACTIVE WHATSAPP CHAT]" in orch.llm.history[0]["content"]
    assert "Chaitanya Joshi" in orch.llm.history[0]["content"]

    st["box_clicked"] = False
    _say(orch, "draft a message saying I'm on my way", "current | I'm on my way")
    assert st["searched"] == ["Chaitanya Joshi"]  # not searched again
    assert st["draft"] == "I'm on my way"
    assert orch.approvals.peek().is_send_message


def test_continuation_refuses_when_the_open_chat_changed():
    hands, st = _world("Chaitanya Joshi")
    orch = _orch(hands)
    _say(orch, "open Chaitanya Joshi's chat", "Chaitanya Joshi", tool="whatsapp_open")
    st["chat"] = "Boss"
    st["box_clicked"] = False
    _say(orch, "draft a message saying hi", "current | hi")
    assert st["draft"] == ""


def test_whatsapp_open_requires_verified_recipient():
    hands, st = _world("Chaitanya Joshi")
    hands._inspect_whatsapp_chat_box = lambda: (None, "", None)
    res = hands.whatsapp_open("Chaitanya Joshi")
    assert res["success"] is False and res["verified"] is False

    hands2, st2 = _world("Boss")
    res2 = hands2.whatsapp_open("Chaitanya Joshi")
    assert res2["success"] is False

    hands3, st3 = _world("Chaitanya Joshi")
    res3 = hands3.whatsapp_open("Chaitanya")
    assert res3.get("requires_permission") is True
    assert res3["message"] == "I found Chaitanya Joshi. Is this the person you meant?"


# ---------------------------------------------------------------------------
# Speech recognition
# ---------------------------------------------------------------------------

def test_recognition_prompt_carries_command_vocabulary_and_contacts():
    stt = SpeechToText(api_key="", prompt_context="T.A.N.V.I., WhatsApp.")
    stt.add_context_terms(["@Chaitanya_Joshi31"])
    prompt = stt.recognition_prompt()
    for word in ("Draft", "Send", "same person", "underscore", "@Chaitanya_Joshi31"):
        assert word in prompt


def test_groq_low_confidence_marks_transcript_uncertain():
    stt = SpeechToText(api_key="k")
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"text": "send it", "segments": [{"avg_logprob": -1.6, "no_speech_prob": 0.1}]}
    audio = np.full(16000, 0.05, dtype=np.float32)
    with patch("tanvi.voice.stt.requests.post", return_value=resp) as post:
        assert stt.transcribe(audio) == "send it"
    assert stt.last_transcript_uncertain is True
    assert post.call_args.kwargs["data"]["response_format"] == "verbose_json"

    resp.json.return_value = {"text": "send it", "segments": [{"avg_logprob": -0.2, "no_speech_prob": 0.05}]}
    with patch("tanvi.voice.stt.requests.post", return_value=resp):
        stt.transcribe(audio)
    assert stt.last_transcript_uncertain is False


def test_uncertain_speech_asks_before_acting_then_uses_original_on_yes():
    orch = _orch(MagicMock())
    orch.stt = MagicMock()
    orch.stt.last_transcript_uncertain = True
    assert orch._resolve_uncertain_speech("message at chaitanya underscore joshi 31 hi") is None
    assert "Did you say" in orch.tts.speak.call_args.args[0]

    orch.stt.last_transcript_uncertain = False
    assert orch._resolve_uncertain_speech("yes") == "message at chaitanya underscore joshi 31 hi"


def test_uncertain_speech_no_asks_to_repeat_and_new_request_replaces_it():
    orch = _orch(MagicMock())
    orch.stt = MagicMock()
    orch.stt.last_transcript_uncertain = True
    orch._resolve_uncertain_speech("send it")
    orch.stt.last_transcript_uncertain = False
    assert orch._resolve_uncertain_speech("no") is None
    orch.stt.last_transcript_uncertain = True
    orch._resolve_uncertain_speech("send it")
    orch.stt.last_transcript_uncertain = False
    assert orch._resolve_uncertain_speech("what's the time") == "what's the time"
