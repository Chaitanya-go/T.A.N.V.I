"""
Dedicated regression tests for ActionCall identity, canonicalization, consistency,
and native tool-call metadata preservation through parsing, approval, and execution.
"""

from dataclasses import FrozenInstanceError
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tanvi.actions import DesktopController
from tanvi.actions.call import ActionCall, from_native_call, parse_action
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.agent.llm import LLMClient
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.agent.tool_calls import split_native_tool_calls
from tanvi.safety.judge import SafetyJudge
from send_fixtures import attach_verified_chat, attach_verified_launch


def _make_orchestrator() -> TanviOrchestrator:
    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    orch._clear_pending_permission()
    orch.permission_ttl_seconds = 45.0
    orch.native_tools_enabled = True
    orch.hud = None
    orch.panic_monitor = None
    orch.safety_judge = SafetyJudge(dry_run=False)
    orch.hands = DesktopController(uia=MagicMock(is_available=lambda: False))
    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()
    return orch


def test_all_registered_names_and_aliases_canonicalize():
    specs = list(GLOBAL_ACTION_REGISTRY._specs.values())
    assert specs
    for spec in specs:
        for alias in (spec.name, *spec.aliases):
            parsed = parse_action(f"{alias}: sample" if spec.param_name else alias)
            assert parsed.name == spec.name
            assert parsed.raw_name == alias.lower()
            assert parsed.spec is spec
            assert parsed.is_consistent(GLOBAL_ACTION_REGISTRY)


def test_native_and_legacy_calls_produce_equal_fingerprints():
    legacy = parse_action("create_doc: Report | Body")
    native = from_native_call({"name": "create_doc", "args": {"param": "Report | Body"}, "id": "tc-1"})
    assert legacy.name == native.name == "create_word_report"
    assert legacy.param == native.param == "Report | Body"
    assert legacy.fingerprint() == native.fingerprint()


def test_changed_parameters_produce_different_fingerprints():
    a = parse_action("write_file: notes.txt | hello")
    b = parse_action("write_file: notes.txt | goodbye")
    c = parse_action("delete_file: notes.txt | hello")
    assert a.fingerprint() != b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


def test_windows_paths_with_colons_remain_intact():
    path = r"C:\Users\Chaitanya\Documents\report:final.docx"
    parsed = parse_action(f"read_file: {path}")
    assert parsed.name == "read_file"
    assert parsed.param == path


def test_unicode_parameters_remain_intact():
    msg = "Vivek | नमस्ते भाई 🚀"
    legacy = parse_action(f"whatsapp_draft: {msg}")
    native = from_native_call({"name": "whatsapp_draft", "args": {"param": msg}})
    assert legacy.param == msg
    assert native.param == msg
    assert legacy.fingerprint() == native.fingerprint()


@pytest.mark.parametrize("bad_name", ["", "type: hi", "open app", "click/now", "a-b", "foo\nbar", None, 123])
def test_malformed_native_names_are_rejected(bad_name):
    with pytest.raises(ValueError):
        from_native_call({"name": bad_name, "args": {}})
    actions, *_ = split_native_tool_calls([{"name": bad_name, "args": {}}])
    assert actions == []


def test_malformed_legacy_name_does_not_resolve_spec():
    parsed = parse_action("bad-name: payload")
    assert parsed.spec is None
    assert not parsed.is_consistent(GLOBAL_ACTION_REGISTRY)


def test_unknown_action_cannot_become_executable_after_approval():
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = [{"name": "totally_fake_action", "args": {"param": "x"}, "id": "u1"}]
    orch.llm.chat_stream.return_value = iter([])

    t1 = orch.process_text_turn("run fake")
    assert t1["status"] == "failed"
    assert orch.approvals.peek() is None
    orch.hands.execute_action.assert_not_called()

    # Even if an unregistered pending approval is injected directly, execution refuses it
    orch._set_pending_permission({
        "action_type": "type_fake",
        "target": "hi",
        "param": "hi",
        "call": ActionCall(name="type_fake", param="hi", raw_name="type_fake", spec=None, source="native"),
    })
    t2 = orch.process_text_turn("yes")
    assert t2["status"] == "permission_handled"
    orch.hands.execute_action.assert_not_called()


def test_provider_supplied_ids_survive_parsing_and_recording():
    # 1. Gemini candidate parts
    llm_gem = LLMClient(model_name="gemini-2.5-flash", system_prompt="sys", provider="gemini", persist_chat_history=False)
    llm_gem.gemini_client = MagicMock()
    fc_part = SimpleNamespace(function_call=SimpleNamespace(name="system_vitals", args={}, id="gem-cand-42"))
    chunk_cand = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fc_part]))], text="")
    llm_gem.gemini_client.models.generate_content_stream.return_value = iter([chunk_cand])
    list(llm_gem._chat_stream_gemini(tools=[]))
    assert llm_gem.last_tool_calls[0]["id"] == "gem-cand-42"

    # 2. Gemini fallback top-level function_calls
    llm_gem2 = LLMClient(model_name="gemini-2.5-flash", system_prompt="sys", provider="gemini", persist_chat_history=False)
    llm_gem2.gemini_client = MagicMock()
    chunk_fb = SimpleNamespace(candidates=[], function_calls=[SimpleNamespace(name="system_vitals", args={}, id="gem-fb-7")], text="")
    llm_gem2.gemini_client.models.generate_content_stream.return_value = iter([chunk_fb])
    list(llm_gem2._chat_stream_gemini(tools=[]))
    assert llm_gem2.last_tool_calls[0]["id"] == "gem-fb-7"

    # 3. Ollama streamed tool calls
    llm_ol = LLMClient(model_name="qwen2.5:3b", system_prompt="sys", provider="ollama", persist_chat_history=False)
    ollama_chunk = {"message": {"content": "", "tool_calls": [{"id": "ol-99", "function": {"name": "system_vitals", "arguments": {}}}]}}
    with patch("tanvi.agent.llm.ollama.chat", return_value=iter([ollama_chunk])):
        list(llm_ol._chat_stream_ollama(model_override="qwen2.5:3b", tools=[]))
    assert llm_ol.last_tool_calls[0]["id"] == "ol-99"

    # 4. record_tool_results preserves id
    llm_ol.record_tool_results([{"name": "system_vitals", "output": "ok", "id": "ol-99"}])
    assert llm_ol.history[-1]["tool_responses"][0]["id"] == "ol-99"

    # 5. split_native_tool_calls + from_native_call preserve id on ActionCall
    actions, *_ = split_native_tool_calls(llm_ol.last_tool_calls)
    assert actions[0].tool_call_id == "ol-99"


def test_queued_actions_preserve_action_call_and_tool_ids():
    orch = _make_orchestrator()
    orch.vision.is_visual_request = lambda _: True
    orch.vision.capture_screen = lambda: b"IMG"
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "ok"}
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = [
        {"name": "open_app", "args": {"param": "notepad"}, "id": "call-1"},
        {"name": "type", "args": {"param": "hello"}, "id": "call-2"},
    ]
    orch.llm.chat_stream.return_value = iter([])

    t1 = orch.process_text_turn("look at screen, open notepad and type hello")
    assert t1["status"] == "awaiting_approval"
    cur_app = orch.approvals.peek()
    assert cur_app is not None and isinstance(cur_app.call, ActionCall)
    assert cur_app.call.tool_call_id == "call-1"
    assert len(cur_app.remaining) == 1
    queued = cur_app.remaining[0]
    assert isinstance(queued, ActionCall)
    assert queued.name == "type"
    assert queued.tool_call_id == "call-2"


def test_inconsistent_action_call_specs_are_rejected():
    type_spec = GLOBAL_ACTION_REGISTRY.get("type")
    # Mismatched name vs spec is rejected at construction
    with pytest.raises(ValueError):
        ActionCall(name="delete_file", param="x", raw_name="delete_file", spec=type_spec, source="native")

    # Spoofed spec=None for an actually registered name fails consistency checks in Judge & Controller
    spoofed = ActionCall(name="type", param="hello", raw_name="type", spec=None, source="native")
    assert not spoofed.is_consistent(GLOBAL_ACTION_REGISTRY)

    from tanvi.safety.verdict import Decision

    judge = SafetyJudge(dry_run=True)
    verdict = judge.evaluate(spoofed, confirmed=True)
    assert verdict.decision is Decision.DENY
    assert verdict.rule_id == "fail_closed.inconsistent"
    assert verdict.risk == "high"
    assert verdict.dry_run_block is True

    controller = DesktopController(uia=MagicMock(is_available=lambda: False))
    res = controller.execute_action(spoofed, confirmed=True)
    assert res["success"] is False
    assert "Inconsistent" in res["message"]


def test_action_call_is_immutable():
    call = parse_action("click: 100, 200")
    with pytest.raises(FrozenInstanceError):
        call.param = "999, 999"


@pytest.mark.parametrize("bad_args", ["not-a-dict", ["a"], 42, True])
def test_native_argument_validation_rejects_malformed_args(bad_args):
    with pytest.raises(ValueError):
        from_native_call({"name": "type", "args": bad_args})
    actions, *_ = split_native_tool_calls([{"name": "type", "args": bad_args}])
    assert actions == []


@pytest.mark.parametrize("action_name", ["open_file", "open_app"])
def test_target_named_send_message_executes_bound_action_not_enter(action_name):
    orch = _make_orchestrator()
    orch.vision.is_visual_request = lambda _: True
    orch.vision.capture_screen = lambda: b"IMG"
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Opened."}
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = [
        {"name": action_name, "args": {"param": "send_message"}, "id": "act-1"},
    ]
    orch.llm.chat_stream.return_value = iter([])

    t1 = orch.process_text_turn(f"look at screen and {action_name} send_message")
    assert t1["status"] == "awaiting_approval"
    cur = orch.approvals.peek()
    assert cur is not None and cur.target == "send_message"
    assert isinstance(cur.call, ActionCall)
    orch.hands.execute_action.assert_not_called()

    t2 = orch.process_text_turn("yes")
    assert t2["status"] == "permission_handled"
    orch.hands.confirm_whatsapp_send.assert_not_called()
    orch.hands.execute_action.assert_called_once()
    executed = orch.hands.execute_action.call_args.args[0]
    assert isinstance(executed, ActionCall)
    assert executed.name == action_name
    assert executed.param == "send_message"
    assert executed.tool_call_id == "act-1"
    assert orch.hands.execute_action.call_args.kwargs["confirmed"] is True


def test_genuine_message_confirmation_executes_exactly_once():
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch.hands.confirm_whatsapp_send.return_value = {"success": True, "message": "Sent!"}
    orch._set_pending_permission({
        "action_type": "whatsapp_draft",
        "target": "send_message",
        "param": "enter",
        "expected_recipient": "Alex",
    })
    assert orch._execute_pending_permission("yes, send it") is True
    orch.hands.confirm_whatsapp_send.assert_called_once_with(expected_recipient="Alex")
    assert orch.approvals.peek() is None
    assert orch._execute_pending_permission("yes, send it") is False
    orch.hands.confirm_whatsapp_send.assert_called_once()

    orch.hands.reset_mock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Sent!"}
    # A bare Enter send approval with no bound draft/recipient/message box is cancelled, never executed
    orch._set_pending_permission({
        "action_type": "hotkey",
        "target": "send_message",
        "param": "enter",
    })
    assert orch._execute_pending_permission("yes, send it") is True
    orch.hands.execute_action.assert_not_called()

    # A fully bound and verifiable send executes exactly once
    attach_verified_chat(orch.hands, recipient="Alex", draft="hello")
    orch._set_pending_permission({
        "action_type": "hotkey",
        "target": "send_message",
        "param": "enter",
        "expected_recipient": "Alex",
        "expected_draft": "hello",
        "expected_control_name": "Type a message to Alex",
        "expected_hwnd": 900,
        "expected_pid": 77,
    })
    assert orch._execute_pending_permission("yes, send it") is True
    orch.hands.execute_action.assert_called_once()
    sent_call = orch.hands.execute_action.call_args.args[0]
    assert sent_call.name == "hotkey"
    assert sent_call.param == "enter"
    assert orch.hands.execute_action.call_args.kwargs["confirmed"] is True
    assert orch._execute_pending_permission("yes, send it") is False
    orch.hands.execute_action.assert_called_once()


def test_modified_approval_parameters_are_rejected():
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    bound = parse_action("write_file: notes.txt | safe")
    orch._set_pending_permission({
        "action_type": "write_file",
        "target": "notes.txt",
        "param": "evil.txt | injected",
        "call": bound,
    })
    assert orch._execute_pending_permission("yes") is True
    orch.hands.execute_action.assert_not_called()


def test_mismatched_approval_action_name_is_rejected():
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    bound = parse_action("open_file: notes.pdf")
    orch._set_pending_permission({
        "action_type": "delete_file",
        "target": "notes.pdf",
        "param": "notes.pdf",
        "call": bound,
    })
    assert orch._execute_pending_permission("yes") is True
    orch.hands.execute_action.assert_not_called()


@pytest.mark.parametrize(
    "bad_action,bad_param",
    [
        ("open_app: calc", ""),
        ("hotkey: enter", "x"),
        ("delete_file|notes.txt", ""),
        ("open app", "notepad"),
        ("type\n", "hello"),
        ("", "hello"),
        (None, "hello"),
        (123, "hello"),
        (["open_app"], "notepad"),
        ("type", 123),
        ("type", None),
    ],
)
def test_malformed_and_non_string_legacy_approvals_are_rejected(bad_action, bad_param):
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch._set_pending_permission({
        "action_type": bad_action,
        "target": "x",
        "param": bad_param,
    })
    assert orch._execute_pending_permission("yes") is True
    orch.hands.execute_action.assert_not_called()


def test_queued_action_call_identity_preserved_through_resumed_execution():
    orch = _make_orchestrator()
    orch.vision.is_visual_request = lambda _: True
    orch.vision.capture_screen = lambda: b"IMG"
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "ok"}
    attach_verified_launch(orch.hands)
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = [
        {"name": "open_app", "args": {"param": "notepad"}, "id": "call-1"},
        {"name": "type", "args": {"param": "hello"}, "id": "call-2"},
    ]
    orch.llm.chat_stream.return_value = iter([])

    t1 = orch.process_text_turn("look at screen, open notepad and type hello")
    assert t1["status"] == "awaiting_approval"
    cur = orch.approvals.peek()
    assert cur is not None
    approved_obj = cur.call
    queued_obj = cur.remaining[0]

    t2 = orch.process_text_turn("yes")
    assert t2["status"] == "permission_handled"
    assert orch.hands.execute_action.call_count == 2
    first_call, second_call = orch.hands.execute_action.call_args_list
    assert first_call.args[0] is approved_obj
    assert first_call.args[0].tool_call_id == "call-1"
    assert first_call.kwargs["confirmed"] is True
    assert second_call.args[0] is queued_obj
    assert second_call.args[0].tool_call_id == "call-2"
    assert second_call.kwargs["confirmed"] is False


# ---------------------------------------------------------------------------
# Phase 1 Strict Review regressions (0bd0dfd findings 1-7)
# ---------------------------------------------------------------------------

def test_tainted_type_enter_drafts_first_before_separate_send_confirmation():
    orch = _make_orchestrator()
    hands = DesktopController(uia=MagicMock(is_available=lambda: False))
    hands.type_text = MagicMock(return_value={"success": True, "message": "Typed"})
    hands.press_hotkey = MagicMock(return_value={"success": True, "message": "Pressed"})
    attach_verified_chat(hands, recipient="Bob", draft="Hello Bob")
    orch.hands = hands
    orch.vision.is_visual_request = lambda _: True
    orch.vision.capture_screen = lambda: b"IMG"
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = [{"name": "type_enter", "args": {"param": "Hello Bob"}, "id": "te-1"}]
    orch.llm.chat_stream.return_value = iter([])

    t1 = orch.process_text_turn("look at screen and send Hello Bob")
    assert t1["status"] == "awaiting_approval"
    hands.type_text.assert_not_called()
    hands.press_hotkey.assert_not_called()

    # Approving draft permission MUST type the message and request a SEPARATE send confirmation
    assert orch._execute_pending_permission("yes") is True
    hands.type_text.assert_called_once_with("Hello Bob", press_enter=False)
    hands.press_hotkey.assert_not_called()
    cur_send = orch.approvals.peek()
    assert cur_send is not None
    assert cur_send.is_send_message

    # Separate second confirmation presses Enter once
    assert orch._execute_pending_permission("yes, send it") is True
    hands.press_hotkey.assert_called_once_with("enter")


@pytest.mark.parametrize(
    "utterance,pending_action",
    [
        ("Can you delete it?", "delete_file"),
        ("Can you send it?", "whatsapp_draft"),
        ("Could you run it?", "run_command"),
        ("Should I send it?", "whatsapp_draft"),
        ("Can you delete it", "delete_file"),
        ("Could you send it", "whatsapp_draft"),
        ("yes delete 2", "delete_file"),
        ("yes delete 2 files", "delete_file"),
        ("yes maybe", "delete_file"),
        ("yes शायद", "delete_file"),
        ("do you send it", "whatsapp_draft"),
    ],
)
def test_interrogative_and_ambiguous_confirmations_are_rejected(utterance, pending_action):
    from tanvi.agent.permissions import classify_confirmation

    assert classify_confirmation(utterance, pending_action) is None


def test_ordinary_typing_text_in_notepad_arms_no_hidden_send_and_messaging_awaits_approval():
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Typed."}
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = [{"name": "type", "args": {"param": "hello"}, "id": "t-1"}]
    orch.llm.chat_stream.side_effect = [iter([]), iter(["Typed it."]), iter(["Okay."])]

    t1 = orch.process_text_turn("Type this text in Notepad")
    assert t1["status"] == "complete"
    assert orch.approvals.peek() is None
    assert orch._execute_pending_permission("yes") is False

    # Explicit messaging turn that types MUST return awaiting_approval (never complete with hidden pending)
    orch.hands.execute_action.reset_mock()
    attach_verified_chat(orch.hands, recipient="Alex", draft="hey")
    orch.llm.last_tool_calls = [{"name": "type", "args": {"param": "hey"}, "id": "t-2"}]
    orch.llm.chat_stream.side_effect = [iter([])]
    t2 = orch.process_text_turn("WhatsApp Alex and type hey")
    assert t2["status"] == "awaiting_approval"
    cur_msg = orch.approvals.peek()
    assert cur_msg is not None
    assert cur_msg.is_send_message


@pytest.mark.parametrize(
    "action_name,orig_param,folder_phrase,folder_name,filename",
    [
        ("write_file", "C:/tmp/report.txt | body", "yes, save it in downloads", "Downloads", "report.txt"),
        ("write_file", "C:/tmp/report.txt | body", "yes, save it on desktop", "Desktop", "report.txt"),
        ("create_word_report", "C:/tmp/report.docx | Title | body", "yes, save it in downloads", "Downloads", "report.docx"),
        ("create_word_report", "C:/tmp/report.docx | Title | body", "yes, save it on desktop", "Desktop", "report.docx"),
    ],
)
def test_rerouting_to_existing_file_requires_fresh_overwrite_confirmation(
    action_name, orig_param, folder_phrase, folder_name, filename
):
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Written."}
    bound = parse_action(f"{action_name}: {orig_param}")
    orch._set_pending_permission({
        "action_type": action_name,
        "target": orig_param.split("|", 1)[0].strip(),
        "param": orig_param,
        "call": bound,
    })
    expected_dest = os.path.abspath(os.path.join(os.path.expanduser(f"~/{folder_name}"), filename))

    with patch("tanvi.agent.approval_flow.os.path.exists", side_effect=lambda p: os.path.abspath(p) == expected_dest):
        assert orch._execute_pending_permission(folder_phrase) is True

    orch.hands.execute_action.assert_not_called()
    cur_ow = orch.approvals.peek()
    assert cur_ow is not None
    assert cur_ow.target == expected_dest
    assert "overwritten" in cur_ow.reason.lower()

    # Protected destination check also blocks rerouting
    orch.hands.execute_action.reset_mock()
    orch._set_pending_permission({
        "action_type": action_name,
        "target": orig_param.split("|", 1)[0].strip(),
        "param": orig_param,
        "call": bound,
    })
    with patch("tanvi.agent.approval_flow.is_protected_path", return_value=True):
        assert orch._execute_pending_permission(folder_phrase) is True
    orch.hands.execute_action.assert_not_called()
    assert orch.approvals.peek() is None


def test_whatsapp_strict_recipient_click_focus_and_draft_verification():
    from tanvi.actions.common import VK_RETURN
    from tanvi.actions.messaging import _recipients_match

    assert not _recipients_match("Alex Smith", "Alex Smith Family")
    assert not _recipients_match("Alex", "Alex Kumar")
    assert _recipients_match("Alex Smith", "alex smith")

    def _make_hands(el=None, click_res=None, inspect_seq=None):
        hands = DesktopController(uia=MagicMock())
        hands.uia.is_available.return_value = True
        hands.open_application = lambda _: {"success": True}
        hands._bring_window_to_foreground = lambda _: 101
        hands.get_active_window = lambda: {"success": True, "active_title": "WhatsApp"}
        hands.click_screen = MagicMock(return_value=click_res if click_res is not None else {"success": True})
        hands._press_key = MagicMock()
        if inspect_seq is not None:
            hands._inspect_whatsapp_chat_box = MagicMock(side_effect=inspect_seq)
        else:
            hands._inspect_whatsapp_chat_box = MagicMock(
                return_value=({"name": "Type a message to Alex Smith", "center": (900, 820)}, "Alex Smith", el)
            )
        return hands

    # 1. Failed click aborts without pressing Enter
    h_click_fail = _make_hands(click_res={"success": False, "message": "Click failed"})
    res1 = h_click_fail.confirm_whatsapp_send(expected_recipient="Alex Smith")
    assert res1["success"] is False
    h_click_fail._press_key.assert_not_called()

    # 2. Recipient changed between initial check and post-click check
    h_changed = _make_hands(inspect_seq=[
        ({"name": "Type a message to Alex Smith", "center": (900, 820)}, "Alex Smith", None),
        ({"name": "Type a message to Alex Smith Family", "center": (900, 820)}, "Alex Smith Family", None),
    ])
    res2 = h_changed.confirm_whatsapp_send(expected_recipient="Alex Smith")
    assert res2["success"] is False
    h_changed._press_key.assert_not_called()

    # 3. Missing keyboard focus aborts without pressing Enter
    unfocused_el = SimpleNamespace(CurrentHasKeyboardFocus=False, GetCurrentPattern=lambda _: None)
    h_unfocused = _make_hands(el=unfocused_el)
    res3 = h_unfocused.confirm_whatsapp_send(expected_recipient="Alex Smith")
    assert res3["success"] is False
    h_unfocused._press_key.assert_not_called()

    # 4. Changed draft text aborts without pressing Enter
    vp = SimpleNamespace(CurrentValue="Completely different draft")
    changed_el = SimpleNamespace(CurrentHasKeyboardFocus=True, GetCurrentPattern=lambda _: vp)
    h_draft = _make_hands(el=changed_el)
    res4 = h_draft.confirm_whatsapp_send(expected_recipient="Alex Smith", expected_draft="Exact message")
    assert res4["success"] is False
    h_draft._press_key.assert_not_called()

    # 5. Matching recipient + focus + unchanged draft sends exactly once
    vp_ok = SimpleNamespace(CurrentValue="Exact message")
    ok_el = SimpleNamespace(CurrentHasKeyboardFocus=True, GetCurrentPattern=lambda _: vp_ok)
    h_ok = _make_hands(el=ok_el)
    res5 = h_ok.confirm_whatsapp_send(expected_recipient="Alex Smith", expected_draft="Exact message")
    assert res5["success"] is True
    assert [c.args[0] for c in h_ok._press_key.call_args_list] == [VK_RETURN]


@pytest.mark.parametrize("combo", ["shift+enter", "ctrl+enter", "alt+enter"])
def test_modified_enter_shortcuts_preserve_identity_and_tool_id(combo):
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Pressed."}
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = [{"name": "hotkey", "args": {"param": combo}, "id": f"hk-{combo}"}]
    orch.llm.chat_stream.return_value = iter([])

    # Without a verifiable chat (draft, recipient, focused message box) the shortcut is refused outright
    t0 = orch.process_text_turn(f"WhatsApp Alex and press {combo}")
    assert t0["status"] != "awaiting_approval"
    assert orch.approvals.peek() is None
    orch.hands.execute_action.assert_not_called()

    attach_verified_chat(orch.hands, recipient="Alex", draft="see you at 5")
    orch.llm.last_tool_calls = [{"name": "hotkey", "args": {"param": combo}, "id": f"hk-{combo}"}]
    orch.llm.chat_stream.return_value = iter([])
    t1 = orch.process_text_turn(f"WhatsApp Alex and press {combo}")
    assert t1["status"] == "awaiting_approval"
    cur_hk = orch.approvals.peek()
    assert cur_hk is not None and not cur_hk.is_send_message
    pending_call = cur_hk.call
    assert isinstance(pending_call, ActionCall)
    assert pending_call.name == "hotkey"
    assert pending_call.param == combo
    assert pending_call.tool_call_id == f"hk-{combo}"

    t2 = orch.process_text_turn("yes")
    assert t2["status"] == "permission_handled"
    orch.hands.execute_action.assert_called_once()
    ran = orch.hands.execute_action.call_args.args[0]
    assert ran is pending_call
    assert ran.param == combo
    assert ran.tool_call_id == f"hk-{combo}"


def test_sensitive_payloads_are_redacted_from_logs(caplog):
    import logging

    secret = "TOP_SECRET_OTP_987654"
    orch = _make_orchestrator()
    hands = DesktopController(uia=MagicMock())
    hands.open_application = lambda _: {"success": True}
    hands._bring_window_to_foreground = lambda _: 101
    hands.get_active_window = lambda: {"success": True, "active_title": "WhatsApp"}
    hands.click_screen = MagicMock(return_value={"success": True})
    hands.press_hotkey = MagicMock()
    hands._press_key = MagicMock()
    hands.type_text = MagicMock(return_value={"success": True, "message": "Typed"})
    hands.uia.is_available.return_value = True
    hands.uia.find_window_handle.return_value = 101
    hands.uia.find_first_control.return_value = {
        "name": "Type a message to Alice",
        "center": (900, 820),
        "element": None,
    }
    orch.hands = hands

    with caplog.at_level(logging.INFO):
        # Controller execution log
        hands.execute_action(from_native_call({"name": "type", "args": {"param": secret}, "id": "log-1"}))
        # Messaging draft log
        hands.whatsapp_draft(f"Alice | {secret}", confirmed=False)
        # Orchestrator mismatch rejection log
        orch._set_pending_permission({
            "action_type": "write_file",
            "target": secret,
            "param": secret,
            "call": from_native_call({"name": "write_file", "args": {"param": "other.txt | safe"}, "id": "log-2"}),
        })
        orch._execute_pending_permission("yes")
        # Orchestrator granted log
        ok_call = from_native_call({"name": "type", "args": {"param": secret}, "id": "log-3"})
        orch._set_pending_permission({
            "action_type": "type",
            "target": secret,
            "param": secret,
            "call": ok_call,
        })
        orch._execute_pending_permission("yes")

    combined = "\n".join(r.getMessage() for r in caplog.records)
    assert secret not in combined
    assert "log-1" in combined
    assert "log-2" in combined
    assert "log-3" in combined
    assert "decision=rejected_mismatch" in combined
    assert "decision=granted" in combined
