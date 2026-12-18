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
    assert orch.pending_permission is None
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
    assert isinstance(orch.pending_permission["call"], ActionCall)
    assert orch.pending_permission["call"].tool_call_id == "call-1"
    assert len(orch.pending_remaining_actions) == 1
    queued = orch.pending_remaining_actions[0]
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

    judge = SafetyJudge(dry_run=True)
    verdict = judge.evaluate(spoofed, confirmed=True)
    assert verdict["requires_permission"] is True
    assert verdict["risk"] == "high"
    assert verdict["dry_run_block"] is True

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
    assert orch.pending_permission["target"] == "send_message"
    assert isinstance(orch.pending_permission["call"], ActionCall)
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
    assert orch.pending_permission is None
    assert orch._execute_pending_permission("yes, send it") is False
    orch.hands.confirm_whatsapp_send.assert_called_once()

    orch.hands.reset_mock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Sent!"}
    orch._set_pending_permission({
        "action_type": "hotkey",
        "target": "send_message",
        "param": "enter",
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
    approved_obj = orch.pending_permission["call"]
    queued_obj = orch.pending_remaining_actions[0]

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
