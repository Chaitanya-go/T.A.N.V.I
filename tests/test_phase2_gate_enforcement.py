"""
Consolidated Phase II regression tests covering:
- Dry-run consistency across ALL registered actions/aliases (confirmed & unconfirmed, tainted & trusted),
  including speed/memory mutations and honest tool outputs.
- Fail-closed Decision.DENY for unknown, malformed, inconsistent, missing gate, invalid verdict,
  unsupported decision, gate exception, and mismatched verdict.call.
- Full approval/messaging context preservation (has_typed, tainted, is_messaging_turn, remaining queue,
  modifiers, tool_call_id) across intermediate approvals, synthetic Enter, retries, and overwrites.
- Safety backlog regressions: cancel_timer read_only=False, play_youtube taint-sensitive,
  UIA @eN resolution & stale refs, intro-word questions, conflicting destinations, log redaction.
"""

import logging
import os
import sys
import time
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tanvi.actions import DesktopController
from tanvi.actions.call import ActionCall, from_native_call, parse_action
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.agent.llm import LLMClient
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.agent.permissions import classify_confirmation
from tanvi.agent.tool_calls import ParsedReply
from tanvi.safety.gate import ActionGate, TAINT_SENSITIVE_ACTIONS
from tanvi.safety.judge import SafetyJudge
from send_fixtures import attach_verified_chat
from tanvi.safety.verdict import Decision, TurnContext, Verdict


def _make_orchestrator(dry_run: bool = False, ttl_seconds: float = 45.0) -> TanviOrchestrator:
    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    orch._clear_pending_permission()
    orch.permission_ttl_seconds = ttl_seconds
    orch.native_tools_enabled = True
    orch.hud = None
    orch.panic_monitor = None
    orch.action_gate = ActionGate(dry_run=dry_run)
    orch.safety_judge = SafetyJudge(gate=orch.action_gate)
    orch.hands = DesktopController(uia=MagicMock(is_available=lambda: False))
    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()
    return orch


def _all_action_names_and_aliases():
    entries = []
    for spec in GLOBAL_ACTION_REGISTRY._specs.values():
        for name in (spec.name, *spec.aliases):
            entries.append((spec, name))
    return entries


_ALL_ENTRIES = _all_action_names_and_aliases()


# ---------------------------------------------------------------------------
# 1. Parameterized matrix over EVERY registered action & alias
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec,alias", _ALL_ENTRIES)
@pytest.mark.parametrize("source", ["native", "legacy"])
@pytest.mark.parametrize("confirmed", [False, True])
@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("tainted", [False, True])
def test_every_action_alias_matrix(spec, alias, source, confirmed, dry_run, tainted):
    param = "sample_arg" if spec.param_name else ""
    if source == "native":
        args = {spec.param_name: param} if spec.param_name else {}
        call = from_native_call({"name": alias, "args": args, "id": f"id-{alias}"})
    else:
        call = parse_action(f"{alias}: {param}" if param else alias, source="tag")

    gate = ActionGate(dry_run=dry_run)
    verdict = gate.check(call, TurnContext(tainted=tainted, confirmed=confirmed))
    assert isinstance(verdict, Verdict)
    assert verdict.call == call
    assert verdict.rule_id

    if spec.read_only and spec.risk == "low":
        assert verdict.decision is Decision.ALLOW
        assert verdict.rule_id == "allow.read_only"
    elif dry_run and not spec.read_only:
        # EVERY mutating action (including confirmed) MUST return DRY_RUN in dry-run mode
        assert verdict.decision is Decision.DRY_RUN
        assert verdict.dry_run_block is True
    elif tainted and not confirmed and spec.name in TAINT_SENSITIVE_ACTIONS:
        assert verdict.decision is Decision.NEEDS_APPROVAL
        assert verdict.rule_id == "taint.sensitive"


def test_dry_run_preserves_triggering_rule_id_for_high_risk_rules():
    gate = ActionGate(dry_run=True)
    assert gate.check("open_app: powershell | -Command calc").rule_id == "launch.shell_or_args"
    assert gate.check("open_file: malware.bat").rule_id == "file.dangerous_extension"
    assert gate.check("hotkey: win+r").rule_id == "hotkey.dangerous"
    assert gate.check("click: 500, 500 | Pay Now").rule_id == "ui.high_risk_target"
    assert gate.check("open_url: https://evil.example", TurnContext(tainted=True)).rule_id == "taint.sensitive"
    assert gate.check("hotkey: enter", TurnContext(has_typed=True)).rule_id == "messaging.enter_after_type"
    assert gate.check("type: hi", TurnContext(confirmed=True)).rule_id == "dry_run.preview"


def test_dry_run_blocks_speed_memory_and_never_arms_permissions():
    orch = _make_orchestrator(dry_run=True)
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {
        "success": False,
        "requires_permission": True,
        "action_type": "delete_file",
        "target": "a.txt",
        "param": "a.txt",
        "message": "Delete?",
    }
    llm = LLMClient(model_name="qwen2.5:3b", system_prompt="sys", provider="ollama", persist_chat_history=False)
    recorded = []
    orig_rec = llm.record_tool_results
    llm.record_tool_results = lambda batch: (recorded.append(batch), orig_rec(batch))

    def scripted(user_text, image_bytes=None, tools=None):
        llm.last_tool_calls = []
        if user_text is not None:
            llm.last_tool_calls = [
                {"name": "set_speech_speed", "args": {"value": "1.5"}, "id": "s1"},
                {"name": "save_memory", "args": {"fact": "Secret fact"}, "id": "m1"},
                {"name": "web_search", "args": {"query": "test"}, "id": "w1"},
            ]
            return iter([])
        yield "Done."

    llm.chat_stream = scripted
    orch.llm = llm
    orch.web_searcher.search.return_value = "results"

    orch.process_text_turn("speed up, remember secret, search test")
    orch.tts.set_speed.assert_not_called()
    orch.memory.save_memory.assert_not_called()
    assert "skipped" in recorded[-1][0]["output"].lower()
    assert "skipped" in recorded[-1][1]["output"].lower()
    assert orch.approvals.peek() is None

    # Even _set_pending_permission refuses to arm during dry-run
    orch._set_pending_permission({"action_type": "type", "target": "x", "param": "x"})
    assert orch.approvals.peek() is None

    # Even a confirmed pending action cannot mutate during dry-run
    orch.action_gate.set_dry_run(False)
    orch._set_pending_permission({
        "action_type": "type",
        "target": "hello",
        "param": "hello",
        "call": parse_action("type: hello"),
    })
    orch.action_gate.set_dry_run(True)
    assert orch._execute_pending_permission("yes") is True
    orch.hands.execute_action.assert_not_called()


# ---------------------------------------------------------------------------
# 2. Fail-closed gate handling: missing, exception, invalid verdict, mismatch
# ---------------------------------------------------------------------------

def test_missing_gate_error_invalid_verdict_and_mismatch_fail_closed():
    call = parse_action("type: hello")

    # Missing gate
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch.action_gate = None
    orch.safety_judge = None
    out = orch._execute_action_sequence([call], "type hello", None, 1)
    assert out["status"] == "error"
    orch.hands.execute_action.assert_not_called()

    # Pending approval refused when gate disappears
    orch2 = _make_orchestrator()
    orch2.hands = MagicMock()
    orch2._set_pending_permission({"action_type": "type", "target": "hello", "param": "hello", "call": call})
    orch2.action_gate = None
    orch2.safety_judge = None
    assert orch2._execute_pending_permission("yes") is True
    orch2.hands.execute_action.assert_not_called()

    # Gate exception
    orch3 = _make_orchestrator()
    orch3.hands = MagicMock()
    orch3.action_gate.check = MagicMock(side_effect=RuntimeError("boom"))
    out3 = orch3._execute_action_sequence([call], "type hello", None, 1)
    assert out3["status"] == "error"
    orch3.hands.execute_action.assert_not_called()

    # Invalid verdict object
    orch4 = _make_orchestrator()
    orch4.hands = MagicMock()
    orch4.action_gate.check = MagicMock(return_value={"decision": "allow"})
    out4 = orch4._execute_action_sequence([call], "type hello", None, 1)
    assert out4["status"] == "error"
    orch4.hands.execute_action.assert_not_called()

    # Mismatched verdict.call
    orch5 = _make_orchestrator()
    orch5.hands = MagicMock()
    other = parse_action("delete_file: secret.txt")
    orch5.action_gate.check = MagicMock(return_value=Verdict(Decision.ALLOW, "low", "ok", "allow.default", other))
    out5 = orch5._execute_action_sequence([call], "type hello", None, 1)
    assert out5["status"] == "error"
    orch5.hands.execute_action.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Context preservation, queues, shortcuts, synthetic Enter, lifecycle
# ---------------------------------------------------------------------------

def test_typing_intermediate_approval_then_enter_preserves_context():
    orch = _make_orchestrator()
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.llm.chat_stream.return_value = iter(["System vitals look normal."])
    orch.hands = MagicMock()
    attach_verified_chat(orch.hands)  # send approvals need a verifiable chat
    orch.hands.execute_action.return_value = {"success": True, "message": "ok"}
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = [
        {"name": "type", "args": {"param": "hi"}, "id": "c1"},
        {"name": "open_url", "args": {"param": "https://example.com"}, "id": "c2"},
        {"name": "hotkey", "args": {"param": "enter"}, "id": "c3"},
    ]
    orch.llm.chat_stream.return_value = iter([])

    t1 = orch.process_text_turn("look at screen and open example", max_steps=1)
    assert t1["status"] == "incomplete" or t1["status"] == "awaiting_approval"
    # Direct sequence run with tainted=True: type runs, open_url pauses with has_typed=True and enter queued
    orch._clear_pending_permission()
    seq = [
        from_native_call({"name": "type", "args": {"param": "hi"}, "id": "c1"}),
        from_native_call({"name": "open_url", "args": {"param": "https://example.com"}, "id": "c2"}),
        from_native_call({"name": "hotkey", "args": {"param": "enter"}, "id": "c3"}),
    ]
    out1 = orch._execute_action_sequence(seq, "open example", b"IMG", 1, tainted=True)
    assert out1["status"] == "permission"
    cur1 = orch.approvals.peek()
    assert cur1 is not None and cur1.raw_action_type == "open_url"
    assert cur1.has_typed is True
    assert cur1.tainted is True
    assert [c.tool_call_id for c in cur1.remaining] == ["c3"]

    # Approving open_url resumes enter — which MUST be caught by messaging.enter_after_type (NOT run blindly!)
    orch.hands.execute_action.reset_mock()
    assert orch._execute_pending_permission("yes") is True
    assert orch.hands.execute_action.call_count == 1
    assert orch.hands.execute_action.call_args.args[0].name == "open_url"
    cur2 = orch.approvals.peek()
    assert cur2 is not None
    assert cur2.rule_id == "messaging.enter_after_type"
    assert cur2.is_send_message


def test_typing_shift_enter_continued_typing_preserves_identity_and_queue():
    orch = _make_orchestrator()
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.llm.chat_stream.return_value = iter(["System vitals look normal."])
    orch.hands = MagicMock()
    attach_verified_chat(orch.hands)  # send approvals need a verifiable chat
    orch.hands.execute_action.return_value = {"success": True, "message": "ok"}

    seq = [
        from_native_call({"name": "type", "args": {"param": "line 1"}, "id": "t1"}),
        from_native_call({"name": "hotkey", "args": {"param": "shift+enter"}, "id": "hk1"}),
        from_native_call({"name": "type", "args": {"param": "line 2"}, "id": "t2"}),
    ]
    out = orch._execute_action_sequence(seq, "WhatsApp Alex", b"IMG", 1, tainted=True)
    assert out["status"] == "permission"
    cur = orch.approvals.peek()
    assert cur.rule_id == "messaging.modified_enter_after_type"
    assert cur.call.param == "shift+enter"
    assert cur.call.tool_call_id == "hk1"
    assert [c.tool_call_id for c in cur.remaining] == ["t2"]

    orch.hands.execute_action.reset_mock()
    assert orch._execute_pending_permission("yes") is True
    ran = [c.args[0] for c in orch.hands.execute_action.call_args_list]
    assert [(r.name, r.param, r.tool_call_id) for r in ran] == [
        ("hotkey", "shift+enter", "hk1"),
        ("type", "line 2", "t2"),
    ]
    # After typing line 2 in a messaging turn, synthetic Enter is armed via ActionGate
    cur_after = orch.approvals.peek()
    assert cur_after is not None
    assert cur_after.rule_id == "messaging.enter_after_type"


@pytest.mark.parametrize("combo", ["ctrl+enter", "alt+enter"])
def test_ctrl_and_alt_enter_preserve_identity_when_queued(combo):
    orch = _make_orchestrator()
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.llm.chat_stream.return_value = iter(["System vitals look normal."])
    orch.hands = MagicMock()
    attach_verified_chat(orch.hands)  # send approvals need a verifiable chat
    orch.hands.execute_action.return_value = {"success": True, "message": "ok"}
    seq = [
        from_native_call({"name": "type", "args": {"param": "draft"}, "id": "t1"}),
        from_native_call({"name": "hotkey", "args": {"param": combo}, "id": "hk-mod"}),
    ]
    out = orch._execute_action_sequence(seq, "WhatsApp Alex", b"IMG", 1)
    assert out["status"] == "permission"
    cur_mod = orch.approvals.peek()
    assert cur_mod.call.param == combo
    assert cur_mod.call.tool_call_id == "hk-mod"
    assert not cur_mod.is_send_message


def test_synthetic_enter_respects_action_gate_and_dry_run():
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Typed."}
    orch.action_gate.check = MagicMock(
        side_effect=[
            Verdict(Decision.ALLOW, "medium", "ok", "allow.default", from_native_call({"name": "type", "args": {"param": "hi"}, "id": "t1"})),
            Verdict(Decision.DENY, "high", "blocked synth", "custom.deny", parse_action("hotkey: enter", source="approval")),
        ]
    )
    out = orch._execute_action_sequence(
        [from_native_call({"name": "type", "args": {"param": "hi"}, "id": "t1"})],
        "WhatsApp Alex",
        b"IMG",
        1,
    )
    assert out["status"] == "error"
    assert orch.approvals.peek() is None


def test_denial_expiry_panic_and_replay_clear_all_context():
    orch = _make_orchestrator(ttl_seconds=10.0)
    orch.hands = MagicMock()

    def _arm():
        orch._set_pending_permission(
            {"action_type": "type", "target": "hi", "param": "hi", "call": parse_action("type: hi")},
            user_goal="goal",
            remaining_actions=[parse_action("type: next")],
            tainted=True,
            has_typed=True,
            is_messaging_turn=True,
        )

    def _assert_cleared():
        assert orch.approvals.peek() is None

    # Denial
    _arm()
    assert orch._execute_pending_permission("no") is True
    _assert_cleared()
    orch.hands.execute_action.assert_not_called()

    # Expiry
    with patch("tanvi.agent.orchestrator.time.monotonic", return_value=100.0):
        _arm()
    with patch("tanvi.agent.orchestrator.time.monotonic", return_value=111.0):
        assert orch._execute_pending_permission("yes") is False
    _assert_cleared()
    orch.hands.execute_action.assert_not_called()

    # Panic
    _arm()
    orch._clear_pending_permission()
    _assert_cleared()

    # Replay (no remaining queued actions — second 'yes' must not re-execute anything)
    orch._set_pending_permission(
        {"action_type": "type", "target": "hi", "param": "hi", "call": parse_action("type: hi")},
        user_goal="goal",
        remaining_actions=[],
        tainted=False,
        has_typed=False,
        is_messaging_turn=False,
    )
    orch.hands.execute_action.return_value = {"success": True, "message": "ok"}
    assert orch._execute_pending_permission("yes") is True
    assert orch._execute_pending_permission("yes") is False


def test_overwrite_reroute_does_not_loop():
    orch = _make_orchestrator()
    orch.hands = MagicMock()
    orch.hands.execute_action.return_value = {"success": True, "message": "Written."}
    bound = parse_action("write_file: C:/tmp/report.txt | body")
    dest = os.path.abspath(os.path.join(os.path.expanduser("~/Downloads"), "report.txt"))
    orch._set_pending_permission({"action_type": "write_file", "target": "C:/tmp/report.txt", "param": "C:/tmp/report.txt | body", "call": bound})

    with patch("tanvi.agent.approval_flow.os.path.exists", return_value=True):
        assert orch._execute_pending_permission("yes, save it in downloads") is True
        assert orch.approvals.peek() is not None
        orch.hands.execute_action.assert_not_called()
        # Second confirmation for the SAME rerouted path MUST execute instead of looping forever
        assert orch._execute_pending_permission("yes, save it in downloads") is True
        orch.hands.execute_action.assert_called_once()
        assert dest in orch.hands.execute_action.call_args.args[0].param


# ---------------------------------------------------------------------------
# 4. Backlog regressions: registry flags, UIA refs, confirmations, logging
# ---------------------------------------------------------------------------

def test_cancel_timer_mutates_and_play_youtube_is_taint_sensitive():
    assert GLOBAL_ACTION_REGISTRY.get("cancel_timer").read_only is False
    assert "play_youtube" in TAINT_SENSITIVE_ACTIONS
    assert ActionGate(dry_run=True).check("cancel_timer").decision is Decision.DRY_RUN
    assert ActionGate().check("play_youtube: lofi", TurnContext(tainted=True)).decision is Decision.NEEDS_APPROVAL


def test_uia_ref_resolution_and_stale_ref_denial():
    uia = MagicMock()
    uia.is_available.return_value = True
    uia.get_control_by_ref.return_value = {"ref": "@e4", "name": "Delete Account", "control_type": "Button"}
    v = ActionGate().check("uia_click: @e4", TurnContext(), uia=uia)
    assert v.decision is Decision.NEEDS_APPROVAL
    assert v.rule_id == "ui.high_risk_target"

    uia.get_control_by_ref.return_value = None
    v_stale = ActionGate().check("uia_click: @e99", TurnContext(), uia=uia)
    assert v_stale.decision is Decision.DENY
    assert v_stale.rule_id == "uia.stale_ref"


@pytest.mark.parametrize("text,act", [
    ("yes, can you delete it?", "delete_file"),
    ("ok should I send it", "whatsapp_draft"),
    ("yes save in downloads or desktop", "write_file"),
    ("yes, save to desktop and downloads", "write_file"),
])
def test_intro_word_questions_and_conflicting_destinations_rejected(text, act):
    assert classify_confirmation(text, act) is None


def test_orchestrator_logs_redact_memory_search_and_transcripts(caplog):
    secret = "PRIVATE_SSN_999000"
    orch = _make_orchestrator()
    orch.llm = MagicMock()
    orch.web_searcher.search.return_value = "ok"
    orch.memory.save_memory.return_value = {"saved": True}
    with caplog.at_level(logging.INFO):
        orch._apply_memory_ops(ParsedReply(memories_to_save=[secret], memories_to_forget=[secret]))
        orch._record_native_tool_results(
            [{"name": "save_memory", "args": {"fact": secret}, "id": "m-1"}],
        )
    combined = "\n".join(r.getMessage() for r in caplog.records)
    assert secret not in combined


# ---------------------------------------------------------------------------
# 5. Phase II Final Follow-up regressions (issues 1-4 + prompt details)
# ---------------------------------------------------------------------------

def test_plain_enter_preserves_tool_call_id_and_resumes_remaining_queue():
    orch = _make_orchestrator()
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.llm.chat_stream.return_value = iter(["System vitals look normal."])
    orch.hands = MagicMock()
    attach_verified_chat(orch.hands)  # send approvals need a verifiable chat
    orch.hands.execute_action.return_value = {"success": True, "message": "ok"}

    seq = [
        from_native_call({"name": "type", "args": {"param": "hello"}, "id": "t1"}),
        from_native_call({"name": "hotkey", "args": {"param": "enter"}, "id": "ent-42"}),
        from_native_call({"name": "system_vitals", "args": {}, "id": "sv-99"}),
    ]
    out = orch._execute_action_sequence(seq, "WhatsApp Alex", b"IMG", 1)
    assert out["status"] == "permission"
    cur_ent = orch.approvals.peek()
    assert cur_ent.is_send_message
    assert cur_ent.call.tool_call_id == "ent-42"
    assert [c.tool_call_id for c in cur_ent.remaining] == ["sv-99"]

    orch.hands.execute_action.reset_mock()
    assert orch._execute_pending_permission("yes, send it") is True
    ran = [c.args[0] for c in orch.hands.execute_action.call_args_list]
    assert [(r.name, r.tool_call_id) for r in ran] == [
        ("hotkey", "ent-42"),
        ("system_vitals", "sv-99"),
    ]


def test_type_line1_type_line2_shift_enter_never_fires_premature_synthetic_enter():
    orch = _make_orchestrator()
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.llm.chat_stream.return_value = iter(["System vitals look normal."])
    orch.hands = MagicMock()
    attach_verified_chat(orch.hands)  # send approvals need a verifiable chat
    orch.hands.execute_action.return_value = {"success": True, "message": "ok"}

    seq = [
        from_native_call({"name": "type", "args": {"param": "line 1"}, "id": "t1"}),
        from_native_call({"name": "type", "args": {"param": "line 2"}, "id": "t2"}),
        from_native_call({"name": "hotkey", "args": {"param": "shift+enter"}, "id": "sh-1"}),
    ]
    out = orch._execute_action_sequence(seq, "WhatsApp Alex", b"IMG", 1)
    assert out["status"] == "permission"
    cur_sh = orch.approvals.peek()
    assert cur_sh.rule_id == "messaging.modified_enter_after_type"
    assert cur_sh.call.param == "shift+enter"
    assert cur_sh.call.tool_call_id == "sh-1"
    ran = [c.args[0] for c in orch.hands.execute_action.call_args_list]
    assert [(r.name, r.param, r.tool_call_id) for r in ran] == [
        ("type", "line 1", "t1"),
        ("type", "line 2", "t2"),
    ]


def test_single_authoritative_gate_and_contradictory_allow_dry_run_block_rejected():
    orch = _make_orchestrator(dry_run=False)
    orch.hands = MagicMock()
    # Replacing orch.action_gate with a dry-run gate MUST take effect even though old safety_judge is dry_run=False
    orch.action_gate = ActionGate(dry_run=True)
    out = orch._execute_action_sequence([parse_action("type: hello")], "type hello", None, 1)
    assert out["status"] == "done"
    assert "dry-run" in out["verified_speech"].lower()
    orch.hands.execute_action.assert_not_called()

    # Contradictory verdict (ALLOW + dry_run_block=True) MUST be denied without dispatch
    call = parse_action("type: hello")
    orch.action_gate = ActionGate(dry_run=False)
    orch.action_gate.check = MagicMock(
        return_value=Verdict(Decision.ALLOW, "low", "oops", "allow.default", call, dry_run_block=True)
    )
    out2 = orch._execute_action_sequence([call], "type hello", None, 1)
    assert out2["status"] == "error"
    orch.hands.execute_action.assert_not_called()


def test_dry_run_overrides_model_success_speech_when_speed_or_memory_skipped():
    orch = _make_orchestrator(dry_run=True)
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.llm.chat_stream.return_value = iter([
        "<SPEED>1.5</SPEED><MEMORY>secret fact</MEMORY>All done! I saved your memory and sped up my voice."
    ])

    res = orch.process_text_turn("speed up and remember secret fact")
    assert res["status"] == "complete"
    assert "dry-run" in res["speech"].lower()
    assert "skipped" in res["speech"].lower()
    assert "speech speed" in res["speech"].lower()
    assert "memory" in res["speech"].lower()
    assert "i saved your memory" not in res["speech"].lower()
    orch.tts.set_speed.assert_not_called()
    orch.memory.save_memory.assert_not_called()


def test_approval_prompts_include_action_details_while_logs_stay_redacted(caplog):
    cmd = "powershell | -Command whoami"
    with caplog.at_level(logging.WARNING):
        v = ActionGate().check(f"open_app: {cmd}")
    assert cmd in v.reason
    assert cmd not in "\n".join(r.getMessage() for r in caplog.records)

