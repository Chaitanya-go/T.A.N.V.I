"""
Phase 2 unit tests for ActionGate, Verdict, Decision, and TurnContext.
Tests every safety rule directly without constructing an orchestrator.
"""

from dataclasses import FrozenInstanceError
import logging
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tanvi.actions.call import ActionCall, from_native_call, parse_action
from tanvi.actions.registry import ActionSpec, GLOBAL_ACTION_REGISTRY
from tanvi.safety.gate import ActionGate
from tanvi.safety.judge import SafetyJudge
from tanvi.safety.verdict import Decision, TurnContext, Verdict


@pytest.mark.parametrize(
    "payload,ctx,dry_run,expected_decision,expected_rule_id,expected_dry_run_block",
    [
        # Fail-closed unknown (ALWAYS DENY, even when confirmed)
        ("totally_unknown_action: arg", TurnContext(), False, Decision.DENY, "fail_closed.unknown", False),
        ("totally_unknown_action: arg", TurnContext(confirmed=True), False, Decision.DENY, "fail_closed.unknown", False),
        # Pure read-only low-risk observation
        ("list_files: Downloads", TurnContext(tainted=True), True, Decision.ALLOW, "allow.read_only", False),
        # Messaging Enter rule moved out of orchestrator
        ("hotkey: enter", TurnContext(has_typed=True), False, Decision.NEEDS_APPROVAL, "messaging.enter_after_type", False),
        ("hotkey: enter", TurnContext(is_messaging_turn=True), True, Decision.DRY_RUN, "messaging.enter_after_type", True),
        # Modified Enter shortcuts keep their own rule_id and never convert to plain Enter
        ("hotkey: shift+enter", TurnContext(has_typed=True), False, Decision.NEEDS_APPROVAL, "messaging.modified_enter_after_type", False),
        ("hotkey: ctrl+enter", TurnContext(is_messaging_turn=True), False, Decision.NEEDS_APPROVAL, "messaging.modified_enter_after_type", False),
        ("hotkey: alt+enter", TurnContext(has_typed=True), True, Decision.DRY_RUN, "messaging.modified_enter_after_type", True),
        # Launch / file / hotkey / UI / taint / dry-run / default allow
        ("open_app: powershell | -Command calc", TurnContext(), False, Decision.NEEDS_APPROVAL, "launch.shell_or_args", False),
        ("open_file: script.py", TurnContext(), False, Decision.NEEDS_APPROVAL, "file.dangerous_extension", False),
        ("hotkey: win+r", TurnContext(), False, Decision.NEEDS_APPROVAL, "hotkey.dangerous", False),
        ("click: 500, 500 | Pay Now", TurnContext(), False, Decision.NEEDS_APPROVAL, "ui.high_risk_target", False),
        ("open_url: https://example.com", TurnContext(tainted=True), False, Decision.NEEDS_APPROVAL, "taint.sensitive", False),
        ("type: hello", TurnContext(), True, Decision.DRY_RUN, "dry_run.preview", True),
        ("type: hello", TurnContext(tainted=True), False, Decision.ALLOW, "allow.default", False),
    ],
)
def test_action_gate_rule_ids_and_decisions(
    payload, ctx, dry_run, expected_decision, expected_rule_id, expected_dry_run_block
):
    gate = ActionGate(dry_run=dry_run)
    verdict = gate.check(payload, ctx)
    assert isinstance(verdict, Verdict)
    assert verdict.decision is expected_decision
    assert verdict.rule_id == expected_rule_id
    assert (verdict.decision is Decision.NEEDS_APPROVAL) is (expected_decision is Decision.NEEDS_APPROVAL)
    assert (verdict.dry_run_block or verdict.decision is Decision.DRY_RUN) is expected_dry_run_block
    assert verdict.rule_id == expected_rule_id
    assert verdict.call.name == verdict.call.name


def test_action_gate_inconsistent_call_fails_closed():
    spoofed = ActionCall(name="type", param="secret", raw_name="type", spec=None, source="native", tool_call_id="bad-1")
    verdict = ActionGate(dry_run=True).check(spoofed, TurnContext(confirmed=True))
    assert verdict.decision is Decision.DENY
    assert verdict.rule_id == "fail_closed.inconsistent"
    assert verdict.risk == "high"
    assert verdict.dry_run_block is True


def test_action_gate_spec_requires_confirmation_rule_id():
    custom_spec = ActionSpec(
        name="phase2_gated_sync",
        handler_name="phase2_gated_sync",
        risk="medium",
        read_only=False,
        requires_confirmation=True,
    )
    GLOBAL_ACTION_REGISTRY.register(custom_spec)
    try:
        v = ActionGate().check("phase2_gated_sync: now")
        assert v.decision is Decision.NEEDS_APPROVAL
        assert v.rule_id == "spec.requires_confirmation"
    finally:
        GLOBAL_ACTION_REGISTRY._specs.pop("phase2_gated_sync", None)
        GLOBAL_ACTION_REGISTRY._alias_map.pop("phase2_gated_sync", None)


def test_modified_enter_preserves_call_and_tool_id():
    call = from_native_call({"name": "hotkey", "args": {"param": "shift+enter"}, "id": "hk-42"})
    verdict = ActionGate().check(call, TurnContext(has_typed=True))
    assert verdict.decision is Decision.NEEDS_APPROVAL
    assert verdict.rule_id == "messaging.modified_enter_after_type"
    assert verdict.call is call
    assert verdict.call.param == "shift+enter"
    assert verdict.call.tool_call_id == "hk-42"


def test_verdict_is_immutable_and_non_allow_logs_rule_id_without_raw_param(caplog):
    secret = "SUPER_SECRET_PAYLOAD_12345"
    call = from_native_call({"name": "open_url", "args": {"param": f"https://example.com/{secret}"}, "id": "u-7"})
    with caplog.at_level(logging.WARNING):
        verdict = ActionGate().check(call, TurnContext(tainted=True))

    with pytest.raises(FrozenInstanceError):
        verdict.rule_id = "tampered"

    combined = "\n".join(r.getMessage() for r in caplog.records)
    assert "rule_id=taint.sensitive" in combined
    assert "id=u-7" in combined
    assert "decision=needs_approval" in combined
    assert secret not in combined


def test_safety_judge_returns_verdict_and_syncs_dry_run_with_gate():
    gate = ActionGate(dry_run=False)
    judge = SafetyJudge(gate=gate)
    judge.set_dry_run(True)
    assert gate.dry_run is True
    verdict = judge.evaluate(parse_action("type: hello"))
    assert isinstance(verdict, Verdict)
    assert verdict.decision is Decision.DRY_RUN
    assert verdict.rule_id == "dry_run.preview"
    assert verdict.dry_run_block is True
