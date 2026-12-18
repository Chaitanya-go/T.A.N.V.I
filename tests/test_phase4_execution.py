"""
Phase 4 tests for approval-bound ActionGate.execute(), structural confirmed=True lockdown,
reroute spoken confirmation, and Phase II carryovers (#5 runtime dry-run via _get_gate,
#6 dry-run streaming speech deferral & multi-step skipped notices).
"""

import os
import pathlib
import re
import sys
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tanvi.actions.call import from_native_call, parse_action
from tanvi.agent.approvals import ApprovalStore, PendingApproval
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.safety.gate import ActionGate
from tanvi.safety.judge import SafetyJudge
from tanvi.safety.verdict import Decision, TurnContext, Verdict


def _make_orchestrator(dry_run: bool = False) -> TanviOrchestrator:
    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    orch.approvals = ApprovalStore()
    orch.permission_ttl_seconds = 45.0
    orch.native_tools_enabled = True
    orch.hud = None
    orch.panic_monitor = None
    orch.action_gate = ActionGate(dry_run=dry_run)
    orch.safety_judge = SafetyJudge(gate=orch.action_gate)
    orch.hands = MagicMock()
    orch.action_gate.hands = orch.hands
    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()
    return orch


def test_confirmed_true_execute_action_exists_only_in_safety_gate():
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    hits = []
    pat = re.compile(r"execute_action\([^)]*confirmed\s*=\s*True")
    for p in sorted(src_root.rglob("*.py")):
        text = p.read_text(encoding="utf-8")
        if pat.search(text):
            hits.append(p.relative_to(src_root).as_posix())
    assert hits == ["tanvi/safety/gate.py"]


def test_action_gate_execute_enforces_fingerprint_expiry_and_gate_rules():
    hands = MagicMock()
    hands.execute_action.return_value = {"success": True, "message": "Done."}
    store = ApprovalStore()
    gate = ActionGate(dry_run=False, hands=hands, approval_store=store)

    call = from_native_call({"name": "open_url", "args": {"param": "https://example.com"}, "id": "u-1"})

    # 1. Without approval under taint -> needs approval, never executes
    res_no_app = gate.execute(call, ctx=TurnContext(tainted=True))
    assert res_no_app["success"] is False
    assert res_no_app["requires_permission"] is True
    hands.execute_action.assert_not_called()

    # 2. PendingApproval BEFORE affirmative authorization -> denied, never executes
    approval = PendingApproval(
        call=call,
        reason="Approve?",
        rule_id="taint.sensitive",
        user_goal="open example",
        remaining=(),
        tainted=True,
        created_at=100.0,
        ttl_seconds=30.0,
        raw_action_type="open_url",
        raw_param=call.param,
    )
    store.set(approval)
    res_no_auth = gate.execute(call, approval, now=105.0)
    assert res_no_auth["success"] is False
    assert res_no_auth["denied"] is True
    assert res_no_auth["rule_id"] == "fail_closed.missing_authorization"
    hands.execute_action.assert_not_called()

    # 3. Issue single-use authorization; fingerprint mismatch -> denied, never executes
    taken, gen = store.take_with_generation()
    auth = store.authorize(taken, call, confirmed=True, expected_generation=gen, now=105.0)
    assert auth is not None
    other_call = from_native_call({"name": "open_url", "args": {"param": "https://evil.com"}, "id": "u-1"})
    res_mismatch = gate.execute(other_call, taken, authorization=auth, now=105.0)
    assert res_mismatch["success"] is False
    assert res_mismatch["denied"] is True
    hands.execute_action.assert_not_called()

    # 4. Expired approval -> blocked without execution
    res_exp = gate.execute(call, taken, authorization=auth, now=135.0)
    assert res_exp["success"] is False
    assert res_exp["expired"] is True
    hands.execute_action.assert_not_called()

    # 5. Re-authorize & execute once -> executes with confirmed=True once
    store.set(approval)
    taken2, gen2 = store.take_with_generation()
    auth2 = store.authorize(taken2, call, confirmed=True, expected_generation=gen2, now=105.0)
    res_ok = gate.execute(call, taken2, authorization=auth2, now=110.0)
    assert res_ok["success"] is True
    hands.execute_action.assert_called_once_with(call, confirmed=True)

    # 6. Replay of same approval + consumed authorization -> denied!
    res_replay = gate.execute(call, taken2, authorization=auth2, now=111.0)
    assert res_replay["success"] is False
    assert res_replay["denied"] is True
    assert hands.execute_action.call_count == 1


def test_rerouted_write_speaks_saved_to_folder_instead():
    orch = _make_orchestrator()
    orch.hands.execute_action.return_value = {"success": True, "message": "Wrote file."}
    call = parse_action("write_file: C:/tmp/notes.txt | hello")
    orch._set_pending_permission({
        "action_type": "write_file",
        "target": "C:/tmp/notes.txt",
        "param": "C:/tmp/notes.txt | hello",
        "call": call,
    })
    spoken = []
    assert orch._execute_pending_permission("yes, save it in downloads", speak_fn=spoken.append) is True
    assert any("saved to downloads instead" in s.lower() for s in spoken)


def test_runtime_dry_run_commands_update_authoritative_gate():
    orch = _make_orchestrator(dry_run=False)
    # Replace action_gate cleanly so old safety_judge no longer shares its gate
    orch.action_gate = ActionGate(dry_run=False, hands=orch.hands)
    assert orch.action_gate.dry_run is False

    out_on = orch.process_text_turn("enable dry run")
    assert out_on["status"] == "complete"
    assert orch.action_gate.dry_run is True
    assert orch._is_dry_run() is True

    out_toggle = orch.process_text_turn("toggle dry run")
    assert orch.action_gate.dry_run is False
    assert "disabled" in out_toggle["speech"].lower()

    out_on2 = orch.process_text_turn("toggle dry run")
    assert orch.action_gate.dry_run is True
    assert "enabled" in out_on2["speech"].lower()


def test_dry_run_defers_streaming_speech_and_keeps_notice_across_multi_step_turn():
    orch = _make_orchestrator(dry_run=True)
    orch.web_searcher.search.return_value = "Pune 28C"
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    # Step 1 emits unverified claim + <MEMORY> + <SEARCH>; Step 2 emits final reply
    orch.llm.chat_stream.side_effect = [
        iter(["I saved ", "your secret memory! ", "<MEMORY>my pin is 1234</MEMORY><SEARCH>weather Pune</SEARCH>"]),
        iter(["It is 28 degrees in Pune."]),
    ]
    spoken = []
    res = orch._run_turn_engine(
        "remember my pin and check Pune weather",
        on_sentence=spoken.append,
    )
    assert res["status"] == "complete"
    # Streaming speech MUST NOT have spoken the unverified "I saved your secret memory!" claim
    assert not any("saved your secret memory" in s.lower() for s in spoken)
    assert "dry-run" in res["speech"].lower()
    assert "skipped memory update" in res["speech"].lower()
    assert any("skipped memory update" in s.lower() for s in spoken)
    orch.memory.save_memory.assert_not_called()
