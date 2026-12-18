"""
Phase 3 unit and concurrency tests for PendingApproval and ApprovalStore.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import os
import sys
import threading
import time
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tanvi.actions.call import from_native_call, parse_action
from tanvi.agent.approvals import ApprovalStore, PendingApproval
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.safety.gate import ActionGate
from tanvi.safety.judge import SafetyJudge
from tanvi.safety.verdict import TurnContext


def _make_orchestrator(dry_run: bool = False, ttl_seconds: float = 45.0) -> TanviOrchestrator:
    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    orch.approvals = ApprovalStore()
    orch.permission_ttl_seconds = ttl_seconds
    orch.native_tools_enabled = True
    orch.hud = None
    orch.panic_monitor = None
    orch.action_gate = ActionGate(dry_run=dry_run)
    orch.safety_judge = SafetyJudge(gate=orch.action_gate)
    orch.hands = MagicMock()
    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()
    return orch


def test_pending_approval_is_immutable_and_checks_expiry():
    call = parse_action("write_file: notes.txt | hi")
    approval = PendingApproval(
        call=call,
        reason="Approve?",
        rule_id="taint.sensitive",
        user_goal="write notes",
        remaining=(),
        tainted=True,
        created_at=100.0,
        ttl_seconds=30.0,
    )
    with pytest.raises(FrozenInstanceError):
        approval.tainted = False

    assert approval.expired(129.9) is False
    assert approval.expired(130.0) is False
    assert approval.expired(130.1) is True


@pytest.mark.parametrize("folder", ["Downloads", "Desktop"])
def test_amend_destination_reroutes_write_actions_and_rejects_others(folder):
    write_call = from_native_call({"name": "write_file", "args": {"param": "C:/tmp/sub/report.txt | body"}, "id": "w-1"})
    approval = PendingApproval(
        call=write_call,
        reason="Approve?",
        rule_id="handler:write_file",
        user_goal="write",
        remaining=(),
        tainted=False,
        created_at=1.0,
        ttl_seconds=45.0,
        raw_action_type="write_file",
        raw_param=write_call.param,
    )
    amended = approval.amend_destination(folder)
    expected_path = os.path.abspath(os.path.join(os.path.expanduser(f"~/{folder}"), "report.txt"))
    assert amended.call.param == f"{expected_path} | body"
    assert amended.call.tool_call_id == "w-1"
    assert amended.target == expected_path

    # Reject invalid folders and non-write actions
    with pytest.raises(ValueError):
        approval.amend_destination("System32")

    del_approval = PendingApproval(
        call=parse_action("delete_file: notes.txt"),
        reason="Delete?",
        rule_id="handler:delete_file",
        user_goal="delete",
        remaining=(),
        tainted=False,
        created_at=1.0,
        ttl_seconds=45.0,
    )
    with pytest.raises(ValueError):
        del_approval.amend_destination("Downloads")


def test_approval_store_atomic_single_slot_and_concurrent_take():
    store = ApprovalStore()
    call = parse_action("type: hello")
    a = PendingApproval(
        call=call,
        reason="Approve?",
        rule_id="test.rule",
        user_goal="goal",
        remaining=(),
        tainted=False,
        created_at=1.0,
        ttl_seconds=45.0,
    )
    store.set(a)
    assert store.peek() is a

    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        return store.take()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: worker(), range(8)))

    taken = [r for r in results if r is not None]
    assert taken == [a]
    assert store.peek() is None


def test_concurrent_double_yes_and_panic_race_execute_at_most_once():
    for _ in range(10):
        orch = _make_orchestrator()
        orch.hands.execute_action.return_value = {"success": True, "message": "Done."}
        orch._set_pending_permission({
            "action_type": "type",
            "target": "hi",
            "param": "hi",
            "call": parse_action("type: hi"),
        })

        barrier = threading.Barrier(2)

        def approve():
            barrier.wait()
            return orch._execute_pending_permission("yes")

        def panic():
            barrier.wait()
            orch._on_panic()
            return "panic"

        # 1. Double concurrent "yes" executes at most once
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(approve)
            f2 = pool.submit(approve)
            r1, r2 = f1.result(), f2.result()
        assert (r1 ^ r2) is True
        assert orch.hands.execute_action.call_count == 1
        assert orch.approvals.peek() is None

        # 2. Panic vs "yes" race executes at most once and always leaves store empty
        orch.hands.execute_action.reset_mock()
        orch._set_pending_permission({
            "action_type": "type",
            "target": "hi",
            "param": "hi",
            "call": parse_action("type: hi"),
        })
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(approve)
            fb = pool.submit(panic)
            fa.result()
            fb.result()
        assert orch.hands.execute_action.call_count <= 1
        assert orch.approvals.peek() is None


def test_set_pending_permission_builds_from_verdict_and_handler_result():
    orch = _make_orchestrator()
    call = from_native_call({"name": "open_url", "args": {"param": "https://example.com"}, "id": "v-1"})
    verdict = orch.action_gate.check(call, TurnContext(tainted=True))
    orch._set_pending_permission(verdict, user_goal="open url", remaining_actions=[], tainted=True)

    stored = orch.approvals.peek()
    assert isinstance(stored, PendingApproval)
    assert stored.call is call
    assert stored.rule_id == "taint.sensitive"
    assert stored.kind == "action"

    # Handler-returned requires_permission builds rule_id="handler:<action>"
    src_call = from_native_call({"name": "delete_file", "args": {"param": "notes.txt"}, "id": "d-1"})
    orch._set_pending_permission(
        {"requires_permission": True, "action_type": "delete_file", "target": "C:/tmp/notes.txt", "param": "C:/tmp/notes.txt", "message": "Delete?"},
        user_goal="delete notes",
        source_call=src_call,
    )
    handler_stored = orch.approvals.peek()
    assert handler_stored.rule_id == "handler:delete_file"
    assert handler_stored.call.name == "delete_file"
    assert handler_stored.call.param == "C:/tmp/notes.txt"
    assert handler_stored.call.tool_call_id == "d-1"


def test_compat_properties_delegate_to_store_and_reset_on_clear():
    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    call = parse_action("write_file: a.txt | hi")
    orch.pending_permission = {"action_type": "write_file", "target": "a.txt", "param": "a.txt | hi", "call": call}
    orch.pending_user_goal = "save a.txt"
    orch.pending_remaining_actions = [parse_action("system_vitals")]
    orch.pending_tainted = True
    orch.pending_has_typed = True
    orch.pending_is_messaging_turn = True

    stored = orch.approvals.peek()
    assert stored.user_goal == "save a.txt"
    assert [c.name for c in stored.remaining] == ["system_vitals"]
    assert stored.tainted is True
    assert stored.has_typed is True
    assert stored.is_messaging_turn is True

    orch._clear_pending_permission("test")
    assert orch.pending_permission is None
    assert orch.pending_user_goal == ""
    assert orch.pending_remaining_actions == []
    assert orch.pending_tainted is False
    assert orch.pending_has_typed is False
    assert orch.pending_is_messaging_turn is False
