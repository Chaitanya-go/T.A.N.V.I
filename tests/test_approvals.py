"""
Phase 3 unit and concurrency tests for PendingApproval and ApprovalStore.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import os
import importlib
import inspect
import pkgutil
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tanvi.actions.call import from_native_call, parse_action
from tanvi.agent.approvals import ApprovalStore, PendingApproval
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.safety.gate import ActionGate
from tanvi.safety.judge import SafetyJudge
from tanvi.safety.verdict import Decision, TurnContext, Verdict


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


# ---------------------------------------------------------------------------
# Phase III Review regressions (items 1-4)
# ---------------------------------------------------------------------------

def test_panic_after_take_before_dispatch_cancels_ordinary_and_send_message():
    # 1. Ordinary action: panic fires inside gate.check during revalidation -> no dispatch
    orch = _make_orchestrator()
    call = parse_action("type: hello")
    orch._set_pending_permission({"action_type": "type", "target": "hello", "param": "hello", "call": call})
    orig_check = orch.action_gate.check

    def panic_during_recheck(c, ctx=None, uia=None):
        v = orig_check(c, ctx, uia=uia)
        orch._on_panic()
        return v

    orch.action_gate.check = panic_during_recheck
    assert orch._execute_pending_permission("yes") is True
    orch.hands.execute_action.assert_not_called()

    # 2. Send-message approval: panic fires during revalidation -> no dispatch
    orch2 = _make_orchestrator()
    orch2._set_pending_permission({"action_type": "whatsapp_draft", "target": "send_message", "param": "enter"})
    orig_check2 = orch2.action_gate.check

    def panic_during_send_recheck(c, ctx=None, uia=None):
        v = orig_check2(c, ctx, uia=uia)
        orch2._on_panic()
        return v

    orch2.action_gate.check = panic_during_send_recheck
    assert orch2._execute_pending_permission("yes, send it") is True
    orch2.hands.confirm_whatsapp_send.assert_not_called()
    orch2.hands.execute_action.assert_not_called()


def test_panic_during_initial_approval_creation_refuses_to_arm():
    orch = _make_orchestrator()
    call = parse_action("open_url: https://example.com")
    orig_check = orch.action_gate.check

    def panic_on_check(c, ctx=None, uia=None):
        v = orig_check(c, ctx, uia=uia)
        orch._on_panic()
        return v

    orch.action_gate.check = panic_on_check
    out = orch._execute_action_sequence([call], "open example", b"IMG", 1, tainted=True)
    assert out["status"] == "aborted"
    assert orch.approvals.peek() is None
    assert orch.pending_permission is None


def test_replacement_of_in_flight_approval_invalidates_prior_evaluation():
    orch = _make_orchestrator()
    first = parse_action("type: first")
    replacement = parse_action("type: second")
    orch._set_pending_permission({"action_type": "type", "target": "first", "param": "first", "call": first})
    orig_check = orch.action_gate.check

    def replace_during_recheck(c, ctx=None, uia=None):
        v = orig_check(c, ctx, uia=uia)
        orch._set_pending_permission({"action_type": "type", "target": "second", "param": "second", "call": replacement})
        return v

    orch.action_gate.check = replace_during_recheck
    assert orch._execute_pending_permission("yes") is True
    orch.hands.execute_action.assert_not_called()
    # Newer replacement remains intact in the store
    assert orch.approvals.peek().call == replacement


def test_expiration_during_revalidation_aborts_before_dispatch():
    # 1. Ordinary action expires inside revalidation
    orch = _make_orchestrator(ttl_seconds=10.0)
    call = parse_action("type: hello")
    now_box = [100.0]
    orig_check = orch.action_gate.check

    def expire_during_recheck(c, ctx=None, uia=None):
        now_box[0] = 115.0
        return orig_check(c, ctx, uia=uia)

    orch.action_gate.check = expire_during_recheck
    with patch("tanvi.agent.orchestrator.time.monotonic", side_effect=lambda: now_box[0]):
        orch._set_pending_permission({"action_type": "type", "target": "hello", "param": "hello", "call": call})
        assert orch._execute_pending_permission("yes") is True
    orch.hands.execute_action.assert_not_called()

    # 2. Send-message expires inside revalidation
    orch2 = _make_orchestrator(ttl_seconds=10.0)
    now_box2 = [200.0]
    orig_check2 = orch2.action_gate.check

    def expire_send_recheck(c, ctx=None, uia=None):
        now_box2[0] = 215.0
        return orig_check2(c, ctx, uia=uia)

    orch2.action_gate.check = expire_send_recheck
    with patch("tanvi.agent.orchestrator.time.monotonic", side_effect=lambda: now_box2[0]):
        orch2._set_pending_permission({"action_type": "whatsapp_draft", "target": "send_message", "param": "enter"})
        assert orch2._execute_pending_permission("yes, send it") is True
    orch2.hands.confirm_whatsapp_send.assert_not_called()
    orch2.hands.execute_action.assert_not_called()


def test_from_verdict_rejects_non_needs_approval_and_identity_overrides():
    open_url = from_native_call({"name": "open_url", "args": {"param": "https://example.com"}, "id": "u-1"})
    delete_file = from_native_call({"name": "delete_file", "args": {"param": "secret.txt"}, "id": "u-1"})
    other_id_url = from_native_call({"name": "open_url", "args": {"param": "https://example.com"}, "id": "u-99"})
    tampered_url = from_native_call({"name": "open_url", "args": {"param": "https://evil.com"}, "id": "u-1"})

    for dec in (Decision.DENY, Decision.ALLOW, Decision.DRY_RUN):
        with pytest.raises(ValueError):
            PendingApproval.from_verdict(Verdict(dec, "high", "blocked", "fail_closed.unknown", open_url))

    needs_verdict = Verdict(Decision.NEEDS_APPROVAL, "high", "tainted", "taint.sensitive", open_url)
    # Action identity override
    with pytest.raises(ValueError):
        PendingApproval.from_verdict(needs_verdict, call=delete_file)
    # Tool-call ID override
    with pytest.raises(ValueError):
        PendingApproval.from_verdict(needs_verdict, call=other_id_url)
    # Non-write parameter override
    with pytest.raises(ValueError):
        PendingApproval.from_verdict(needs_verdict, call=tampered_url)


def test_python312_eager_annotation_and_package_import_compatibility():
    import tanvi

    for mod_info in pkgutil.walk_packages(tanvi.__path__, prefix="tanvi."):
        mod = importlib.import_module(mod_info.name)
        for obj in vars(mod).values():
            if getattr(obj, "__module__", None) != mod_info.name:
                continue
            if inspect.isfunction(obj):
                inspect.get_annotations(obj, eval_str=True)
            elif inspect.isclass(obj):
                inspect.get_annotations(obj, eval_str=True)
                for member in vars(obj).values():
                    if isinstance(member, property):
                        fns = (member.fget, member.fset, member.fdel)
                    elif isinstance(member, (classmethod, staticmethod)):
                        fns = (member.__func__,)
                    else:
                        fns = (member,)
                    for fn in fns:
                        if inspect.isfunction(fn):
                            inspect.get_annotations(fn, eval_str=True)
