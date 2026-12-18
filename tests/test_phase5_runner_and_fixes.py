"""
Phase V & Phase IV-Review Regression Suite:
Covers all 7 Phase IV review findings + ActionRunner / approval_flow / StepStatus contracts.
"""

from dataclasses import replace
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tanvi.actions import DesktopController
from tanvi.actions.call import from_native_call, parse_action
from tanvi.actions.common import VK_RETURN
from tanvi.agent.action_runner import StepResult, StepStatus
from tanvi.agent.approvals import ApprovalStore, ExecutionAuthorization, PendingApproval
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.safety.gate import ActionGate
from tanvi.safety.judge import SafetyJudge
from tanvi.safety.verdict import Decision, TurnContext, Verdict


def _make_orchestrator(dry_run: bool = False, hands=None) -> TanviOrchestrator:
    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    orch.approvals = ApprovalStore()
    orch.permission_ttl_seconds = 45.0
    orch.native_tools_enabled = True
    orch.hud = None
    orch.panic_monitor = None
    orch.hands = hands if hands is not None else DesktopController(uia=None)
    orch.action_gate = ActionGate(dry_run=dry_run, hands=orch.hands, approval_store=orch.approvals)
    orch.safety_judge = SafetyJudge(gate=orch.action_gate)
    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()
    return orch


# ---------------------------------------------------------------------------
# Finding #1 — WhatsApp cancellation during final draft verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("trigger", ["panic", "replacement", "expiry", "dry_run"])
def test_whatsapp_send_cancels_before_enter_on_abort_conditions(trigger):
    store = ApprovalStore()
    now_box = [100.0]

    class _AbortFlag:
        def __init__(self):
            self.ev = SimpleNamespace(is_set=lambda: False)
        def is_set(self):
            return self.ev.is_set()

    panic_flag = _AbortFlag()

    hands = DesktopController(uia=MagicMock())
    hands.open_application = lambda _: {"success": True}
    hands._bring_window_to_foreground = lambda _: 101
    hands.get_active_window = lambda: {"success": True, "active_title": "WhatsApp"}
    hands.click_screen = MagicMock(return_value={"success": True})
    hands._press_key = MagicMock()

    el = SimpleNamespace(
        CurrentHasKeyboardFocus=True,
        GetCurrentPattern=lambda _: SimpleNamespace(CurrentValue="Hello Alex"),
    )

    gate = ActionGate(dry_run=False, hands=hands, approval_store=store)
    send_call = parse_action("hotkey: enter", source="approval")
    approval = PendingApproval(
        call=send_call,
        reason="Shall I hit send?",
        rule_id="messaging.enter_after_type",
        user_goal="message Alex",
        remaining=(),
        tainted=False,
        created_at=100.0,
        ttl_seconds=30.0,
        kind="send_message",
        expected_recipient="Alex",
        expected_draft="Hello Alex",
        raw_action_type="whatsapp_draft",
        raw_param="enter",
    )
    store.set(approval)
    taken, gen = store.take_with_generation()
    auth = store.authorize(taken, send_call, expected_generation=gen, now=now_box[0])
    assert auth is not None

    call_n = [0]

    def _inspect_side_effect():
        call_n[0] += 1
        # Trigger the cancellation condition mid-verification before VK_RETURN
        if call_n[0] == 2:
            if trigger == "panic":
                panic_flag.ev = SimpleNamespace(is_set=lambda: True)
            elif trigger == "replacement":
                other = PendingApproval.from_verdict(
                    Verdict(Decision.NEEDS_APPROVAL, "high", "Confirm?", "taint.sensitive", parse_action("open_url: https://example.com")),
                    created_at=now_box[0],
                )
                store.set(other)
            elif trigger == "expiry":
                now_box[0] = 200.0
            elif trigger == "dry_run":
                gate.set_dry_run(True)
        return ({"name": "Type a message to Alex", "center": (900, 820)}, "Alex", el)

    hands._inspect_whatsapp_chat_box = MagicMock(side_effect=_inspect_side_effect)

    def _abort_check():
        if panic_flag.is_set() or not store.is_valid_generation(gen):
            return "Stopped immediately."
        return None

    res = gate.execute(
        send_call,
        taken,
        authorization=auth,
        ctx=TurnContext(user_text="message Alex", has_typed=True, is_messaging_turn=True, confirmed=True),
        now_fn=lambda: now_box[0],
        abort_check=_abort_check,
    )
    assert res["success"] is False
    assert res.get("aborted") is True
    hands._press_key.assert_not_called()


# ---------------------------------------------------------------------------
# Finding #2 — Empty or unverified WhatsApp drafts fail closed
# ---------------------------------------------------------------------------

def test_whatsapp_rejects_empty_draft_and_missing_or_unfocused_uia_elements():
    hands = DesktopController(uia=MagicMock())
    hands.uia.is_available.return_value = True
    hands.open_application = lambda _: {"success": True}
    hands._bring_window_to_foreground = lambda _: 101
    hands.get_active_window = lambda: {"success": True, "active_title": "WhatsApp"}
    hands.click_screen = MagicMock(return_value={"success": True})
    hands.type_text = MagicMock(return_value={"success": True})
    hands._press_key = MagicMock()

    # 1. Empty message ("current |") never drafts and never requests send confirmation
    res_empty = hands.whatsapp_draft("current |")
    assert res_empty["success"] is False
    assert not res_empty.get("requires_permission")
    assert "empty" in res_empty["message"].lower()

    # 2. confirm_whatsapp_send rejects empty expected_draft
    res_no_draft = hands.confirm_whatsapp_send(expected_recipient="Alex", expected_draft="   ")
    assert res_no_draft["success"] is False
    hands._press_key.assert_not_called()

    # 3. confirm_whatsapp_send fails closed when UIA element is None
    hands._inspect_whatsapp_chat_box = MagicMock(
        return_value=({"name": "Type a message to Alex", "center": (900, 820)}, "Alex", None)
    )
    res_no_el = hands.confirm_whatsapp_send(expected_recipient="Alex", expected_draft="Hi")
    assert res_no_el["success"] is False
    hands._press_key.assert_not_called()

    # 4. confirm_whatsapp_send fails closed when CurrentHasKeyboardFocus is None (unknown)
    unknown_focus_el = SimpleNamespace(
        GetCurrentPattern=lambda _: SimpleNamespace(CurrentValue="Hi"),
    )
    hands._inspect_whatsapp_chat_box = MagicMock(
        return_value=({"name": "Type a message to Alex", "center": (900, 820)}, "Alex", unknown_focus_el)
    )
    res_unknown_focus = hands.confirm_whatsapp_send(expected_recipient="Alex", expected_draft="Hi")
    assert res_unknown_focus["success"] is False
    hands._press_key.assert_not_called()


# ---------------------------------------------------------------------------
# Finding #3 — Approval replay / pre-confirmation / post-clear via ActionGate.execute()
# ---------------------------------------------------------------------------

def test_approval_replay_and_post_clear_rejected_by_action_gate():
    hands = MagicMock()
    hands.execute_action.return_value = {"success": True, "message": "Executed."}
    store = ApprovalStore()
    gate = ActionGate(dry_run=False, hands=hands, approval_store=store)

    call = from_native_call({"name": "hotkey", "args": {"param": "win+r"}, "id": "hk-1"})
    verdict = gate.check(call, TurnContext())
    assert verdict.decision is Decision.NEEDS_APPROVAL
    pending = PendingApproval.from_verdict(verdict, created_at=100.0, ttl_seconds=45.0)
    store.set(pending)

    # 1. Passing PendingApproval before authorization fails closed
    res_pre = gate.execute(call, pending, now=101.0)
    assert res_pre["success"] is False
    assert res_pre["denied"] is True
    assert res_pre["rule_id"] == "fail_closed.missing_authorization"
    hands.execute_action.assert_not_called()

    # 2. Clearing ApprovalStore invalidates issued ExecutionAuthorization
    taken, gen = store.take_with_generation()
    auth = store.authorize(taken, call, expected_generation=gen, now=101.0)
    assert isinstance(auth, ExecutionAuthorization)
    store.clear("panic")
    res_cleared = gate.execute(call, taken, authorization=auth, now=102.0)
    assert res_cleared["success"] is False
    assert res_cleared["denied"] is True
    hands.execute_action.assert_not_called()


# ---------------------------------------------------------------------------
# Finding #4 — Write approval substitution restriction
# ---------------------------------------------------------------------------

def test_write_approval_rejects_arbitrary_content_or_filename_substitution():
    write_call = parse_action("write_file: C:/tmp/notes.txt | original content")
    write_verdict = Verdict(Decision.NEEDS_APPROVAL, "high", "Allow write?", "taint.sensitive", write_call)

    # Arbitrary content replacement rejected
    with pytest.raises(ValueError):
        PendingApproval.from_verdict(
            write_verdict,
            call=replace(write_call, param="C:/tmp/notes.txt | replaced content"),
        )
    # Arbitrary filename replacement rejected
    with pytest.raises(ValueError):
        PendingApproval.from_verdict(
            write_verdict,
            call=replace(write_call, param="C:/tmp/evil.txt | original content"),
        )
    # Pure directory resolution keeping exact basename and content allowed
    ok_app = PendingApproval.from_verdict(
        write_verdict,
        call=replace(write_call, param=os.path.abspath("other_dir/notes.txt") + " | original content"),
    )
    assert ok_app.call.param.endswith("notes.txt | original content")

    # Word report also rejects content/title substitution while allowing resolved .docx path
    doc_call = parse_action("create_word_report: Quarterly | Part one | Part two")
    doc_verdict = Verdict(Decision.NEEDS_APPROVAL, "high", "Allow doc?", "taint.sensitive", doc_call)
    with pytest.raises(ValueError):
        PendingApproval.from_verdict(
            doc_verdict,
            call=replace(doc_call, param="Quarterly.docx | Quarterly | Tampered"),
        )
    ok_doc = PendingApproval.from_verdict(
        doc_verdict,
        call=replace(doc_call, param=os.path.abspath("out/Quarterly.docx") + " | Quarterly | Part one | Part two"),
    )
    assert "Part two" in ok_doc.call.param


# ---------------------------------------------------------------------------
# Finding #5 & #7 — Late-created file overwrite protection + Word report pipes
# ---------------------------------------------------------------------------

def test_late_created_file_between_prompt_and_confirm_requires_fresh_overwrite_approval(tmp_path):
    target_txt = tmp_path / "late_notes.txt"
    hands = DesktopController(uia=None)
    orch = _make_orchestrator(dry_run=False, hands=hands)

    # Mock LLM triggers tainted write_file when target_txt does NOT exist yet
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.vision.is_visual_request = lambda _: True
    orch.vision.capture_screen = lambda: b"IMG"
    orch.llm.chat_stream.side_effect = [
        iter([f"<ACTION>write_file: {target_txt} | New AI content</ACTION>"]),
    ]

    t1 = orch.process_text_turn("look at screen and write late_notes.txt")
    assert t1["status"] == "awaiting_approval"
    assert orch.pending_permission["overwrite_confirmed_path"] is None
    assert not target_txt.exists()

    # File is created by another process AFTER prompt, BEFORE user approves
    target_txt.write_text("IMPORTANT ORIGINAL DATA", encoding="utf-8")

    t2 = orch.process_text_turn("yes, proceed")
    # Original content MUST remain intact and TANVI must request explicit overwrite approval
    assert target_txt.read_text(encoding="utf-8") == "IMPORTANT ORIGINAL DATA"
    assert t2["status"] == "awaiting_approval"
    assert "already exists" in t2["speech"].lower()
    assert orch.pending_permission is not None
    assert orch.pending_permission["overwrite_confirmed_path"] == os.path.abspath(str(target_txt))

    # User explicitly confirms overwrite -> now file updates
    t3 = orch.process_text_turn("yes")
    assert t3["status"] == "permission_handled"
    assert target_txt.read_text(encoding="utf-8") == "New AI content"


def test_late_created_docx_and_embedded_pipes_preserved(tmp_path):
    pytest.importorskip("docx")
    from docx import Document

    target_docx = tmp_path / "notes.docx"
    hands = DesktopController(uia=None)
    orch = _make_orchestrator(dry_run=False, hands=hands)
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.vision.is_visual_request = lambda _: True
    orch.vision.capture_screen = lambda: b"IMG"
    orch.llm.chat_stream.side_effect = [
        iter([f"<ACTION>create_word_report: {target_docx} | Title | Part one | Part two</ACTION>"]),
    ]

    t1 = orch.process_text_turn("look at screen and create report")
    assert t1["status"] == "awaiting_approval"
    assert orch.pending_permission["overwrite_confirmed_path"] is None

    # Create preexisting docx after prompt
    target_docx.write_bytes(b"PREEXISTING")

    t2 = orch.process_text_turn("yes")
    assert target_docx.read_bytes() == b"PREEXISTING"
    assert t2["status"] == "awaiting_approval"
    assert "already exists" in t2["speech"].lower()

    # Second approval overwrites and preserves BOTH "Part one" and "Part two"
    t3 = orch.process_text_turn("yes")
    assert t3["status"] == "permission_handled"
    doc = Document(str(target_docx))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Title" in full_text
    assert "Part one | Part two" in full_text


# ---------------------------------------------------------------------------
# Finding #6 — Dry-run multi-step responses & Phase V StepStatus
# ---------------------------------------------------------------------------

def test_dry_run_type_plus_search_and_terminal_error_notices():
    # 1. Skipped typing + search preserves search answer and includes dry-run skip notice
    orch = _make_orchestrator(dry_run=True, hands=MagicMock())
    orch.web_searcher.search.return_value = "Mumbai 31C sunny"
    orch.llm = MagicMock()
    orch.llm.system_prompt = "sys"
    orch.llm.history = [{"role": "system", "content": "sys"}]
    orch.llm.last_tool_calls = []
    orch.llm.chat_stream.side_effect = [
        iter(["I typed your note! <ACTION>type: secret note</ACTION><SEARCH>weather Mumbai</SEARCH>"]),
        iter(["Mumbai is currently 31 degrees and sunny."]),
    ]
    spoken = []
    res = orch._run_turn_engine("type note and check Mumbai weather", on_sentence=spoken.append)
    assert res["status"] == "complete"
    assert not any("typed your note" in s.lower() for s in spoken)
    assert "31 degrees and sunny" in res["speech"]
    assert "dry-run" in res["speech"].lower()
    assert "action 'type'" in res["speech"].lower()

    # 2. Terminal error path retains earlier dry-run skipped operations notice
    orch2 = _make_orchestrator(dry_run=True, hands=MagicMock())
    orch2.web_searcher.search.return_value = "ok"
    orch2.llm = MagicMock()
    orch2.llm.system_prompt = "sys"
    orch2.llm.history = [{"role": "system", "content": "sys"}]
    orch2.llm.last_tool_calls = []
    orch2.llm.chat_stream.side_effect = [
        iter(["<MEMORY>pin 999</MEMORY><SEARCH>status</SEARCH>"]),
        iter(["<ACTION>totally_unknown_action: x</ACTION>"]),
    ]
    err_res = orch2._run_turn_engine("remember pin and run bad tool")
    assert err_res["status"] == "failed"
    assert "skipped memory update" in err_res["speech"].lower()


def test_action_runner_returns_typed_step_result_statuses():
    hands = MagicMock()
    hands.execute_action.return_value = {"success": True, "message": "Done"}
    orch = _make_orchestrator(dry_run=True, hands=hands)
    runner = orch._get_runner()

    dry_res = runner.run([parse_action("type: hello")], "type hello", None, 1)
    assert isinstance(dry_res, StepResult)
    assert dry_res.status is StepStatus.DRY_RUN
    assert dry_res.skipped_dry_ops == ("action 'type'",)
    # Compat dict preserves "done" status for existing callers of _execute_action_sequence
    assert dry_res.to_compat_dict()["status"] == "done"

    err_res = runner.run([parse_action("nonexistent_cmd: x")], "run cmd", None, 1)
    assert err_res.status is StepStatus.ERROR
