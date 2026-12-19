"""
src/tanvi/agent/action_runner.py — Typed step outcome and single-step desktop action runner.

Evaluates each ActionCall fail-closed through ActionGate, handles blind-click / observe /
self-heal continuations, arms PendingApprovals with overwrite disclosure, and tracks dry-run skips.
"""

from dataclasses import dataclass, replace
from enum import Enum
import os
import re
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

from tanvi.actions.call import ActionCall, parse_action, parse_ui_target_param
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.actions.write_paths import get_file_identity, plan_write_action
from tanvi.agent.approvals import ApprovalStore, PendingApproval
from tanvi.agent.prompts import observation_prompt
from tanvi.safety.gate import ActionGate
from tanvi.safety.policy import (
    SEND_APPROVAL_RULES,
    SEND_ENTER_HOTKEYS,
    is_messaging_window,
    normalize_hotkey,
    resolve_foreground_identity,
)
from tanvi.safety.verdict import Decision, TurnContext, Verdict
from tanvi.utils.logger import get_logger

logger = get_logger("ActionRunner")

_VALID_DECISIONS = (Decision.ALLOW, Decision.NEEDS_APPROVAL, Decision.DRY_RUN, Decision.DENY)

MSG_INTENT_RE = re.compile(
    r"\b(?:whatsapp|sms|dm|direct\s+message|text\s+message)\b"
    r"|\bsend\s+(?:(?:a|the|this|that|my)\s+)?(?:message|msg|text|reply)\b"
    r"|\breply\s+to\b"
    r"|\blet\s+(?!(?:me|us|this|that|the|it)\b)[a-z]+\s+know\b"
    r"|\b(?:ping|ask)\s+(?!(?:me|us|this|that|the|some|a|an|it|about|why|how|what|if|whether|for|for\s+a)\b)[a-z]+\b"
    r"|\b(?:message|text|send|tell)\s+(?!(?:me|us|this|that|the|some|a|an|it|here|in|into|inside|below|above|notepad|about|why|how|what|hi|hello|hey|them|him|her)\b)[a-z]+"
    r"|\b(?:message|text|send|tell)\s+(?:hi|hello|hey|them|him|her)\s+to\b",
    re.IGNORECASE,
)


def dependent_input_blocked_reason(
    call: ActionCall,
    result: dict,
    remaining: Sequence[ActionCall],
    hands: Any = None,
) -> Optional[str]:
    """
    Shared guard across direct ActionRunner execution and approval-resumed workflows:
    blocks dependent typing/click/hotkey steps when open_app failed readiness verification
    or when a real/configured foreground window is uncertain/mismatched.
    """
    if not remaining:
        return None
    has_dependent = any(
        bool(r.spec and (r.spec.types_text or r.name in ("click", "uia_click", "grounded_click", "hotkey", "type_enter")))
        for r in remaining
    )
    if not has_dependent:
        return None
    if call.name == "open_app":
        if result.get("verified") is not True:
            return result.get("message") or f"Launched '{call.param}', but window readiness is not yet verified before continuing input."
        binding = launch_binding_from_result(call, result)
        if binding is None:
            return f"Opened '{call.param}', but I couldn't confirm which window it is, so I won't type into it."
        return launch_binding_mismatch(binding, hands, call.param)
    return None


INPUT_ACTION_NAMES = frozenset({"type", "uia_type", "type_enter", "click", "uia_click", "grounded_click", "hotkey", "scroll"})


def launch_binding_from_result(call: ActionCall, result: dict) -> Optional[dict]:
    """The exact launched window (HWND/PID/process) that dependent input must stay bound to."""
    if call.name != "open_app" or not isinstance(result, dict) or result.get("verified") is not True:
        return None
    hwnd = result.get("window_hwnd")
    if not isinstance(hwnd, int) or isinstance(hwnd, bool) or hwnd <= 0:
        return None
    pid = result.get("window_pid")
    proc = result.get("window_process")
    return {
        "hwnd": hwnd,
        "pid": pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
        "process": proc.lower() if isinstance(proc, str) else "",
    }


def launch_binding_mismatch(binding: Optional[dict], hands: Any, label: str = "") -> Optional[str]:
    """Returns a reason when the foreground window is no longer the launched, bound window."""
    if not binding:
        return None
    fg = resolve_foreground_identity(hands) if hands is not None else {"uncertain": True}
    what = f"'{label}'" if label else "the app I opened"
    if fg.get("uncertain"):
        return f"I can't confirm the active window is {what}; stopped before sending any input."
    if fg.get("hwnd") != binding["hwnd"]:
        return f"The active window is no longer {what} (now '{fg.get('title') or 'unknown'}'); stopped before sending any input."
    if binding.get("pid") is not None and fg.get("pid") != binding["pid"]:
        return f"The active window's process changed from {what}; stopped before sending any input."
    if binding.get("process") and (fg.get("process") or "").lower() != binding["process"]:
        return f"The active application changed from {what}; stopped before sending any input."
    return None


def _capture_send_binding(hands: Any, fg_ident: dict, last_typed_draft: str) -> dict:
    """Captures exact recipient, draft, control name, and conversation context for send approvals."""
    info = {
        "expected_recipient": "",
        "expected_draft": last_typed_draft or "",
        "expected_control_name": "",
        "active_conversation": fg_ident.get("conversation", "") or "",
    }
    title = fg_ident.get("title", "") or ""
    proc = fg_ident.get("process", "") or ""
    uia = getattr(hands, "uia", None)
    if (
        (is_messaging_window(title, proc) or info["active_conversation"])
        and uia is not None
        and callable(getattr(uia, "is_available", None))
        and uia.is_available()
        and callable(getattr(hands, "_inspect_whatsapp_chat_box", None))
    ):
        try:
            mc, rec, msg_el = hands._inspect_whatsapp_chat_box()
            if isinstance(mc, dict):
                info["expected_control_name"] = str(mc.get("name") or "")
            if isinstance(rec, str) and rec.strip():
                info["expected_recipient"] = rec.strip()
                if not info["active_conversation"]:
                    info["active_conversation"] = rec.strip()
            read_fn = getattr(hands, "_read_element_text", None)
            if msg_el is not None and callable(read_fn):
                live_txt = read_fn(msg_el)
                if isinstance(live_txt, str) and live_txt.strip():
                    info["expected_draft"] = live_txt
        except Exception:
            pass
    return info


_UNVERIFIABLE_SEND_SPEECH = (
    "I couldn't verify the message box, recipient and draft, so I won't send it. "
    "Nothing was sent; please check the chat on your screen."
)


def _send_binding_complete(binding: dict) -> bool:
    """A send approval needs a verified non-empty draft, a recipient/conversation and the message box identity."""
    if not isinstance(binding, dict):
        return False
    draft = binding.get("expected_draft") or ""
    recipient = binding.get("expected_recipient") or binding.get("active_conversation") or ""
    return bool(draft.strip() and recipient.strip() and binding.get("expected_control_name"))


def _is_whatsapp_foreground(hands: Any) -> bool:
    """Returns True when the active foreground desktop window belongs to WhatsApp."""
    get_win = getattr(hands, "get_active_window", None)
    if not callable(get_win):
        return False
    try:
        win = get_win()
    except Exception:
        return False
    return isinstance(win, dict) and isinstance(win.get("active_title"), str) and "whatsapp" in win["active_title"].lower()


class StepStatus(Enum):
    DONE = "done"
    PERMISSION = "permission"
    OBSERVE = "observe"
    SELF_HEAL = "self_heal"
    BLIND_CLICK = "blind_click"
    ERROR = "error"
    ABORTED = "aborted"
    DRY_RUN = "dry_run"


@dataclass(frozen=True)
class StepResult:
    status: StepStatus
    speech: Optional[str] = None
    verified_speech: Optional[str] = None
    llm_prompt: Optional[str] = None
    active_image: Optional[bytes] = None
    tainted: bool = False
    external_tainted: bool = False
    has_typed: bool = False
    is_messaging_turn: bool = False
    permission: Optional[dict] = None
    skipped_dry_ops: Tuple[str, ...] = ()

    def to_compat_dict(self) -> dict:
        """Legacy dict representation for direct callers of _execute_action_sequence."""
        status_str = "done" if self.status is StepStatus.DRY_RUN else self.status.value
        out: dict = {
            "status": status_str,
            "tainted": self.tainted,
            "has_typed": self.has_typed,
        }
        if self.speech is not None:
            out["speech"] = self.speech
        if self.verified_speech is not None:
            out["verified_speech"] = self.verified_speech
        if self.llm_prompt is not None:
            out["llm_prompt"] = self.llm_prompt
        if self.active_image is not None:
            out["active_image"] = self.active_image
        if self.status is StepStatus.BLIND_CLICK or self.status is StepStatus.PERMISSION:
            out["is_messaging_turn"] = self.is_messaging_turn
        if self.permission is not None:
            out["result"] = self.permission
        if self.skipped_dry_ops:
            out["skipped_dry_ops"] = list(self.skipped_dry_ops)
        return out


def is_dry_run_active(gate: Optional[ActionGate] = None, safety_judge: Any = None) -> bool:
    if gate is not None:
        return bool(getattr(gate, "dry_run", False))
    if safety_judge is not None:
        return bool(getattr(safety_judge, "dry_run", False))
    return False


def is_recoverable_failure(step_count: int, result: dict) -> bool:
    if step_count >= 3 or result.get("success") or result.get("requires_permission"):
        return False
    if result.get("uncertain"):
        # A mutation may already have happened: halt dependent actions, never self-heal/retry it.
        return False
    msg = result.get("message", "")
    if "Safety Shield" in msg or "Safety check" in msg:
        return False
    return True


def safe_gate_check(
    gate: Optional[ActionGate],
    call: ActionCall,
    ctx: TurnContext,
    *,
    uia: Any = None,
) -> Verdict:
    """
    Runs ActionGate.check() fail-closed: rejects missing gate, exceptions,
    malformed verdicts, unsupported decisions, and mismatched verdict.call.
    """
    if gate is None:
        logger.error(
            f"🛡️ ActionGate missing; denying action={call.name}, id={call.tool_call_id or 'none'}, rule_id=fail_closed.gate_missing"
        )
        return Verdict(Decision.DENY, "high", "Safety gate is unavailable; refusing to execute.", "fail_closed.gate_missing", call)
    try:
        verdict = gate.check(call, ctx, uia=uia)
    except Exception as e:
        logger.error(
            f"🛡️ ActionGate exception ({type(e).__name__}); denying "
            f"action={call.name}, id={call.tool_call_id or 'none'}, rule_id=fail_closed.gate_error"
        )
        return Verdict(Decision.DENY, "high", "Safety gate encountered an error; refusing to execute.", "fail_closed.gate_error", call)
    if not isinstance(verdict, Verdict) or verdict.decision not in _VALID_DECISIONS:
        logger.error(
            f"🛡️ ActionGate returned invalid verdict; denying "
            f"action={call.name}, id={call.tool_call_id or 'none'}, rule_id=fail_closed.invalid_verdict"
        )
        return Verdict(Decision.DENY, "high", "Safety gate returned an invalid verdict; refusing to execute.", "fail_closed.invalid_verdict", call)
    if verdict.call != call:
        logger.error(
            f"🛡️ ActionGate verdict call mismatch; denying "
            f"action={call.name}, id={call.tool_call_id or 'none'}, rule_id=fail_closed.call_mismatch"
        )
        return Verdict(Decision.DENY, "high", "Safety gate verdict did not match the evaluated action; refusing to execute.", "fail_closed.call_mismatch", call)
    if verdict.decision is Decision.ALLOW and verdict.dry_run_block:
        logger.error(
            f"🛡️ ActionGate contradictory verdict (ALLOW + dry_run_block=True); denying "
            f"action={call.name}, id={call.tool_call_id or 'none'}, rule_id=fail_closed.invalid_verdict"
        )
        return Verdict(
            Decision.DENY,
            "high",
            "Safety gate returned a contradictory verdict; refusing to execute.",
            "fail_closed.invalid_verdict",
            call,
            dry_run_block=True,
        )
    return verdict


def arm_pending_permission(
    store: ApprovalStore,
    perm_or_verdict: Any,
    user_goal: str = "",
    remaining_actions: Optional[Sequence[ActionCall]] = None,
    tainted: bool = False,
    has_typed: bool = False,
    is_messaging_turn: bool = False,
    *,
    external_tainted: bool = False,
    expected_hwnd: Optional[int] = None,
    expected_pid: Optional[int] = None,
    expected_control_name: str = "",
    expected_automation_id: str = "",
    expected_ui_ref: str = "",
    expected_snapshot_generation: Optional[int] = None,
    expected_file_identity: Optional[Tuple[int, int, int, int]] = None,
    expected_process_pids: Tuple[int, ...] = (),
    expected_process_names: Tuple[str, ...] = (),
    expected_process_create_times: Tuple[float, ...] = (),
    expected_recipient: str = "",
    expected_draft: str = "",
    active_window_title: str = "",
    active_process: str = "",
    active_conversation: str = "",
    bind_foreground: bool = False,
    dry_run: bool = False,
    panic_monitor: Any = None,
    ttl_seconds: float = 45.0,
    source_call: Optional[ActionCall] = None,
    call_override: Optional[ActionCall] = None,
    reason_override: Optional[str] = None,
    target_override: Optional[str] = None,
    overwrite_confirmed_path: Optional[str] = None,
    expected_generation: Optional[int] = None,
) -> bool:
    """Validates and arms a PendingApproval in ApprovalStore, respecting dry-run and panic abort."""
    if dry_run:
        logger.info("🧪 Dry-Run: refused to arm executable pending permission.")
        return False
    if panic_monitor and panic_monitor.abort_event.is_set():
        logger.info("🛑 Panic active: refused to arm pending permission.")
        return False
    rem = tuple(remaining_actions or ())
    now = time.monotonic()

    if isinstance(perm_or_verdict, PendingApproval):
        approval = perm_or_verdict
    elif isinstance(perm_or_verdict, Verdict):
        approval = PendingApproval.from_verdict(
            perm_or_verdict,
            call=call_override,
            reason=reason_override,
            target=target_override,
            user_goal=user_goal,
            remaining=rem,
            tainted=tainted,
            external_tainted=external_tainted,
            has_typed=has_typed,
            is_messaging_turn=is_messaging_turn,
            expected_hwnd=expected_hwnd,
            expected_pid=expected_pid,
            expected_recipient=expected_recipient,
            expected_draft=expected_draft,
            expected_control_name=expected_control_name,
            expected_automation_id=expected_automation_id,
            expected_ui_ref=expected_ui_ref,
            expected_snapshot_generation=expected_snapshot_generation,
            expected_file_identity=expected_file_identity,
            expected_process_pids=expected_process_pids,
            expected_process_names=expected_process_names,
            expected_process_create_times=expected_process_create_times,
            active_window_title=active_window_title,
            active_process=active_process,
            active_conversation=active_conversation,
            bind_foreground=bind_foreground,
            overwrite_confirmed_path=overwrite_confirmed_path,
            ttl_seconds=ttl_seconds,
            created_at=now,
        )
    elif source_call is not None:
        approval = PendingApproval.from_handler_result(
            perm_or_verdict,
            source_call,
            user_goal=user_goal,
            remaining=rem,
            tainted=tainted,
            external_tainted=external_tainted,
            has_typed=has_typed,
            is_messaging_turn=is_messaging_turn,
            expected_hwnd=expected_hwnd,
            expected_pid=expected_pid,
            expected_control_name=expected_control_name,
            expected_automation_id=expected_automation_id,
            expected_ui_ref=expected_ui_ref,
            expected_snapshot_generation=expected_snapshot_generation,
            expected_file_identity=expected_file_identity,
            expected_process_pids=expected_process_pids,
            expected_process_names=expected_process_names,
            expected_process_create_times=expected_process_create_times,
            active_window_title=active_window_title,
            active_process=active_process,
            active_conversation=active_conversation,
            bind_foreground=bind_foreground,
            ttl_seconds=ttl_seconds,
            created_at=now,
        )
    else:
        approval = PendingApproval.from_dict(
            perm_or_verdict,
            user_goal=user_goal,
            remaining=rem,
            tainted=tainted,
            external_tainted=external_tainted,
            has_typed=has_typed,
            is_messaging_turn=is_messaging_turn,
            expected_hwnd=expected_hwnd,
            expected_pid=expected_pid,
            expected_control_name=expected_control_name,
            expected_automation_id=expected_automation_id,
            expected_ui_ref=expected_ui_ref,
            expected_snapshot_generation=expected_snapshot_generation,
            expected_file_identity=expected_file_identity,
            expected_process_pids=expected_process_pids,
            expected_process_names=expected_process_names,
            expected_process_create_times=expected_process_create_times,
            active_window_title=active_window_title,
            active_process=active_process,
            active_conversation=active_conversation,
            bind_foreground=bind_foreground,
            ttl_seconds=ttl_seconds,
            now=now,
        )
    stored = store.set(approval, expected_generation=expected_generation)
    if not stored:
        logger.info("🛡️ Stale/replaced generation; refused to arm in-flight pending permission.")
    return stored


class ActionRunner:
    """Executes a sequence of parsed/native ActionCalls through ActionGate and hands."""

    def __init__(
        self,
        *,
        get_gate: Callable[[], Optional[ActionGate]],
        get_safety_judge: Callable[[], Any] = lambda: None,
        get_hands: Callable[[], Any],
        get_vision: Callable[[], Any],
        get_hud: Callable[[], Any],
        get_approvals: Callable[[], ApprovalStore],
        get_panic_monitor: Callable[[], Any],
        get_ttl_seconds: Callable[[], float],
    ):
        self._get_gate = get_gate
        self._get_safety_judge = get_safety_judge
        self._get_hands = get_hands
        self._get_vision = get_vision
        self._get_hud = get_hud
        self._get_approvals = get_approvals
        self._get_panic_monitor = get_panic_monitor
        self._get_ttl_seconds = get_ttl_seconds

    def _is_dry_run(self) -> bool:
        return is_dry_run_active(self._get_gate(), self._get_safety_judge())

    def _resolve_write_overwrite_info(
        self, hands: Any, canonical_act: str, resolved_param: str
    ) -> Tuple[str, str, Optional[str], Optional[str], Optional[Tuple[int, int, int, int]]]:
        """Resolves and binds absolute destination path & existing file identity BEFORE prompting for approval."""
        overwrite_note = ""
        overwrite_path: Optional[str] = None
        bound_target: Optional[str] = None
        overwrite_file_id: Optional[Tuple[int, int, int, int]] = None
        if canonical_act == "create_word_report":
            planned = None
            if hasattr(hands, "_plan_word_report"):
                cand = hands._plan_word_report(resolved_param)
                if isinstance(cand, tuple) and len(cand) == 3 and isinstance(cand[0], str):
                    planned = cand
            if planned is None:
                planned = plan_write_action(canonical_act, resolved_param)
            doc_path, title, content = planned
            abs_doc = os.path.abspath(doc_path)
            resolved_param = f"{abs_doc} | {title} | {content}"
            bound_target = abs_doc
            if os.path.exists(abs_doc):
                overwrite_note = f" Note: '{os.path.basename(abs_doc)}' already exists and will be overwritten."
                overwrite_path = abs_doc
                overwrite_file_id = get_file_identity(abs_doc)
        elif canonical_act == "write_file":
            head, sep, tail = (resolved_param or "").partition("|")
            raw_p = head.strip().strip('"').strip("'")
            if not raw_p:
                raise ValueError("Missing destination filename for write_file.")
            content = tail.strip() if sep else ""
            w_path = None
            if hasattr(hands, "_resolve_target_write_path"):
                cand_p = hands._resolve_target_write_path(raw_p)
                if isinstance(cand_p, str):
                    w_path = cand_p
            if w_path is None:
                w_path, _, content = plan_write_action(canonical_act, resolved_param)
            abs_w = os.path.abspath(w_path)
            resolved_param = f"{abs_w} | {content}"
            bound_target = abs_w
            if os.path.exists(abs_w):
                overwrite_note = f" Note: '{os.path.basename(abs_w)}' already exists and will be overwritten."
                overwrite_path = abs_w
                overwrite_file_id = get_file_identity(abs_w)
        return resolved_param, overwrite_note, overwrite_path, bound_target, overwrite_file_id

    def run(
        self,
        action_matches: Sequence[Any],
        user_text: str,
        current_image: Any,
        step_count: int,
        *,
        tainted: bool = False,
        external_tainted: bool = False,
        turn_has_typed: bool = False,
        is_messaging_turn_override: Optional[bool] = None,
        launch_binding: Optional[dict] = None,
    ) -> StepResult:
        has_typed_in_turn = bool(turn_has_typed)
        is_messaging_turn = (
            bool(is_messaging_turn_override)
            if is_messaging_turn_override is not None
            else bool(MSG_INTENT_RE.search(user_text or ""))
        )
        last_verified_speech: Optional[str] = None
        last_typed_draft: str = ""
        became_tainted = bool(tainted)
        became_external_taint = bool(external_tainted)
        dry_previews: List[str] = []
        skipped_dry_ops: List[str] = []

        def _note_dry(op_label: str, preview_txt: str) -> None:
            if preview_txt:
                dry_previews.append(preview_txt)
            if op_label and op_label not in skipped_dry_ops:
                skipped_dry_ops.append(op_label)

        gate = self._get_gate()
        hands = self._get_hands()
        hud = self._get_hud()
        vision = self._get_vision()
        store = self._get_approvals()
        panic_monitor = self._get_panic_monitor()
        ttl_seconds = float(self._get_ttl_seconds())
        uia = getattr(hands, "uia", None)

        for idx, raw_action in enumerate(action_matches):
            call = raw_action if isinstance(raw_action, ActionCall) else parse_action(raw_action)
            action_payload = call.as_legacy_string()
            remaining_after = tuple(
                r if isinstance(r, ActionCall) else parse_action(r)
                for r in action_matches[idx + 1:]
            )

            if panic_monitor and panic_monitor.abort_event.is_set():
                return StepResult(status=StepStatus.ABORTED, speech="Stopped immediately.", has_typed=has_typed_in_turn, tainted=became_tainted, external_tainted=became_external_taint, is_messaging_turn=is_messaging_turn, skipped_dry_ops=tuple(skipped_dry_ops))

            if call.spec is None or not call.is_consistent(GLOBAL_ACTION_REGISTRY):
                logger.warning(f"🛡️ Rejected unknown or inconsistent ActionCall: action={call.name}, id={call.tool_call_id or 'none'}, decision=deny")
                return StepResult(
                    status=StepStatus.ERROR,
                    speech=f"I can't run '{call.name}' because it isn't a valid registered action.",
                    has_typed=has_typed_in_turn,
                    tainted=became_tainted,
                    external_tainted=became_external_taint,
                    is_messaging_turn=is_messaging_turn,
                    skipped_dry_ops=tuple(skipped_dry_ops),
                )

            if hud:
                hud.set_state("acting", call.name)

            # 1. BLIND CLICK GUARD
            if call.name == "click" and not current_image:
                logger.info("👁️ Blind click intercepted! Capturing desktop for visual grounding...")
                shot = vision.capture_screen()
                cap_meta = getattr(vision, "last_capture_meta", None)
                if isinstance(cap_meta, dict):
                    hands.last_capture_meta = cap_meta
                return StepResult(
                    status=StepStatus.BLIND_CLICK,
                    tainted=True,
                    external_tainted=became_external_taint,
                    has_typed=has_typed_in_turn,
                    is_messaging_turn=is_messaging_turn,
                    active_image=shot,
                    skipped_dry_ops=tuple(skipped_dry_ops),
                    llm_prompt=(
                        "System Note: You attempted to click screen coordinates without inspecting the user's screen. "
                        "A fresh screenshot has been captured and attached (untrusted external visual content).\n"
                        f"User request: '{user_text}'.\n"
                        "Locate the exact target element or contact and output verified click coordinates or UIA tool."
                    ),
                )

            # 2. Fail-closed ActionGate evaluation — ONLY Decision.ALLOW may execute
            eval_gen = store.generation
            fg_ident = resolve_foreground_identity(hands)
            fg_title, fg_proc, fg_conv = fg_ident["title"], fg_ident["process"], fg_ident.get("conversation", "")
            fg_hwnd, fg_pid, fg_uncertain = fg_ident["hwnd"], fg_ident["pid"], fg_ident["uncertain"]
            ctx = TurnContext(
                user_text=user_text,
                tainted=became_tainted,
                external_tainted=became_external_taint,
                has_typed=has_typed_in_turn,
                is_messaging_turn=is_messaging_turn,
                confirmed=False,
                active_window_title=fg_title,
                active_process=fg_proc,
                active_conversation=fg_conv,
                active_hwnd=fg_hwnd,
                active_pid=fg_pid,
                foreground_uncertain=fg_uncertain,
            )
            verdict = safe_gate_check(gate, call, ctx, uia=uia)
            if verdict.decision is Decision.DENY:
                return StepResult(status=StepStatus.ERROR, speech=verdict.reason, has_typed=has_typed_in_turn, tainted=became_tainted, external_tainted=became_external_taint, is_messaging_turn=is_messaging_turn, skipped_dry_ops=tuple(skipped_dry_ops))

            if verdict.decision is Decision.DRY_RUN:
                if hud:
                    hud.set_state("dry_run", call.name)
                    if verdict.call.name == "click":
                        coords = re.findall(r"\d+", verdict.call.param)
                        if len(coords) >= 2:
                            hud.show_target_highlight(
                                int(coords[0]),
                                int(coords[1]),
                                label=f"DRY-RUN ({coords[0]}, {coords[1]})",
                                color="#f59e0b",
                            )
                preview_msg = (
                    verdict.reason
                    if verdict.rule_id.startswith("messaging.")
                    else f"Dry-run preview: {verdict.reason}"
                )
                _note_dry(f"action '{call.name}'", preview_msg)
                continue

            if verdict.decision is Decision.NEEDS_APPROVAL:
                should_bind_fg = bool(
                    fg_hwnd is not None or fg_pid is not None
                ) and (
                    verdict.rule_id.startswith(("foreground.", "messaging.", "window.", "hotkey.", "ui."))
                    or call.name in ("hotkey", "click", "uia_click", "grounded_click", "type", "uia_type", "type_enter", "close_app")
                )
                ui_ref_tok = ""
                ui_ref_gen = None
                ui_ref_aid = ""
                ui_ref_name = ""
                ui_ref_hwnd = None
                ui_ref_pid = fg_pid
                if call.name in ("click", "uia_click", "uia_type"):
                    win_part, cand_tok, _ = parse_ui_target_param(call.name, call.param)
                    if re.match(r"^@?e\d+$", cand_tok, re.IGNORECASE):
                        # A '@eN' approval MUST bind the exact element identity and snapshot generation.
                        # If either cannot be captured, refuse to create the approval (never bind it later).
                        rc = None
                        if uia is not None and uia.is_available():
                            try:
                                rc = uia.get_control_by_ref(
                                    cand_tok,
                                    window_identifier=win_part or fg_hwnd or fg_title or None,
                                )
                            except Exception:
                                rc = None
                        rc_gen = rc.get("generation") if isinstance(rc, dict) else None
                        if not isinstance(rc, dict) or not isinstance(rc_gen, int) or isinstance(rc_gen, bool):
                            logger.warning(
                                f"🛡️ Could not bind UI element identity for approval: action={call.name}, "
                                f"id={call.tool_call_id or 'none'}, decision=reject_unbound"
                            )
                            return StepResult(
                                status=StepStatus.ERROR,
                                speech=(
                                    f"I couldn't pin down the exact screen element '{cand_tok}' for '{call.name}', "
                                    "so I won't ask to approve it. Please let me look at the window again."
                                ),
                                has_typed=has_typed_in_turn,
                                tainted=became_tainted,
                                external_tainted=became_external_taint,
                                is_messaging_turn=is_messaging_turn,
                                skipped_dry_ops=tuple(skipped_dry_ops),
                            )
                        ui_ref_tok = cand_tok
                        ui_ref_gen = rc_gen
                        ui_ref_aid = rc.get("automation_id") if isinstance(rc.get("automation_id"), str) else ""
                        ui_ref_name = rc.get("name") if isinstance(rc.get("name"), str) else ""
                        ui_ref_hwnd = rc.get("hwnd") if isinstance(rc.get("hwnd"), int) else None

                bound_file_id = None
                try:
                    is_send_approval = (
                        verdict.rule_id in SEND_APPROVAL_RULES
                        and call.name == "hotkey"
                        and normalize_hotkey(call.param) in SEND_ENTER_HOTKEYS
                    )
                    if is_send_approval:
                        send_bind = _capture_send_binding(hands, fg_ident, last_typed_draft)
                        if not _send_binding_complete(send_bind):
                            logger.warning(
                                f"🛡️ Could not verify draft/recipient/message box for send approval: "
                                f"rule_id={verdict.rule_id}, decision=reject_unverifiable"
                            )
                            return StepResult(
                                status=StepStatus.ERROR,
                                speech=_UNVERIFIABLE_SEND_SPEECH,
                                has_typed=has_typed_in_turn,
                                tainted=became_tainted,
                                external_tainted=became_external_taint,
                                is_messaging_turn=is_messaging_turn,
                                skipped_dry_ops=tuple(skipped_dry_ops),
                            )
                        armed_ok = arm_pending_permission(
                            store,
                            verdict,
                            user_goal=user_text,
                            remaining_actions=remaining_after,
                            tainted=became_tainted,
                            external_tainted=became_external_taint,
                            has_typed=has_typed_in_turn,
                            is_messaging_turn=is_messaging_turn,
                            expected_hwnd=fg_hwnd if should_bind_fg else None,
                            expected_pid=fg_pid if should_bind_fg else None,
                            expected_recipient=send_bind.get("expected_recipient", ""),
                            expected_draft=send_bind.get("expected_draft", ""),
                            expected_control_name=send_bind.get("expected_control_name", ""),
                            active_window_title=fg_title,
                            active_process=fg_proc,
                            active_conversation=send_bind.get("active_conversation") or fg_conv,
                            bind_foreground=should_bind_fg,
                            dry_run=self._is_dry_run(),
                            panic_monitor=panic_monitor,
                            ttl_seconds=ttl_seconds,
                            reason_override=(
                                verdict.reason
                                if verdict.rule_id == "messaging.enter_after_type"
                                else f"Safety check: {verdict.reason}"
                            ),
                            target_override=(
                                "send_message"
                                if verdict.rule_id == "messaging.enter_after_type"
                                else normalize_hotkey(call.param)
                            ),
                            expected_generation=eval_gen,
                        )
                    else:
                        canonical_act = verdict.call.name
                        resolved_param = verdict.call.param
                        overwrite_note = ""
                        overwrite_path = None
                        bound_target = None
                        overwrite_file_id = None
                        if canonical_act in ("create_word_report", "write_file"):
                            resolved_param, overwrite_note, overwrite_path, bound_target, overwrite_file_id = self._resolve_write_overwrite_info(
                                hands, canonical_act, resolved_param
                            )
                        elif canonical_act in ("delete_file", "read_file", "open_file") and hasattr(hands, "resolve_filepath"):
                            cand_f = hands.resolve_filepath(resolved_param.split("|", 1)[0].strip() if canonical_act == "open_file" else resolved_param)
                            if isinstance(cand_f, str) and cand_f and os.path.exists(cand_f):
                                if canonical_act == "delete_file" and os.path.isdir(cand_f):
                                    return StepResult(
                                        status=StepStatus.ERROR,
                                        speech="Safety Shield: Deleting directories is not supported; specify an individual file.",
                                        has_typed=has_typed_in_turn,
                                        tainted=became_tainted,
                                        external_tainted=became_external_taint,
                                        is_messaging_turn=is_messaging_turn,
                                        skipped_dry_ops=tuple(skipped_dry_ops),
                                    )
                                resolved_param = cand_f if canonical_act != "open_file" else resolved_param
                                bound_target = cand_f
                                bound_file_id = get_file_identity(cand_f)
                        pending_call = replace(call, param=resolved_param) if resolved_param != call.param else call
                        armed_ok = arm_pending_permission(
                            store,
                            verdict,
                            user_goal=user_text,
                            remaining_actions=remaining_after,
                            tainted=became_tainted,
                            external_tainted=became_external_taint,
                            has_typed=has_typed_in_turn,
                            is_messaging_turn=is_messaging_turn,
                            expected_hwnd=ui_ref_hwnd if ui_ref_hwnd is not None else (fg_hwnd if should_bind_fg else None),
                            expected_pid=ui_ref_pid if should_bind_fg else None,
                            expected_control_name=ui_ref_name,
                            expected_automation_id=ui_ref_aid,
                            expected_ui_ref=ui_ref_tok,
                            expected_snapshot_generation=ui_ref_gen,
                            expected_file_identity=bound_file_id or overwrite_file_id,
                            active_window_title=fg_title,
                            active_process=fg_proc,
                            active_conversation=fg_conv,
                            bind_foreground=should_bind_fg or bool(ui_ref_tok),
                            dry_run=self._is_dry_run(),
                            panic_monitor=panic_monitor,
                            ttl_seconds=ttl_seconds,
                            call_override=pending_call,
                            reason_override=f"Safety check: {verdict.reason}{overwrite_note} Should I proceed?",
                            target_override=bound_target or verdict.call.param or call.name,
                            overwrite_confirmed_path=overwrite_path,
                            expected_generation=eval_gen,
                        )
                except ValueError as ve:
                    logger.warning(f"🛡️ Validation rejected approval creation for {call.name}: {ve}")
                    return StepResult(
                        status=StepStatus.ERROR,
                        speech=f"I couldn't verify the parameters for '{call.name}': {ve}",
                        has_typed=has_typed_in_turn,
                        tainted=became_tainted,
                        external_tainted=became_external_taint,
                        is_messaging_turn=is_messaging_turn,
                        skipped_dry_ops=tuple(skipped_dry_ops),
                    )
                if not armed_ok:
                    return StepResult(status=StepStatus.ABORTED, speech="Stopped immediately.", has_typed=has_typed_in_turn, tainted=became_tainted, external_tainted=became_external_taint, is_messaging_turn=is_messaging_turn, skipped_dry_ops=tuple(skipped_dry_ops))
                armed_obj = store.peek()
                armed = armed_obj.to_compat_dict() if armed_obj is not None else None
                hud_label = armed.get("target", call.name) if armed else call.name
                if hud:
                    hud.set_state("permission", hud_label if hud_label == "send_message" else call.name)
                return StepResult(
                    status=StepStatus.PERMISSION,
                    permission=armed,
                    speech=armed["message"] if armed else verdict.reason,
                    has_typed=has_typed_in_turn,
                    tainted=became_tainted,
                    external_tainted=became_external_taint,
                    is_messaging_turn=is_messaging_turn,
                    skipped_dry_ops=tuple(skipped_dry_ops),
                )

            if (panic_monitor and panic_monitor.abort_event.is_set()) or not store.is_valid_generation(eval_gen):
                return StepResult(status=StepStatus.ABORTED, speech="Stopped immediately.", has_typed=has_typed_in_turn, tainted=became_tainted, external_tainted=became_external_taint, is_messaging_turn=is_messaging_turn, skipped_dry_ops=tuple(skipped_dry_ops))

            if launch_binding and call.name in INPUT_ACTION_NAMES:
                bind_err = launch_binding_mismatch(launch_binding, hands)
                if bind_err:
                    logger.warning(f"🛡️ Launched-window binding lost before {call.name}; decision=block_input")
                    return StepResult(
                        status=StepStatus.ERROR,
                        speech=bind_err,
                        has_typed=has_typed_in_turn,
                        tainted=became_tainted,
                        external_tainted=became_external_taint,
                        is_messaging_turn=is_messaging_turn,
                        skipped_dry_ops=tuple(skipped_dry_ops),
                    )

            logger.info(f"🤖 AI triggered system action: action={call.name}, id={call.tool_call_id or 'none'}")
            direct_abort_cb = (
                (lambda: "Stopped immediately." if panic_monitor.abort_event.is_set() else None)
                if panic_monitor is not None
                else None
            )
            try:
                exec_params = __import__("inspect").signature(hands.execute_action).parameters
            except Exception:
                exec_params = {}
            if direct_abort_cb is not None and "abort_check" in exec_params:
                result = hands.execute_action(call, confirmed=False, abort_check=direct_abort_cb)
            else:
                result = hands.execute_action(call, confirmed=False)

            if result.get("untrusted_content") or (call.name == "read_file" and result.get("success")):
                became_tainted = True
                became_external_taint = True

            if result.get("success") and bool(call.spec and call.spec.types_text):
                has_typed_in_turn = True
                if call.name == "uia_type":
                    _, _, last_typed_draft = parse_ui_target_param(call.name, call.param)
                else:
                    last_typed_draft = call.param
                if _is_whatsapp_foreground(hands):
                    is_messaging_turn = True
                # Never interrupt unfinished drafting or explicitly queued shortcuts/sends
                has_unfinished_drafting = any(
                    bool(r.spec and r.spec.types_text) or r.name in {"hotkey", "whatsapp_draft", "type_enter"}
                    for r in remaining_after
                )
                if is_messaging_turn and store.peek() is None and not has_unfinished_drafting:
                    # Route synthetic Enter through ActionGate (never bypasses dry-run / gate errors)
                    synth_call = parse_action("hotkey: enter", source="approval")
                    synth_verdict = safe_gate_check(
                        gate,
                        synth_call,
                        TurnContext(
                            user_text=user_text,
                            tainted=became_tainted,
                            external_tainted=became_external_taint,
                            has_typed=True,
                            is_messaging_turn=True,
                            confirmed=False,
                            active_window_title=fg_title,
                            active_process=fg_proc,
                            active_hwnd=fg_hwnd,
                            active_pid=fg_pid,
                        ),
                        uia=uia,
                    )
                    if synth_verdict.decision is Decision.DRY_RUN:
                        _note_dry("send confirmation", synth_verdict.reason)
                        continue
                    if synth_verdict.decision is Decision.DENY:
                        return StepResult(
                            status=StepStatus.ERROR,
                            speech=synth_verdict.reason,
                            has_typed=has_typed_in_turn,
                            tainted=became_tainted,
                            external_tainted=became_external_taint,
                            is_messaging_turn=is_messaging_turn,
                            skipped_dry_ops=tuple(skipped_dry_ops),
                        )
                    if synth_verdict.decision is Decision.NEEDS_APPROVAL:
                        synth_fg = resolve_foreground_identity(hands)
                        synth_bind = bool(synth_fg["hwnd"] is not None or synth_fg["pid"] is not None)
                        synth_send = _capture_send_binding(hands, synth_fg, last_typed_draft)
                        if not _send_binding_complete(synth_send):
                            logger.warning("🛡️ Typed draft could not be verified for a send approval; decision=reject_unverifiable")
                            return StepResult(
                                status=StepStatus.ERROR,
                                speech=_UNVERIFIABLE_SEND_SPEECH,
                                has_typed=has_typed_in_turn,
                                tainted=became_tainted,
                                external_tainted=became_external_taint,
                                is_messaging_turn=is_messaging_turn,
                                skipped_dry_ops=tuple(skipped_dry_ops),
                            )
                        armed_ok = arm_pending_permission(
                            store,
                            synth_verdict,
                            user_goal=user_text,
                            remaining_actions=remaining_after,
                            tainted=became_tainted,
                            external_tainted=became_external_taint,
                            has_typed=True,
                            is_messaging_turn=True,
                            expected_hwnd=synth_fg["hwnd"] if synth_bind else None,
                            expected_pid=synth_fg["pid"] if synth_bind else None,
                            expected_recipient=synth_send["expected_recipient"],
                            expected_draft=synth_send["expected_draft"],
                            expected_control_name=synth_send["expected_control_name"],
                            active_window_title=synth_fg["title"],
                            active_process=synth_fg["process"],
                            active_conversation=synth_send["active_conversation"] or synth_fg.get("conversation", ""),
                            bind_foreground=synth_bind,
                            dry_run=self._is_dry_run(),
                            panic_monitor=panic_monitor,
                            ttl_seconds=ttl_seconds,
                            expected_generation=eval_gen,
                        )
                        if not armed_ok:
                            return StepResult(status=StepStatus.ABORTED, speech="Stopped immediately.", has_typed=has_typed_in_turn, tainted=became_tainted, external_tainted=became_external_taint, is_messaging_turn=is_messaging_turn, skipped_dry_ops=tuple(skipped_dry_ops))
                        armed_obj = store.peek()
                        armed = armed_obj.to_compat_dict() if armed_obj is not None else None
                        if hud:
                            hud.set_state("permission", "send_message")
                        return StepResult(
                            status=StepStatus.PERMISSION,
                            permission=armed,
                            speech=armed["message"] if armed else synth_verdict.reason,
                            has_typed=has_typed_in_turn,
                            tainted=became_tainted,
                            external_tainted=became_external_taint,
                            is_messaging_turn=True,
                            skipped_dry_ops=tuple(skipped_dry_ops),
                        )

            # 3. Permission Gate returned by DesktopController
            if result.get("requires_permission"):
                if self._is_dry_run():
                    _note_dry(f"action '{call.name}'", f"Dry-run preview: skipped '{call.name}' confirmation.")
                    continue
                res_fg_bind = bool(
                    result.get("bind_foreground")
                    or result.get("expected_hwnd") is not None
                    or result.get("expected_pid") is not None
                    or (call.name in ("type_enter", "whatsapp_draft") and (fg_hwnd is not None or fg_pid is not None))
                )
                armed_ok = arm_pending_permission(
                    store,
                    result,
                    user_goal=user_text,
                    remaining_actions=remaining_after,
                    tainted=became_tainted,
                    external_tainted=became_external_taint,
                    has_typed=has_typed_in_turn,
                    is_messaging_turn=is_messaging_turn,
                    expected_hwnd=result.get("expected_hwnd") if result.get("expected_hwnd") is not None else (fg_hwnd if res_fg_bind else None),
                    expected_pid=result.get("expected_pid") if result.get("expected_pid") is not None else (fg_pid if res_fg_bind else None),
                    active_window_title=str(result.get("active_window_title") or fg_title),
                    active_process=str(result.get("active_process") or fg_proc),
                    active_conversation=str(result.get("active_conversation") or fg_conv),
                    bind_foreground=res_fg_bind,
                    dry_run=self._is_dry_run(),
                    panic_monitor=panic_monitor,
                    ttl_seconds=ttl_seconds,
                    source_call=call,
                    expected_generation=eval_gen,
                )
                if not armed_ok:
                    return StepResult(status=StepStatus.ABORTED, speech="Stopped immediately.", has_typed=has_typed_in_turn, tainted=became_tainted, external_tainted=became_external_taint, is_messaging_turn=is_messaging_turn, skipped_dry_ops=tuple(skipped_dry_ops))
                if hud:
                    hud.set_state("permission", result.get("action_type", "") or call.name)
                return StepResult(
                    status=StepStatus.PERMISSION,
                    permission=result,
                    speech=result.get("message", "I need your permission before proceeding."),
                    has_typed=has_typed_in_turn,
                    tainted=became_tainted,
                    external_tainted=became_external_taint,
                    is_messaging_turn=is_messaging_turn,
                    skipped_dry_ops=tuple(skipped_dry_ops),
                )

            # 4. Failure / Uncertainty handling — NEVER self-heal retry after uncertain mutation
            if not result.get("success"):
                fail_msg = result.get("message", f"I was unable to complete the action for {action_payload}.")
                if result.get("uncertain"):
                    return StepResult(
                        status=StepStatus.ERROR,
                        speech=fail_msg,
                        has_typed=has_typed_in_turn,
                        tainted=became_tainted,
                        external_tainted=became_external_taint,
                        is_messaging_turn=is_messaging_turn,
                        skipped_dry_ops=tuple(skipped_dry_ops),
                    )
                if is_recoverable_failure(step_count, result):
                    logger.info(f"🔄 Self-healing retry (step {step_count}) for action={call.name}, id={call.tool_call_id or 'none'}")
                    return StepResult(
                        status=StepStatus.SELF_HEAL,
                        tainted=became_tainted,
                        external_tainted=became_external_taint,
                        has_typed=has_typed_in_turn,
                        is_messaging_turn=is_messaging_turn,
                        skipped_dry_ops=tuple(skipped_dry_ops),
                        llm_prompt=(
                            f"System Note: Action '{action_payload}' failed with error: '{fail_msg}'.\n"
                            f"Original user request: '{user_text}'.\n"
                            "Diagnose what went wrong and either call an observation tool or honestly explain the issue."
                        ),
                    )
                return StepResult(status=StepStatus.ERROR, speech=fail_msg, has_typed=has_typed_in_turn, tainted=became_tainted, external_tainted=became_external_taint, is_messaging_turn=is_messaging_turn, skipped_dry_ops=tuple(skipped_dry_ops))

            # #7/#10 Stop dependent remaining input if open_app launch is not confirmed ready or foreground is uncertain
            blocked_reason = dependent_input_blocked_reason(call, result, remaining_after, hands=hands)
            if blocked_reason:
                return StepResult(
                    status=StepStatus.ERROR,
                    speech=blocked_reason,
                    has_typed=has_typed_in_turn,
                    tainted=became_tainted,
                    external_tainted=became_external_taint,
                    is_messaging_turn=is_messaging_turn,
                    skipped_dry_ops=tuple(skipped_dry_ops),
                )
            if call.name == "open_app" and result.get("success"):
                launch_binding = launch_binding_from_result(call, result)

            # 5. Observation continuation
            obs_prompt = observation_prompt(action_payload, result, user_text)
            if obs_prompt:
                return StepResult(status=StepStatus.OBSERVE, llm_prompt=obs_prompt, tainted=became_tainted, external_tainted=became_external_taint, has_typed=has_typed_in_turn, is_messaging_turn=is_messaging_turn, skipped_dry_ops=tuple(skipped_dry_ops))

            if call.name in {"draft_email", "create_word_report"}:
                last_verified_speech = result.get("message")

        if skipped_dry_ops:
            combined_preview = " ".join(dry_previews).strip()
            return StepResult(
                status=StepStatus.DRY_RUN,
                verified_speech=combined_preview or f"Dry-run active: skipped {', '.join(skipped_dry_ops)}.",
                tainted=became_tainted,
                external_tainted=became_external_taint,
                has_typed=has_typed_in_turn,
                is_messaging_turn=is_messaging_turn,
                skipped_dry_ops=tuple(skipped_dry_ops),
            )

        return StepResult(status=StepStatus.DONE, verified_speech=last_verified_speech, tainted=became_tainted, external_tainted=became_external_taint, has_typed=has_typed_in_turn, is_messaging_turn=is_messaging_turn)
