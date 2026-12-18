"""
src/tanvi/safety/gate.py — Single rule-tagged safety gate (ActionGate) returning typed Verdicts.

Security guarantees:
  - Unknown, malformed, unregistered, and inconsistent actions ALWAYS return Decision.DENY (even if confirmed).
  - Under dry_run=True, EVERY non-read-only action (including confirmed) returns Decision.DRY_RUN
    while preserving the triggering rule_id.
  - Every non-ALLOW verdict logs only redacted metadata (rule_id, action name, correlation ID,
    decision, risk — never raw parameters or message content).
"""

import inspect
import os
import re
import time
from typing import Callable, Optional, TYPE_CHECKING, Union

from tanvi.actions.call import ActionCall, parse_action
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.actions.write_paths import plan_write_action
import tanvi.actions.controller  # noqa: F401 — ensure all @action specs are registered
from tanvi.safety.policy import (
    DANGEROUS_FILE_EXTENSIONS,
    DANGEROUS_HOTKEYS,
    SAFE_DOCUMENT_EXTENSIONS,
    looks_like_shell_launch,
    normalize_hotkey,
)
from tanvi.safety.verdict import Decision, TurnContext, Verdict
from tanvi.utils.logger import get_logger

if TYPE_CHECKING:
    from tanvi.agent.approvals import ExecutionAuthorization, PendingApproval

logger = get_logger("ActionGate")

# Registry-derived sets kept as compatibility aliases (single source of truth in @action metadata)
SELF_GATED_CONFIRMATION_ACTIONS = frozenset(
    spec.name for spec in GLOBAL_ACTION_REGISTRY.all_specs() if spec.self_gated
)
TAINT_SENSITIVE_ACTIONS = frozenset(
    spec.name for spec in GLOBAL_ACTION_REGISTRY.all_specs() if spec.taint_sensitive
)
# High-risk click/invoke target keywords
HIGH_RISK_UI_KEYWORDS = {
    "pay", "pay now", "purchase", "buy now", "checkout", "place order",
    "confirm order", "send money", "transfer", "wire", "unsubscribe",
    "send", "post", "submit", "reply", "publish",
    "delete", "permanently delete", "erase", "format", "wipe",
    "shutdown", "restart", "reset pc", "uninstall",
}

_REF_ID_RE = re.compile(r"^@?e\d+$", re.IGNORECASE)


def _match_high_risk_ui_keyword(text: str) -> Optional[str]:
    low = (text or "").lower()
    for kw in sorted(HIGH_RISK_UI_KEYWORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(kw)}\b", low):
            return kw
    return None


class ActionGate:
    """Single authoritative source of deterministic action safety rules and approval-bound dispatch."""

    def __init__(self, dry_run: bool = False, hands=None, approval_store=None):
        self.dry_run = bool(dry_run)
        self.hands = hands
        self.approval_store = approval_store

    def set_dry_run(self, enabled: bool):
        self.dry_run = bool(enabled)
        logger.info(f"🧪 ActionGate Dry-Run Mode: {'ENABLED' if self.dry_run else 'DISABLED'}")

    def _verdict(
        self,
        decision: Decision,
        risk: str,
        reason: str,
        rule_id: str,
        call: ActionCall,
        dry_run_block: bool = False,
    ) -> Verdict:
        verdict = Verdict(
            decision=decision,
            risk=risk,
            reason=reason,
            rule_id=rule_id,
            call=call,
            dry_run_block=dry_run_block,
        )
        if decision is not Decision.ALLOW:
            logger.warning(
                f"🛡️ ActionGate verdict: rule_id={rule_id}, decision={decision.value}, "
                f"action={call.name}, id={call.tool_call_id or 'none'}, risk={risk}"
            )
        return verdict

    def check(
        self,
        action_payload: Union[str, ActionCall],
        ctx: Optional[TurnContext] = None,
        uia=None,
    ) -> Verdict:
        """Evaluates an ActionCall (or legacy string) against all safety rules in order."""
        call = action_payload if isinstance(action_payload, ActionCall) else parse_action(action_payload)
        context = ctx if ctx is not None else TurnContext()
        act = call.name
        param = call.param
        param_lower = param.lower()
        spec = call.spec
        confirmed = context.confirmed
        tainted = context.tainted

        # 0. FAIL-CLOSED: Malformed or internally inconsistent ActionCall is ALWAYS DENIED (even if confirmed)
        if not call.is_consistent(GLOBAL_ACTION_REGISTRY):
            return self._verdict(
                Decision.DENY,
                "high",
                f"Malformed or inconsistent action call '{act}' is denied by fail-closed policy.",
                "fail_closed.inconsistent",
                call,
                dry_run_block=self.dry_run,
            )

        # 1. FAIL-CLOSED: Unknown/unregistered actions are ALWAYS DENIED (even if confirmed)
        if spec is None:
            return self._verdict(
                Decision.DENY,
                "high",
                f"Unregistered action '{act}' is denied by fail-closed policy.",
                "fail_closed.unknown",
                call,
                dry_run_block=self.dry_run,
            )

        canonical = spec.name

        # 2. Pure read-only LOW-risk observations are always safe (even under dry-run / taint)
        if spec.read_only and spec.risk == "low":
            return self._verdict(
                Decision.ALLOW,
                "low",
                "Read-only low-risk observation.",
                "allow.read_only",
                call,
            )

        # 3. Resolve cached @eN UIA references BEFORE risk evaluation
        resolved_ui_target = ""
        if canonical in ("uia_click", "uia_type"):
            parts = [p.strip() for p in param.split("|")]
            if canonical == "uia_click":
                target_token = parts[1] if len(parts) >= 2 else parts[0]
            else:
                target_token = parts[1] if len(parts) >= 3 else parts[0]
            if _REF_ID_RE.match(target_token) and uia is not None and uia.is_available():
                ref_ctrl = uia.get_control_by_ref(target_token)
                if not isinstance(ref_ctrl, dict):
                    return self._verdict(
                        Decision.DENY,
                        "high",
                        f"UI element reference '{target_token}' is stale or missing.",
                        "uia.stale_ref",
                        call,
                        dry_run_block=self.dry_run,
                    )
                resolved_ui_target = str(ref_ctrl.get("name") or "")

        # 4. Determine the highest-priority triggering safety rule (preserving rule_id in dry-run)
        risk = spec.risk
        if canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc"):
            risk = "high"

        triggered_rule: Optional[str] = None
        triggered_reason: str = ""
        triggered_risk: str = risk

        # 4a. Enter-after-typing / messaging turn shortcut rules
        if not confirmed and canonical == "hotkey" and (context.has_typed or context.is_messaging_turn):
            norm_hotkey = normalize_hotkey(param)
            if norm_hotkey == "enter":
                triggered_rule = "messaging.enter_after_type"
                triggered_reason = (
                    "Dry-run preview: skipped sending message."
                    if self.dry_run
                    else "I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?"
                )
                triggered_risk = "high"
            elif norm_hotkey in ("ctrl+enter", "shift+enter", "alt+enter"):
                triggered_rule = "messaging.modified_enter_after_type"
                triggered_reason = (
                    f"Dry-run preview: skipped '{norm_hotkey}'."
                    if self.dry_run
                    else f"Should I press the '{norm_hotkey}' shortcut?"
                )
                triggered_risk = "high"

        if not confirmed and canonical in ("click", "uia_click", "grounded_click") and context.has_typed:
            triggered_rule = "messaging.click_after_type"
            triggered_reason = (
                "Dry-run preview: skipped clicking after typing."
                if self.dry_run
                else "You recently typed text in this turn; clicking now could submit or send it. Shall I click?"
            )
            triggered_risk = "high"

        # 4b. Dangerous launcher / executable / hotkey escalation checks
        if triggered_rule is None and not confirmed:
            if canonical == "open_app":
                app_part, arg_part = (
                    [x.strip() for x in param.split("|", 1)] if "|" in param else (param, None)
                )
                if looks_like_shell_launch(app_part, arg_part):
                    triggered_rule = "launch.shell_or_args"
                    triggered_reason = f"Launching shell or parameterized command '{param}' requires confirmation."
                    triggered_risk = "high"

            elif canonical == "open_file":
                target_part = param.split("|", 1)[0].strip() if "|" in param else param
                ext = os.path.splitext(target_part.strip().strip('"').strip("'"))[1].lower()
                if ext in DANGEROUS_FILE_EXTENSIONS or (ext and ext not in SAFE_DOCUMENT_EXTENSIONS):
                    triggered_rule = "file.dangerous_extension"
                    triggered_reason = f"Opening executable, script, or macro file '{target_part}' ({ext or 'unknown'}) requires confirmation."
                    triggered_risk = "high"

            elif canonical == "hotkey":
                norm = normalize_hotkey(param)
                if norm in DANGEROUS_HOTKEYS:
                    triggered_rule = "hotkey.dangerous"
                    triggered_reason = f"Dangerous shortcut '{norm}' requires explicit confirmation."
                    triggered_risk = "high"

        # 4c. High-risk UI click/type targets (literal text or resolved @eN control name)
        if triggered_rule is None and not confirmed and canonical in ("click", "uia_click", "grounded_click", "uia_type"):
            target_part = param_lower.split("|")[-1].strip() if canonical != "uia_type" else ""
            matched_kw = _match_high_risk_ui_keyword(resolved_ui_target) or _match_high_risk_ui_keyword(target_part)
            if matched_kw:
                triggered_rule = "ui.high_risk_target"
                triggered_reason = f"Target UI element looks irreversible/high-risk ('{matched_kw}')."
                triggered_risk = "high"

        # 4d. Spec-level requires_confirmation (non-self-gated)
        if (
            triggered_rule is None
            and spec.requires_confirmation
            and not spec.self_gated
            and not confirmed
        ):
            triggered_rule = "spec.requires_confirmation"
            triggered_reason = f"Action '{canonical}' requires explicit user confirmation."
            triggered_risk = "high"

        # 4e. Scoped taint check
        is_taint_sensitive = bool(spec.taint_sensitive) or (
            canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc")
        )
        if triggered_rule is None and tainted and is_taint_sensitive and not confirmed:
            triggered_rule = "taint.sensitive"
            detail = f" ({param})" if param else ""
            triggered_reason = f"Untrusted external content entered this turn; '{canonical}'{detail} requires your confirmation."
            triggered_risk = "high"
        elif (
            triggered_rule is None
            and context.external_tainted
            and canonical in ("click", "uia_click", "grounded_click", "type", "uia_type")
            and not confirmed
        ):
            triggered_rule = "taint.external_content_input"
            detail = f" ({param})" if param else ""
            triggered_reason = (
                f"Untrusted external document or web data entered this turn; '{canonical}'{detail} requires your confirmation."
            )
            triggered_risk = "high"

        # 5. Dry-run ALWAYS blocks EVERY non-read-only action (including confirmed), preserving rule_id
        if self.dry_run and not spec.read_only:
            return self._verdict(
                Decision.DRY_RUN,
                triggered_risk,
                triggered_reason or f"Dry-Run active: previewed '{canonical}' without mutating desktop.",
                triggered_rule or "dry_run.preview",
                call,
                dry_run_block=True,
            )

        if triggered_rule is not None:
            return self._verdict(
                Decision.NEEDS_APPROVAL,
                triggered_risk,
                triggered_reason,
                triggered_rule,
                call,
            )

        return self._verdict(
            Decision.ALLOW,
            risk,
            "Cleared by ActionGate.",
            "allow.default",
            call,
        )

    @staticmethod
    def _resolve_write_dest(call: ActionCall, target_hands) -> Optional[str]:
        try:
            if call.name == "create_word_report" and hasattr(target_hands, "_plan_word_report"):
                doc_path, _, _ = target_hands._plan_word_report(call.param)
                return os.path.abspath(doc_path)
            if call.name == "write_file" and hasattr(target_hands, "_resolve_target_write_path"):
                raw_p = (call.param or "").partition("|")[0].strip().strip('"').strip("'")
                return os.path.abspath(target_hands._resolve_target_write_path(raw_p))
            path, _, _ = plan_write_action(call.name, call.param)
            return os.path.abspath(path)
        except Exception:
            return None

    def execute(
        self,
        call: ActionCall,
        approval: Optional["PendingApproval"] = None,
        *,
        authorization: Optional["ExecutionAuthorization"] = None,
        approval_store=None,
        hands=None,
        ctx: Optional[TurnContext] = None,
        now: Optional[float] = None,
        now_fn: Optional[Callable[[], float]] = None,
        abort_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> dict:
        """
        Single authorized dispatch path for DesktopController.
        `confirmed=True` may ONLY be reached here with a matching, unexpired PendingApproval
        AND a single-use ExecutionAuthorization issued after affirmative user confirmation.
        """
        from tanvi.agent.approvals import ApprovalStore, ExecutionAuthorization, PendingApproval

        target_hands = hands if hands is not None else self.hands
        if target_hands is None:
            return {"success": False, "rule_id": "fail_closed.no_hands", "message": "Desktop controller is unavailable."}
        if not isinstance(call, ActionCall) or not call.is_consistent(GLOBAL_ACTION_REGISTRY) or call.spec is None:
            logger.warning("🛡️ ActionGate.execute rejected malformed/unregistered ActionCall.")
            return {"success": False, "denied": True, "rule_id": "fail_closed.inconsistent", "message": "Invalid or unregistered action call."}

        uia = getattr(target_hands, "uia", None)

        if approval is None:
            base_ctx = ctx if ctx is not None else TurnContext(confirmed=False)
            unconfirmed_ctx = TurnContext(
                user_text=base_ctx.user_text,
                tainted=base_ctx.tainted,
                external_tainted=base_ctx.external_tainted,
                has_typed=base_ctx.has_typed,
                is_messaging_turn=base_ctx.is_messaging_turn,
                confirmed=False,
            )
            verdict = self.check(call, unconfirmed_ctx, uia=uia)
            if not isinstance(verdict, Verdict) or verdict.call != call:
                return {"success": False, "denied": True, "rule_id": "fail_closed.call_mismatch", "message": "Safety verdict mismatch."}
            if verdict.decision is Decision.DENY:
                return {"success": False, "denied": True, "rule_id": verdict.rule_id, "message": verdict.reason}
            if verdict.decision is Decision.DRY_RUN or (verdict.decision is Decision.ALLOW and verdict.dry_run_block):
                return {"success": False, "dry_run_block": True, "rule_id": verdict.rule_id, "message": verdict.reason}
            if verdict.decision is Decision.NEEDS_APPROVAL:
                return {"success": False, "requires_permission": True, "verdict": verdict, "rule_id": verdict.rule_id, "message": verdict.reason}
            if verdict.decision is not Decision.ALLOW:
                return {"success": False, "denied": True, "rule_id": "fail_closed.invalid_verdict", "message": "Unsupported safety decision."}
            if abort_check:
                abort_reason = abort_check()
                if abort_reason:
                    return {"success": False, "aborted": True, "message": abort_reason}
            return target_hands.execute_action(call, confirmed=False)

        # Approval-bound confirmed execution
        if not isinstance(approval, PendingApproval):
            return {"success": False, "denied": True, "rule_id": "fail_closed.invalid_approval", "message": "Missing valid PendingApproval."}

        if approval.call is not None:
            if (
                not isinstance(approval.call, ActionCall)
                or not approval.call.is_consistent(GLOBAL_ACTION_REGISTRY)
                or approval.call.fingerprint() != call.fingerprint()
                or approval.call.name != call.name
                or approval.call.tool_call_id != call.tool_call_id
            ):
                logger.warning(f"🛡️ ActionGate.execute fingerprint/identity mismatch for action={call.name}, id={call.tool_call_id or 'none'}.")
                return {"success": False, "denied": True, "rule_id": "fail_closed.approval_mismatch", "message": "Approved action does not match the pending approval."}
        elif not (approval.is_send_message and call.name == "hotkey" and normalize_hotkey(call.param) == "enter"):
            return {"success": False, "denied": True, "rule_id": "fail_closed.approval_mismatch", "message": "Pending approval has no matching ActionCall."}

        current_now = now_fn() if now_fn is not None else (time.monotonic() if now is None else now)
        if approval.expired(current_now):
            logger.info(f"⏱️ ActionGate.execute blocked expired approval for action={call.name}, id={call.tool_call_id or 'none'}.")
            return {"success": False, "expired": True, "rule_id": "approval.expired", "message": "That approval expired before execution, so I cancelled it."}

        base_ctx = ctx if ctx is not None else TurnContext(
            user_text=approval.user_goal,
            tainted=approval.tainted,
            external_tainted=approval.external_tainted,
            has_typed=approval.has_typed,
            is_messaging_turn=approval.is_messaging_turn,
            confirmed=True,
        )
        confirmed_ctx = TurnContext(
            user_text=base_ctx.user_text,
            tainted=base_ctx.tainted,
            external_tainted=base_ctx.external_tainted,
            has_typed=base_ctx.has_typed,
            is_messaging_turn=base_ctx.is_messaging_turn,
            confirmed=True,
        )
        recheck = self.check(call, confirmed_ctx, uia=uia)
        if not isinstance(recheck, Verdict) or recheck.call != call:
            return {"success": False, "denied": True, "rule_id": "fail_closed.call_mismatch", "message": "Safety verdict mismatch."}
        if recheck.decision is Decision.DRY_RUN or (recheck.decision is Decision.ALLOW and recheck.dry_run_block):
            return {"success": False, "dry_run_block": True, "rule_id": recheck.rule_id, "message": recheck.reason}
        if recheck.decision is not Decision.ALLOW:
            return {"success": False, "denied": True, "rule_id": recheck.rule_id, "message": recheck.reason}

        # Final staleness check right before dispatch (catches panic/replacement/expiry inside check())
        if abort_check:
            abort_reason = abort_check()
            if abort_reason:
                return {"success": False, "aborted": True, "message": abort_reason}
        post_now = now_fn() if now_fn is not None else (time.monotonic() if now is None else now)
        if approval.expired(post_now):
            return {"success": False, "expired": True, "rule_id": "approval.expired", "message": "That approval expired before execution, so I cancelled it."}

        # Single-use authorization issued after affirmative confirmation must be present & unconsumed
        if not isinstance(authorization, ExecutionAuthorization):
            logger.warning(f"🛡️ ActionGate.execute rejected un-authorized approval replay/bypass for action={call.name}.")
            return {"success": False, "denied": True, "rule_id": "fail_closed.missing_authorization", "message": "Missing affirmative execution authorization."}
        auth_store = approval_store or self.approval_store or getattr(authorization, "_store", None)
        if not isinstance(auth_store, ApprovalStore) or getattr(authorization, "_store", None) not in (None, auth_store):
            logger.warning(f"🛡️ ActionGate.execute rejected unbound authorization for action={call.name}.")
            return {"success": False, "denied": True, "rule_id": "fail_closed.missing_authorization", "message": "Execution authorization store is invalid or missing."}
        auth_ok, auth_rule, auth_msg = auth_store.consume_authorization(authorization, approval, call, now=post_now)
        if not auth_ok:
            logger.warning(f"🛡️ ActionGate.execute blocked authorization failure ({auth_rule}) for action={call.name}.")
            return {
                "success": False,
                "expired": auth_rule == "approval.expired",
                "denied": auth_rule != "approval.expired",
                "rule_id": auth_rule,
                "message": auth_msg,
            }

        def _still_valid() -> bool:
            if abort_check and abort_check():
                return False
            if self.dry_run:
                return False
            t_now = now_fn() if now_fn is not None else (time.monotonic() if now is None else now)
            if approval.expired(t_now) or t_now > authorization.expires_at:
                return False
            if not auth_store.is_valid_generation(authorization.generation):
                return False
            return True

        if (
            approval.is_send_message
            and isinstance(approval.raw_action_type, str)
            and approval.raw_action_type.lower() == "whatsapp_draft"
            and hasattr(target_hands, "confirm_whatsapp_send")
        ):
            send_kwargs = {"expected_recipient": approval.expected_recipient}
            try:
                sig_params = inspect.signature(target_hands.confirm_whatsapp_send).parameters
            except Exception:
                sig_params = {}
            if "expected_draft" in sig_params:
                send_kwargs["expected_draft"] = approval.expected_draft
            if approval.expected_hwnd is not None and "expected_hwnd" in sig_params:
                send_kwargs["expected_hwnd"] = approval.expected_hwnd
            if approval.expected_control_name and "expected_control_name" in sig_params:
                send_kwargs["expected_control_name"] = approval.expected_control_name
            if "valid_check" in sig_params:
                send_kwargs["valid_check"] = _still_valid
            return target_hands.confirm_whatsapp_send(**send_kwargs)

        if call.name in ("write_file", "create_word_report"):
            try:
                exec_params = inspect.signature(target_hands.execute_action).parameters
            except Exception:
                exec_params = {}
            if "allow_overwrite" in exec_params:
                dest_path = self._resolve_write_dest(call, target_hands)
                allow_overwrite = bool(
                    approval.overwrite_confirmed_path
                    and dest_path
                    and os.path.abspath(approval.overwrite_confirmed_path) == dest_path
                )
                return target_hands.execute_action(call, confirmed=True, allow_overwrite=allow_overwrite)
        return target_hands.execute_action(call, confirmed=True)
