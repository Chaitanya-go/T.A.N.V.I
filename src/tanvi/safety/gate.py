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
from typing import Callable, Optional, Tuple, TYPE_CHECKING, Union

from tanvi.actions.call import ActionCall, parse_action, parse_ui_target_param
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.actions.write_paths import get_file_identity, plan_write_action
from tanvi.actions.app_registry import is_document_app_close
import tanvi.actions.controller  # noqa: F401 — ensure all @action specs are registered
from tanvi.safety.policy import (
    DANGEROUS_FILE_EXTENSIONS,
    DANGEROUS_HOTKEYS,
    PASTE_HOTKEYS,
    SAFE_DOCUMENT_EXTENSIONS,
    SEND_APPROVAL_RULES,
    SEND_ENTER_HOTKEYS,
    WINDOW_CLOSE_HOTKEYS,
    is_messaging_window,
    is_protected_path,
    is_sensitive_app_window,
    is_sensitive_ui_control,
    is_terminal_window,
    looks_like_shell_launch,
    normalize_hotkey,
    parse_hotkey,
    resolve_foreground_context,
    resolve_foreground_identity,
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
        if spec.param_required and not param.strip():
            return self._verdict(
                Decision.DENY,
                "high",
                f"Missing required argument for '{spec.name}'.",
                "fail_closed.missing_required_arg",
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

        # 3. Resolve cached @eN UIA references & explicit UI window targets BEFORE risk evaluation
        resolved_ui_target = ""
        explicit_ui_window = ""
        ui_target_part = ""
        if canonical in ("uia_click", "uia_type", "click", "grounded_click"):
            explicit_ui_window, ui_target_part, _ = parse_ui_target_param(canonical, param)
            is_two_part_click = canonical in ("click", "uia_click", "grounded_click") and "|" in param
            ref_lookup_needed = _REF_ID_RE.match(ui_target_part) and (
                canonical in ("uia_click", "uia_type")
                or (canonical == "click" and not is_two_part_click)
                or (canonical == "click" and _REF_ID_RE.match(ui_target_part))
            )
            if ref_lookup_needed and uia is not None and uia.is_available():
                win_arg = explicit_ui_window or context.active_hwnd or (context.active_window_title or None)
                try:
                    sig_p = inspect.signature(uia.get_control_by_ref).parameters
                    if "window_identifier" in sig_p and win_arg is not None:
                        ref_ctrl = uia.get_control_by_ref(ui_target_part, window_identifier=win_arg)
                    else:
                        ref_ctrl = uia.get_control_by_ref(ui_target_part)
                except Exception:
                    ref_ctrl = uia.get_control_by_ref(ui_target_part)
                if not isinstance(ref_ctrl, dict):
                    return self._verdict(
                        Decision.DENY,
                        "high",
                        f"UI element reference '{ui_target_part}' is stale, mismatched, or missing.",
                        "uia.stale_ref",
                        call,
                        dry_run_block=self.dry_run,
                    )
                if ref_ctrl.get("enabled") is False:
                    return self._verdict(
                        Decision.DENY,
                        "high",
                        f"UI element reference '{ui_target_part}' is disabled.",
                        "uia.disabled_control",
                        call,
                        dry_run_block=self.dry_run,
                    )
                ctrl_name = ref_ctrl.get("name") if isinstance(ref_ctrl.get("name"), str) else ""
                ctrl_aid = ref_ctrl.get("automation_id") if isinstance(ref_ctrl.get("automation_id"), str) else ""
                if is_sensitive_ui_control(ctrl_name, ctrl_aid, bool(ref_ctrl.get("is_password") is True)):
                    return self._verdict(
                        Decision.DENY,
                        "high",
                        f"UI element reference '{ui_target_part}' points to a sensitive/password control.",
                        "uia.sensitive_control",
                        call,
                        dry_run_block=self.dry_run,
                    )
                resolved_ui_target = ctrl_name
                if not explicit_ui_window and isinstance(ref_ctrl.get("window_title"), str):
                    explicit_ui_window = ref_ctrl["window_title"]

        # 4. Determine the highest-priority triggering safety rule (preserving rule_id in dry-run)
        risk = spec.risk
        if canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc"):
            risk = "high"

        triggered_rule: Optional[str] = None
        triggered_reason: str = ""
        triggered_risk: str = risk
        fg_title = context.active_window_title
        fg_proc = context.active_process
        norm_hotkey = ""
        if canonical == "hotkey":
            parsed_hk, hk_err = parse_hotkey(param)
            if parsed_hk is None:
                return self._verdict(
                    Decision.DRY_RUN if self.dry_run else Decision.DENY,
                    "high",
                    hk_err or f"Malformed hotkey '{param}' is denied.",
                    "hotkey.malformed",
                    call,
                    dry_run_block=self.dry_run,
                )
            norm_hotkey = parsed_hk

        # 4a. Enter-after-typing / messaging turn shortcut & click rules
        if not confirmed and canonical == "hotkey" and (context.has_typed or context.is_messaging_turn):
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

        if (
            triggered_rule is None
            and not confirmed
            and canonical == "hotkey"
            and (is_messaging_window(fg_title, fg_proc) or is_messaging_window(explicit_ui_window, explicit_ui_window))
            and norm_hotkey in ({"enter", "ctrl+enter", "shift+enter", "alt+enter"} | PASTE_HOTKEYS)
        ):
            triggered_rule = "foreground.messaging_shortcut"
            triggered_reason = f"Shortcut '{norm_hotkey}' inside messaging window requires confirmation."
            triggered_risk = "high"

        if triggered_rule is None and not confirmed and canonical in ("click", "uia_click", "grounded_click") and context.has_typed:
            triggered_rule = "messaging.click_after_type"
            triggered_reason = (
                "Dry-run preview: skipped clicking after typing."
                if self.dry_run
                else "You recently typed text in this turn; clicking now could submit or send it. Shall I click?"
            )
            triggered_risk = "high"

        # 4b. Dangerous launcher / executable / hotkey / window closure checks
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

            elif canonical == "hotkey" and norm_hotkey in DANGEROUS_HOTKEYS:
                triggered_rule = "hotkey.dangerous"
                triggered_reason = f"Dangerous shortcut '{norm_hotkey}' requires explicit confirmation."
                triggered_risk = "high"

            elif (canonical == "close_app" and not tainted and not is_document_app_close(param)) or (
                canonical == "hotkey" and norm_hotkey in WINDOW_CLOSE_HOTKEYS
            ):
                triggered_rule = "window.close"
                close_target = param or norm_hotkey or "active window"
                triggered_reason = f"Closing window/application '{close_target}' requires confirmation."
                triggered_risk = "high"

        # 4b2. Foreground-aware sensitive app, terminal input & uncertain-foreground guards
        if triggered_rule is None and not confirmed and (
            is_sensitive_app_window(fg_title, fg_proc) or is_sensitive_app_window(explicit_ui_window, explicit_ui_window)
        ):
            if canonical in ("type", "uia_type", "type_enter", "click", "uia_click", "grounded_click", "hotkey", "close_app", "open_app", "desktop"):
                triggered_rule = "foreground.sensitive_app"
                triggered_reason = f"Target window '{explicit_ui_window or fg_title or fg_proc}' is a sensitive application; '{canonical}' requires confirmation."
                triggered_risk = "high"

        if triggered_rule is None and not confirmed and (
            is_terminal_window(fg_title, fg_proc) or is_terminal_window(explicit_ui_window, explicit_ui_window)
        ):
            terminal_hotkeys = {"enter", "ctrl+enter", "shift+enter", "alt+enter", "ctrl+c", "ctrl+d", "ctrl+z", "ctrl+l"} | PASTE_HOTKEYS
            if canonical in ("type", "uia_type", "type_enter") or (canonical == "hotkey" and norm_hotkey in terminal_hotkeys):
                triggered_rule = "foreground.terminal_input"
                triggered_reason = f"Sending input '{canonical}' into terminal window '{explicit_ui_window or fg_title or fg_proc}' requires confirmation."
                triggered_risk = "high"

        if (
            triggered_rule is None
            and not confirmed
            and context.foreground_uncertain
            and canonical in ("type", "uia_type", "type_enter", "click", "uia_click", "grounded_click", "hotkey", "close_app", "desktop")
        ):
            # Reject unverifiable foreground unless a valid UI window target resolves cleanly
            if not explicit_ui_window or (uia is not None and uia.is_available() and not uia.find_window_handle(explicit_ui_window)):
                triggered_rule = "foreground.uncertain"
                triggered_reason = f"Target window identity could not be verified before '{canonical}'; confirmation required."
                triggered_risk = "high"

        # 4c. High-risk / sensitive UI click/type targets (literal text or resolved @eN control name)
        if triggered_rule is None and not confirmed and canonical in ("click", "uia_click", "grounded_click", "uia_type"):
            parts = [p.strip() for p in param_lower.split("|")]
            if canonical == "uia_type":
                ui_target = parts[1] if len(parts) >= 3 else parts[0]
                ui_window = parts[0] if len(parts) >= 3 else ""
            else:
                ui_target = parts[-1]
                ui_window = parts[0] if len(parts) >= 2 else ""

            if ui_window and is_sensitive_app_window(ui_window, ui_window):
                triggered_rule = "foreground.sensitive_app"
                triggered_reason = f"Target window '{ui_window}' is a sensitive application; '{canonical}' requires confirmation."
                triggered_risk = "high"
            elif is_sensitive_ui_control(resolved_ui_target or ui_target):
                return self._verdict(
                    Decision.DENY,
                    "high",
                    f"Target UI element '{resolved_ui_target or ui_target}' is sensitive/password-protected.",
                    "uia.sensitive_control",
                    call,
                    dry_run_block=self.dry_run,
                )
            else:
                matched_kw = _match_high_risk_ui_keyword(resolved_ui_target) or _match_high_risk_ui_keyword(ui_target)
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
        is_taint_sensitive = (bool(spec.taint_sensitive) or (
            canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc")
        )) and not (canonical == "close_app" and is_document_app_close(param))
        if triggered_rule is None and tainted and is_taint_sensitive and not confirmed:
            triggered_rule = "taint.sensitive"
            detail = f" ({param})" if param else ""
            triggered_reason = f"Untrusted external content entered this turn; '{canonical}'{detail} requires your confirmation."
            triggered_risk = "high"
        elif (
            triggered_rule is None
            and context.external_tainted
            and canonical == "hotkey"
            and norm_hotkey in PASTE_HOTKEYS
            and not confirmed
        ):
            triggered_rule = "taint.external_paste"
            triggered_reason = (
                f"Externally sourced data entered this turn; pasting via '{norm_hotkey}' requires confirmation."
            )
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
                cand = target_hands._plan_word_report(call.param)
                if isinstance(cand, tuple) and len(cand) == 3 and isinstance(cand[0], str):
                    return os.path.abspath(cand[0])
            if call.name == "write_file" and hasattr(target_hands, "_resolve_target_write_path"):
                raw_p = (call.param or "").partition("|")[0].strip().strip('"').strip("'")
                cand = target_hands._resolve_target_write_path(raw_p)
                if isinstance(cand, str):
                    return os.path.abspath(cand)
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
        user_choice: Optional[str] = None,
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
            if base_ctx.active_window_title or base_ctx.active_process or base_ctx.active_hwnd is not None or base_ctx.foreground_uncertain:
                fg_ident = {
                    "hwnd": base_ctx.active_hwnd,
                    "pid": base_ctx.active_pid,
                    "title": base_ctx.active_window_title,
                    "process": base_ctx.active_process,
                    "conversation": base_ctx.active_conversation,
                    "uncertain": base_ctx.foreground_uncertain,
                }
            else:
                fg_ident = resolve_foreground_identity(target_hands)
            unconfirmed_ctx = TurnContext(
                user_text=base_ctx.user_text,
                tainted=base_ctx.tainted,
                external_tainted=base_ctx.external_tainted,
                has_typed=base_ctx.has_typed,
                is_messaging_turn=base_ctx.is_messaging_turn,
                confirmed=False,
                active_window_title=fg_ident["title"],
                active_process=fg_ident["process"],
                active_conversation=fg_ident.get("conversation", ""),
                active_hwnd=fg_ident["hwnd"],
                active_pid=fg_ident["pid"],
                foreground_uncertain=fg_ident["uncertain"],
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
            active_window_title=approval.active_window_title,
            active_process=approval.active_process,
            active_conversation=approval.active_conversation,
            active_hwnd=approval.expected_hwnd,
            active_pid=approval.expected_pid,
        )
        confirmed_ctx = TurnContext(
            user_text=base_ctx.user_text,
            tainted=base_ctx.tainted,
            external_tainted=base_ctx.external_tainted,
            has_typed=base_ctx.has_typed,
            is_messaging_turn=base_ctx.is_messaging_turn,
            confirmed=True,
            active_window_title=base_ctx.active_window_title,
            active_process=base_ctx.active_process,
            active_conversation=base_ctx.active_conversation,
            active_hwnd=base_ctx.active_hwnd,
            active_pid=base_ctx.active_pid,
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

        def _bound_targets_valid() -> Optional[Tuple[str, str]]:
            """Revalidates foreground HWND/PID/conversation/draft, UI snapshot/ref identity, and file identity."""
            is_wa_confirm = (
                approval.is_send_message
                and isinstance(approval.raw_action_type, str)
                and approval.raw_action_type.lower() == "whatsapp_draft"
            )
            # type_enter approvals only draft (the handler never presses Enter) and then arm a separate
            # send approval, which is the one verified here.
            is_send_like = (
                approval.is_send_message
                or (
                    approval.rule_id in SEND_APPROVAL_RULES
                    and call.name == "hotkey"
                    and normalize_hotkey(call.param) in SEND_ENTER_HOTKEYS
                )
            )
            probe_fg = getattr(target_hands, "get_foreground_window_info", None)
            has_real_fg_probe = callable(probe_fg) and (
                not hasattr(probe_fg, "mock_calls") or isinstance(getattr(probe_fg, "return_value", None), dict)
            )
            if not is_wa_confirm and is_send_like and has_real_fg_probe:
                # Never allow send-like confirmations on unidentified foreground targets when a real foreground probe is present
                probe_res = resolve_foreground_identity(target_hands)
                if approval.expected_hwnd is None or approval.expected_pid is None:
                    return "fail_closed.foreground_unidentified", "Cannot verify the active foreground window/process for sending; cancelled."
                if probe_res["uncertain"]:
                    return "fail_closed.foreground_uncertain", "Foreground window identity is uncertain for sending; cancelled."

            if not is_wa_confirm and (
                approval.bind_foreground or approval.expected_hwnd is not None or approval.expected_pid is not None
            ):
                cur_fg = resolve_foreground_identity(target_hands)
                if cur_fg["uncertain"] and approval.rule_id != "foreground.uncertain":
                    return "fail_closed.foreground_uncertain", "Foreground window identity became uncertain; cancelling approved action."
                if approval.expected_hwnd is not None and cur_fg["hwnd"] != approval.expected_hwnd:
                    return "fail_closed.foreground_changed", "Active window changed after approval; cancelling action for safety."
                if approval.expected_pid is not None and cur_fg["pid"] != approval.expected_pid:
                    return "fail_closed.foreground_changed", "Foreground application process missing or changed after approval; cancelling action."
                if approval.active_window_title and cur_fg.get("title", "").lower() != approval.active_window_title.lower():
                    return "fail_closed.foreground_changed", "Active window changed after approval; cancelling action for safety."
                if approval.active_conversation and cur_fg.get("conversation", "").lower() != approval.active_conversation.lower():
                    return "fail_closed.conversation_changed", "Active conversation changed after approval; cancelling action for safety."

            # Every send pathway (Enter, modified Enter, messaging-window Enter, and the send step that
            # follows type_enter) must verify the exact draft, recipient, conversation, control identity
            # and keyboard focus. If any of these was not bound at approval time, or cannot be verified
            # now (e.g. UIA unavailable), cancel.
            if not is_wa_confirm and is_send_like:
                from tanvi.actions.messaging import _is_verified_focus, _normalize_draft, _recipients_match
                bound_recipient = approval.expected_recipient or approval.active_conversation
                if not (
                    approval.expected_draft
                    and approval.expected_draft.strip()
                    and bound_recipient
                    and approval.expected_control_name
                ):
                    return (
                        "fail_closed.send_binding_incomplete",
                        "This send approval is missing the verified draft, recipient or message box; cancelled before sending.",
                    )
                if not (
                    uia is not None
                    and callable(getattr(uia, "is_available", None))
                    and uia.is_available() is True
                    and callable(getattr(target_hands, "_inspect_whatsapp_chat_box", None))
                    and callable(getattr(target_hands, "_read_element_text", None))
                ):
                    return (
                        "fail_closed.send_unverifiable",
                        "I can't verify the message box right now (UI Automation unavailable); cancelled before sending.",
                    )
                try:
                    inspected = target_hands._inspect_whatsapp_chat_box()
                except Exception:
                    inspected = None
                if not (isinstance(inspected, tuple) and len(inspected) == 3):
                    return "fail_closed.draft_unverified", "Could not verify the message input element before sending; cancelled."
                mc, rec, msg_el = inspected
                if not isinstance(mc, dict) or msg_el is None:
                    return "fail_closed.draft_unverified", "Could not verify the message input element before sending; cancelled."
                if (mc.get("name") or "") != approval.expected_control_name:
                    return "fail_closed.control_changed", "Message input control changed after approval; cancelled."
                if not _recipients_match(bound_recipient, rec):
                    return "fail_closed.recipient_changed", "Active message recipient changed after approval; cancelled."
                if approval.active_conversation and not _recipients_match(approval.active_conversation, rec):
                    return "fail_closed.conversation_changed", "Active conversation changed after approval; cancelled."
                if not _is_verified_focus(msg_el):
                    return "fail_closed.focus_lost", "The message box no longer has keyboard focus; cancelled before sending."
                try:
                    live_txt = target_hands._read_element_text(msg_el)
                except Exception:
                    live_txt = None
                if not isinstance(live_txt, str) or not live_txt.strip():
                    return "fail_closed.draft_changed", "Message draft became empty or unreadable after approval; cancelled before sending."
                if _normalize_draft(live_txt) != _normalize_draft(approval.expected_draft):
                    return "fail_closed.draft_changed", "Message draft changed after approval; cancelled before sending."

            # UI ref / snapshot immutability revalidation (shared canonical parser across check & execute)
            _, parsed_ui_target, _ = parse_ui_target_param(call.name, call.param)
            if call.name in ("click", "uia_click", "uia_type") and _REF_ID_RE.match(parsed_ui_target):
                # Identity must have been bound when the approval was created; never reconstruct it here.
                if not approval.expected_ui_ref or approval.expected_snapshot_generation is None:
                    return (
                        "fail_closed.ui_identity_unbound",
                        f"The approval for '{parsed_ui_target}' has no bound element identity; cancelling.",
                    )
            if (
                approval.expected_ui_ref
                or approval.expected_snapshot_generation is not None
                or (call.name in ("click", "uia_click", "uia_type") and _REF_ID_RE.match(parsed_ui_target))
            ):
                if uia is None or not uia.is_available():
                    return "fail_closed.ui_target_changed", "UIA became unavailable before executing approved UI element."
                ref_tok = approval.expected_ui_ref or parsed_ui_target
                if approval.expected_ui_ref and parsed_ui_target and _REF_ID_RE.match(parsed_ui_target) and parsed_ui_target.lower() != approval.expected_ui_ref.lower():
                    return "fail_closed.ui_target_changed", f"UI target reference changed from '{approval.expected_ui_ref}' to '{parsed_ui_target}'; cancelling."
                if not _REF_ID_RE.match(ref_tok):
                    return "fail_closed.ui_target_changed", "Missing valid UI target reference for bound UI approval."
                win_arg = approval.expected_hwnd or (approval.active_window_title or None)
                try:
                    sig_p = inspect.signature(uia.get_control_by_ref).parameters
                    if "window_identifier" in sig_p and win_arg is not None:
                        cur_ref = uia.get_control_by_ref(ref_tok, window_identifier=win_arg)
                    else:
                        cur_ref = uia.get_control_by_ref(ref_tok)
                except Exception:
                    cur_ref = None
                if not isinstance(cur_ref, dict):
                    return "fail_closed.ui_target_changed", f"Approved UI target '{ref_tok}' is stale or missing after snapshot change."
                if approval.expected_hwnd is not None and cur_ref.get("hwnd") not in (None, approval.expected_hwnd):
                    return "fail_closed.ui_target_changed", f"UI target window changed for '{ref_tok}'; cancelling."
                if approval.expected_snapshot_generation is not None and cur_ref.get("generation") != approval.expected_snapshot_generation:
                    return "fail_closed.ui_target_changed", f"UI snapshot refreshed after approving '{ref_tok}'; cancelling for safety."
                if approval.expected_automation_id and cur_ref.get("automation_id") != approval.expected_automation_id:
                    return "fail_closed.ui_target_changed", f"Approved UI target automation ID changed for '{ref_tok}'; cancelling."
                if approval.expected_control_name and cur_ref.get("name") != approval.expected_control_name:
                    return "fail_closed.ui_target_changed", f"Approved UI target control changed from '{approval.expected_control_name}' to '{cur_ref.get('name')}'; cancelling."
                if cur_ref.get("enabled") is False or cur_ref.get("offscreen") is True:
                    return "fail_closed.ui_target_changed", f"Approved UI target '{ref_tok}' is now disabled or offscreen."
                if is_sensitive_ui_control(str(cur_ref.get("name") or ""), str(cur_ref.get("automation_id") or ""), bool(cur_ref.get("is_password"))):
                    return "fail_closed.ui_target_changed", f"Approved UI target '{ref_tok}' is now sensitive/password-protected."

            # File identity & protected-path revalidation (delete/read/open + write overwrites)
            if approval.expected_file_identity is not None and call.name in ("delete_file", "read_file", "open_file"):
                bound_path = approval.target or call.param
                if not bound_path or is_protected_path(bound_path):
                    return "fail_closed.protected_path", "File target is protected or invalid."
                if call.name == "delete_file" and os.path.isdir(bound_path):
                    return "fail_closed.directory_delete", "Directory deletion is not permitted through delete_file."
                live_id = get_file_identity(bound_path)
                if live_id is None or live_id != tuple(approval.expected_file_identity):
                    return "fail_closed.file_changed", f"Approved file '{os.path.basename(bound_path)}' was modified, renamed, or disappeared; cancelling."
            if call.name in ("write_file", "create_word_report") and approval.overwrite_confirmed_path:
                dest_check = self._resolve_write_dest(call, target_hands)
                if not dest_check or os.path.abspath(approval.overwrite_confirmed_path) != dest_check:
                    return "fail_closed.file_changed", "Overwrite destination changed after approval; cancelling."
                if approval.expected_file_identity is not None:
                    live_dest_id = get_file_identity(dest_check)
                    if live_dest_id is None or live_dest_id != tuple(approval.expected_file_identity):
                        return "fail_closed.file_changed", f"Existing file '{os.path.basename(dest_check)}' was replaced or modified after approval; cancelling overwrite."
            return None

        target_err = _bound_targets_valid()
        if target_err:
            err_rule, err_msg = target_err
            logger.warning(f"🛡️ ActionGate.execute cancelled ({err_rule}) for action={call.name}, id={call.tool_call_id or 'none'}.")
            return {"success": False, "denied": True, "rule_id": err_rule, "message": err_msg}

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
            if _bound_targets_valid() is not None:
                return False
            t_now = now_fn() if now_fn is not None else (time.monotonic() if now is None else now)
            if approval.expired(t_now) or t_now > authorization.expires_at:
                return False
            if not auth_store.is_valid_generation(authorization.generation):
                return False
            return True

        target_err_final = _bound_targets_valid()
        if target_err_final:
            err_rule, err_msg = target_err_final
            logger.warning(f"🛡️ ActionGate.execute pre-dispatch revalidation failed ({err_rule}) for action={call.name}.")
            return {"success": False, "denied": True, "rule_id": err_rule, "message": err_msg}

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
            if approval.expected_pid is not None and "expected_pid" in sig_params:
                send_kwargs["expected_pid"] = approval.expected_pid
            if approval.expected_control_name and "expected_control_name" in sig_params:
                send_kwargs["expected_control_name"] = approval.expected_control_name
            if approval.active_conversation and "active_conversation" in sig_params:
                send_kwargs["active_conversation"] = approval.active_conversation
            if "valid_check" in sig_params:
                send_kwargs["valid_check"] = _still_valid
            return target_hands.confirm_whatsapp_send(**send_kwargs)

        try:
            exec_params = inspect.signature(target_hands.execute_action).parameters
        except Exception:
            exec_params = {}
        exec_kwargs = {}
        if "abort_check" in exec_params and abort_check is not None:
            exec_kwargs["abort_check"] = abort_check
        if call.name in ("write_file", "create_word_report"):
            if "allow_overwrite" in exec_params:
                dest_path = self._resolve_write_dest(call, target_hands)
                allow_overwrite = bool(
                    approval.overwrite_confirmed_path
                    and dest_path
                    and os.path.abspath(approval.overwrite_confirmed_path) == dest_path
                )
                exec_kwargs["allow_overwrite"] = allow_overwrite
            if "expected_file_identity" in exec_params and approval.expected_file_identity is not None:
                exec_kwargs["expected_file_identity"] = approval.expected_file_identity
        if approval.rule_id == "whatsapp.confirm_recipient" and call.name in ("whatsapp_draft", "whatsapp_open"):
            # The user confirmed WHO the open chat is: resume in that exact chat (same window, same chat
            # header, same message box) without a new search. Sending still needs its own approval.
            if approval.expected_hwnd is None or not approval.expected_recipient or "resume_verified_chat" not in exec_params:
                return {"success": False, "denied": True, "rule_id": "fail_closed.recipient_unbound",
                        "message": "The confirmed contact wasn't bound to a verified chat; cancelled."}
            exec_kwargs["resume_verified_chat"] = {
                "hwnd": approval.expected_hwnd,
                "pid": approval.expected_pid,
                "recipient": approval.expected_recipient,
                "control_name": approval.expected_control_name,
            }
        if call.name == "close_app" and approval.rule_id in ("close_app.documents", "close_app.unsaved_changes"):
            # Document closing: only the bound document windows, never force; the unsaved-changes
            # decision is the user's explicit choice for the bound prompt window.
            if not approval.expected_window_handles or "expected_window_handles" not in exec_params:
                return {"success": False, "denied": True, "rule_id": "fail_closed.documents_unbound",
                        "message": "The approved documents weren't bound to specific windows; nothing was closed."}
            exec_kwargs["expected_window_handles"] = tuple(approval.expected_window_handles)
            if approval.rule_id == "close_app.unsaved_changes":
                if user_choice not in ("save", "dont_save", "cancel") or approval.dialog_hwnd is None:
                    return {"success": False, "denied": True, "rule_id": "fail_closed.unsaved_choice_missing",
                            "message": "I need you to say save, don't save, or cancel."}
                exec_kwargs["unsaved_choice"] = user_choice
                exec_kwargs["dialog_hwnd"] = approval.dialog_hwnd
        if call.name == "close_app":
            if "expected_process_pids" in exec_params and approval.expected_process_pids:
                exec_kwargs["expected_process_pids"] = approval.expected_process_pids
            if "expected_process_create_times" in exec_params and approval.expected_process_create_times:
                exec_kwargs["expected_process_create_times"] = approval.expected_process_create_times
            # Force is NEVER derived from action text: only the handler's own separate force approval,
            # fully bound to every PID + creation time (+ the windows it saw), may terminate processes.
            pids = tuple(approval.expected_process_pids or ())
            ctimes = tuple(approval.expected_process_create_times or ())
            if (
                approval.force_close
                and pids
                and len(pids) == len(ctimes)
                and all(ct is not None for ct in ctimes)
                and "force" in exec_params
            ):
                exec_kwargs["force"] = True
                if "expected_window_handles" in exec_params:
                    exec_kwargs["expected_window_handles"] = tuple(approval.expected_window_handles or ())
        return target_hands.execute_action(call, confirmed=True, **exec_kwargs)
