"""
src/tanvi/safety/gate.py — Single rule-tagged safety gate (ActionGate) returning typed Verdicts.

Every non-ALLOW verdict carries a stable `rule_id` and logs only redacted metadata
(rule_id, action name, correlation ID, decision, risk — never raw parameters).
"""

import os
import re
from typing import Optional, Union

from tanvi.actions.call import ActionCall, parse_action
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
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

logger = get_logger("ActionGate")

# Actions whose own handlers run pre-checks (e.g. Safety Shield, overwrite prompt, UIA draft)
# before returning requires_permission=True; other @action(requires_confirmation=True) actions
# are blocked directly here in ActionGate.
SELF_GATED_CONFIRMATION_ACTIONS = {
    "read_file", "write_file", "delete_file", "run_command", "whatsapp_draft", "type_enter"
}
# Actions that exfiltrate data, spawn programs/files/URLs, or modify disk/messages
TAINT_SENSITIVE_ACTIONS = {
    "whatsapp_draft", "whatsapp_open", "draft_email", "type_enter",
    "write_file", "create_word_report", "delete_file", "run_command",
    "open_file", "open_url", "search", "close_app", "open_app",
}
# High-risk click/invoke target keywords
HIGH_RISK_UI_KEYWORDS = {
    "pay", "pay now", "purchase", "buy now", "checkout", "place order",
    "confirm order", "send money", "transfer", "wire", "unsubscribe",
    "delete", "permanently delete", "erase", "format", "wipe",
    "shutdown", "restart", "reset pc", "uninstall",
}


class ActionGate:
    """Single source of truth for deterministic action safety rules."""

    def __init__(self, dry_run: bool = False):
        self.dry_run = bool(dry_run)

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

        # 0. FAIL-CLOSED: Malformed or internally inconsistent ActionCall is NEVER allowed (even if confirmed)
        if not call.is_consistent(GLOBAL_ACTION_REGISTRY):
            return self._verdict(
                Decision.NEEDS_APPROVAL,
                "high",
                f"Malformed or inconsistent action call '{act}' is blocked by fail-closed policy.",
                "fail_closed.inconsistent",
                call,
                dry_run_block=self.dry_run,
            )

        # 1. FAIL-CLOSED: Unknown/unregistered actions are NEVER allowed without confirmation
        if spec is None:
            if not confirmed:
                return self._verdict(
                    Decision.NEEDS_APPROVAL,
                    "high",
                    f"Unregistered action '{act}' is blocked by fail-closed policy.",
                    "fail_closed.unknown",
                    call,
                    dry_run_block=self.dry_run,
                )
            return self._verdict(
                Decision.ALLOW,
                "high",
                f"Unregistered action '{act}' explicitly confirmed.",
                "fail_closed.unknown_confirmed",
                call,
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

        # 3. Enter-after-typing / messaging turn shortcut safety rule (moved from orchestrator)
        if not confirmed and canonical == "hotkey" and (context.has_typed or context.is_messaging_turn):
            norm_hotkey = normalize_hotkey(param)
            if norm_hotkey == "enter":
                if self.dry_run:
                    return self._verdict(
                        Decision.DRY_RUN,
                        "high",
                        "Dry-run preview: skipped sending message.",
                        "messaging.enter_after_type",
                        call,
                        dry_run_block=True,
                    )
                return self._verdict(
                    Decision.NEEDS_APPROVAL,
                    "high",
                    "I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?",
                    "messaging.enter_after_type",
                    call,
                )
            if norm_hotkey in ("ctrl+enter", "shift+enter", "alt+enter"):
                if self.dry_run:
                    return self._verdict(
                        Decision.DRY_RUN,
                        "high",
                        f"Dry-run preview: skipped '{norm_hotkey}'.",
                        "messaging.modified_enter_after_type",
                        call,
                        dry_run_block=True,
                    )
                return self._verdict(
                    Decision.NEEDS_APPROVAL,
                    "high",
                    f"Should I press the '{norm_hotkey}' shortcut?",
                    "messaging.modified_enter_after_type",
                    call,
                )

        # 4. Dangerous launcher / executable / hotkey escalation checks
        if not confirmed:
            if canonical == "open_app":
                app_part, arg_part = (
                    [x.strip() for x in param.split("|", 1)] if "|" in param else (param, None)
                )
                if looks_like_shell_launch(app_part, arg_part):
                    return self._verdict(
                        Decision.NEEDS_APPROVAL,
                        "high",
                        f"Launching shell or parameterized command '{param}' requires confirmation.",
                        "launch.shell_or_args",
                        call,
                        dry_run_block=self.dry_run,
                    )

            elif canonical == "open_file":
                target_part = param.split("|", 1)[0].strip() if "|" in param else param
                ext = os.path.splitext(target_part.strip().strip('"').strip("'"))[1].lower()
                if ext in DANGEROUS_FILE_EXTENSIONS or (ext and ext not in SAFE_DOCUMENT_EXTENSIONS):
                    return self._verdict(
                        Decision.NEEDS_APPROVAL,
                        "high",
                        f"Opening executable, script, or macro file '{target_part}' requires confirmation.",
                        "file.dangerous_extension",
                        call,
                        dry_run_block=self.dry_run,
                    )

            elif canonical == "hotkey":
                norm = normalize_hotkey(param)
                if norm in DANGEROUS_HOTKEYS:
                    return self._verdict(
                        Decision.NEEDS_APPROVAL,
                        "high",
                        f"Dangerous shortcut '{norm}' requires explicit confirmation.",
                        "hotkey.dangerous",
                        call,
                        dry_run_block=self.dry_run,
                    )

        # 5. Check UI clicks for dangerous financial or destructive targets
        if canonical in ("click", "uia_click", "grounded_click"):
            target_part = param_lower.split("|")[-1].strip()
            for kw in HIGH_RISK_UI_KEYWORDS:
                if re.search(rf"\b{re.escape(kw)}\b", target_part):
                    if not confirmed:
                        return self._verdict(
                            Decision.NEEDS_APPROVAL,
                            "high",
                            f"Target UI element '{target_part}' looks irreversible/high-risk ('{kw}').",
                            "ui.high_risk_target",
                            call,
                            dry_run_block=self.dry_run,
                        )

        # 6. Compute explicit risk from ActionSpec and enforce spec.requires_confirmation
        risk = spec.risk
        if canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc"):
            risk = "high"

        if spec.requires_confirmation and canonical not in SELF_GATED_CONFIRMATION_ACTIONS and not confirmed:
            return self._verdict(
                Decision.NEEDS_APPROVAL,
                "high",
                f"Action '{canonical}' requires explicit user confirmation.",
                "spec.requires_confirmation",
                call,
                dry_run_block=self.dry_run,
            )

        # 7. Scoped taint check: under untrusted content, require confirmation ONLY for
        # irreversible / external / launch / exfiltrating actions (not local click/scroll/type)
        is_taint_sensitive = (canonical in TAINT_SENSITIVE_ACTIONS) or (
            canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc")
        )
        if tainted and is_taint_sensitive and not confirmed:
            return self._verdict(
                Decision.NEEDS_APPROVAL,
                "high",
                f"Untrusted external content entered this turn; '{canonical}' ({param or 'no args'}) requires your confirmation.",
                "taint.sensitive",
                call,
                dry_run_block=self.dry_run,
            )

        # 8. Dry-Run intercepts any non-read-only action unless confirmed
        if self.dry_run and not spec.read_only and not confirmed:
            return self._verdict(
                Decision.DRY_RUN,
                risk,
                f"Dry-Run active: previewed '{canonical}: {param}' without mutating desktop.",
                "dry_run.preview",
                call,
                dry_run_block=True,
            )

        return self._verdict(
            Decision.ALLOW,
            risk,
            "Cleared by ActionGate.",
            "allow.default",
            call,
        )
