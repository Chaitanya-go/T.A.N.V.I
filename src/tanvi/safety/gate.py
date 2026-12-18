"""
src/tanvi/safety/gate.py — Single rule-tagged safety gate (ActionGate) returning typed Verdicts.

Security guarantees:
  - Unknown, malformed, unregistered, and inconsistent actions ALWAYS return Decision.DENY (even if confirmed).
  - Under dry_run=True, EVERY non-read-only action (including confirmed) returns Decision.DRY_RUN
    while preserving the triggering rule_id.
  - Every non-ALLOW verdict logs only redacted metadata (rule_id, action name, correlation ID,
    decision, risk — never raw parameters or message content).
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
    "open_file", "open_url", "search", "play_youtube", "close_app", "open_app",
}
# High-risk click/invoke target keywords
HIGH_RISK_UI_KEYWORDS = {
    "pay", "pay now", "purchase", "buy now", "checkout", "place order",
    "confirm order", "send money", "transfer", "wire", "unsubscribe",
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
    """Single authoritative source of deterministic action safety rules."""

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

    def _gate_decision(self, default_decision: Decision = Decision.NEEDS_APPROVAL):
        if self.dry_run:
            return Decision.DRY_RUN, True
        return default_decision, False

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

        # 4b. Dangerous launcher / executable / hotkey escalation checks
        if triggered_rule is None and not confirmed:
            if canonical == "open_app":
                app_part, arg_part = (
                    [x.strip() for x in param.split("|", 1)] if "|" in param else (param, None)
                )
                if looks_like_shell_launch(app_part, arg_part):
                    triggered_rule = "launch.shell_or_args"
                    triggered_reason = f"Launching shell or parameterized command '{canonical}' requires confirmation."
                    triggered_risk = "high"

            elif canonical == "open_file":
                target_part = param.split("|", 1)[0].strip() if "|" in param else param
                ext = os.path.splitext(target_part.strip().strip('"').strip("'"))[1].lower()
                if ext in DANGEROUS_FILE_EXTENSIONS or (ext and ext not in SAFE_DOCUMENT_EXTENSIONS):
                    triggered_rule = "file.dangerous_extension"
                    triggered_reason = f"Opening executable, script, or macro file ({ext or 'unknown'}) requires confirmation."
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
            and canonical not in SELF_GATED_CONFIRMATION_ACTIONS
            and not confirmed
        ):
            triggered_rule = "spec.requires_confirmation"
            triggered_reason = f"Action '{canonical}' requires explicit user confirmation."
            triggered_risk = "high"

        # 4e. Scoped taint check
        is_taint_sensitive = (canonical in TAINT_SENSITIVE_ACTIONS) or (
            canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc")
        )
        if triggered_rule is None and tainted and is_taint_sensitive and not confirmed:
            triggered_rule = "taint.sensitive"
            triggered_reason = f"Untrusted external content entered this turn; '{canonical}' requires your confirmation."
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
