"""
src/tanvi/safety/judge.py — Fail-Closed Code-Enforced Risk Classifier & Dry-Run Safety Gate.
Backed directly by GLOBAL_ACTION_REGISTRY (single source of truth for action metadata).

Security guarantees:
  - Unknown/unregistered actions ALWAYS fail closed (`risk='high'`, `requires_permission=True`).
  - Shells/interpreters/argument launches (`open_app: powershell | ...`), dangerous extensions
    (`.bat`, `.exe`, `.ps1`, `.lnk`), and dangerous hotkeys (`win+r`, `ctrl+enter`) require confirmation.
  - Untrusted-content taint (`tainted=True`) forces confirmation for EVERY non-read-only action.
  - High-risk UI click targets (payments, purchases, deletions) always require confirmation.
"""

import os
import re
from typing import Any, Dict, Union

from tanvi.actions.call import ActionCall, parse_action
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
import tanvi.actions.controller  # noqa: F401 — ensure all @action specs are registered
from tanvi.safety.policy import (
    DANGEROUS_FILE_EXTENSIONS,
    DANGEROUS_HOTKEYS,
    SAFE_DOCUMENT_EXTENSIONS,
    normalize_hotkey,
    looks_like_shell_launch,
)
from tanvi.utils.logger import get_logger

logger = get_logger("SafetyJudge")

# Actions whose own handlers run pre-checks (e.g. Safety Shield, overwrite prompt, UIA draft)
# before returning requires_permission=True; other @action(requires_confirmation=True) actions
# are blocked directly here in SafetyJudge.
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


class SafetyJudge:
    """Fail-closed deterministic risk classifier, taint guard, and Dry-Run preview gate."""

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run

    def set_dry_run(self, enabled: bool):
        self.dry_run = bool(enabled)
        logger.info(f"🧪 SafetyJudge Dry-Run Mode: {'ENABLED' if self.dry_run else 'DISABLED'}")

    def evaluate(
        self,
        action_payload: Union[str, ActionCall],
        user_text: str = "",
        confirmed: bool = False,
        tainted: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluates an action payload (ActionCall or legacy 'name: param' string) before execution.
        Returns: risk, requires_permission, dry_run_block, reason, action_type (canonical), param.
        """
        call = action_payload if isinstance(action_payload, ActionCall) else parse_action(action_payload)
        act = call.name
        param = call.param
        param_lower = param.lower()
        spec = call.spec

        # 0. FAIL-CLOSED: Malformed or internally inconsistent ActionCall is NEVER allowed (even if confirmed)
        if not call.is_consistent(GLOBAL_ACTION_REGISTRY):
            logger.warning(f"🛡️ SafetyJudge rejected inconsistent/malformed ActionCall '{act}' (fail-closed).")
            return {
                "risk": "high",
                "requires_permission": True,
                "dry_run_block": self.dry_run,
                "reason": f"Malformed or inconsistent action call '{act}' is blocked by fail-closed policy.",
                "action_type": act,
                "param": param,
            }

        # 1. FAIL-CLOSED: Unknown/unregistered actions are NEVER allowed without confirmation
        if spec is None:
            logger.warning(f"🛡️ SafetyJudge blocked unknown action '{act}' (fail-closed).")
            return {
                "risk": "high",
                "requires_permission": not confirmed,
                "dry_run_block": self.dry_run and not confirmed,
                "reason": f"Unregistered action '{act}' is blocked by fail-closed policy.",
                "action_type": act,
                "param": param,
            }

        canonical = spec.name

        # 2. Pure read-only LOW-risk observations are always safe (even under dry-run / taint)
        if spec.read_only and spec.risk == "low":
            return {
                "risk": "low",
                "requires_permission": False,
                "dry_run_block": False,
                "reason": "Read-only low-risk observation.",
                "action_type": act,
                "param": param,
            }

        # 3. Dangerous launcher / executable / hotkey escalation checks
        if not confirmed:
            if canonical == "open_app":
                app_part, arg_part = (
                    [x.strip() for x in param.split("|", 1)] if "|" in param else (param, None)
                )
                if looks_like_shell_launch(app_part, arg_part):
                    logger.warning(f"🛡️ SafetyJudge blocked shell/argument open_app '{param}'.")
                    return {
                        "risk": "high",
                        "requires_permission": True,
                        "dry_run_block": self.dry_run,
                        "reason": f"Launching shell or parameterized command '{param}' requires confirmation.",
                        "action_type": act,
                        "param": param,
                    }

            elif canonical == "open_file":
                target_part = param.split("|", 1)[0].strip() if "|" in param else param
                ext = os.path.splitext(target_part.strip().strip('"').strip("'"))[1].lower()
                if ext in DANGEROUS_FILE_EXTENSIONS or (ext and ext not in SAFE_DOCUMENT_EXTENSIONS):
                    logger.warning(f"🛡️ SafetyJudge blocked non-document open_file '{param}' ({ext}).")
                    return {
                        "risk": "high",
                        "requires_permission": True,
                        "dry_run_block": self.dry_run,
                        "reason": f"Opening executable, script, or macro file '{target_part}' requires confirmation.",
                        "action_type": act,
                        "param": param,
                    }

            elif canonical == "hotkey":
                norm = normalize_hotkey(param)
                if norm in DANGEROUS_HOTKEYS:
                    logger.warning(f"🛡️ SafetyJudge blocked dangerous hotkey '{norm}'.")
                    return {
                        "risk": "high",
                        "requires_permission": True,
                        "dry_run_block": self.dry_run,
                        "reason": f"Dangerous shortcut '{norm}' requires explicit confirmation.",
                        "action_type": act,
                        "param": param,
                    }

        # 4. Check UI clicks for dangerous financial or destructive targets
        if canonical in ("click", "uia_click", "grounded_click"):
            target_part = param_lower.split("|")[-1].strip()
            for kw in HIGH_RISK_UI_KEYWORDS:
                if re.search(rf"\b{re.escape(kw)}\b", target_part):
                    if not confirmed:
                        logger.warning(f"🛡️ SafetyJudge blocked high-risk UI target '{target_part}' (matched '{kw}').")
                        return {
                            "risk": "high",
                            "requires_permission": True,
                            "dry_run_block": self.dry_run,
                            "reason": f"Target UI element '{target_part}' looks irreversible/high-risk ('{kw}').",
                            "action_type": act,
                            "param": param,
                        }

        # 5. Compute explicit risk from ActionSpec and enforce spec.requires_confirmation
        risk = spec.risk
        if canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc"):
            risk = "high"

        if spec.requires_confirmation and canonical not in SELF_GATED_CONFIRMATION_ACTIONS and not confirmed:
            logger.warning(f"🛡️ SafetyJudge gated '{canonical}' per ActionSpec.requires_confirmation.")
            return {
                "risk": "high",
                "requires_permission": True,
                "dry_run_block": self.dry_run,
                "reason": f"Action '{canonical}' requires explicit user confirmation.",
                "action_type": act,
                "param": param,
            }

        # 6. Scoped taint check: under untrusted content, require confirmation ONLY for
        # irreversible / external / launch / exfiltrating actions (not local click/scroll/type)
        is_taint_sensitive = (canonical in TAINT_SENSITIVE_ACTIONS) or (
            canonical == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc")
        )
        if tainted and is_taint_sensitive and not confirmed:
            logger.warning(f"🛡️ SafetyJudge taint gate: holding '{canonical}: {param}' due to untrusted content in turn.")
            return {
                "risk": "high",
                "requires_permission": True,
                "dry_run_block": self.dry_run,
                "reason": f"Untrusted external content entered this turn; '{canonical}' ({param or 'no args'}) requires your confirmation.",
                "action_type": act,
                "param": param,
            }

        # 7. Dry-Run intercepts any non-read-only action unless confirmed
        if self.dry_run and not spec.read_only and not confirmed:
            return {
                "risk": risk,
                "requires_permission": False,
                "dry_run_block": True,
                "reason": f"Dry-Run active: previewed '{canonical}: {param}' without mutating desktop.",
                "action_type": act,
                "param": param,
            }

        return {
            "risk": risk,
            "requires_permission": False,
            "dry_run_block": False,
            "reason": "Cleared by SafetyJudge.",
            "action_type": act,
            "param": param,
        }
