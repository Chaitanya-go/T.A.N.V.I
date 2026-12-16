"""
modules/safety_judge.py — Code-Enforced Risk Classifier & Dry-Run Safety Gate for T.A.N.V.I.
Inspired by Freefall's separated Planner vs. Safety Judge runtime architecture.

Ensures dangerous or irreversible UI/system actions (financial clicks, deletions,
message sends, shell execution) are intercepted in deterministic Python code rather
than relying purely on LLM prompt compliance.
"""

import re
from typing import Dict, Any
from utils.logger import get_logger

logger = get_logger("SafetyJudge")

# Keywords inside click/UIA targets that ALWAYS indicate high-risk irreversible actions
HIGH_RISK_UI_KEYWORDS = {
    "pay", "pay now", "purchase", "buy now", "checkout", "place order",
    "confirm order", "send money", "transfer", "wire", "unsubscribe",
    "delete", "permanently delete", "erase", "format", "wipe",
    "shutdown", "restart", "reset pc", "uninstall"
}


class SafetyJudge:
    """Deterministic risk classifier and optional Dry-Run preview gate."""

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run

    def set_dry_run(self, enabled: bool):
        self.dry_run = bool(enabled)
        logger.info(f"🧪 SafetyJudge Dry-Run Mode: {'ENABLED' if self.dry_run else 'DISABLED'}")

    def evaluate(self, action_payload: str, user_text: str = "", confirmed: bool = False) -> Dict[str, Any]:
        """
        Evaluates an '<ACTION>' string before DesktopController execution.
        Returns:
            {
                "risk": "low" | "medium" | "high",
                "requires_permission": bool,
                "dry_run_block": bool,
                "reason": str,
                "action_type": str,
                "param": str,
            }
        """
        raw = (action_payload or "").strip()
        if ":" in raw:
            action_type, param = [x.strip() for x in raw.split(":", 1)]
        else:
            action_type, param = raw, ""

        act = action_type.lower()
        param_lower = param.lower()

        # 1. Pure read-only / non-destructive observations are always LOW risk
        if act in (
            "system_vitals", "list_files", "dir", "ls", "scan_folder", "list_dir",
            "get_active_window", "active_window", "window_info", "check_window",
            "uia_list", "list_controls", "inspect_window", "cancel_timer", "stop_timer"
        ):
            return {
                "risk": "low",
                "requires_permission": False,
                "dry_run_block": False,
                "reason": "Read-only observation or benign state check.",
                "action_type": act,
                "param": param,
            }

        # 2. Check UI clicks/invocations for dangerous financial or destructive targets
        if act in ("click", "click_screen", "mouse_click", "uia_click", "click_ui", "ui_click",
                   "control_click", "click_button", "grounded_click", "ground_click",
                   "click_element", "click_target", "find_and_click"):
            # Inspect the target description / button name
            target_part = param_lower.split("|")[-1].strip()
            for kw in HIGH_RISK_UI_KEYWORDS:
                if re.search(rf'\b{re.escape(kw)}\b', target_part):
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

        # 3. High-risk explicit system actions (already gated in Hands, tagged here for auditability)
        if act in ("delete_file", "recycle_file", "trash_file", "run_command", "command",
                   "run_script", "write_file", "read_file", "type_enter", "send_message"):
            risk = "high"
        elif act == "desktop" and param_lower in ("sleep", "suspend", "sleep_pc"):
            risk = "high"
        else:
            risk = "medium"

        # 4. Dry-Run Mode intercepts physical side-effect actions (unless strictly read-only)
        if self.dry_run and not confirmed and act not in ("open_app", "volume", "media"):
            return {
                "risk": risk,
                "requires_permission": False,
                "dry_run_block": True,
                "reason": f"Dry-Run active: previewed '{act}: {param}' without mutating desktop.",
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
