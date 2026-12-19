"""
src/tanvi/safety/verdict.py — Typed decision, turn context, and rule-tagged Verdict for ActionGate.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from tanvi.actions.call import ActionCall


class Decision(Enum):
    ALLOW = "allow"
    NEEDS_APPROVAL = "needs_approval"
    DRY_RUN = "dry_run"
    DENY = "deny"


@dataclass(frozen=True)
class TurnContext:
    user_text: str = ""
    tainted: bool = False
    external_tainted: bool = False
    has_typed: bool = False
    is_messaging_turn: bool = False
    confirmed: bool = False
    active_window_title: str = ""
    active_process: str = ""
    active_conversation: str = ""
    active_hwnd: Optional[int] = None
    active_pid: Optional[int] = None
    foreground_uncertain: bool = False


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    risk: str
    reason: str
    rule_id: str
    call: ActionCall
    dry_run_block: bool = False
