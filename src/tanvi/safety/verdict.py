"""
src/tanvi/safety/verdict.py — Typed decision, turn context, and rule-tagged Verdict for ActionGate.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any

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
    has_typed: bool = False
    is_messaging_turn: bool = False
    confirmed: bool = False


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    risk: str
    reason: str
    rule_id: str
    call: ActionCall
    dry_run_block: bool = False

    def _to_compat_map(self) -> dict:
        return {
            "decision": self.decision,
            "risk": self.risk,
            "requires_permission": self.decision is Decision.NEEDS_APPROVAL,
            "dry_run_block": self.dry_run_block or (self.decision is Decision.DRY_RUN),
            "denied": self.decision is Decision.DENY,
            "reason": self.reason,
            "rule_id": self.rule_id,
            "action_type": self.call.name,
            "param": self.call.param,
        }

    # shortcut: temporary dict-style shim for legacy tests, removed in Phase 6
    def __getitem__(self, key: str) -> Any:
        return self._to_compat_map()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._to_compat_map().get(key, default)
