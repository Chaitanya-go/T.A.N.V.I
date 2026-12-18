"""
src/tanvi/safety/judge.py — Backwards-compatible SafetyJudge wrapper over ActionGate.

All rule definitions live in `tanvi.safety.gate.ActionGate`.
"""

from typing import Optional, Union

from tanvi.actions.call import ActionCall
from tanvi.safety.gate import (
    ActionGate,
    HIGH_RISK_UI_KEYWORDS,
    SELF_GATED_CONFIRMATION_ACTIONS,
    TAINT_SENSITIVE_ACTIONS,
)
from tanvi.safety.verdict import TurnContext, Verdict

__all__ = [
    "SafetyJudge",
    "HIGH_RISK_UI_KEYWORDS",
    "SELF_GATED_CONFIRMATION_ACTIONS",
    "TAINT_SENSITIVE_ACTIONS",
]


class SafetyJudge:
    """Thin facade forwarding to ActionGate and returning rule-tagged Verdict objects."""

    def __init__(self, dry_run: bool = False, gate: Optional[ActionGate] = None):
        self._gate = gate if gate is not None else ActionGate(dry_run=dry_run)

    @property
    def dry_run(self) -> bool:
        return self._gate.dry_run

    @dry_run.setter
    def dry_run(self, enabled: bool):
        self._gate.dry_run = bool(enabled)

    def set_dry_run(self, enabled: bool):
        self._gate.set_dry_run(enabled)

    def evaluate(
        self,
        action_payload: Union[str, ActionCall],
        user_text: str = "",
        confirmed: bool = False,
        tainted: bool = False,
        has_typed: bool = False,
        is_messaging_turn: bool = False,
    ) -> Verdict:
        ctx = TurnContext(
            user_text=user_text,
            tainted=tainted,
            has_typed=has_typed,
            is_messaging_turn=is_messaging_turn,
            confirmed=confirmed,
        )
        return self._gate.check(action_payload, ctx)
