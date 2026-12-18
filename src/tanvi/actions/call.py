"""
src/tanvi/actions/call.py — Single typed representation and parser for desktop actions.
"""

from dataclasses import dataclass
import hashlib
import json
from typing import Optional

from tanvi.actions.registry import ActionSpec, GLOBAL_ACTION_REGISTRY


@dataclass(frozen=True)
class ActionCall:
    name: str                    # canonical name if registered, else raw lowercased name
    param: str                   # single-string param (unchanged during migration)
    raw_name: str                # original name emitted by the model
    spec: Optional[ActionSpec]   # None means unregistered (fail closed)
    source: str                  # "native" | "tag" | "approval"
    tool_call_id: Optional[str] = None

    def fingerprint(self) -> str:
        payload = json.dumps([self.name, self.param], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def as_legacy_string(self) -> str:
        return f"{self.name}: {self.param}" if self.param else self.name


def parse_action(text: str, source: str = "tag", registry=GLOBAL_ACTION_REGISTRY) -> ActionCall:
    """Parses a legacy 'name: param' string into a canonical ActionCall."""
    raw = (text or "").strip()
    if ":" in raw:
        raw_head, param = [part.strip() for part in raw.split(":", 1)]
    else:
        raw_head, param = raw, ""
    raw_name = raw_head.lower()
    spec = registry.get(raw_name)
    return ActionCall(
        name=spec.name if spec else raw_name,
        param=param,
        raw_name=raw_name,
        spec=spec,
        source=source,
    )


def from_native_call(tc: dict, registry=GLOBAL_ACTION_REGISTRY) -> ActionCall:
    """Converts a native LLM function-call dict into a canonical ActionCall."""
    raw_name = str(tc.get("name") or "").strip().lower()
    args = tc.get("args") or {}
    spec = registry.get(raw_name)
    if spec:
        param = str(args.get(spec.param_name, args.get("param", "")) or "").strip() if spec.param_name else ""
        canonical = spec.name
    else:
        param = str(args.get("param", next(iter(args.values()), "")) or "").strip()
        canonical = raw_name
    call_id = tc.get("id") or tc.get("tool_call_id")
    return ActionCall(
        name=canonical,
        param=param,
        raw_name=raw_name,
        spec=spec,
        source="native",
        tool_call_id=str(call_id) if call_id is not None else None,
    )
