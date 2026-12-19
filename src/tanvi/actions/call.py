"""
src/tanvi/actions/call.py — Single typed representation and parser for desktop actions.
"""

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Optional

from tanvi.actions.registry import ActionSpec, GLOBAL_ACTION_REGISTRY

ACTION_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_UI_REF_RE = re.compile(r"^@?e\d+$", re.IGNORECASE)


def parse_ui_target_param(action_name: str, param: str) -> tuple[str, str, str]:
    """
    Canonical UI target parser shared across ActionGate, ActionRunner, PendingApproval, and InputMixin.
    Returns (window_name, target_control_or_ref, text_payload).
    Supports:
      - uia_type: '@e1 | a | b', 'Window | @e1 | a | b', 'Window | Edit | a | b', or 'Edit | text'
      - uia_click / click / grounded_click: '@e1', 'Window | @e1', or 'Window | Control'
    """
    act = (action_name or "").strip().lower()
    raw = (param or "").strip()
    if act == "uia_type":
        first, sep, rest = raw.partition("|")
        if not sep:
            return "", raw, ""
        f_s = first.strip()
        if _UI_REF_RE.fullmatch(f_s):
            return "", f_s, rest.strip()
        if "|" in rest:
            second, _, third = rest.partition("|")
            return f_s, second.strip(), third.strip()
        return "", f_s, rest.strip()
    head, sep, tail = raw.partition("|")
    if sep:
        return head.strip(), tail.strip(), ""
    return "", head.strip(), ""


def is_valid_action_name(name: str) -> bool:
    return bool(isinstance(name, str) and ACTION_NAME_RE.fullmatch(name))


@dataclass(frozen=True)
class ActionCall:
    name: str                    # canonical name if registered, else raw lowercased name
    param: str                   # single-string param (unchanged during migration)
    raw_name: str                # original name emitted by the model
    spec: Optional[ActionSpec]   # None means unregistered (fail closed)
    source: str                  # "native" | "tag" | "approval"
    tool_call_id: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.param, str):
            raise ValueError(f"ActionCall.param must be str, got {type(self.param).__name__}")
        if self.spec is not None and self.spec.name != self.name:
            raise ValueError(
                f"Inconsistent ActionCall: name='{self.name}' does not match spec.name='{self.spec.name}'"
            )

    def is_consistent(self, registry=GLOBAL_ACTION_REGISTRY) -> bool:
        """True iff name is well-formed and spec matches the live registry entry."""
        if not is_valid_action_name(self.name):
            return False
        registered = registry.get(self.name)
        if self.spec is None:
            return registered is None
        return self.spec.name == self.name and registered is self.spec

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
    spec = registry.get(raw_name) if is_valid_action_name(raw_name) else None
    return ActionCall(
        name=spec.name if spec else raw_name,
        param=param,
        raw_name=raw_name,
        spec=spec,
        source=source,
    )


def from_native_call(tc: dict, registry=GLOBAL_ACTION_REGISTRY) -> ActionCall:
    """Converts a native LLM function-call dict into a canonical ActionCall. Raises ValueError if malformed."""
    if not isinstance(tc, dict):
        raise ValueError(f"Malformed native tool call: expected dict, got {type(tc).__name__}")
    raw_name_val = tc.get("name")
    if not isinstance(raw_name_val, str):
        raise ValueError(f"Malformed native action name: expected str, got {type(raw_name_val).__name__}")
    raw_name = raw_name_val.strip().lower()
    if not is_valid_action_name(raw_name):
        raise ValueError(f"Malformed native action name: {raw_name!r}")
    raw_args = tc.get("args")
    if raw_args is None:
        args = {}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        raise ValueError(f"Malformed native args for '{raw_name}': expected dict, got {type(raw_args).__name__}")
    spec = registry.get(raw_name)
    if spec:
        canonical = spec.name
        for k, v in args.items():
            if v is not None and not isinstance(v, (str, int, float)) or isinstance(v, bool):
                raise ValueError(
                    f"Malformed native argument '{k}' for '{canonical}': expected str or number, got {type(v).__name__}"
                )
        if spec.param_name:
            raw_val = args.get(spec.param_name, args.get("param"))
            if raw_val is None:
                param = ""
            elif isinstance(raw_val, str):
                param = raw_val.strip()
            elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                param = str(raw_val).strip()
            else:
                raise ValueError(
                    f"Malformed native argument for '{canonical}': expected str or number, got {type(raw_val).__name__}"
                )
        else:
            param = ""
        if spec.param_required and not param.strip():
            raise ValueError(
                f"Missing required argument '{spec.param_name or 'param'}' for action '{canonical}'."
            )
    else:
        raw_val = args.get("param", next(iter(args.values()), None))
        if raw_val is None:
            param = ""
        elif isinstance(raw_val, str):
            param = raw_val.strip()
        elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            param = str(raw_val).strip()
        else:
            raise ValueError(f"Malformed native argument for '{raw_name}': unexpected type {type(raw_val).__name__}")
        canonical = raw_name
    call_id = tc.get("id") if tc.get("id") is not None else tc.get("tool_call_id")
    return ActionCall(
        name=canonical,
        param=param,
        raw_name=raw_name,
        spec=spec,
        source="native",
        tool_call_id=str(call_id) if call_id is not None else None,
    )
