"""
src/tanvi/actions/registry.py — Single Source of Truth for T.A.N.V.I. Actions.
Replaces duplicated alias tables across DesktopController, SafetyJudge, and Orchestrator.
Provides:
  - @action decorator carrying name, aliases, risk ("low" | "medium" | "high"),
    read_only flag, requires_confirmation flag, and parameter schema.
  - ActionRegistry lookup by canonical name or alias.
  - JSON-schema tool export for Gemini and Ollama native function calling.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class ActionSpec:
    name: str
    handler_name: str
    risk: str = "high"  # fail-closed default
    read_only: bool = False
    requires_confirmation: bool = False
    taint_sensitive: bool = False
    self_gated: bool = False
    types_text: bool = False
    confirm_verbs: Tuple[str, ...] = ()
    destructive: bool = False
    open_world: bool = False
    aliases: List[str] = field(default_factory=list)
    description: str = ""
    param_name: str = "param"
    param_description: str = "Action parameter string"
    param_required: bool = True


class ActionRegistry:
    """Central registry mapping canonical action names and aliases to ActionSpec."""

    def __init__(self):
        self._specs: Dict[str, ActionSpec] = {}
        self._alias_map: Dict[str, str] = {}

    def register(self, spec: ActionSpec):
        key = spec.name.strip().lower()
        self._specs[key] = spec
        self._alias_map[key] = key
        for alias in spec.aliases:
            self._alias_map[alias.strip().lower()] = key

    def get(self, name_or_alias: str) -> Optional[ActionSpec]:
        key = (name_or_alias or "").strip().lower()
        canonical = self._alias_map.get(key)
        if canonical is None:
            return None
        return self._specs.get(canonical)

    def resolve_canonical(self, name_or_alias: str) -> str:
        spec = self.get(name_or_alias)
        return spec.name if spec else (name_or_alias or "").strip().lower()

    def all_specs(self) -> List[ActionSpec]:
        return list(self._specs.values())

    def all_names_and_aliases(self) -> List[str]:
        return list(self._alias_map.keys())

    def to_tool_declarations(self) -> List[Dict[str, Any]]:
        """
        Exports canonical desktop tools in provider-neutral JSON schema format
        compatible with Google GenAI FunctionDeclaration and Ollama tool schemas.
        """
        tools = []
        for spec in self._specs.values():
            props: Dict[str, Any] = {}
            required: List[str] = []
            if spec.param_name:
                props[spec.param_name] = {
                    "type": "string",
                    "description": spec.param_description,
                }
                if spec.param_required:
                    required.append(spec.param_name)
            tools.append({
                "name": spec.name,
                "description": spec.description or f"Execute {spec.name}.",
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                },
            })
        return tools


GLOBAL_ACTION_REGISTRY = ActionRegistry()


def action(
    name: str,
    *,
    aliases: Optional[List[str]] = None,
    risk: str = "medium",
    read_only: bool = False,
    requires_confirmation: bool = False,
    taint_sensitive: bool = False,
    self_gated: bool = False,
    types_text: bool = False,
    confirm_verbs: Optional[Iterable[str]] = None,
    destructive: bool = False,
    open_world: bool = False,
    description: str = "",
    param_name: str = "param",
    param_description: str = "Action parameter string",
    param_required: bool = True,
) -> Callable:
    """Decorator tagging a DesktopController / domain method with registry metadata."""
    def decorator(func: Callable) -> Callable:
        spec = ActionSpec(
            name=name.strip().lower(),
            handler_name=func.__name__,
            risk=risk,
            read_only=read_only,
            requires_confirmation=requires_confirmation,
            taint_sensitive=bool(taint_sensitive),
            self_gated=bool(self_gated),
            types_text=bool(types_text),
            confirm_verbs=tuple(v.strip().lower() for v in (confirm_verbs or ()) if v and v.strip()),
            destructive=bool(destructive),
            open_world=bool(open_world),
            aliases=[a.strip().lower() for a in (aliases or [])],
            description=description,
            param_name=param_name,
            param_description=param_description,
            param_required=param_required,
        )
        GLOBAL_ACTION_REGISTRY.register(spec)
        setattr(func, "_action_spec", spec)
        return func
    return decorator
