"""
src/tanvi/agent/tool_calls.py — Splits native LLM tool calls into meta tools and desktop action strings.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional

from tanvi.actions.call import ActionCall, from_native_call, parse_action
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.utils.logger import get_logger

logger = get_logger("ToolCalls")


def split_task_calls(tool_calls: List[dict]):
    """Pulls start_task / task_control calls out of native calls: (other_calls, task_goal, task_commands)."""
    rest, goal, commands = [], None, []
    for tc in tool_calls or []:
        name = tc.get("name", "").strip().lower() if isinstance(tc, dict) and isinstance(tc.get("name"), str) else ""
        args = tc.get("args") if isinstance(tc, dict) and isinstance(tc.get("args"), dict) else {}
        if name == "start_task":
            g = args.get("goal")
            if isinstance(g, str) and g.strip():
                goal = g.strip()
        elif name == "task_control":
            cmd = args.get("command")
            if isinstance(cmd, str) and cmd.strip():
                detail = args.get("detail")
                commands.append((cmd.strip().lower(), detail.strip() if isinstance(detail, str) else ""))
        else:
            rest.append(tc)
    return rest, goal, commands


def split_native_tool_calls(tool_calls: List[dict], registry=GLOBAL_ACTION_REGISTRY):
    """Returns (action_calls, search_query, screen_focus, memories_to_save, memories_to_forget, speed_val)."""
    action_calls: List[ActionCall] = []
    search_query = None
    screen_focus = None
    memories_to_save = []
    memories_to_forget = []
    speed_val = None

    tool_calls, _, _ = split_task_calls(tool_calls)
    for tc in tool_calls:
        if not isinstance(tc, dict):
            logger.warning(f"Rejected malformed native tool call (expected dict, got {type(tc).__name__}).")
            continue
        raw_name = tc.get("name")
        if not isinstance(raw_name, str):
            logger.warning(f"Rejected malformed native tool call name (type={type(raw_name).__name__}).")
            continue
        name = raw_name.strip().lower()
        raw_args = tc.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}
        if name == "web_search":
            search_query = args.get("query", "")
        elif name == "capture_screen":
            screen_focus = args.get("focus", "screen")
        elif name == "save_memory":
            if args.get("fact"):
                memories_to_save.append(str(args["fact"]).strip())
        elif name == "forget_memory":
            if args.get("query"):
                memories_to_forget.append(str(args["query"]).strip())
        elif name == "set_speech_speed":
            speed_val = str(args.get("value", "")).strip()
        else:
            # Reject malformed native calls; preserve valid unknown names as spec=None so fail-closed gate blocks them
            try:
                action_calls.append(from_native_call(tc, registry))
            except ValueError as e:
                logger.warning(f"Rejected malformed native tool call for action '{name}' ({type(e).__name__}).")

    return action_calls, search_query, screen_focus, memories_to_save, memories_to_forget, speed_val


_TAG_RE = {
    name: re.compile(rf"<{name}>(.*?)</{name}>", re.IGNORECASE | re.DOTALL)
    for name in ("ACTION", "SEARCH", "SCREEN", "MEMORY", "SPEED", "TASK")
}


@dataclass
class ParsedReply:
    """Everything one LLM step asked for, from native tool calls and legacy XML tags combined."""

    actions: List[ActionCall] = field(default_factory=list)
    search_query: Optional[str] = None
    screen_focus: Optional[str] = None
    speed: Optional[str] = None
    memories_to_save: List[str] = field(default_factory=list)
    memories_to_forget: List[str] = field(default_factory=list)
    task_goal: Optional[str] = None
    task_commands: List[tuple] = field(default_factory=list)  # (command, detail)


def _first(tag: str, text: str) -> Optional[str]:
    m = _TAG_RE[tag].search(text)
    return m.group(1).strip() if m else None


def parse_reply(full_response: str, native_calls: List[dict], registry=GLOBAL_ACTION_REGISTRY) -> ParsedReply:
    """Native tool calls take precedence; XML tags in the text are used only when no native call was made."""
    calls = list(native_calls) if isinstance(native_calls, (list, tuple)) else []
    if calls:
        _, task_goal, task_commands = split_task_calls(calls)
        n_actions, n_search, n_screen, n_save, n_forget, n_speed = split_native_tool_calls(calls, registry)
        return ParsedReply(
            actions=n_actions,
            search_query=n_search,
            screen_focus=n_screen,
            speed=n_speed,
            memories_to_save=n_save,
            memories_to_forget=n_forget,
            task_goal=task_goal,
            task_commands=task_commands,
        )
    tag_actions, task_goal, task_commands = [], _first("TASK", full_response) or None, []
    for raw in _TAG_RE["ACTION"].findall(full_response):
        name, _, param = raw.partition(":")
        key = name.strip().lower()
        if key == "start_task" and param.strip():
            task_goal = task_goal or param.strip()
        elif key == "task_control":
            cmd, _, detail = param.strip().partition("|")
            if cmd.strip():
                task_commands.append((cmd.strip().lower(), detail.strip()))
        else:
            tag_actions.append(parse_action(raw, source="tag", registry=registry))
    return ParsedReply(
        task_goal=task_goal,
        task_commands=task_commands,
        actions=tag_actions,
        search_query=_first("SEARCH", full_response),
        screen_focus=_first("SCREEN", full_response),
        speed=_first("SPEED", full_response),
        memories_to_save=[m.strip() for m in _TAG_RE["MEMORY"].findall(full_response) if m.strip()],
        memories_to_forget=[],
    )
