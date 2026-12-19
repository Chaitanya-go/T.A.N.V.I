"""
src/tanvi/agent/approvals.py — Immutable PendingApproval and thread-safe single-slot ApprovalStore.
"""

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
import secrets
import threading
import time
from typing import Any, Callable, Optional, Tuple

from tanvi.actions.call import ActionCall, is_valid_action_name
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.actions.write_paths import allowed_write_destinations, plan_write_action
from tanvi.safety.policy import normalize_hotkey
from tanvi.safety.verdict import Decision, Verdict
from tanvi.utils.logger import get_logger

logger = get_logger("ApprovalStore")


def _validate_write_param_amendment(orig_call: ActionCall, new_call: ActionCall) -> None:
    """Rejects write overrides unless they preserve file/title/content in default dir or Downloads/Desktop."""
    if new_call.param == orig_call.param:
        return
    if orig_call.name not in ("write_file", "create_word_report"):
        raise ValueError("Parameter amendments are restricted to write destination resolution.")
    orig_path, orig_title, orig_content = plan_write_action(orig_call.name, orig_call.param)
    new_path, new_title, new_content = plan_write_action(new_call.name, new_call.param)
    if (os.path.basename(new_path), new_title, new_content) != (os.path.basename(orig_path), orig_title, orig_content):
        raise ValueError("Write approval amendment must preserve exact filename, title, and content.")
    if os.path.abspath(new_path) not in allowed_write_destinations(orig_call.name, orig_call.param):
        raise ValueError("Write approval destination may only resolve deterministically or reroute to Downloads/Desktop.")


def _extract_legacy_call(
    raw_action_type: Any,
    raw_param: Any,
    bound_call: Any = None,
) -> Optional[ActionCall]:
    if bound_call is not None:
        return bound_call if isinstance(bound_call, ActionCall) else None
    if not isinstance(raw_action_type, str) or not isinstance(raw_param, str):
        return None
    act_low = raw_action_type.lower()
    if not is_valid_action_name(act_low):
        return None
    spec = GLOBAL_ACTION_REGISTRY.get(act_low)
    if spec is None:
        return None
    return ActionCall(
        name=spec.name,
        param=raw_param,
        raw_name=act_low,
        spec=spec,
        source="approval",
    )


@dataclass(frozen=True)
class PendingApproval:
    call: Optional[ActionCall]
    reason: str
    rule_id: str
    user_goal: str
    remaining: Tuple[ActionCall, ...]
    tainted: bool
    created_at: float
    ttl_seconds: float
    kind: str = "action"                     # "action" | "send_message"
    expected_recipient: str = ""
    expected_draft: str = ""
    expected_hwnd: Optional[int] = None
    expected_pid: Optional[int] = None
    expected_control_name: str = ""
    expected_automation_id: str = ""
    expected_ui_ref: str = ""
    expected_snapshot_generation: Optional[int] = None
    expected_file_identity: Optional[Tuple[int, int, int, int]] = None
    expected_process_pids: Tuple[int, ...] = ()
    expected_process_names: Tuple[str, ...] = ()
    expected_process_create_times: Tuple[float, ...] = ()
    expected_window_handles: Tuple[int, ...] = ()
    # True only for the separate force-close approval issued by close_application itself (never from text)
    force_close: bool = False
    # Unsaved-changes prompt window bound to a document-closing approval (Save / Don't Save / Cancel)
    dialog_hwnd: Optional[int] = None
    active_window_title: str = ""
    active_process: str = ""
    active_conversation: str = ""
    bind_foreground: bool = False
    has_typed: bool = False
    is_messaging_turn: bool = False
    external_tainted: bool = False
    overwrite_confirmed_path: Optional[str] = None
    target: str = ""
    raw_action_type: Any = None
    raw_param: Any = None

    def expired(self, now: float) -> bool:
        return (now - self.created_at) > self.ttl_seconds

    @property
    def is_send_message(self) -> bool:
        if self.kind != "send_message":
            return False
        if not isinstance(self.raw_action_type, str) or not isinstance(self.raw_param, str):
            return False
        if self.raw_action_type.lower() not in ("whatsapp_draft", "hotkey") or self.raw_param.lower() != "enter":
            return False
        if self.call is not None:
            return (
                isinstance(self.call, ActionCall)
                and self.call.name == "hotkey"
                and normalize_hotkey(self.call.param) == "enter"
                and self.call.is_consistent(GLOBAL_ACTION_REGISTRY)
            )
        return True

    def digest(self) -> str:
        """Canonical SHA-256 digest binding complete approval and WhatsApp/overwrite metadata."""
        payload = {
            "call_fp": self.call.fingerprint() if self.call is not None else "",
            "call_name": self.call.name if self.call is not None else "",
            "call_param": self.call.param if self.call is not None else "",
            "call_id": (self.call.tool_call_id or "") if self.call is not None else "",
            "kind": self.kind,
            "rule_id": self.rule_id,
            "user_goal": self.user_goal,
            "remaining": [r.fingerprint() if isinstance(r, ActionCall) else str(r) for r in self.remaining],
            "tainted": self.tainted,
            "external_tainted": self.external_tainted,
            "created_at": round(self.created_at, 6),
            "ttl_seconds": round(self.ttl_seconds, 6),
            "expected_recipient": self.expected_recipient,
            "expected_draft": self.expected_draft,
            "expected_hwnd": self.expected_hwnd,
            "expected_pid": self.expected_pid,
            "expected_control_name": self.expected_control_name,
            "expected_automation_id": self.expected_automation_id,
            "expected_ui_ref": self.expected_ui_ref,
            "expected_snapshot_generation": self.expected_snapshot_generation,
            "expected_file_identity": list(self.expected_file_identity) if self.expected_file_identity is not None else None,
            "expected_process_pids": list(self.expected_process_pids),
            "expected_process_names": list(self.expected_process_names),
            "expected_process_create_times": list(self.expected_process_create_times),
            "expected_window_handles": list(self.expected_window_handles),
            "force_close": self.force_close,
            "dialog_hwnd": self.dialog_hwnd,
            "active_window_title": self.active_window_title,
            "active_process": self.active_process,
            "active_conversation": self.active_conversation,
            "bind_foreground": self.bind_foreground,
            "has_typed": self.has_typed,
            "is_messaging_turn": self.is_messaging_turn,
            "overwrite_confirmed_path": os.path.abspath(self.overwrite_confirmed_path) if self.overwrite_confirmed_path else "",
            "target": self.target,
            "raw_action_type": str(self.raw_action_type),
            "raw_param": str(self.raw_param),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def amend_destination(self, folder: str) -> "PendingApproval":
        """Re-routes a write action strictly to Downloads or Desktop, keeping basename, title, and content."""
        if self.call is None or self.call.name not in ("write_file", "create_word_report"):
            raise ValueError("Destination amendment is restricted to write_file and create_word_report.")
        if folder not in ("Downloads", "Desktop"):
            raise ValueError(f"Unsupported reroute folder: {folder!r}")
        orig_path, title, content = plan_write_action(self.call.name, self.call.param)
        b_name = os.path.basename(orig_path)
        if not b_name or b_name in (".", ".."):
            raise ValueError("Invalid filename for rerouted destination.")
        new_path = os.path.abspath(os.path.join(os.path.expanduser(f"~/{folder}"), b_name))
        new_param = (
            f"{new_path} | {title} | {content}"
            if self.call.name == "create_word_report"
            else f"{new_path} | {content}"
        )
        keep_overwrite = (
            os.path.abspath(self.overwrite_confirmed_path)
            if (self.overwrite_confirmed_path and os.path.abspath(self.overwrite_confirmed_path) == new_path)
            else None
        )
        new_call = replace(self.call, param=new_param)
        return replace(
            self,
            call=new_call,
            target=new_path,
            overwrite_confirmed_path=keep_overwrite,
            expected_file_identity=self.expected_file_identity if keep_overwrite else None,
            raw_action_type=new_call.name,
            raw_param=new_param,
        )

    @classmethod
    def from_verdict(
        cls,
        verdict: Verdict,
        *,
        call: Optional[ActionCall] = None,
        reason: Optional[str] = None,
        target: Optional[str] = None,
        user_goal: str = "",
        remaining: Tuple[ActionCall, ...] = (),
        tainted: bool = False,
        external_tainted: bool = False,
        has_typed: bool = False,
        is_messaging_turn: bool = False,
        expected_recipient: str = "",
        expected_draft: str = "",
        expected_hwnd: Optional[int] = None,
        expected_pid: Optional[int] = None,
        expected_control_name: str = "",
        expected_automation_id: str = "",
        expected_ui_ref: str = "",
        expected_snapshot_generation: Optional[int] = None,
        expected_file_identity: Optional[Tuple[int, int, int, int]] = None,
        expected_process_pids: Tuple[int, ...] = (),
        expected_process_names: Tuple[str, ...] = (),
        expected_process_create_times: Tuple[float, ...] = (),
        active_window_title: str = "",
        active_process: str = "",
        active_conversation: str = "",
        bind_foreground: bool = False,
        overwrite_confirmed_path: Optional[str] = None,
        ttl_seconds: float = 45.0,
        created_at: Optional[float] = None,
    ) -> "PendingApproval":
        if not isinstance(verdict, Verdict) or verdict.decision is not Decision.NEEDS_APPROVAL:
            raise ValueError(
                f"Cannot construct PendingApproval from non-NEEDS_APPROVAL verdict: {getattr(verdict, 'decision', verdict)!r}"
            )
        if not isinstance(verdict.call, ActionCall) or verdict.call.spec is None or not verdict.call.is_consistent(GLOBAL_ACTION_REGISTRY):
            raise ValueError("Cannot construct PendingApproval from invalid or unregistered ActionCall.")
        if call is not None:
            if (
                not isinstance(call, ActionCall)
                or call.spec is None
                or not call.is_consistent(GLOBAL_ACTION_REGISTRY)
                or call.name != verdict.call.name
                or call.tool_call_id != verdict.call.tool_call_id
            ):
                raise ValueError("Approved ActionCall override must preserve verdict action identity and tool_call_id.")
            _validate_write_param_amendment(verdict.call, call)
        resolved_call = call if call is not None else verdict.call
        is_send = verdict.rule_id == "messaging.enter_after_type"
        if is_send and (resolved_call.name != "hotkey" or normalize_hotkey(resolved_call.param) != "enter"):
            raise ValueError("messaging.enter_after_type verdict must bind to hotkey: enter.")
        return cls(
            call=resolved_call,
            reason=reason if reason is not None else verdict.reason,
            rule_id=verdict.rule_id,
            user_goal=user_goal,
            remaining=tuple(remaining),
            tainted=bool(tainted),
            external_tainted=bool(external_tainted),
            created_at=time.monotonic() if created_at is None else float(created_at),
            ttl_seconds=float(ttl_seconds),
            kind="send_message" if is_send else "action",
            expected_hwnd=expected_hwnd,
            expected_pid=expected_pid,
            expected_recipient=expected_recipient,
            expected_draft=expected_draft,
            expected_control_name=expected_control_name,
            expected_automation_id=expected_automation_id,
            expected_ui_ref=expected_ui_ref,
            expected_snapshot_generation=expected_snapshot_generation,
            expected_file_identity=tuple(expected_file_identity) if expected_file_identity is not None else None,
            expected_process_pids=tuple(expected_process_pids or ()),
            expected_process_names=tuple(expected_process_names or ()),
            expected_process_create_times=tuple(expected_process_create_times or ()),
            active_window_title=active_window_title,
            active_process=active_process,
            active_conversation=active_conversation,
            bind_foreground=bool(bind_foreground),
            has_typed=bool(has_typed),
            is_messaging_turn=bool(is_messaging_turn),
            overwrite_confirmed_path=os.path.abspath(overwrite_confirmed_path) if overwrite_confirmed_path else None,
            target="send_message" if is_send else (target if target is not None else (resolved_call.param or resolved_call.name)),
            raw_action_type="hotkey" if is_send else resolved_call.name,
            raw_param="enter" if is_send else resolved_call.param,
        )

    @classmethod
    def from_handler_result(
        cls,
        result: dict,
        call: ActionCall,
        *,
        user_goal: str = "",
        remaining: Tuple[ActionCall, ...] = (),
        tainted: bool = False,
        external_tainted: bool = False,
        has_typed: bool = False,
        is_messaging_turn: bool = False,
        expected_hwnd: Optional[int] = None,
        expected_pid: Optional[int] = None,
        expected_control_name: str = "",
        expected_automation_id: str = "",
        expected_ui_ref: str = "",
        expected_snapshot_generation: Optional[int] = None,
        expected_file_identity: Optional[Tuple[int, int, int, int]] = None,
        expected_process_pids: Tuple[int, ...] = (),
        expected_process_names: Tuple[str, ...] = (),
        expected_process_create_times: Tuple[float, ...] = (),
        active_window_title: str = "",
        active_process: str = "",
        active_conversation: str = "",
        bind_foreground: bool = False,
        ttl_seconds: float = 45.0,
        created_at: Optional[float] = None,
    ) -> "PendingApproval":
        is_send = (
            result.get("target") == "send_message"
            and isinstance(result.get("action_type"), str)
            and result["action_type"].lower() in ("whatsapp_draft", "hotkey")
            and isinstance(result.get("param"), str)
            and result["param"].lower() == "enter"
        )
        raw_type = result.get("action_type") if "action_type" in result else call.name
        raw_param = result.get("param") if "param" in result else call.param
        bound = result.get("call")
        if bound is None and not is_send:
            res_type = result.get("action_type")
            if not (isinstance(res_type, str) and res_type.lower() != call.name):
                if isinstance(raw_param, str):
                    bound = replace(call, param=raw_param)
                else:
                    bound = call
        overwrite_raw = result.get("overwrite_confirmed_path") or result.get("allow_overwrite_path")
        force_close = bool(
            result.get("needs_force_close") is True
            and call.name == "close_app"
            and bound is not None
            and bound.name == "close_app"
        )
        keeps_windows = force_close or (
            call.name == "close_app" and result.get("rule_id") in ("close_app.documents", "close_app.unsaved_changes")
        )
        win_handles = tuple(
            int(h) for h in (result.get("expected_window_handles") or ())
            if isinstance(h, int) and not isinstance(h, bool)
        ) if keeps_windows else ()
        raw_dialog = result.get("dialog_hwnd")
        dialog_hwnd = (
            int(raw_dialog)
            if result.get("rule_id") == "close_app.unsaved_changes" and isinstance(raw_dialog, int) and not isinstance(raw_dialog, bool)
            else None
        )
        return cls(
            call=bound,
            reason=str(result.get("message") or "I need your permission before proceeding."),
            rule_id=str(result.get("rule_id") or f"handler:{call.name}"),
            user_goal=user_goal,
            remaining=tuple(remaining),
            tainted=bool(tainted),
            external_tainted=bool(external_tainted),
            created_at=time.monotonic() if created_at is None else float(created_at),
            ttl_seconds=float(ttl_seconds),
            kind="send_message" if is_send else "action",
            expected_recipient=str(result.get("expected_recipient") or ""),
            expected_draft=str(result.get("expected_draft") or ""),
            expected_hwnd=result.get("expected_hwnd") if result.get("expected_hwnd") is not None else expected_hwnd,
            expected_pid=result.get("expected_pid") if result.get("expected_pid") is not None else expected_pid,
            expected_control_name=str(result.get("expected_control_name") or expected_control_name or ""),
            expected_automation_id=str(result.get("expected_automation_id") or expected_automation_id or ""),
            expected_ui_ref=str(result.get("expected_ui_ref") or expected_ui_ref or ""),
            expected_snapshot_generation=result.get("expected_snapshot_generation") if result.get("expected_snapshot_generation") is not None else expected_snapshot_generation,
            expected_file_identity=tuple(result["expected_file_identity"]) if result.get("expected_file_identity") is not None else (tuple(expected_file_identity) if expected_file_identity is not None else None),
            expected_process_pids=tuple(result.get("expected_process_pids") or expected_process_pids or ()),
            expected_process_names=tuple(result.get("expected_process_names") or expected_process_names or ()),
            expected_process_create_times=tuple(result.get("expected_process_create_times") or expected_process_create_times or ()),
            expected_window_handles=win_handles,
            force_close=force_close,
            dialog_hwnd=dialog_hwnd,
            active_window_title=str(result.get("active_window_title") or active_window_title or ""),
            active_process=str(result.get("active_process") or active_process or ""),
            active_conversation=str(result.get("active_conversation") or active_conversation or ""),
            bind_foreground=bool(result.get("bind_foreground", bind_foreground)),
            has_typed=bool(has_typed),
            is_messaging_turn=bool(is_messaging_turn),
            overwrite_confirmed_path=os.path.abspath(overwrite_raw) if overwrite_raw else None,
            target=str(result.get("target") or (bound.param if bound else "")),
            raw_action_type=raw_type,
            raw_param=raw_param,
        )

    @classmethod
    def from_dict(
        cls,
        perm_dict: dict,
        *,
        user_goal: str = "",
        remaining: Tuple[ActionCall, ...] = (),
        tainted: bool = False,
        external_tainted: bool = False,
        has_typed: bool = False,
        is_messaging_turn: bool = False,
        expected_hwnd: Optional[int] = None,
        expected_pid: Optional[int] = None,
        expected_control_name: str = "",
        expected_automation_id: str = "",
        expected_ui_ref: str = "",
        expected_snapshot_generation: Optional[int] = None,
        expected_file_identity: Optional[Tuple[int, int, int, int]] = None,
        expected_process_pids: Tuple[int, ...] = (),
        expected_process_names: Tuple[str, ...] = (),
        expected_process_create_times: Tuple[float, ...] = (),
        active_window_title: str = "",
        active_process: str = "",
        active_conversation: str = "",
        bind_foreground: bool = False,
        ttl_seconds: float = 45.0,
        now: Optional[float] = None,
    ) -> "PendingApproval":
        raw_act = perm_dict.get("action_type")
        raw_param = perm_dict.get("param", "")
        has_explicit_call = "call" in perm_dict and perm_dict["call"] is not None
        bound_call = perm_dict.get("call") if has_explicit_call else None

        is_send = (
            perm_dict.get("target") == "send_message"
            and isinstance(raw_act, str)
            and raw_act.lower() in ("whatsapp_draft", "hotkey")
            and isinstance(raw_param, str)
            and raw_param.lower() == "enter"
            and (
                not has_explicit_call
                or (
                    isinstance(bound_call, ActionCall)
                    and bound_call.name == "hotkey"
                    and normalize_hotkey(bound_call.param) == "enter"
                    and bound_call.is_consistent(GLOBAL_ACTION_REGISTRY)
                )
            )
        )
        extracted_call = bound_call if (has_explicit_call or is_send) else _extract_legacy_call(raw_act, raw_param)
        created = perm_dict.get("created_at")
        if created is None:
            created = time.monotonic() if now is None else float(now)

        act_label = raw_act.lower() if isinstance(raw_act, str) else "unknown"
        return cls(
            call=extracted_call,
            reason=str(perm_dict.get("message") or perm_dict.get("reason") or "I need your permission before proceeding."),
            rule_id=str(perm_dict.get("rule_id") or f"handler:{act_label}"),
            user_goal=user_goal,
            remaining=tuple(remaining),
            tainted=bool(tainted),
            external_tainted=bool(external_tainted),
            created_at=float(created),
            ttl_seconds=float(ttl_seconds),
            kind="send_message" if is_send else "action",
            expected_recipient=str(perm_dict.get("expected_recipient") or ""),
            expected_draft=str(perm_dict.get("expected_draft") or ""),
            expected_hwnd=perm_dict.get("expected_hwnd") if perm_dict.get("expected_hwnd") is not None else expected_hwnd,
            expected_pid=perm_dict.get("expected_pid") if perm_dict.get("expected_pid") is not None else expected_pid,
            expected_control_name=str(perm_dict.get("expected_control_name") or expected_control_name or ""),
            expected_automation_id=str(perm_dict.get("expected_automation_id") or expected_automation_id or ""),
            expected_ui_ref=str(perm_dict.get("expected_ui_ref") or expected_ui_ref or ""),
            expected_snapshot_generation=perm_dict.get("expected_snapshot_generation") if perm_dict.get("expected_snapshot_generation") is not None else expected_snapshot_generation,
            expected_file_identity=tuple(perm_dict["expected_file_identity"]) if perm_dict.get("expected_file_identity") is not None else (tuple(expected_file_identity) if expected_file_identity is not None else None),
            expected_process_pids=tuple(perm_dict.get("expected_process_pids") or expected_process_pids or ()),
            expected_process_names=tuple(perm_dict.get("expected_process_names") or expected_process_names or ()),
            expected_process_create_times=tuple(perm_dict.get("expected_process_create_times") or expected_process_create_times or ()),
            active_window_title=str(perm_dict.get("active_window_title") or active_window_title or ""),
            active_process=str(perm_dict.get("active_process") or active_process or ""),
            active_conversation=str(perm_dict.get("active_conversation") or active_conversation or ""),
            bind_foreground=bool(perm_dict.get("bind_foreground", bind_foreground)),
            has_typed=bool(has_typed),
            is_messaging_turn=bool(is_messaging_turn),
            overwrite_confirmed_path=(
                os.path.abspath(perm_dict.get("overwrite_confirmed_path") or perm_dict.get("allow_overwrite_path"))
                if (perm_dict.get("overwrite_confirmed_path") or perm_dict.get("allow_overwrite_path"))
                else None
            ),
            target=str(perm_dict.get("target") or ""),
            raw_action_type=raw_act,
            raw_param=raw_param,
        )

    # shortcut: temporary dict-style compatibility view for tests until Phase 6
    def to_compat_dict(self) -> dict:
        act = self.raw_action_type if self.raw_action_type is not None else (self.call.name if self.call else "")
        param = self.raw_param if self.raw_param is not None else (self.call.param if self.call else "")
        return {
            "action_type": act,
            "param": param,
            "target": self.target or (self.call.param if self.call else ""),
            "call": self.call,
            "reason": self.reason,
            "rule_id": self.rule_id,
            "message": self.reason,
            "created_at": self.created_at,
            "expected_recipient": self.expected_recipient,
            "expected_draft": self.expected_draft,
            "expected_hwnd": self.expected_hwnd,
            "expected_control_name": self.expected_control_name,
            "overwrite_confirmed_path": self.overwrite_confirmed_path,
            "kind": self.kind,
            "requires_permission": True,
        }


@dataclass(frozen=True)
class ExecutionAuthorization:
    """Single-use token issued by ApprovalStore after affirmative user confirmation."""
    token: str
    generation: int
    call_fingerprint: str
    expires_at: float
    rule_id: str
    approval_digest: str = ""
    _store: Optional[Any] = field(default=None, repr=False, compare=False)


class ApprovalStore:
    """Thread-safe single-slot holder for PendingApproval with monotonic invalidation generation."""

    def __init__(self):
        self._lock = threading.Lock()
        self._current: Optional[PendingApproval] = None
        self._generation: int = 0
        self._active_auth: Optional[ExecutionAuthorization] = None
        self._slot_generation: int = 0
        self._slot_digest: Optional[str] = None
        self._slot_taken: bool = False
        self._slot_authorized: bool = False

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def is_valid_generation(self, expected_generation: int) -> bool:
        with self._lock:
            return self._generation == expected_generation

    def set(self, approval: PendingApproval, *, expected_generation: Optional[int] = None) -> bool:
        if not isinstance(approval, PendingApproval):
            raise TypeError(f"Expected PendingApproval, got {type(approval).__name__}")
        digest = approval.digest()
        with self._lock:
            if expected_generation is not None and self._generation != expected_generation:
                return False
            self._generation += 1
            self._current = approval
            self._active_auth = None
            self._slot_generation = self._generation
            self._slot_digest = digest
            self._slot_taken = False
            self._slot_authorized = False
            return True

    def authorize(
        self,
        approval: PendingApproval,
        call: ActionCall,
        *,
        confirmed: bool = False,
        expected_generation: Optional[int] = None,
        source_approval: Optional[PendingApproval] = None,
        now: Optional[float] = None,
    ) -> Optional[ExecutionAuthorization]:
        """Issues a non-reissuable single-use ExecutionAuthorization requiring explicit confirmed=True."""
        if confirmed is not True:
            return None
        if not isinstance(approval, PendingApproval) or not isinstance(call, ActionCall):
            return None
        if not call.is_consistent(GLOBAL_ACTION_REGISTRY) or call.spec is None:
            return None
        if approval.call is not None:
            if (
                not isinstance(approval.call, ActionCall)
                or approval.call.fingerprint() != call.fingerprint()
                or approval.call.name != call.name
                or approval.call.tool_call_id != call.tool_call_id
            ):
                return None
        elif not (approval.is_send_message and call.name == "hotkey" and normalize_hotkey(call.param) == "enter"):
            return None

        target_digest = approval.digest()
        with self._lock:
            if not self._slot_taken or self._slot_authorized or self._slot_digest is None:
                return None
            if self._generation != self._slot_generation:
                return None
            if expected_generation is not None and self._generation != expected_generation:
                return None
            if source_approval is not None:
                if not isinstance(source_approval, PendingApproval) or source_approval.digest() != self._slot_digest:
                    return None
                allowed_amendments = []
                for fld in ("Downloads", "Desktop"):
                    try:
                        allowed_amendments.append(source_approval.amend_destination(fld).digest())
                    except ValueError:
                        pass
                if target_digest not in allowed_amendments:
                    return None
            elif target_digest != self._slot_digest:
                return None

            cur_now = time.monotonic() if now is None else float(now)
            if approval.expired(cur_now):
                return None
            self._slot_authorized = True
            auth = ExecutionAuthorization(
                token=secrets.token_hex(16),
                generation=self._generation,
                call_fingerprint=call.fingerprint(),
                expires_at=approval.created_at + approval.ttl_seconds,
                rule_id=approval.rule_id,
                approval_digest=target_digest,
                _store=self,
            )
            self._active_auth = auth
            return auth

    def consume_authorization(
        self,
        auth: Optional[ExecutionAuthorization],
        approval: PendingApproval,
        call: ActionCall,
        *,
        now: Optional[float] = None,
    ) -> Tuple[bool, str, str]:
        """Atomically verifies and consumes a single-use ExecutionAuthorization before dispatch."""
        if not isinstance(auth, ExecutionAuthorization):
            return False, "fail_closed.missing_authorization", "Missing affirmative execution authorization."
        if not isinstance(call, ActionCall) or not isinstance(approval, PendingApproval):
            return False, "fail_closed.approval_mismatch", "Invalid approval or action call."

        approval_digest = approval.digest()
        with self._lock:
            active = self._active_auth
            if active is None:
                return False, "fail_closed.authorization_replay", "That approval was already consumed or cleared."
            if (
                auth.token != active.token
                or auth.generation != active.generation
                or auth.call_fingerprint != active.call_fingerprint
                or auth.approval_digest != active.approval_digest
                or auth.expires_at != active.expires_at
                or auth.rule_id != active.rule_id
                or auth._store is not self
            ):
                return False, "fail_closed.authorization_tampered", "Execution authorization does not match issued record."
            if auth.generation != self._generation or active.generation != self._generation:
                self._active_auth = None
                self._slot_digest = None
                return False, "fail_closed.stale_generation", "Approval was invalidated before execution."
            if auth.call_fingerprint != call.fingerprint() or auth.approval_digest != approval_digest:
                return False, "fail_closed.approval_mismatch", "Execution authorization does not match this action or approval metadata."
            cur_now = time.monotonic() if now is None else float(now)
            if approval.expired(cur_now) or cur_now > auth.expires_at:
                self._active_auth = None
                self._slot_digest = None
                return False, "approval.expired", "That approval expired before execution, so I cancelled it."
            self._active_auth = None
            self._slot_digest = None
            return True, "allow.authorized", ""

    def peek(self) -> Optional[PendingApproval]:
        with self._lock:
            return self._current

    def take(self) -> Optional[PendingApproval]:
        """Atomically reads and clears the active approval so it cannot execute twice."""
        with self._lock:
            current = self._current
            self._current = None
            if current is not None:
                self._slot_taken = True
            return current

    def take_with_generation(self) -> Tuple[Optional[PendingApproval], int]:
        """Atomically takes the active approval and returns the current invalidation generation."""
        with self._lock:
            current = self._current
            self._current = None
            if current is not None:
                self._slot_taken = True
            return current, self._generation

    def update(self, fn: Callable[[Optional[PendingApproval]], Optional[PendingApproval]]) -> Optional[PendingApproval]:
        with self._lock:
            new_cur = fn(self._current)
            self._current = new_cur
            self._active_auth = None
            self._slot_authorized = False
            self._slot_taken = False
            self._slot_generation = self._generation
            self._slot_digest = new_cur.digest() if new_cur is not None else None
            return self._current

    def clear(self, reason: str = "", *, expected_generation: Optional[int] = None) -> bool:
        with self._lock:
            if expected_generation is not None and self._generation != expected_generation:
                return False
            had = self._current is not None or self._active_auth is not None
            self._current = None
            self._active_auth = None
            self._slot_digest = None
            self._slot_taken = False
            self._slot_authorized = False
            self._generation += 1
        if had and reason:
            logger.info(f"🛡️ Cleared pending approval: reason={reason}")
        return True
