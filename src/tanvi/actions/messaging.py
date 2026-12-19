"""
src/tanvi/actions/messaging.py — Safe WhatsApp & Gmail Compose Automation.
Hardened against:
  - Delimiter bugs (`|` prioritized cleanly over `:`)
  - Blind pixel `(1000, 780)` clicking when UIA fails
  - Unverified recipient mismatch in WhatsApp search
  - Sending into the wrong foreground window after permission delay
"""

import re
import subprocess
import unicodedata
import time
from typing import Any, Callable, Optional
import urllib.parse
import webbrowser

from tanvi.actions.registry import action
from tanvi.actions.common import VK_BACK, VK_DOWN, VK_RETURN, logger
from tanvi.safety.policy import resolve_foreground_identity


_UNKNOWN_RECIPIENTS = {"unknown", "unknown recipient", "recipient", ""}


def _clean_display_name(name: str) -> str:
    """
    Normalizes a WhatsApp chat/contact name for comparison and display: NFKC form, invisible
    formatting characters removed (direction marks such as U+200E/U+202A, zero-width spaces),
    the "~" WhatsApp shows for unsaved numbers dropped, and a trailing self-chat "(You)" removed.
    """
    text = unicodedata.normalize("NFKC", name or "")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = " ".join(text.split())
    text = text.lstrip("~").strip()
    text = re.sub(r"\s*\(you\)\s*$", "", text, flags=re.IGNORECASE)
    return text.strip()


def _tokenize_name(name: str) -> list:
    """Splits a Unicode name into comparable words, ignoring invisible marks and symbol-only bits (~, emoji)."""
    cleaned = _clean_display_name(name).casefold()
    tokens = re.split(r"[\s,.;:!?()\[\]{}<>/\\|\"'`—–-]+", cleaned)
    tokens = [t.lstrip("@") for t in tokens]
    return [t for t in tokens if t and any(ch.isalnum() for ch in t)]


RECIPIENT_CONFIRM_RULE = "whatsapp.confirm_recipient"
_ACTIVE_CHAT_TTL_SECONDS = 600.0
_CURRENT_CHAT_WORDS = {
    "him", "her", "them", "this person", "chat", "current", "active", "it", "", "you",
    "this chat", "current chat", "same person", "same chat", "the same person",
}
_SPOKEN_AT_RE = re.compile(r"\b(?:at\s+the\s+rate(?:\s+of)?|at\s+sign|at\s+symbol)\b", re.IGNORECASE)


def _spoken_to_handle(text: str) -> str:
    """
    Turns a spoken username into its written form, ONLY in username contexts (an '@'/'_' is present,
    or 'underscore' / 'at the rate' / 'at sign' is spoken, or a leading 'at' precedes a digit-suffixed
    name): 'at Chaitanya underscore Joshi 31' -> '@Chaitanya_Joshi31'. Ordinary names are returned as-is.
    """
    t = unicodedata.normalize("NFKC", text or "")
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf").strip()
    low = t.lower()
    username_ctx = (
        "_" in t
        or t.startswith("@")
        or re.search(r"\bunderscore\b", low) is not None
        or _SPOKEN_AT_RE.search(low) is not None
        or re.match(r"^at\s+\S.*\d\s*$", low) is not None
    )
    if not username_ctx:
        return t
    t = _SPOKEN_AT_RE.sub("@", t)
    t = re.sub(r"^\s*at\s+", "@", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*\bunderscore\b\s*", "_", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*\bdot\b\s*", ".", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", "", t)


def _handle_key(name: str) -> str:
    """Comparison key for a username/handle: normalized, case-folded, without a leading '@'."""
    return _clean_display_name(_spoken_to_handle(name)).casefold().lstrip("@")


def _looks_like_handle(name: str) -> bool:
    t = _clean_display_name(_spoken_to_handle(name))
    if not t or any(ch.isspace() for ch in t):
        return False
    return t.startswith("@") or "_" in t or (any(c.isdigit() for c in t) and any(c.isalpha() for c in t))


def _name_parts(name: str) -> set:
    """Word parts used only for clarification (handles split on '_', '.', and letter/digit boundaries)."""
    parts = set()
    for tok in _tokenize_name(_spoken_to_handle(name)):
        for piece in re.split(r"[_.]+", tok):
            parts.update(p for p in re.findall(r"[^\W\d_]+|\d+", piece) if p)
    return parts


def _partial_name_match(spoken: str, detected: str) -> bool:
    """
    True when one name's words are all contained (as whole words) in the other, e.g. 'Chaitanya'
    vs 'Chaitanya Joshi'. Used only to ASK the user to confirm, never to draft or send by itself.
    """
    s_tokens = _tokenize_name(_spoken_to_handle(spoken))
    d_tokens = _tokenize_name(_spoken_to_handle(detected))
    if not s_tokens or not d_tokens:
        return False
    if " ".join(d_tokens) in _UNKNOWN_RECIPIENTS or " ".join(s_tokens) in _UNKNOWN_RECIPIENTS:
        return False
    s_set, d_set = _name_parts(spoken), _name_parts(detected)
    if not s_set or not d_set or not any(len(t) >= 2 and not t.isdigit() for t in s_set):
        return False
    return s_set <= d_set or d_set <= s_set


def _recipients_match(expected: str, detected: str) -> bool:
    """
    Exact Unicode-aware normalized recipient matching (rejects partial, subset, and ambiguous matches).
    Usernames compare as whole handles: case-insensitive, optional leading '@', digits and '_'/'.' kept.
    """
    if _looks_like_handle(expected) or _looks_like_handle(detected):
        he, hd = _handle_key(expected), _handle_key(detected)
        if he and hd and he == hd and he not in _UNKNOWN_RECIPIENTS:
            return True
        if _looks_like_handle(expected) and _looks_like_handle(detected):
            return False
    exp_tokens = _tokenize_name(_spoken_to_handle(expected))
    det_tokens = _tokenize_name(_spoken_to_handle(detected))
    exp_clean = " ".join(exp_tokens)
    det_clean = " ".join(det_tokens)
    if not exp_tokens or not det_tokens:
        return False
    if exp_clean in _UNKNOWN_RECIPIENTS or det_clean in _UNKNOWN_RECIPIENTS:
        return False
    return exp_clean == det_clean


def _normalize_draft(text: str) -> str:
    """Preserves case-sensitive draft content while normalizing whitespace boundaries."""
    return " ".join((text or "").split())


def _is_verified_focus(el) -> bool:
    """Validates Python bools and native Windows COM BOOL/VARIANT_BOOL integers (1/-1), rejecting 0/False/None/mocks."""
    val = getattr(el, "CurrentHasKeyboardFocus", None)
    return (isinstance(val, bool) and val) or (type(val) is int and val != 0)


class MessagingMixin:
    def _inspect_whatsapp_chat_box(self):
        """Returns (focused_edit_dict_or_None, detected_recipient_str, element_or_None) via UIA."""
        if not self.uia or not self.uia.is_available():
            return None, "", None
        wa_hwnd = self.uia.find_window_handle("WhatsApp")
        if not wa_hwnd:
            return None, "", None
        msg_ctrl = self.uia.find_first_control(
            wa_hwnd,
            control_type_id=50004,
            exclude_names=["Search or start a new chat", ""],
        )
        if not msg_ctrl:
            return None, "", None
        cname = msg_ctrl.get("name", "") if isinstance(msg_ctrl, dict) else ""
        center = msg_ctrl.get("center", (0, 0)) if isinstance(msg_ctrl, dict) else None
        if not (isinstance(center, (tuple, list)) and len(center) == 2):
            return None, "", None
        cx, cy = int(center[0]), int(center[1])
        min_x, min_y = 300, 400
        try:
            if isinstance(wa_hwnd, int) and wa_hwnd > 0 and callable(getattr(self._user32, "GetWindowRect", None)):
                from ctypes import wintypes
                wrect = wintypes.RECT()
                if self._user32.GetWindowRect(wa_hwnd, __import__("ctypes").byref(wrect)):
                    ww = wrect.right - wrect.left
                    wh = wrect.bottom - wrect.top
                    if ww > 200 and wh > 200:
                        min_x = wrect.left + int(ww * 0.22)
                        min_y = wrect.top + int(wh * 0.35)
        except Exception:
            pass
        if cx <= min_x or cy <= min_y:
            return None, "", None
        detected_recipient = ""
        if "type a message to " in cname.lower():
            detected_recipient = cname.split("to ", 1)[-1].strip()
        return msg_ctrl, detected_recipient, msg_ctrl.get("element")

    def _read_element_text(self, el) -> Optional[str]:
        """Reads full text from a UIA edit element via ValuePattern or child text nodes."""
        if el is None or not self.uia:
            return None
        try:
            vp = getattr(el, "GetCurrentPattern", lambda _: None)(10002)
            if vp is not None:
                val = getattr(vp, "CurrentValue", None)
                if isinstance(val, str):
                    return val
        except Exception:
            pass
        try:
            cond_true = self.uia.uia.CreateTrueCondition()
            sub_nodes = el.FindAll(4, cond_true)
            parts = []
            for i in range(min(sub_nodes.Length, 25)):
                s_name = sub_nodes.GetElement(i).CurrentName
                if isinstance(s_name, str) and s_name:
                    parts.append(s_name)
            return " ".join(parts)
        except Exception:
            return None

    @staticmethod
    def _verify_foreground_whatsapp(win: Any, expected_hwnd: Optional[int], find_hwnd_fn=None) -> Optional[str]:
        """Returns error message if foreground window is not the approved WhatsApp HWND/title, else None."""
        fg_title = (win.get("active_title") if isinstance(win, dict) else "") or ""
        if "whatsapp" not in fg_title.lower():
            return f"Safety check: Active foreground window is '{fg_title or 'unknown'}', not WhatsApp. Refusing to send."
        if expected_hwnd is not None:
            if isinstance(win, dict) and ("active_hwnd" in win or "hwnd" in win):
                fg_hwnd = win.get("active_hwnd") if "active_hwnd" in win else win.get("hwnd")
                if fg_hwnd != expected_hwnd:
                    return "Safety check: Foreground WhatsApp window handle changed before sending. Refusing to send."
            elif find_hwnd_fn is not None and find_hwnd_fn() != expected_hwnd:
                return "Safety check: WhatsApp window handle changed before sending. Refusing to send."
        return None

    def confirm_whatsapp_send(
        self,
        expected_recipient: str = "",
        expected_draft: str = "",
        expected_hwnd: Optional[int] = None,
        expected_pid: Optional[int] = None,
        expected_control_name: str = "",
        active_conversation: str = "",
        valid_check: Optional[Callable[[], bool]] = None,
    ) -> dict:
        """
        Brings WhatsApp back to the foreground, strictly requires WhatsApp to be the
        active foreground window, and verifies bound window handle, PID, control name, exact
        UIA recipient, verified input element focus, unchanged case-sensitive nonempty draft
        content, conversation, and cancellation immediately before pressing Enter to send.
        """
        def _cancelled() -> bool:
            return valid_check is not None and not valid_check()

        def _check_pid_err(win_dict: Any) -> Optional[str]:
            if expected_pid is not None and isinstance(win_dict, dict):
                live_pid = win_dict.get("active_pid")
                if live_pid is not None and live_pid != expected_pid:
                    return f"Safety check: Foreground process PID changed ({live_pid} != {expected_pid}). Refusing to send."
            return None

        if _cancelled():
            return {"success": False, "aborted": True, "message": "Safety check: Message send was cancelled before starting."}
        if not (expected_draft and expected_draft.strip()):
            return {
                "success": False,
                "message": "Safety check: No verified non-empty draft bound to this send request. Refusing to send.",
            }

        self._bring_window_to_foreground("WhatsApp")
        time.sleep(0.15)
        if _cancelled():
            return {"success": False, "aborted": True, "message": "Safety check: Message send was cancelled before focusing WhatsApp."}
        if not self.uia or not self.uia.is_available():
            return {
                "success": False,
                "message": "Safety check: Windows UI Automation is unavailable to verify the active WhatsApp recipient before sending. Refusing to send.",
            }

        find_hwnd = lambda: self.uia.find_window_handle("WhatsApp")
        win_snap = self.get_active_window()
        fg_err = self._verify_foreground_whatsapp(win_snap, expected_hwnd, find_hwnd) or _check_pid_err(win_snap)
        if fg_err:
            return {"success": False, "message": fg_err}

        msg_ctrl, detected_recipient, msg_el = self._inspect_whatsapp_chat_box()
        if not msg_ctrl:
            return {
                "success": False,
                "message": "Safety check: Could not verify the WhatsApp message input box before sending. Cancelled.",
            }
        if expected_control_name and (msg_ctrl.get("name") or "") != expected_control_name:
            return {
                "success": False,
                "message": "Safety check: WhatsApp message input control changed before sending. Refusing to send.",
            }
        if active_conversation and detected_recipient and not _recipients_match(active_conversation, detected_recipient):
            return {
                "success": False,
                "message": f"Safety check: Active conversation changed from '{active_conversation}' to '{detected_recipient}'. Refusing to send.",
            }
        if expected_recipient and not _recipients_match(expected_recipient, detected_recipient):
            return {
                "success": False,
                "message": f"Safety check: Expected '{expected_recipient}' on WhatsApp, but chat reports '{detected_recipient or 'unknown recipient'}'. Refusing to send.",
            }
        if not expected_recipient and not _recipients_match(detected_recipient, detected_recipient):
            return {
                "success": False,
                "message": "Safety check: Could not verify the active WhatsApp recipient before sending. Refusing to send.",
            }
        cx, cy = msg_ctrl.get("center", (0, 0))
        if not (cx and cy):
            return {
                "success": False,
                "message": "Safety check: Could not focus WhatsApp's message input box (missing coordinates). Refusing to send.",
            }
        if _cancelled():
            return {"success": False, "aborted": True, "message": "Safety check: Message send was cancelled before focusing input."}
        click_res = self.click_screen(f"raw: {cx}, {cy}")
        if isinstance(click_res, dict) and not click_res.get("success", True):
            return {
                "success": False,
                "message": "Safety check: Failed to focus WhatsApp's message input box. Refusing to send.",
            }
        time.sleep(0.08)

        # Re-verify cancellation, foreground window, handle, PID, control, recipient, focus, and draft right before Enter
        if _cancelled():
            return {"success": False, "aborted": True, "message": "Safety check: Message send was cancelled during verification."}
        win_snap_after = self.get_active_window()
        fg_err_after = self._verify_foreground_whatsapp(win_snap_after, expected_hwnd, find_hwnd) or _check_pid_err(win_snap_after)
        if fg_err_after:
            return {"success": False, "message": fg_err_after}
        msg_ctrl_after, detected_after, msg_el_after = self._inspect_whatsapp_chat_box()
        if not msg_ctrl_after or msg_el_after is None:
            return {
                "success": False,
                "message": "Safety check: Lost WhatsApp message input element before sending. Refusing to send.",
            }
        if expected_control_name and (msg_ctrl_after.get("name") or "") != expected_control_name:
            return {
                "success": False,
                "message": "Safety check: WhatsApp message input control changed before sending. Refusing to send.",
            }
        if active_conversation and not _recipients_match(active_conversation, detected_after):
            return {
                "success": False,
                "message": "Safety check: Active WhatsApp conversation changed before sending. Refusing to send.",
            }
        target_recip = expected_recipient or detected_recipient
        if not _recipients_match(target_recip, detected_after):
            return {
                "success": False,
                "message": "Safety check: WhatsApp chat recipient changed before sending. Refusing to send.",
            }
        if not _is_verified_focus(msg_el_after):
            return {
                "success": False,
                "message": "Safety check: WhatsApp message input box does not have verified keyboard focus. Refusing to send.",
            }
        live_text = self._read_element_text(msg_el_after)
        if not live_text or not _normalize_draft(live_text) or _normalize_draft(live_text) != _normalize_draft(expected_draft):
            return {
                "success": False,
                "message": "Safety check: WhatsApp draft changed or could not be verified before sending. Refusing to send.",
            }
        # Final check immediately before VK_RETURN: foreground HWND, PID, fresh focus, and cancellation
        win_snap_final = self.get_active_window()
        fg_err_final = self._verify_foreground_whatsapp(win_snap_final, expected_hwnd, find_hwnd) or _check_pid_err(win_snap_final)
        if fg_err_final:
            return {"success": False, "message": fg_err_final}
        if not _is_verified_focus(msg_el_after):
            return {
                "success": False,
                "message": "Safety check: WhatsApp input lost focus right before sending. Refusing to send.",
            }
        if _cancelled():
            return {"success": False, "aborted": True, "message": "Safety check: Message send was cancelled right before sending."}

        self._press_key(VK_RETURN)
        logger.info("⌨️ Dispatched Enter in verified WhatsApp chat (delivery not independently confirmed).")
        return {
            "success": True,
            "dispatched": True,
            "delivery_verified": False,
            "message": "Sent Enter keystroke to verified WhatsApp chat (delivery not independently confirmed).",
        }

    def _ensure_whatsapp_foreground(self, abort_check=None) -> Optional[str]:
        """Verifies WhatsApp is the active foreground window (and checks cancellation), returning error string if not."""
        if abort_check is not None and bool(abort_check()):
            return "Cancelled WhatsApp operation."
        win = self.get_active_window() if callable(getattr(self, "get_active_window", None)) else {}
        fg_title = (win.get("active_title") if isinstance(win, dict) else "") or ""
        fg_proc = (win.get("active_process") if isinstance(win, dict) else "") or ""
        if "whatsapp" not in fg_title.lower() and "whatsapp" not in fg_proc.lower():
            return f"WhatsApp is not in the foreground (active: '{fg_title or 'unknown'}')."
        return None

    def _whatsapp_fg_identity(self) -> dict:
        """Current foreground identity (hwnd, pid, title, process) via the shared foreground resolver."""
        fg = resolve_foreground_identity(self)
        hwnd = fg.get("hwnd")
        return {
            "hwnd": hwnd if isinstance(hwnd, int) and not isinstance(hwnd, bool) and hwnd > 0 and not fg.get("uncertain") else None,
            "pid": fg.get("pid") if isinstance(fg.get("pid"), int) else None,
            "title": fg.get("title") or "",
            "process": fg.get("process") or "",
        }

    def _bind_whatsapp_window(self) -> tuple:
        """Returns (binding, error): the exact WhatsApp foreground window to keep all input bound to."""
        fg = self._whatsapp_fg_identity()
        label = (fg["title"] + " " + fg["process"]).lower()
        if "whatsapp" not in label:
            return None, f"WhatsApp is not in the foreground (active: '{fg['title'] or 'unknown'}')."
        if fg["hwnd"] is None:
            return None, "Could not identify the WhatsApp window handle; cancelled before any input."
        return fg, None

    def _guard_whatsapp_input(self, binding: dict, abort_check=None) -> Optional[str]:
        """Re-verifies the bound WhatsApp HWND, PID and process immediately before a physical mutation."""
        if abort_check is not None and bool(abort_check()):
            return "Cancelled WhatsApp operation."
        fg = self._whatsapp_fg_identity()
        if fg["hwnd"] != binding.get("hwnd"):
            return f"The active window changed (now '{fg['title'] or 'unknown'}'); stopped before sending any more keys."
        if binding.get("pid") is not None and fg["pid"] != binding.get("pid"):
            return "The WhatsApp process changed; stopped before sending any more keys."
        if binding.get("process") and fg["process"].lower() != binding["process"].lower():
            return "The foreground application changed; stopped before sending any more keys."
        if "whatsapp" not in (fg["title"] + " " + fg["process"]).lower():
            return f"WhatsApp is no longer in the foreground (active: '{fg['title'] or 'unknown'}')."
        return None

    # ------------------------------------------------------------------
    # Shared WhatsApp navigation helpers
    # ------------------------------------------------------------------

    def _wa_prepare(self, abort_check=None):
        """Launches/focuses WhatsApp and binds its exact window. Returns (binding, guard_fn, error_dict)."""
        def _cancelled() -> bool:
            return abort_check is not None and bool(abort_check())

        if _cancelled():
            return None, None, {"success": False, "aborted": True, "message": "Cancelled WhatsApp navigation."}
        launch_res = self.open_application("WhatsApp")
        if isinstance(launch_res, dict) and launch_res.get("success") is False:
            return None, None, {"success": False, "message": launch_res.get("message") or "Failed to launch WhatsApp."}
        time.sleep(0.35)
        if _cancelled():
            return None, None, {"success": False, "aborted": True, "message": "Cancelled WhatsApp navigation."}
        brought_hwnd = self._bring_window_to_foreground("WhatsApp")
        time.sleep(0.25)
        fg_err = self._ensure_whatsapp_foreground(abort_check)
        if not brought_hwnd and fg_err:
            return None, None, {"success": False, "aborted": _cancelled(), "message": f"Could not bring WhatsApp to foreground: {fg_err}"}
        if fg_err:
            return None, None, {"success": False, "aborted": _cancelled(), "message": fg_err}
        wa_bind, bind_err = self._bind_whatsapp_window()
        if bind_err:
            return None, None, {"success": False, "message": bind_err}

        def _guard() -> Optional[dict]:
            err = self._guard_whatsapp_input(wa_bind, abort_check)
            if err:
                return {"success": False, "aborted": _cancelled(), "message": err}
            return None

        return wa_bind, _guard, None

    def _wa_search_contact(self, contact: str, guard) -> Optional[dict]:
        """Searches for and opens a chat; every key is guarded against foreground changes."""
        steps = (
            ("hotkey", "ctrl+f", 0.25, "Failed to focus WhatsApp search bar."),
            ("hotkey", "ctrl+a", 0.1, "Failed to clear WhatsApp search bar."),
            ("key", VK_BACK, 0.1, ""),
            ("type", contact, 0.7, "Failed typing contact in WhatsApp search."),
            ("key", VK_DOWN, 0.25, ""),
            ("key", VK_RETURN, 0.4, ""),
        )
        for kind, value, pause, fail_msg in steps:
            g = guard()
            if g:
                return g
            if kind == "hotkey":
                res = self.press_hotkey(value)
            elif kind == "type":
                res = self.type_text(value, press_enter=False)
            else:
                self._press_key(value)
                res = None
            if isinstance(res, dict) and res.get("success") is False:
                return {"success": False, "aborted": bool(res.get("aborted")), "message": res.get("message") or fail_msg}
            time.sleep(pause)
        return None

    def _wa_remember_chat(self, wa_bind: dict, recipient: str, control_name: str) -> None:
        """Remembers the verified open chat so a follow-up 'draft a message' continues there."""
        self._wa_active_chat = {
            "recipient": _clean_display_name(recipient),
            "hwnd": wa_bind.get("hwnd"),
            "pid": wa_bind.get("pid"),
            "control_name": control_name or "",
            "verified_at": time.monotonic(),
        }

    def _wa_active_chat_fresh(self) -> Optional[dict]:
        chat = getattr(self, "_wa_active_chat", None)
        if not isinstance(chat, dict) or not chat.get("recipient"):
            return None
        if time.monotonic() - float(chat.get("verified_at", 0)) > _ACTIVE_CHAT_TTL_SECONDS:
            return None
        return chat

    def _wa_revalidate_chat(self, wa_bind: dict, expected: dict) -> tuple:
        """
        Re-verifies, without any new search, that the bound WhatsApp window still shows exactly the
        expected chat. Returns (msg_ctrl, detected, element, error_dict).
        """
        if expected.get("hwnd") is not None and wa_bind.get("hwnd") != expected.get("hwnd"):
            return None, "", None, {"success": False, "message": "WhatsApp's window changed since you confirmed the contact; cancelled."}
        if expected.get("pid") is not None and wa_bind.get("pid") not in (None, expected.get("pid")):
            return None, "", None, {"success": False, "message": "WhatsApp restarted since you confirmed the contact; cancelled."}
        msg_ctrl, detected, el = self._inspect_whatsapp_chat_box()
        if not msg_ctrl:
            return None, "", None, {"success": False, "message": "Could not verify the open WhatsApp chat; cancelled."}
        if not _recipients_match(expected.get("recipient", ""), detected):
            return None, "", None, {
                "success": False,
                "message": (
                    f"The open chat changed to '{_clean_display_name(detected) or 'an unknown chat'}' "
                    f"after you confirmed '{expected.get('recipient', '')}'; cancelled without drafting."
                ),
            }
        if expected.get("control_name") and (msg_ctrl.get("name") or "") != expected["control_name"]:
            return None, "", None, {"success": False, "message": "WhatsApp's message box changed since you confirmed the contact; cancelled."}
        return msg_ctrl, detected, el, None

    def _wa_recipient_clarification(self, kind: str, contact: str, detected: str, message: str, wa_bind: dict, msg_ctrl: dict) -> dict:
        """
        Pending clarification for a potentially matching chat. A confirmation authorizes the RECIPIENT
        only: the chat is re-verified (same window, same chat) and drafting resumes without a new search;
        sending still needs its own separate confirmation.
        """
        shown = _clean_display_name(detected)
        fg = self._whatsapp_fg_identity()
        logger.info("🛡️ WhatsApp chat only potentially matches the requested recipient; asking the user to confirm.")
        return {
            "success": False,
            "requires_permission": True,
            "action_type": kind,
            "target": shown,
            "param": f"{shown} | {message}" if kind == "whatsapp_draft" else shown,
            "rule_id": RECIPIENT_CONFIRM_RULE,
            "requested_recipient": contact,
            "expected_recipient": shown,
            "expected_control_name": msg_ctrl.get("name", "") if isinstance(msg_ctrl, dict) else "",
            "expected_hwnd": wa_bind.get("hwnd"),
            "expected_pid": wa_bind.get("pid"),
            "active_window_title": fg.get("title") or "",
            "active_process": fg.get("process") or "",
            "bind_foreground": True,
            "message": f"I found {shown}. Is this the person you meant?",
        }

    def _wa_draft_into_open_chat(self, wa_bind, guard, msg_ctrl, detected, message_edit_el, message, label) -> dict:
        """Focuses the verified message box, types the draft, verifies it, and asks separately before sending."""
        g = guard()
        if g:
            return g
        cx, cy = msg_ctrl.get("center", (0, 0))
        click_res = self.click_screen(f"raw: {cx}, {cy}")
        if isinstance(click_res, dict) and not click_res.get("success", True):
            logger.warning("🛡️ WhatsApp input box click failed; cancelled without drafting.")
            return {"success": False, "message": "Could not focus WhatsApp's message input box safely."}
        time.sleep(0.2)
        g = guard()
        if g:
            return g
        if message_edit_el is None or not _is_verified_focus(message_edit_el):
            logger.warning("🛡️ WhatsApp message box does not have verified keyboard focus; cancelled without drafting.")
            return {
                "success": False,
                "message": "WhatsApp's message box didn't take keyboard focus, so I didn't type anything.",
            }

        type_res = self.type_text(message, press_enter=False)
        if isinstance(type_res, dict) and not type_res.get("success", True):
            err = type_res.get("message", "Could not type message into WhatsApp.")
            logger.warning("🛡️ WhatsApp draft typing failed; cancelled before requesting send.")
            return {"success": False, "aborted": bool(type_res.get("aborted")), "message": f"Could not draft WhatsApp message: {err}"}
        logger.info(f"✍️ Drafted message in WhatsApp (len={len(message)}).")
        verified_draft = False
        if message_edit_el is not None and self.uia:
            live_text = self._read_element_text(message_edit_el)
            if live_text is not None and _normalize_draft(live_text) == _normalize_draft(message):
                verified_draft = True
        if not verified_draft:
            logger.warning("🛡️ WhatsApp draft verification failed (missing or mismatched UIA element); refusing to ask to send.")
            return {
                "success": False,
                "message": "Could not verify the drafted message in WhatsApp's input box; cancelled before sending.",
            }

        self._wa_remember_chat(wa_bind, detected, msg_ctrl.get("name", ""))
        win_fg = self.get_active_window()
        fg_hwnd = win_fg.get("active_hwnd") if (isinstance(win_fg, dict) and "whatsapp" in (win_fg.get("active_title") or "").lower()) else None
        wa_hwnd = fg_hwnd if fg_hwnd is not None else (self.uia.find_window_handle("WhatsApp") if (self.uia and self.uia.is_available()) else None)
        recipient_note = f" (chat box reports: '{detected}')" if detected else ""
        return {
            "success": False,
            "requires_permission": True,
            "action_type": "whatsapp_draft",
            "target": "send_message",
            "param": "enter",
            "expected_recipient": detected,
            "expected_draft": message,
            "expected_hwnd": wa_hwnd,
            "expected_control_name": msg_ctrl.get("name", ""),
            "draft_verified": verified_draft,
            "detected_recipient": detected,
            "message": f"I've opened {label}'s chat{recipient_note} and drafted that message for you. Please check your screen—shall I hit send?",
        }

    @action(
        name="whatsapp_draft",
        aliases=["whatsapp_message", "whatsapp_send", "whatsapp"],
        risk="high",
        read_only=False,
        requires_confirmation=True,
        taint_sensitive=True,
        self_gated=True,
        open_world=True,
        confirm_verbs=("send", "hit", "message", "draft"),
        description=(
            "Opens a WhatsApp chat, verifies the recipient via UIA, drafts the message without sending, and asks "
            "before sending. Use 'current | message' to draft into the chat that is already open and verified."
        ),
        param_description="'recipient | message', 'current | message' or 'message'",
    )
    def whatsapp_draft(
        self,
        param: str,
        confirmed: bool = False,
        expected_recipient: str = "",
        abort_check: Optional[Callable[[], Any]] = None,
        resume_verified_chat: Optional[dict] = None,
    ) -> dict:
        """Navigates WhatsApp, verifies recipient via UIA, drafts without sending, and guards send."""
        param = (param or "").strip()
        if "|" in param:
            parts = [p.strip() for p in param.split("|", 1)]
        elif ":" in param:
            parts = [p.strip() for p in param.split(":", 1)]
        else:
            parts = [param]
        if len(parts) < 2:
            contact, message = "", param
        else:
            contact, message = parts[0], parts[1]
        contact = _spoken_to_handle(contact)
        is_pronoun_or_current = contact.lower() in _CURRENT_CHAT_WORDS
        if not message or not message.strip():
            logger.warning("🛡️ WhatsApp draft rejected empty message text.")
            return {"success": False, "message": "Cannot draft an empty WhatsApp message. Please tell me what to write."}

        logger.info(f"📱 Navigating WhatsApp to draft message (recipient_provided={bool(contact)})...")
        wa_bind, guard, err = self._wa_prepare(abort_check)
        if err:
            return err

        # 1. Resume after the user confirmed the recipient: re-verify the same chat, no new search.
        if resume_verified_chat:
            msg_ctrl, detected, el, rerr = self._wa_revalidate_chat(wa_bind, resume_verified_chat)
            if rerr:
                return rerr
            self._wa_remember_chat(wa_bind, detected, msg_ctrl.get("name", ""))
            return self._wa_draft_into_open_chat(wa_bind, guard, msg_ctrl, detected, el, message, _clean_display_name(detected))

        # 2. Continue in the chat verified earlier in this conversation, if it is still the one open.
        active = self._wa_active_chat_fresh()
        if active and (is_pronoun_or_current or _recipients_match(contact, active["recipient"])):
            msg_ctrl, detected, el, rerr = self._wa_revalidate_chat(wa_bind, active)
            if not rerr:
                logger.info("📱 Continuing in the verified WhatsApp chat (no new search).")
                return self._wa_draft_into_open_chat(wa_bind, guard, msg_ctrl, detected, el, message, _clean_display_name(detected))
            if is_pronoun_or_current:
                return rerr

        # 3. Search for the requested contact.
        if contact and not is_pronoun_or_current:
            serr = self._wa_search_contact(contact, guard)
            if serr:
                return serr
        g = guard()
        if g:
            return g
        msg_ctrl, detected, message_edit_el = self._inspect_whatsapp_chat_box()
        if not msg_ctrl:
            logger.warning("🛡️ WhatsApp UIA could not locate message input box; refusing blind pixel click (1000, 780).")
            return {
                "success": False,
                "message": "Could not locate WhatsApp's message box safely via UIA. Please open the chat window manually first.",
            }

        if contact and not is_pronoun_or_current and not _recipients_match(contact, detected):
            if _partial_name_match(contact, detected) and _clean_display_name(detected):
                return self._wa_recipient_clarification("whatsapp_draft", contact, detected, message, wa_bind, msg_ctrl)
            logger.warning("🛡️ WhatsApp recipient mismatch; cancelled without drafting.")
            return {
                "success": False,
                "message": (
                    f"Safety check: You asked for '{contact}', but WhatsApp opened "
                    f"'{_clean_display_name(detected) or 'an unknown chat'}'. Cancelled without drafting."
                ),
            }

        label = contact if (contact and not is_pronoun_or_current) else (detected or "recipient")
        return self._wa_draft_into_open_chat(wa_bind, guard, msg_ctrl, detected, message_edit_el, message, label)

    @action(
        name="whatsapp_open",
        aliases=["open_chat", "whatsapp_chat"],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        open_world=True,
        confirm_verbs=("open",),
        description="Opens WhatsApp and navigates to a specific contact or group chat without typing a message.",
        param_description="Contact or group name",
    )
    def whatsapp_open(
        self,
        contact_name: str,
        abort_check: Optional[Callable[[], Any]] = None,
        confirmed: bool = False,
        resume_verified_chat: Optional[dict] = None,
    ) -> dict:
        """Opens the requested chat and reports success ONLY when the open chat is verified to be it."""
        contact = _spoken_to_handle((contact_name or "").strip())
        if not contact:
            return self.open_application("WhatsApp")

        logger.info("📱 Opening WhatsApp chat...")
        wa_bind, guard, err = self._wa_prepare(abort_check)
        if err:
            return err

        if resume_verified_chat:
            msg_ctrl, detected, _el, rerr = self._wa_revalidate_chat(wa_bind, resume_verified_chat)
            if rerr:
                return rerr
            self._wa_remember_chat(wa_bind, detected, msg_ctrl.get("name", ""))
            shown = _clean_display_name(detected)
            return {"success": True, "verified": True, "recipient": shown, "message": f"Okay, {shown}'s chat is open."}

        serr = self._wa_search_contact(contact, guard)
        if serr:
            return serr
        msg_ctrl, detected, _el = self._inspect_whatsapp_chat_box()
        shown = _clean_display_name(detected)
        if not msg_ctrl or not shown or " ".join(_tokenize_name(shown)) in _UNKNOWN_RECIPIENTS:
            return {
                "success": False,
                "verified": False,
                "message": f"I searched WhatsApp for '{contact}', but couldn't verify which chat opened.",
            }
        if _recipients_match(contact, detected):
            self._wa_remember_chat(wa_bind, detected, msg_ctrl.get("name", ""))
            return {"success": True, "verified": True, "recipient": shown, "message": f"Opened {shown}'s chat in WhatsApp."}
        if _partial_name_match(contact, detected):
            return self._wa_recipient_clarification("whatsapp_open", contact, detected, "", wa_bind, msg_ctrl)
        return {"success": False, "verified": False, "message": f"WhatsApp opened '{shown}' instead of '{contact}'."}

    @action(
        name="draft_email",
        aliases=["email_draft", "email", "mail"],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        open_world=True,
        confirm_verbs=("draft", "email", "open"),
        description="Opens Gmail Compose with a pre-filled draft to recipient email, subject, and body (without sending).",
        param_description="'recipient@example.com | subject | body' or 'recipient@example.com | body'",
    )
    def draft_email(self, param: str) -> dict:
        """Drafts an email in Gmail Compose using the user's preferred browser."""
        parts = [p.strip() for p in param.split("|", 2)]
        recipient = parts[0] if len(parts) > 0 else ""
        default_sender = f"Message from {self.user_name}" if getattr(self, "user_name", "") else "Message via T.A.N.V.I."
        subject = parts[1] if len(parts) > 2 else default_sender
        body = parts[2] if len(parts) > 2 else (parts[1] if len(parts) > 1 else "")

        if not recipient or "@" not in recipient:
            return {
                "success": False,
                "message": f"Please specify a valid recipient email address (received '{recipient}').",
            }

        gmail_url = (
            f"https://mail.google.com/mail/?view=cm&fs=1"
            f"&to={urllib.parse.quote(recipient)}"
            f"&su={urllib.parse.quote(subject)}"
            f"&body={urllib.parse.quote(body)}"
        )

        try:
            browser_name, browser_exe = self._find_preferred_browser()
            if browser_exe:
                subprocess.Popen(
                    [browser_exe, gmail_url],
                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW,
                )
                used_client = browser_name
            else:
                webbrowser.open(gmail_url)
                used_client = "default browser"

            time.sleep(0.8)
            if browser_name:
                self._bring_window_to_foreground("Chrome" if "Chrome" in browser_name else browser_name.split()[-1])

            win_state = self.get_active_window()
            active_title = win_state.get("active_title", "")
            open_titles = " | ".join(win_state.get("open_windows", []))
            verified = any(k in (active_title + " " + open_titles).lower() for k in ["gmail", "compose", "chrome", "brave", "edge"])

            logger.info(f"📧 Launched Gmail Compose in {used_client} (verified={verified}).")
            return {
                "success": True,
                "verified": verified,
                "browser": used_client,
                "url": gmail_url,
                "message": f"I've opened Gmail Compose in {used_client} with a draft to {recipient} about '{subject}'. Please review your screen before sending.",
            }
        except Exception as e:
            logger.error(f"Failed to draft email: {e}")
            return {"success": False, "message": f"Could not launch Gmail compose window: {e}"}

    @action(
        name="type_enter",
        aliases=["type_and_enter", "send_text", "send_message", "message"],
        risk="high",
        read_only=False,
        requires_confirmation=True,
        taint_sensitive=True,
        self_gated=True,
        open_world=True,
        confirm_verbs=("send", "hit", "message"),
        description="Drafts text in the focused window without pressing Enter until the user confirms sending.",
        param_description="Text message to draft and confirm before sending",
    )
    def type_enter_safe(self, param: str, confirmed: bool = False) -> dict:
        # Capture foreground & messaging context before drafting; sending binds to exact window + recipient + draft.
        win_fg = self.get_foreground_window_info() if callable(getattr(self, "get_foreground_window_info", None)) else (
            self.get_active_window() if callable(getattr(self, "get_active_window", None)) else {}
        )
        fg_hwnd = win_fg.get("active_hwnd") if isinstance(win_fg, dict) else None
        fg_pid = win_fg.get("active_pid") if isinstance(win_fg, dict) else None
        fg_title = (win_fg.get("active_title") if isinstance(win_fg, dict) else "") or ""
        fg_proc = (win_fg.get("active_process") if isinstance(win_fg, dict) else "") or ""
        expected_recip = ""
        expected_ctrl = ""
        if "whatsapp" in (fg_title + " " + fg_proc).lower() and getattr(self, "uia", None) and self.uia.is_available():
            mc, rec, _el = self._inspect_whatsapp_chat_box()
            if mc:
                expected_ctrl = mc.get("name", "")
            if rec:
                expected_recip = rec

        type_res = self.type_text(param, press_enter=False)
        if not isinstance(type_res, dict) or not type_res.get("success"):
            return type_res if isinstance(type_res, dict) else {"success": False, "message": "Could not draft message text."}
        logger.info(f"🛡️ Messaging Safety Net: Drafted message (len={len(param)}) without sending. Awaiting confirmation.")
        return {
            "success": False,
            "requires_permission": True,
            "action_type": "hotkey",
            "target": "send_message",
            "param": "enter",
            "expected_hwnd": fg_hwnd if (isinstance(fg_hwnd, int) and fg_hwnd > 0) else None,
            "expected_pid": fg_pid if (isinstance(fg_pid, int) and fg_pid > 0) else None,
            "active_window_title": fg_title,
            "active_process": fg_proc,
            "active_conversation": expected_recip,
            "expected_recipient": expected_recip,
            "expected_control_name": expected_ctrl,
            "expected_draft": param,
            "bind_foreground": bool((isinstance(fg_hwnd, int) and fg_hwnd > 0) or (isinstance(fg_pid, int) and fg_pid > 0)),
            "message": "I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?",
        }
