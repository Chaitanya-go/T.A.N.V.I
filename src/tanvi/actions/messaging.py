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
import time
from typing import Any, Callable, Optional
import urllib.parse
import webbrowser

from tanvi.actions.registry import action
from tanvi.actions.common import VK_BACK, VK_DOWN, VK_RETURN, logger


_UNKNOWN_RECIPIENTS = {"unknown", "unknown recipient", "recipient", ""}


def _tokenize_name(name: str) -> list:
    """Splits a Unicode name on whitespace/punctuation cleanly without stripping non-ASCII letters."""
    cleaned = re.sub(r"\s*\(you\)\s*$", "", (name or "").casefold().strip())
    return [t for t in re.split(r"[\s,.;:!?()\[\]{}<>/\\|\"'`—–-]+", cleaned) if t]


def _recipients_match(expected: str, detected: str) -> bool:
    """Exact Unicode-aware normalized recipient matching (rejects partial, subset, and ambiguous matches)."""
    exp_tokens = _tokenize_name(expected)
    det_tokens = _tokenize_name(detected)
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
        cname = msg_ctrl.get("name", "")
        cx, cy = msg_ctrl.get("center", (0, 0))
        if cx <= 300 or cy <= 400:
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
        expected_control_name: str = "",
        valid_check: Optional[Callable[[], bool]] = None,
    ) -> dict:
        """
        Brings WhatsApp back to the foreground, strictly requires WhatsApp to be the
        active foreground window, and verifies bound window handle, control name, exact
        UIA recipient, verified input element focus, unchanged case-sensitive nonempty draft
        content, foreground HWND, and cancellation immediately before pressing Enter to send.
        """
        def _cancelled() -> bool:
            return valid_check is not None and not valid_check()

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
        fg_err = self._verify_foreground_whatsapp(self.get_active_window(), expected_hwnd, find_hwnd)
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
        click_res = self.click_screen(f"raw: {cx}, {cy}")
        if isinstance(click_res, dict) and not click_res.get("success", True):
            return {
                "success": False,
                "message": "Safety check: Failed to focus WhatsApp's message input box. Refusing to send.",
            }
        time.sleep(0.08)

        # Re-verify cancellation, foreground window, handle, control, recipient, focus, and draft right before Enter
        if _cancelled():
            return {"success": False, "aborted": True, "message": "Safety check: Message send was cancelled during verification."}
        fg_err_after = self._verify_foreground_whatsapp(self.get_active_window(), expected_hwnd, find_hwnd)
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
        # Final check immediately before VK_RETURN: foreground HWND, title, fresh focus, and cancellation
        fg_err_final = self._verify_foreground_whatsapp(self.get_active_window(), expected_hwnd, find_hwnd)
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
        logger.info("⌨️ Confirmed verified send in WhatsApp: pressed Enter.")
        return {"success": True, "message": "Sent! Message has been sent on WhatsApp."}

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
        description="Opens a WhatsApp chat, verifies the recipient via UIA, drafts the message without sending, and asks before sending.",
        param_description="'recipient | message' or 'message'",
    )
    def whatsapp_draft(self, param: str, confirmed: bool = False, expected_recipient: str = "") -> dict:
        """Navigates WhatsApp, verifies recipient via UIA, drafts without sending, and guards send."""
        param = (param or "").strip()
        if "|" in param:
            parts = [p.strip() for p in param.split("|", 1)]
        elif ":" in param:
            parts = [p.strip() for p in param.split(":", 1)]
        else:
            parts = [param]

        if len(parts) < 2:
            contact = ""
            message = param
        else:
            contact, message = parts[0], parts[1]

        is_pronoun_or_current = contact.lower() in (
            "him", "her", "them", "this person", "chat", "current", "active", "it", "", "you",
        )
        if not message or not message.strip():
            logger.warning("🛡️ WhatsApp draft rejected empty message text.")
            return {
                "success": False,
                "message": "Cannot draft an empty WhatsApp message. Please tell me what to write.",
            }

        # Drafting NEVER implicitly sends (even when approved past taint via confirmed=True);
        # sending happens exclusively through confirm_whatsapp_send().
        logger.info(f"📱 Navigating WhatsApp to draft message (recipient_provided={bool(contact)})...")
        self.open_application("WhatsApp")
        time.sleep(0.4)
        self._bring_window_to_foreground("WhatsApp")
        time.sleep(0.3)

        if contact and not is_pronoun_or_current:
            self.press_hotkey("ctrl+f")
            time.sleep(0.3)
            self.press_hotkey("ctrl+a")
            time.sleep(0.1)
            self._press_key(VK_BACK)
            time.sleep(0.1)
            self.type_text(contact, press_enter=False)
            time.sleep(0.7)
            self._press_key(VK_DOWN)
            time.sleep(0.25)
            self._press_key(VK_RETURN)
            time.sleep(0.4)

        msg_ctrl, detected_recipient, message_edit_el = self._inspect_whatsapp_chat_box()
        if not msg_ctrl:
            logger.warning("🛡️ WhatsApp UIA could not locate message input box; refusing blind pixel click (1000, 780).")
            return {
                "success": False,
                "message": "Could not locate WhatsApp's message box safely via UIA. Please open the chat window manually first.",
            }

        if contact and not is_pronoun_or_current and not _recipients_match(contact, detected_recipient):
            logger.warning("🛡️ WhatsApp recipient mismatch; cancelled without drafting.")
            c_tokens = _tokenize_name(contact)
            d_tokens = _tokenize_name(detected_recipient)
            if c_tokens and d_tokens and len(d_tokens) > len(c_tokens) and d_tokens[:len(c_tokens)] == c_tokens:
                return {
                    "success": False,
                    "message": (
                        f"Safety check: You asked for '{contact}', and WhatsApp opened '{detected_recipient}'. "
                        f"Did you mean '{detected_recipient}'? Cancelled without drafting."
                    ),
                }
            return {
                "success": False,
                "message": f"Safety check: You asked for '{contact}', but WhatsApp reports '{detected_recipient or 'unknown recipient'}'. Cancelled without drafting.",
            }

        cx, cy = msg_ctrl.get("center", (0, 0))
        click_res = self.click_screen(f"raw: {cx}, {cy}")
        if isinstance(click_res, dict) and not click_res.get("success", True):
            logger.warning("🛡️ WhatsApp input box click failed; cancelled without drafting.")
            return {"success": False, "message": "Could not focus WhatsApp's message input box safely."}
        time.sleep(0.2)

        type_res = self.type_text(message, press_enter=False)
        if isinstance(type_res, dict) and not type_res.get("success", True):
            err = type_res.get("message", "Could not type message into WhatsApp.")
            logger.warning("🛡️ WhatsApp draft typing failed; cancelled before requesting send.")
            return {"success": False, "message": f"Could not draft WhatsApp message: {err}"}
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

        target_label = contact if (contact and not is_pronoun_or_current) else (detected_recipient or "recipient")
        expected_recip = detected_recipient or (contact if not is_pronoun_or_current else "")
        win_fg = self.get_active_window()
        fg_hwnd = win_fg.get("active_hwnd") if (isinstance(win_fg, dict) and "whatsapp" in (win_fg.get("active_title") or "").lower()) else None
        wa_hwnd = fg_hwnd if fg_hwnd is not None else (self.uia.find_window_handle("WhatsApp") if (self.uia and self.uia.is_available()) else None)
        recipient_note = f" (chat box reports: '{detected_recipient}')" if detected_recipient else ""
        return {
            "success": False,
            "requires_permission": True,
            "action_type": "whatsapp_draft",
            "target": "send_message",
            "param": "enter",
            "expected_recipient": expected_recip,
            "expected_draft": message,
            "expected_hwnd": wa_hwnd,
            "expected_control_name": msg_ctrl.get("name", ""),
            "draft_verified": verified_draft,
            "detected_recipient": detected_recipient,
            "message": f"I've opened {target_label}'s chat{recipient_note} and drafted that message for you. Please check your screen—shall I hit send?",
        }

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
    def whatsapp_open(self, contact_name: str) -> dict:
        """Brings WhatsApp to foreground and searches for the contact/group name."""
        contact = (contact_name or "").strip()
        if not contact:
            return self.open_application("WhatsApp")

        logger.info("📱 Opening WhatsApp chat...")
        self.open_application("WhatsApp")
        time.sleep(0.4)
        self._bring_window_to_foreground("WhatsApp")
        time.sleep(0.3)
        self.press_hotkey("ctrl+f")
        time.sleep(0.3)
        self.press_hotkey("ctrl+a")
        time.sleep(0.1)
        self._press_key(VK_BACK)
        time.sleep(0.1)
        self.type_text(contact, press_enter=False)
        time.sleep(0.6)
        self._press_key(VK_DOWN)
        time.sleep(0.2)
        self._press_key(VK_RETURN)
        time.sleep(0.3)
        return {"success": True, "message": f"Opened {contact}'s chat in WhatsApp."}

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
        # Always draft and verify typing first — permission to draft (e.g. past taint)
        # NEVER implicitly presses Enter; sending requires a separate send confirmation.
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
            "message": "I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?",
        }
