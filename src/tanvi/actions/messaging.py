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
import urllib.parse
import webbrowser

from tanvi.actions.registry import action
from tanvi.actions.common import VK_BACK, VK_DOWN, VK_RETURN, logger


_UNKNOWN_RECIPIENTS = {"unknown", "unknown recipient", "recipient", ""}


def _tokenize_name(name: str) -> list:
    """Splits a Unicode name on whitespace/punctuation cleanly without stripping non-ASCII letters."""
    return [t for t in re.split(r"[\s,.;:!?()\[\]{}<>/\\|\"'`—–-]+", (name or "").casefold().strip()) if t]


def _recipients_match(expected: str, detected: str) -> bool:
    """Unicode-aware whole-token recipient matching (never substring inside another word)."""
    exp_tokens = _tokenize_name(expected)
    det_tokens = _tokenize_name(detected)
    exp_clean = " ".join(exp_tokens)
    det_clean = " ".join(det_tokens)
    if not exp_tokens or not det_tokens:
        return False
    if exp_clean in _UNKNOWN_RECIPIENTS or det_clean in _UNKNOWN_RECIPIENTS:
        return False
    if exp_tokens == det_tokens:
        return True
    exp_set = set(exp_tokens)
    det_set = set(det_tokens)
    # Every whole word of the requested contact must appear as a whole word in the detected name (blocks 'Ann' matching 'Joanne' and 'Alex Shah' matching 'Alex Kumar')
    return exp_set <= det_set or (len(det_set) >= 2 and det_set <= exp_set)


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

    def confirm_whatsapp_send(self, expected_recipient: str = "") -> dict:
        """
        Brings WhatsApp back to the foreground, strictly requires WhatsApp to be the
        active foreground window, and requires UIA verification of the active chat
        recipient before pressing Enter to send.
        """
        self._bring_window_to_foreground("WhatsApp")
        time.sleep(0.15)
        win = self.get_active_window()
        fg_title = (win.get("active_title") or "").lower()
        if "whatsapp" not in fg_title:
            return {
                "success": False,
                "message": f"Safety check: Active foreground window is '{win.get('active_title') or 'unknown'}', not WhatsApp. Refusing to send.",
            }

        if not self.uia or not self.uia.is_available():
            return {
                "success": False,
                "message": "Safety check: Windows UI Automation is unavailable to verify the active WhatsApp recipient before sending. Refusing to send.",
            }

        msg_ctrl, detected_recipient, _ = self._inspect_whatsapp_chat_box()
        if not msg_ctrl:
            return {
                "success": False,
                "message": "Safety check: Could not verify the WhatsApp message input box before sending. Cancelled.",
            }
        if expected_recipient and not _recipients_match(expected_recipient, detected_recipient):
            return {
                "success": False,
                "message": f"Safety check: Expected '{expected_recipient}' on WhatsApp, but chat reports '{detected_recipient or 'unknown recipient'}'. Refusing to send.",
            }
        cx, cy = msg_ctrl.get("center", (0, 0))
        if cx and cy:
            self.click_screen(f"raw: {cx}, {cy}")
            time.sleep(0.08)

        self._press_key(VK_RETURN)
        logger.info("⌨️ Confirmed verified send in WhatsApp: pressed Enter.")
        return {"success": True, "message": "Sent! Message has been sent on WhatsApp."}

    @action(
        name="whatsapp_draft",
        aliases=["whatsapp_message", "whatsapp_send", "whatsapp"],
        risk="high",
        read_only=False,
        requires_confirmation=True,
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

        # Drafting NEVER implicitly sends (even when approved past taint via confirmed=True);
        # sending happens exclusively through confirm_whatsapp_send().
        logger.info(f"📱 Navigating WhatsApp to draft message for '{contact}'...")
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
            logger.warning(f"🛡️ Recipient mismatch: requested '{contact}', UIA detected '{detected_recipient or 'unknown'}'.")
            return {
                "success": False,
                "message": f"Safety check: You asked for '{contact}', but WhatsApp reports '{detected_recipient or 'unknown recipient'}'. Cancelled without drafting.",
            }

        cx, cy = msg_ctrl.get("center", (0, 0))
        self.click_screen(f"raw: {cx}, {cy}")
        time.sleep(0.2)

        verified_draft = False
        if message:
            type_res = self.type_text(message, press_enter=False)
            if isinstance(type_res, dict) and not type_res.get("success", True):
                err = type_res.get("message", "Could not type message into WhatsApp.")
                logger.warning(f"🛡️ WhatsApp draft typing failed: {err}")
                return {"success": False, "message": f"Could not draft WhatsApp message: {err}"}
            logger.info(f"✍️ Drafted message in WhatsApp: '{message}'")
            if message_edit_el is not None and self.uia:
                try:
                    cond_true = self.uia.uia.CreateTrueCondition()
                    sub_nodes = message_edit_el.FindAll(4, cond_true)
                    msg_snippet = message[:20].lower()
                    for i in range(min(sub_nodes.Length, 10)):
                        s_name = (sub_nodes.GetElement(i).CurrentName or "").lower()
                        if msg_snippet in s_name:
                            verified_draft = True
                            break
                except Exception:
                    pass
                if not verified_draft:
                    logger.warning("🛡️ WhatsApp draft verification failed; refusing to ask to send.")
                    return {
                        "success": False,
                        "message": "Could not verify the drafted message in WhatsApp's input box; cancelled before sending.",
                    }

        target_label = contact if (contact and not is_pronoun_or_current) else (detected_recipient or "recipient")
        expected_recip = detected_recipient or (contact if not is_pronoun_or_current else "")
        recipient_note = f" (chat box reports: '{detected_recipient}')" if detected_recipient else ""
        return {
            "success": False,
            "requires_permission": True,
            "action_type": "whatsapp_draft",
            "target": "send_message",
            "param": "enter",
            "expected_recipient": expected_recip,
            "draft_verified": verified_draft,
            "detected_recipient": detected_recipient,
            "message": f"I've opened {target_label}'s chat{recipient_note} and drafted that message for you. Please check your screen—shall I hit send?",
        }

    @action(
        name="whatsapp_open",
        aliases=["open_chat", "whatsapp_chat"],
        risk="medium",
        read_only=False,
        description="Opens WhatsApp and navigates to a specific contact or group chat without typing a message.",
        param_description="Contact or group name",
    )
    def whatsapp_open(self, contact_name: str) -> dict:
        """Brings WhatsApp to foreground and searches for the contact/group name."""
        contact = (contact_name or "").strip()
        if not contact:
            return self.open_application("WhatsApp")

        logger.info(f"📱 Opening WhatsApp chat for '{contact}'...")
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

            logger.info(f"📧 Launched Gmail Compose for '{recipient}' in {used_client} (verified={verified}, active='{active_title}').")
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
        description="Drafts text in the focused window without pressing Enter until the user confirms sending.",
        param_description="Text message to draft and confirm before sending",
    )
    def type_enter_safe(self, param: str, confirmed: bool = False) -> dict:
        if not confirmed:
            type_res = self.type_text(param, press_enter=False)
            if not type_res.get("success"):
                return type_res
            logger.info(f"🛡️ Messaging Safety Net: Drafted '{param[:40]}' without sending. Awaiting confirmation.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "hotkey",
                "target": "send_message",
                "param": "enter",
                "message": "I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?",
            }
        self._press_key(VK_RETURN)
        logger.info("⌨️ Confirmed message send: pressed Enter.")
        return {"success": True, "message": "Message sent."}
