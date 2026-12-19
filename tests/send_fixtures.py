"""
tests/send_fixtures.py — Shared offline fixture giving a hands object a verifiable WhatsApp chat
(UIA available, foreground WhatsApp window, focused message box, readable draft) so tests that
exercise send approvals meet the full send-verification requirements.
"""

from unittest.mock import MagicMock


class _FocusedMessageBox:
    CurrentHasKeyboardFocus = True


def attach_verified_chat(hands, recipient: str = "Alex", draft: str = "hey", hwnd: int = 900, pid: int = 77):
    """Mutates hands in place and returns the shared state dict (edit it to simulate changes)."""
    state = {"recipient": recipient, "draft": draft, "uia": True}
    uia = getattr(hands, "uia", None)
    if not isinstance(uia, MagicMock):
        uia = MagicMock()
        hands.uia = uia
    uia.is_available = lambda: state["uia"]

    def _fg():
        return {
            "success": True,
            "active_hwnd": hwnd,
            "active_pid": pid,
            "active_title": "WhatsApp",
            "active_process": "whatsapp.exe",
            "active_conversation": state["recipient"],
            "uncertain": False,
        }

    hands.get_foreground_window_info = _fg
    hands.get_active_window = _fg
    box = _FocusedMessageBox()
    hands._inspect_whatsapp_chat_box = lambda: (
        {"name": f"Type a message to {state['recipient']}", "center": (900, 900)},
        state["recipient"],
        box,
    )
    hands._read_element_text = lambda _el: state["draft"]
    return state


NOTEPAD_WINDOW = {"hwnd": 4242, "pid": 4343, "title": "Untitled - Notepad", "process": "notepad.exe"}


def attach_verified_launch(hands, window: dict = None):
    """
    Makes open_app report a verified launch of a specific window and keeps that window in the
    foreground, so dependent typing is allowed. Returns a dict whose "window" entry can be swapped
    (e.g. to another editor) to simulate the foreground changing after launch.
    """
    state = {"window": dict(window or NOTEPAD_WINDOW)}
    launched = dict(state["window"])

    def _fg():
        w = state["window"]
        return {
            "success": True,
            "active_hwnd": w["hwnd"],
            "active_pid": w["pid"],
            "active_title": w["title"],
            "active_process": w["process"],
            "uncertain": False,
        }

    hands.get_foreground_window_info = _fg
    hands.get_active_window = _fg
    inner = hands.execute_action

    def _exec(action_call, *args, **kwargs):
        res = inner(action_call, *args, **kwargs)
        if getattr(action_call, "name", "") == "open_app" and isinstance(res, dict) and res.get("success"):
            res = {
                **res,
                "verified": True,
                "window_hwnd": launched["hwnd"],
                "window_pid": launched["pid"],
                "window_process": launched["process"],
            }
        return res

    if isinstance(inner, MagicMock):
        base = inner.side_effect
        rv = inner.return_value

        def _mock_exec(action_call, *args, **kwargs):
            res = base(action_call, *args, **kwargs) if callable(base) else rv
            if getattr(action_call, "name", "") == "open_app" and isinstance(res, dict) and res.get("success"):
                res = {
                    **res,
                    "verified": True,
                    "window_hwnd": launched["hwnd"],
                    "window_pid": launched["pid"],
                    "window_process": launched["process"],
                }
            return res

        inner.side_effect = _mock_exec
    else:
        hands.execute_action = _exec
    return state
