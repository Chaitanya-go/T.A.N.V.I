"""
src/tanvi/actions/controller.py — Composed DesktopController backed by GLOBAL_ACTION_REGISTRY.
"""

import inspect
import threading

from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.actions.apps import AppsMixin
from tanvi.actions.common import _user32, logger
from tanvi.actions.documents import DocumentsMixin
from tanvi.actions.files import FilesMixin
from tanvi.actions.input_ctrl import InputMixin
from tanvi.actions.messaging import MessagingMixin
from tanvi.actions.system import SystemMixin


class DesktopController(
    AppsMixin,
    InputMixin,
    FilesMixin,
    DocumentsMixin,
    MessagingMixin,
    SystemMixin,
):
    def __init__(
        self,
        notify_callback=None,
        local_vision=None,
        multitasking_shield: bool = True,
        uia=None,
        hud=None,
        user_name: str = "",
    ):
        self.notify_callback = notify_callback
        self.local_vision = local_vision
        self.multitasking_shield = multitasking_shield
        self.hud = hud
        self.user_name = (user_name or "").strip()
        self.active_timers = {}
        self._timer_lock = threading.Lock()
        self._user32 = _user32
        self.registry = GLOBAL_ACTION_REGISTRY

        if uia is not None:
            self.uia = uia
        else:
            try:
                from tanvi.perception.uia import WindowsUIAutomation
                self.uia = WindowsUIAutomation()
            except Exception as e:
                logger.warning(f"UIA initialization fallback: {e}")
                self.uia = None

        logger.info("Desktop Controller (Hands) online with UIA, Focus Shield, Local Vision & Recycle Bin Safety Net.")

    def execute_action(
        self,
        action_string,
        confirmed: bool = False,
        allow_overwrite: bool = False,
        abort_check=None,
        expected_file_identity=None,
        force=None,
        expected_process_pids=None,
        expected_process_create_times=None,
        expected_window_handles=None,
        resume_verified_chat=None,
        unsaved_choice=None,
        dialog_hwnd=None,
    ) -> dict:
        """
        Routes an ActionCall or legacy '<ACTION>type: parameter</ACTION>' string
        through GLOBAL_ACTION_REGISTRY to the matching domain handler.
        """
        from tanvi.actions.call import ActionCall, parse_action

        if abort_check and abort_check():
            return {"success": False, "aborted": True, "message": "Action cancelled before dispatch."}

        call = action_string if isinstance(action_string, ActionCall) else parse_action(action_string)
        action_type = call.name
        param = call.param
        logger.info(
            f"🤖 Executing action: type='{action_type}', id='{call.tool_call_id or 'none'}', "
            f"confirmed={confirmed}, param_len={len(param)}"
        )

        if not call.is_consistent(self.registry):
            logger.warning(f"Rejected inconsistent/malformed ActionCall '{action_type}'.")
            return {"success": False, "message": f"Inconsistent or malformed action call '{action_type}'."}

        spec = call.spec
        if not spec:
            return {"success": False, "message": f"Unknown action type '{action_type}'."}
        if spec.param_required and not param.strip():
            return {"success": False, "message": f"Missing required parameter for action '{spec.name}'."}

        handler = getattr(self, spec.handler_name, None)
        if not handler:
            return {"success": False, "message": f"Handler missing for action '{spec.name}'."}

        sig = inspect.signature(handler)
        kwargs = {}
        if "confirmed" in sig.parameters:
            kwargs["confirmed"] = confirmed
        if "allow_overwrite" in sig.parameters:
            kwargs["allow_overwrite"] = allow_overwrite
        if "abort_check" in sig.parameters and abort_check is not None:
            kwargs["abort_check"] = abort_check
        if "expected_file_identity" in sig.parameters and expected_file_identity is not None:
            kwargs["expected_file_identity"] = expected_file_identity
        if "force" in sig.parameters and force is not None:
            kwargs["force"] = force
        if "expected_process_pids" in sig.parameters and expected_process_pids is not None:
            kwargs["expected_process_pids"] = expected_process_pids
        if "expected_process_create_times" in sig.parameters and expected_process_create_times is not None:
            kwargs["expected_process_create_times"] = expected_process_create_times
        if "expected_window_handles" in sig.parameters and expected_window_handles is not None:
            kwargs["expected_window_handles"] = expected_window_handles
        if "resume_verified_chat" in sig.parameters and resume_verified_chat is not None:
            kwargs["resume_verified_chat"] = resume_verified_chat
        if "unsaved_choice" in sig.parameters and unsaved_choice is not None:
            kwargs["unsaved_choice"] = unsaved_choice
        if "dialog_hwnd" in sig.parameters and dialog_hwnd is not None:
            kwargs["dialog_hwnd"] = dialog_hwnd

        if spec.param_name == "":
            return handler(**kwargs)
        return handler(param, **kwargs)
