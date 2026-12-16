"""
modules/hands_pkg/controller.py — Composed DesktopController backed by GLOBAL_ACTION_REGISTRY.
"""

import inspect
import threading

from modules.action_registry import GLOBAL_ACTION_REGISTRY
from modules.hands_pkg.apps import AppsMixin
from modules.hands_pkg.common import _user32, logger
from modules.hands_pkg.documents import DocumentsMixin
from modules.hands_pkg.files import FilesMixin
from modules.hands_pkg.input_ctrl import InputMixin
from modules.hands_pkg.messaging import MessagingMixin
from modules.hands_pkg.system import SystemMixin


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
                from modules.uia_controller import WindowsUIAutomation
                self.uia = WindowsUIAutomation()
            except Exception as e:
                logger.warning(f"UIA initialization fallback: {e}")
                self.uia = None

        logger.info("Desktop Controller (Hands) online with UIA, Focus Shield, Local Vision & Recycle Bin Safety Net.")

    def execute_action(self, action_string: str, confirmed: bool = False) -> dict:
        """
        Routes an '<ACTION>type: parameter</ACTION>' or native tool invocation
        through GLOBAL_ACTION_REGISTRY to the matching domain handler.
        """
        action_string = (action_string or "").strip()
        if ":" in action_string:
            action_type, param = action_string.split(":", 1)
            action_type = action_type.strip().lower()
            param = param.strip()
        else:
            action_type = action_string.strip().lower()
            param = ""

        logger.info(f"🤖 Executing action: type='{action_type}', param='{param}', confirmed={confirmed}")

        spec = GLOBAL_ACTION_REGISTRY.get(action_type)
        if not spec:
            return {"success": False, "message": f"Unknown action type '{action_type}'."}

        handler = getattr(self, spec.handler_name, None)
        if not handler:
            return {"success": False, "message": f"Handler missing for action '{spec.name}'."}

        sig = inspect.signature(handler)
        kwargs = {}
        if "confirmed" in sig.parameters:
            kwargs["confirmed"] = confirmed

        if spec.param_name == "":
            return handler(**kwargs)
        return handler(param, **kwargs)
