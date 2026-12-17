"""src/tanvi/actions — Modular Desktop Control Package for T.A.N.V.I."""

from tanvi.actions.common import (
    APP_LOOKUP,
    FocusShield,
    PROJECT_ROOT,
    VK_DOWN,
    VK_ESCAPE,
    VK_RETURN,
    VK_TAB,
    send_to_recycle_bin,
    set_clipboard,
)
from tanvi.safety.policy import (
    DANGEROUS_FILE_EXTENSIONS,
    DANGEROUS_HOTKEYS,
    DANGEROUS_SHELL_APPS,
    DANGEROUS_SHELL_FLAGS,
    PROTECTED_PROJECT_FILES,
    PROTECTED_PROJECT_PREFIXES,
    PROTECTED_ROOT_PATHS,
    is_protected_path,
    normalize_hotkey,
)
from tanvi.actions.controller import DesktopController

__all__ = [
    "APP_LOOKUP",
    "DANGEROUS_FILE_EXTENSIONS",
    "DANGEROUS_HOTKEYS",
    "DANGEROUS_SHELL_APPS",
    "DANGEROUS_SHELL_FLAGS",
    "DesktopController",
    "FocusShield",
    "PROJECT_ROOT",
    "PROTECTED_PROJECT_FILES",
    "PROTECTED_PROJECT_PREFIXES",
    "PROTECTED_ROOT_PATHS",
    "VK_DOWN",
    "VK_ESCAPE",
    "VK_RETURN",
    "VK_TAB",
    "is_protected_path",
    "normalize_hotkey",
    "send_to_recycle_bin",
    "set_clipboard",
]
