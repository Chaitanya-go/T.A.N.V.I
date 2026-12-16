"""
modules/hands.py — Backward-Compatible Facade for Modular DesktopController (`modules/hands_pkg`).
"""

from modules.hands_pkg import (  # noqa: F401
    APP_LOOKUP,
    DANGEROUS_FILE_EXTENSIONS,
    DANGEROUS_HOTKEYS,
    DANGEROUS_SHELL_APPS,
    DANGEROUS_SHELL_FLAGS,
    DesktopController,
    FocusShield,
    PROJECT_ROOT,
    PROTECTED_PROJECT_FILES,
    PROTECTED_PROJECT_PREFIXES,
    PROTECTED_ROOT_PATHS,
    VK_DOWN,
    VK_ESCAPE,
    VK_RETURN,
    VK_TAB,
    is_protected_path,
    normalize_hotkey,
    send_to_recycle_bin,
    set_clipboard,
)
