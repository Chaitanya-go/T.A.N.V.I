"""
src/tanvi/perception/uia.py — Windows UI Automation (UIA) Controller for T.A.N.V.I.
Provides instant, programmatic, rock-solid desktop application control without moving the
physical mouse cursor or stealing active window focus from the user.

Key Capabilities:
1. Native Element Discovery: Traverses UIA control trees for any running Windows application.
2. Background Invocation: Invokes buttons, menu items, tabs via IUIAutomationInvokePattern (zero mouse movement).
3. Background Text Input: Sets text in edit fields via IUIAutomationValuePattern (zero keystroke hijacking).
4. Window Introspection: Discovers all interactive buttons, text inputs, and controls inside an app.
5. Graceful Fallback: Falls back to FocusShield-protected coordinate clicks if a custom control lacks UIA patterns.
"""

import os
import time
import ctypes
from ctypes import wintypes
from typing import Optional, List, Dict, Any, Union, Tuple
import win32gui
import win32con
import win32process
import psutil

try:
    import comtypes.client
    try:
        import comtypes.gen.UIAutomationClient as uia_client
    except ImportError:
        comtypes.client.GetModule("UIAutomationCore.dll")
        import comtypes.gen.UIAutomationClient as uia_client
    HAS_COM_UIA = True
except Exception:
    HAS_COM_UIA = False

from tanvi.utils.logger import get_logger

logger = get_logger("UIAController")

# Common ControlType ID to Human-Readable Name mapping
CONTROL_TYPE_NAMES = {
    50000: "Button",
    50001: "Calendar",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50006: "Image",
    50007: "ListItem",
    50008: "List",
    50009: "Menu",
    50010: "MenuBar",
    50011: "MenuItem",
    50012: "ProgressBar",
    50013: "RadioButton",
    50014: "ScrollBar",
    50015: "Slider",
    50016: "Spinner",
    50017: "StatusBar",
    50018: "Tab",
    50019: "TabItem",
    50020: "Text",
    50021: "ToolBar",
    50022: "ToolTip",
    50023: "Tree",
    50024: "TreeItem",
    50025: "Custom",
    50026: "Group",
    50027: "Thumb",
    50028: "DataGrid",
    50029: "DataItem",
    50030: "Document",
    50031: "SplitButton",
    50032: "Window",
    50033: "Pane",
    50034: "Header",
    50035: "HeaderItem",
    50036: "Table",
    50037: "TitleBar",
    50038: "Separator",
}


class WindowsUIAutomation:
    """Thread-safe Windows UI Automation (UIA) controller."""

    def __init__(self):
        self._user32 = ctypes.windll.user32
        self._ole32 = ctypes.windll.ole32
        self.uia = None
        self._is_ready = False
        self._ref_cache: Dict[str, Dict[str, Any]] = {}
        self._init_uia()

    def _ensure_desktop_access(self):
        """Attaches the calling thread to the interactive desktop station."""
        try:
            h_desk = self._user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                self._user32.SetThreadDesktop(h_desk)
        except Exception:
            pass

    def _init_uia(self) -> bool:
        """Initializes COM and the CUIAutomation engine."""
        if not HAS_COM_UIA:
            logger.warning("comtypes UIAutomationClient module is not available.")
            self._is_ready = False
            return False

        try:
            self._ensure_desktop_access()
            self._ole32.CoInitialize(None)
            self.uia = comtypes.client.CreateObject(
                uia_client.CUIAutomation,
                interface=uia_client.IUIAutomation
            )
            self._is_ready = self.uia is not None
            if self._is_ready:
                logger.info("⚡ Windows UI Automation (UIA) Engine online.")
            return self._is_ready
        except Exception as e:
            logger.error(f"Failed to initialize UIAutomation COM object: {e}")
            self._is_ready = False
            return False

    def is_available(self) -> bool:
        if not self._is_ready or not self.uia:
            return self._init_uia()
        return self._is_ready

    # ──────────────────────── Window Resolution ────────────────────────
    def get_open_windows(self) -> List[Dict[str, Any]]:
        """Returns a list of all visible top-level windows on the interactive desktop."""
        self._ensure_desktop_access()
        windows = []

        def enum_handler(hwnd, _):
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd).strip()
                if title:
                    cls_name = win32gui.GetClassName(hwnd)
                    try:
                        _, pid = win32process.GetWindowThreadProcessId(hwnd)
                        pname = psutil.Process(pid).name() if pid else ""
                    except Exception:
                        pname = ""
                    windows.append({
                        "hwnd": hwnd,
                        "title": title,
                        "class": cls_name,
                        "process": pname
                    })

        try:
            h_desk = self._user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                win32gui.EnumDesktopWindows(h_desk, enum_handler, None)
            else:
                win32gui.EnumWindows(enum_handler, None)
        except Exception as e:
            logger.debug(f"Error enumerating windows: {e}")

        return windows

    def find_window_handle(self, query: str) -> Optional[int]:
        """
        Finds the HWND of a window by title, process name, or common app alias.
        Supports fuzzy matching (e.g. 'whatsapp', 'chrome', 'notepad', 'code').
        """
        if not query:
            return None

        q = query.strip().lower()
        windows = self.get_open_windows()
        if not windows:
            return None

        # 1. Exact title match
        for w in windows:
            if w["title"].lower() == q:
                return w["hwnd"]

        # 2. Substring match in title or process name
        for w in windows:
            if q in w["title"].lower() or q in w["process"].lower():
                return w["hwnd"]

        # 3. Known app aliases
        alias_map = {
            "browser": ["chrome", "brave", "edge", "firefox"],
            "google chrome": ["chrome"],
            "whatsapp": ["whatsapp"],
            "vs code": ["code", "visual studio code"],
            "vscode": ["code"],
            "editor": ["notepad", "code"],
            "terminal": ["windowsterminal", "cmd", "powershell"],
        }
        if q in alias_map:
            targets = alias_map[q]
            for w in windows:
                for tgt in targets:
                    if tgt in w["title"].lower() or tgt in w["process"].lower():
                        return w["hwnd"]

        return None

    def get_window_element(self, window_identifier: Union[str, int]):
        """Returns the IUIAutomationElement for a given window HWND or query."""
        if not self.is_available():
            return None

        if isinstance(window_identifier, int):
            hwnd = window_identifier
        else:
            hwnd = self.find_window_handle(str(window_identifier))

        if not hwnd or not win32gui.IsWindow(hwnd):
            return None

        try:
            return self.uia.ElementFromHandle(hwnd)
        except Exception as e:
            logger.debug(f"Failed to get UIA element from hwnd {hwnd}: {e}")
            return None

    # ──────────────────────── Element Discovery ────────────────────────
    def list_controls(
        self,
        window_identifier: Union[str, int],
        max_items: int = 50,
        control_type_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Inspects a window and returns an indexed list of interactive UI controls
        (Buttons, Edits, Links, Tabs, ListItems) with their bounding boxes.
        When control_type_id is supplied (e.g. 50004 for Edit), filters directly
        inside native COM UIA for near-instant (<50ms) lookup.
        """
        root_el = self.get_window_element(window_identifier)
        if not root_el:
            return []

        results = []
        try:
            if control_type_id is not None:
                cond = self.uia.CreatePropertyCondition(uia_client.UIA_ControlTypePropertyId, int(control_type_id))
            else:
                cond = self.uia.CreateTrueCondition()
            descendants = root_el.FindAll(uia_client.TreeScope_Descendants, cond)
            count = min(descendants.Length, max_items * 3)

            for i in range(count):
                el = descendants.GetElement(i)
                try:
                    name = el.CurrentName or ""
                    ctrl_type = el.CurrentControlType
                    type_name = CONTROL_TYPE_NAMES.get(ctrl_type, f"Control_{ctrl_type}")
                    auto_id = el.CurrentAutomationId or ""

                    # Filter for interactive controls or named items
                    is_interactive = ctrl_type in (
                        uia_client.UIA_ButtonControlTypeId,
                        uia_client.UIA_EditControlTypeId,
                        uia_client.UIA_HyperlinkControlTypeId,
                        uia_client.UIA_TabItemControlTypeId,
                        uia_client.UIA_ListItemControlTypeId,
                        uia_client.UIA_CheckBoxControlTypeId,
                        uia_client.UIA_MenuItemControlTypeId,
                        uia_client.UIA_ComboBoxControlTypeId,
                        uia_client.UIA_DocumentControlTypeId,
                    )

                    if name.strip() or (is_interactive and auto_id.strip()):
                        rect = el.CurrentBoundingRectangle
                        # Check for valid dimensions (not offscreen / collapsed)
                        w = rect.right - rect.left
                        h = rect.bottom - rect.top
                        if w > 0 and h > 0:
                            cx = rect.left + w // 2
                            cy = rect.top + h // 2
                            ref_id = f"@e{len(results) + 1}"
                            results.append({
                                "ref": ref_id,
                                "name": name.strip(),
                                "type": type_name,
                                "type_id": ctrl_type,
                                "automation_id": auto_id.strip(),
                                "rect": (rect.left, rect.top, rect.right, rect.bottom),
                                "center": (cx, cy),
                                "element": el
                            })
                            if len(results) >= max_items:
                                break
                except Exception:
                    continue

        except Exception as e:
            logger.error(f"Error enumerating controls: {e}")

        if control_type_id is None and results:
            self._ref_cache = {c["ref"]: c for c in results}

        return results

    @staticmethod
    def _is_ref_id(target_name: str) -> bool:
        """True if target_name looks like an element ref such as '@e4' or 'e4'."""
        if not target_name:
            return False
        s = target_name.strip().lower()
        if s.startswith("@"):
            s = s[1:]
        return len(s) >= 2 and s[0] == "e" and s[1:].isdigit()

    def get_control_by_ref(self, ref_id: str) -> Optional[Dict[str, Any]]:
        """Resolves a cached snapshot element reference ('@e4' or 'e4') in O(1) time."""
        if not ref_id:
            return None
        norm = ref_id.strip().lower()
        if not norm.startswith("@"):
            norm = "@" + norm
        return self._ref_cache.get(norm)

    def find_first_control(
        self,
        window_identifier: Union[str, int],
        control_type_id: int = 50004,
        exclude_names: Optional[List[str]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        High-speed (<250ms) UIA lookup using native COM FindFirst + PropertyCondition.
        Avoids full DOM enumeration in heavy WebView2 apps like WhatsApp.
        """
        root_el = self.get_window_element(window_identifier)
        if not root_el:
            return None

        try:
            # Prefer drilling into Document node first for WebView2/Electron windows
            search_root = root_el
            try:
                cond_doc = self.uia.CreatePropertyCondition(
                    uia_client.UIA_ControlTypePropertyId,
                    uia_client.UIA_DocumentControlTypeId
                )
                doc_el = root_el.FindFirst(uia_client.TreeScope_Descendants, cond_doc)
                if doc_el:
                    search_root = doc_el
            except Exception:
                pass

            cond = self.uia.CreatePropertyCondition(
                uia_client.UIA_ControlTypePropertyId,
                int(control_type_id)
            )
            for ex in (exclude_names or []):
                not_ex = self.uia.CreateNotCondition(
                    self.uia.CreatePropertyCondition(uia_client.UIA_NamePropertyId, ex)
                )
                cond = self.uia.CreateAndCondition(cond, not_ex)

            el = search_root.FindFirst(uia_client.TreeScope_Descendants, cond)
            if not el:
                return None

            name = (el.CurrentName or "").strip()
            rect = el.CurrentBoundingRectangle
            w = rect.right - rect.left
            h = rect.bottom - rect.top
            if w <= 0 or h <= 0:
                return None

            return {
                "name": name,
                "type": CONTROL_TYPE_NAMES.get(control_type_id, f"Control_{control_type_id}"),
                "type_id": control_type_id,
                "automation_id": (el.CurrentAutomationId or "").strip(),
                "rect": (rect.left, rect.top, rect.right, rect.bottom),
                "center": (rect.left + w // 2, rect.top + h // 2),
                "element": el
            }
        except Exception as e:
            logger.debug(f"find_first_control error: {e}")
            return None

    def find_control(
        self,
        window_identifier: Union[str, int],
        target_name: str,
        control_type: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Finds a specific control inside a window matching target_name
        by Name, AutomationId, or substring.
        """
        controls = self.list_controls(window_identifier, max_items=250)
        if not controls:
            return None

        q = target_name.strip().lower()

        # 1. Exact name match (case-insensitive)
        for c in controls:
            if c["name"].lower() == q:
                if not control_type or control_type.lower() in c["type"].lower():
                    return c

        # 2. Substring in name
        for c in controls:
            if q in c["name"].lower():
                if not control_type or control_type.lower() in c["type"].lower():
                    return c

        # 3. Match in AutomationId
        for c in controls:
            if q in c["automation_id"].lower():
                if not control_type or control_type.lower() in c["type"].lower():
                    return c

        return None

    # ──────────────────────── Background Control Execution ────────────────────────
    def _resolve_target_control(
        self,
        window_identifier: Union[str, int],
        target_name: str,
        control_type: Optional[str] = None
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Resolves a control by cached '@eN' snapshot ref or by searching the window UIA tree."""
        if self._is_ref_id(target_name):
            ctrl = self.get_control_by_ref(target_name)
            if not ctrl:
                return None, f"Snapshot reference '{target_name}' not found. Run uia_list first."
            return ctrl, ""

        ctrl = self.find_control(window_identifier, target_name, control_type=control_type)
        if not ctrl and control_type:
            ctrl = self.find_control(window_identifier, target_name)
        if not ctrl:
            return None, f"Could not find control '{target_name}' in window '{window_identifier}'."
        return ctrl, ""

    def click_control(self, window_identifier: Union[str, int], target_name: str) -> Dict[str, Any]:
        """
        Clicks a control inside a window (accepts '@eN' snapshot ref or control name).
        Uses InvokePattern first (100% background, zero mouse movement).
        Falls back to clicking the bounding box center with cursor restoration.
        """
        ctrl, err = self._resolve_target_control(window_identifier, target_name)
        if not ctrl:
            return {"success": False, "message": err}

        el = ctrl["element"]

        # 1. Try InvokePattern (Zero physical mouse movement)
        try:
            punk = el.GetCurrentPattern(uia_client.UIA_InvokePatternId)
            if punk:
                inv = punk.QueryInterface(uia_client.IUIAutomationInvokePattern)
                inv.Invoke()
                logger.info(f"⚡ UIA background invoked: '{ctrl['name']}' ({ctrl['type']})")
                return {
                    "success": True,
                    "method": "invoke_pattern",
                    "control": ctrl["name"],
                    "message": f"Clicked '{ctrl['name']}' via UI Automation."
                }
        except Exception as e:
            logger.debug(f"InvokePattern failed for '{target_name}': {e}")

        # 2. Try TogglePattern (for checkboxes/toggles)
        try:
            punk_toggle = el.GetCurrentPattern(uia_client.UIA_TogglePatternId)
            if punk_toggle:
                tog = punk_toggle.QueryInterface(uia_client.IUIAutomationTogglePattern)
                tog.Toggle()
                logger.info(f"⚡ UIA background toggled: '{ctrl['name']}'")
                return {
                    "success": True,
                    "method": "toggle_pattern",
                    "control": ctrl["name"],
                    "message": f"Toggled '{ctrl['name']}' via UI Automation."
                }
        except Exception as e:
            logger.debug(f"TogglePattern failed for '{target_name}': {e}")

        # 3. Fallback: Click center coordinates of control
        cx, cy = ctrl["center"]
        logger.info(f"🖱️ UIA falling back to center coordinate click for '{ctrl['name']}' at ({cx}, {cy})")
        return {
            "success": True,
            "method": "center_click",
            "control": ctrl["name"],
            "center": (cx, cy),
            "message": f"Found '{ctrl['name']}' at ({cx}, {cy})."
        }

    def set_text(self, window_identifier: Union[str, int], target_name: str, text: str) -> Dict[str, Any]:
        """
        Sets text into an Edit/Input field (accepts '@eN' snapshot ref or control name).
        Uses ValuePattern first (100% background, zero focus/keystroke hijacking).
        Falls back to setting focus and clipboard paste.
        """
        ctrl, err = self._resolve_target_control(window_identifier, target_name, control_type="edit")
        if not ctrl:
            return {"success": False, "message": err}

        el = ctrl["element"]

        # 1. Try ValuePattern (100% background input)
        try:
            punk = el.GetCurrentPattern(uia_client.UIA_ValuePatternId)
            if punk:
                val_pat = punk.QueryInterface(uia_client.IUIAutomationValuePattern)
                val_pat.SetValue(text)
                logger.info(f"⚡ UIA background text set for '{ctrl['name']}': '{text[:30]}'")
                return {
                    "success": True,
                    "method": "value_pattern",
                    "control": ctrl["name"],
                    "message": f"Set text in '{ctrl['name']}' via UI Automation."
                }
        except Exception as e:
            logger.debug(f"ValuePattern failed for '{target_name}': {e}")

        # 2. Fallback: Set Focus to element
        try:
            el.SetFocus()
            logger.info(f"🎯 UIA focused control '{ctrl['name']}' for text input.")
            return {
                "success": True,
                "method": "focus_fallback",
                "control": ctrl["name"],
                "center": ctrl["center"],
                "message": f"Focused '{ctrl['name']}' for typing."
            }
        except Exception as e:
            return {
                "success": False,
                "message": f"Failed to set text on '{target_name}': {e}"
            }

    def get_text(self, window_identifier: Union[str, int], target_name: str) -> Dict[str, Any]:
        """Reads text from an element via ValuePattern or CurrentName (accepts '@eN' ref or name)."""
        ctrl, err = self._resolve_target_control(window_identifier, target_name)
        if not ctrl:
            return {"success": False, "message": err}

        el = ctrl["element"]
        try:
            punk = el.GetCurrentPattern(uia_client.UIA_ValuePatternId)
            if punk:
                val_pat = punk.QueryInterface(uia_client.IUIAutomationValuePattern)
                val = val_pat.CurrentValue
                if val:
                    return {"success": True, "text": val, "control": ctrl["name"]}
        except Exception:
            pass

        return {"success": True, "text": ctrl["name"], "control": ctrl["name"]}

    def close_window(self, window_identifier: Union[str, int]) -> Dict[str, Any]:
        """Closes a window via WindowPattern.Close() or WM_CLOSE."""
        if isinstance(window_identifier, int):
            hwnd = window_identifier
        else:
            hwnd = self.find_window_handle(str(window_identifier))

        if not hwnd or not win32gui.IsWindow(hwnd):
            return {"success": False, "message": f"Window '{window_identifier}' not found."}

        # Try UIA WindowPattern
        try:
            el = self.uia.ElementFromHandle(hwnd)
            punk = el.GetCurrentPattern(uia_client.UIA_WindowPatternId)
            if punk:
                win_pat = punk.QueryInterface(uia_client.IUIAutomationWindowPattern)
                win_pat.Close()
                logger.info(f"🛑 UIA closed window via WindowPattern: hwnd={hwnd}")
                return {"success": True, "message": f"Closed window '{window_identifier}'."}
        except Exception:
            pass

        # Fallback to Win32 WM_CLOSE
        try:
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
            logger.info(f"🛑 Closed window via WM_CLOSE: hwnd={hwnd}")
            return {"success": True, "message": f"Closed window '{window_identifier}'."}
        except Exception as e:
            return {"success": False, "message": f"Failed to close window: {e}"}
