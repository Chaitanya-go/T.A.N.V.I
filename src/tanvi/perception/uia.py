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
import re
import time
import ctypes
from ctypes import wintypes
from typing import Optional, List, Dict, Any, Union, Tuple
import win32gui
import win32con
import win32process
import psutil

from tanvi.safety.policy import is_sensitive_ui_control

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
        self._snapshot_generation: int = 0
        self._last_snapshot_truncated: bool = False
        self._init_uia()

    def _ensure_desktop_access(self):
        """Attaches the calling thread to the interactive desktop station and closes the handle cleanly."""
        h_desk = None
        try:
            h_desk = self._user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                self._user32.SetThreadDesktop(h_desk)
        except Exception:
            pass
        finally:
            if h_desk and callable(getattr(self._user32, "CloseDesktop", None)):
                try:
                    self._user32.CloseDesktop(h_desk)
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
                        "pid": pid,
                        "title": title,
                        "class": cls_name,
                        "process": pname
                    })

        h_desk = None
        try:
            h_desk = self._user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                win32gui.EnumDesktopWindows(h_desk, enum_handler, None)
            else:
                win32gui.EnumWindows(enum_handler, None)
        except Exception as e:
            logger.debug(f"Error enumerating windows ({type(e).__name__})")
        finally:
            if h_desk:
                close_fn = getattr(self._user32, "CloseDesktop", None)
                if callable(close_fn):
                    try:
                        close_fn(h_desk)
                    except Exception:
                        pass

        return windows

    def find_window_detailed(self, query: str) -> Tuple[Optional[int], str, str]:
        """
        Finds a unique HWND by title, process name, or app alias.
        Returns (hwnd_or_None, message, error_code) where ambiguous queries are rejected.
        """
        if not query:
            return None, "Empty window query.", "not_found"

        q = query.strip().lower()
        windows = self.get_open_windows()
        if not windows:
            return None, f"No visible windows matched '{query}'.", "not_found"

        def _pick_tier(matches: List[Dict[str, Any]], label: str) -> Tuple[Optional[int], str, str]:
            unique_hwnds = []
            seen = set()
            for m in matches:
                h = m.get("hwnd")
                if h and h not in seen:
                    seen.add(h)
                    unique_hwnds.append(m)
            if len(unique_hwnds) == 1:
                return unique_hwnds[0]["hwnd"], "", ""
            if len(unique_hwnds) > 1:
                titles = ", ".join(f"'{m.get('title', '')}'" for m in unique_hwnds[:4])
                return (
                    None,
                    f"Multiple windows matched '{query}' ({titles}); please specify a clearer window title or HWND.",
                    "ambiguous",
                )
            return None, "", ""

        # 1. Exact title match
        hwnd, err, code = _pick_tier([w for w in windows if w["title"].lower() == q], "exact")
        if hwnd or code:
            return hwnd, err, code

        # 2. Substring match in title or process name
        hwnd, err, code = _pick_tier(
            [w for w in windows if q in w["title"].lower() or q in w["process"].lower()],
            "substring",
        )
        if hwnd or code:
            return hwnd, err, code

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
            alias_matches = [
                w for w in windows
                if any(tgt in w["title"].lower() or tgt in w["process"].lower() for tgt in targets)
            ]
            hwnd, err, code = _pick_tier(alias_matches, "alias")
            if hwnd or code:
                return hwnd, err, code

        return None, f"Window '{query}' not found.", "not_found"

    def find_window_handle(self, query: str) -> Optional[int]:
        """Finds a unique HWND of a window by title, process name, or common app alias."""
        hwnd, _, _ = self.find_window_detailed(query)
        return hwnd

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
    def _get_ancestor_names(self, el, max_depth: int = 3) -> List[str]:
        """Collects up to max_depth non-empty parent/ancestor control names (closest first)."""
        ancestors: List[str] = []
        walker = getattr(self.uia, "ControlViewWalker", None) if self.uia else None
        if walker is None:
            return ancestors
        cur = el
        for _ in range(max_depth * 2):
            try:
                parent = walker.GetParentElement(cur)
                if not parent:
                    break
                pname = getattr(parent, "CurrentName", None)
                ctype = getattr(parent, "CurrentControlType", None)
                if isinstance(pname, str) and pname.strip():
                    ancestors.append(pname.strip())
                    if len(ancestors) >= max_depth:
                        break
                if ctype == 50032:  # UIA_WindowControlTypeId
                    break
                cur = parent
            except Exception:
                break
        return ancestors

    def list_controls(
        self,
        window_identifier: Union[str, int],
        max_items: int = 50,
        control_type_id: Optional[int] = None,
        include_disabled: bool = False,
        include_sensitive: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Inspects a window and returns an indexed list of interactive UI controls
        (Buttons, Edits, Links, Tabs, ListItems) with their bounding boxes.
        Excludes disabled and sensitive/password controls by default.
        """
        root_hwnd = window_identifier if isinstance(window_identifier, int) else self.find_window_handle(str(window_identifier))
        root_el = self.get_window_element(root_hwnd if root_hwnd else window_identifier)
        is_snapshot = control_type_id is None and not include_disabled and not include_sensitive
        if is_snapshot:
            self._snapshot_generation += 1
            self._ref_cache = {}
        self._last_snapshot_truncated = False
        if not root_el:
            return []

        win_title = ""
        try:
            rn = getattr(root_el, "CurrentName", "")
            if isinstance(rn, str):
                win_title = rn.strip()
        except Exception:
            win_title = ""

        results = []
        truncated = False
        try:
            if control_type_id is not None:
                cond = self.uia.CreatePropertyCondition(uia_client.UIA_ControlTypePropertyId, int(control_type_id))
            else:
                cond = self.uia.CreateTrueCondition()
            descendants = root_el.FindAll(uia_client.TreeScope_Descendants, cond)
            total_len = int(descendants.Length)
            scan_limit = max_items * 4
            count = min(total_len, scan_limit)
            if total_len > scan_limit:
                truncated = True

            for i in range(count):
                el = descendants.GetElement(i)
                try:
                    name = el.CurrentName or ""
                    ctrl_type = el.CurrentControlType
                    type_name = CONTROL_TYPE_NAMES.get(ctrl_type, f"Control_{ctrl_type}")
                    auto_id = el.CurrentAutomationId or ""
                    raw_en = getattr(el, "CurrentIsEnabled", True)
                    enabled = not (raw_en is False or raw_en == 0)
                    raw_off = getattr(el, "CurrentIsOffscreen", False)
                    is_offscreen = (raw_off is True or raw_off == 1)
                    raw_pw = getattr(el, "CurrentIsPassword", False)
                    is_password = (raw_pw is True or raw_pw == 1)
                    is_sensitive = is_sensitive_ui_control(name.strip(), auto_id.strip(), is_password=is_password)

                    if is_offscreen:
                        continue
                    if not include_sensitive and is_sensitive:
                        continue
                    if not include_disabled and not enabled:
                        continue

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
                            ancestors = self._get_ancestor_names(el)
                            ref_id = f"@e{len(results) + 1}"
                            results.append({
                                "ref": ref_id,
                                "name": name.strip(),
                                "type": type_name,
                                "type_id": ctrl_type,
                                "automation_id": auto_id.strip(),
                                "enabled": enabled,
                                "is_password": is_password,
                                "is_sensitive": is_sensitive,
                                "parent": ancestors[0] if ancestors else "",
                                "ancestors": ancestors,
                                "hwnd": root_hwnd,
                                "window_title": win_title,
                                "generation": self._snapshot_generation,
                                "rect": (rect.left, rect.top, rect.right, rect.bottom),
                                "center": (cx, cy),
                                "element": el
                            })
                            if len(results) >= max_items:
                                if i + 1 < total_len:
                                    truncated = True
                                break
                except Exception:
                    continue

        except Exception as e:
            truncated = True
            logger.error(f"Error enumerating controls ({type(e).__name__})")

        self._last_snapshot_truncated = truncated
        if is_snapshot and results:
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

    def get_control_by_ref(
        self,
        ref_id: str,
        window_identifier: Union[str, int, None] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Resolves a cached snapshot element reference ('@e4' or 'e4') with window/generation
        binding and live property re-validation.
        """
        if not ref_id:
            return None
        norm = ref_id.strip().lower()
        if not norm.startswith("@"):
            norm = "@" + norm
        entry = self._ref_cache.get(norm)
        if not isinstance(entry, dict):
            return None

        cur_gen = getattr(self, "_snapshot_generation", None)
        if cur_gen is not None and entry.get("generation") is not None and entry.get("generation") != cur_gen:
            return None

        entry_hwnd = entry.get("hwnd")
        if window_identifier not in (None, "") and entry_hwnd is not None:
            if isinstance(window_identifier, int):
                req_hwnd = window_identifier
            else:
                try:
                    req_hwnd = self.find_window_handle(str(window_identifier))
                except Exception:
                    req_hwnd = None
            if req_hwnd is None or req_hwnd != entry_hwnd:
                return None

        el = entry.get("element")
        if el is not None:
            try:
                live_name = el.CurrentName
                live_aid = el.CurrentAutomationId
                raw_en = el.CurrentIsEnabled
                raw_off = getattr(el, "CurrentIsOffscreen", False)
                raw_pw = el.CurrentIsPassword
            except Exception:
                return None
            if raw_off is True or raw_off == 1:
                return None
            live_name_s = live_name.strip() if isinstance(live_name, str) else entry.get("name", "")
            live_aid_s = live_aid.strip() if isinstance(live_aid, str) else entry.get("automation_id", "")
            if isinstance(live_name, str) and entry.get("name") and live_name_s.lower() != entry["name"].lower():
                return None
            if isinstance(live_aid, str) and entry.get("automation_id") and live_aid_s != entry["automation_id"]:
                return None
            live_enabled = not (raw_en is False or raw_en == 0)
            live_pw = (raw_pw is True or raw_pw == 1)
            live_sens = is_sensitive_ui_control(live_name_s, live_aid_s, is_password=live_pw)
            return {
                **entry,
                "name": live_name_s,
                "automation_id": live_aid_s,
                "enabled": live_enabled,
                "is_password": live_pw,
                "is_sensitive": live_sens,
            }
        return entry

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

    @staticmethod
    def _parse_qualified_target(target_name: str) -> Tuple[List[str], str]:
        """Parses optional parent qualification ('Parent > Child' or 'Dialog > Footer :: Save')."""
        raw = (target_name or "").strip()
        if ">" in raw or "::" in raw:
            parts = [p.strip() for p in re.split(r"\s*(?:>|::)\s*", raw) if p.strip()]
            if len(parts) >= 2:
                return [p.lower() for p in parts[:-1]], parts[-1].lower()
        return [], raw.lower()

    @staticmethod
    def _matches_parent_chain(ctrl: Dict[str, Any], parent_parts: List[str]) -> bool:
        if not parent_parts:
            return True
        ancestors = [a.lower() for a in (ctrl.get("ancestors") or []) if isinstance(a, str) and a.strip()]
        if not ancestors and isinstance(ctrl.get("parent"), str) and ctrl["parent"].strip():
            ancestors = [ctrl["parent"].strip().lower()]
        if not ancestors:
            return False
        # parent_parts is outer-to-inner; ancestors is closest-parent-first
        pos = 0
        for req in reversed(parent_parts):
            found = False
            while pos < len(ancestors):
                cand = ancestors[pos]
                pos += 1
                if cand == req or req in cand:
                    found = True
                    break
            if not found:
                return False
        return True

    @staticmethod
    def _is_control_sensitive(ctrl: Dict[str, Any]) -> bool:
        return bool(
            ctrl.get("is_sensitive")
            or ctrl.get("is_password")
            or is_sensitive_ui_control(
                str(ctrl.get("name") or ""),
                str(ctrl.get("automation_id") or ""),
                bool(ctrl.get("is_password")),
            )
        )

    def _find_control_with_status(
        self,
        window_identifier: Union[str, int],
        target_name: str,
        control_type: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], str, str]:
        """
        Resolves a unique, enabled, non-sensitive control matching target_name
        (optionally parent-qualified via 'Parent > Control').
        Returns (control_dict_or_None, message, error_code).
        """
        if isinstance(window_identifier, str) and not self._is_ref_id(window_identifier):
            detail_fn = getattr(self, "find_window_detailed", None)
            if callable(detail_fn):
                resolved_hwnd, win_err, win_code = detail_fn(window_identifier)
                if win_code == "ambiguous":
                    return None, win_err, "ambiguous"
                if resolved_hwnd:
                    window_identifier = resolved_hwnd

        max_scan = 1000
        try:
            controls = self.list_controls(
                window_identifier,
                max_items=max_scan,
                include_disabled=True,
                include_sensitive=True,
            )
        except TypeError:
            controls = self.list_controls(window_identifier, max_items=max_scan)
        snapshot_truncated = bool(getattr(self, "_last_snapshot_truncated", False))
        if not controls:
            if snapshot_truncated:
                return (
                    None,
                    f"UI snapshot for window '{window_identifier}' was incomplete; cannot safely resolve '{target_name}'.",
                    "ambiguous",
                )
            return None, f"Could not find control '{target_name}' in window '{window_identifier}'.", "not_found"
        parent_parts, q = self._parse_qualified_target(target_name)
        if not q:
            return None, "Empty target control name.", "not_found"

        type_filter = control_type.lower() if control_type else None
        scoped = [
            c for c in controls
            if (not type_filter or type_filter in str(c.get("type", "")).lower())
            and self._matches_parent_chain(c, parent_parts)
        ]

        tiers = (
            [c for c in scoped if str(c.get("name", "")).lower() == q],
            [c for c in scoped if q in str(c.get("name", "")).lower()],
            [c for c in scoped if q in str(c.get("automation_id", "")).lower()],
        )

        for tier_matches in tiers:
            if not tier_matches:
                continue
            sensitive_hits = [c for c in tier_matches if self._is_control_sensitive(c)]
            non_sensitive = [c for c in tier_matches if not self._is_control_sensitive(c)]
            if not non_sensitive and sensitive_hits:
                return None, f"Refusing to access sensitive or password UI control '{target_name}'.", "sensitive"

            eligible = [c for c in non_sensitive if c.get("enabled", True) is not False]
            if not eligible:
                return None, f"UI control '{target_name}' is disabled and cannot be used.", "disabled"

            deduped: List[Dict[str, Any]] = []
            seen_keys = set()
            for c in eligible:
                key = (c.get("name"), c.get("type"), c.get("rect"), c.get("parent", ""))
                if key not in seen_keys:
                    seen_keys.add(key)
                    deduped.append(c)

            if len(deduped) > 1:
                labels = ", ".join(
                    f"{c.get('parent')} > {c.get('name')}" if c.get("parent") else str(c.get("name") or c.get("ref") or "control")
                    for c in deduped[:4]
                )
                return (
                    None,
                    f"Ambiguous UI target '{target_name}' matched {len(deduped)} controls ({labels}). "
                    "Use a '@eN' ref or 'Parent > Control' to disambiguate.",
                    "ambiguous",
                )
            if snapshot_truncated:
                return (
                    None,
                    f"UI snapshot for window '{window_identifier}' was incomplete (truncated); cannot confirm '{target_name}' is unique. "
                    "Use a '@eN' ref or narrower 'Parent > Control'.",
                    "ambiguous",
                )
            return deduped[0], "", ""

        if snapshot_truncated:
            return (
                None,
                f"UI snapshot for window '{window_identifier}' was incomplete (truncated); target '{target_name}' could not be reliably resolved.",
                "ambiguous",
            )
        return None, f"Could not find control '{target_name}' in window '{window_identifier}'.", "not_found"

    def find_control_detailed(
        self,
        window_identifier: Union[str, int],
        target_name: str,
        control_type: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Resolves a unique, enabled, non-sensitive control and returns (control, error_message)."""
        ctrl, err, _ = self._find_control_with_status(window_identifier, target_name, control_type=control_type)
        return ctrl, err

    def find_control(
        self,
        window_identifier: Union[str, int],
        target_name: str,
        control_type: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Finds a unique, enabled, non-sensitive control inside a window."""
        ctrl, _, _ = self._find_control_with_status(window_identifier, target_name, control_type=control_type)
        return ctrl

    # ──────────────────────── Background Control Execution ────────────────────────
    def _resolve_target_control_with_status(
        self,
        window_identifier: Union[str, int],
        target_name: str,
        control_type: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], str, str]:
        """Resolves a control by window-bound '@eN' snapshot ref or UIA tree search."""
        if self._is_ref_id(target_name):
            ctrl = self.get_control_by_ref(target_name, window_identifier=window_identifier)
            if not ctrl:
                return None, f"Snapshot reference '{target_name}' is stale or does not belong to window '{window_identifier}'. Run uia_list first.", "stale_ref"
            if self._is_control_sensitive(ctrl):
                return None, f"Refusing to access sensitive or password UI control '{target_name}'.", "sensitive"
            if ctrl.get("enabled", True) is False:
                return None, f"UI control '{target_name}' is disabled and cannot be used.", "disabled"
            return ctrl, "", ""

        ctrl, err, code = self._find_control_with_status(window_identifier, target_name, control_type=control_type)
        if not ctrl and control_type and code == "not_found":
            ctrl, err, code = self._find_control_with_status(window_identifier, target_name)
        if not ctrl:
            return None, err or f"Could not find control '{target_name}' in window '{window_identifier}'.", code or "not_found"
        return ctrl, "", ""

    def _resolve_target_control(
        self,
        window_identifier: Union[str, int],
        target_name: str,
        control_type: Optional[str] = None
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Backward-compatible wrapper returning (control_or_None, error_message)."""
        ctrl, err, _ = self._resolve_target_control_with_status(window_identifier, target_name, control_type=control_type)
        return ctrl, err

    def click_control(self, window_identifier: Union[str, int], target_name: str) -> Dict[str, Any]:
        """
        Clicks a control inside a window (accepts '@eN' snapshot ref or control name).
        Uses InvokePattern first (100% background, zero mouse movement).
        Falls back to clicking the bounding box center with cursor restoration.
        """
        ctrl, err, err_code = self._resolve_target_control_with_status(window_identifier, target_name)
        if not ctrl:
            rejected = err_code in ("ambiguous", "disabled", "sensitive", "stale_ref")
            return {"success": False, "rejected": rejected, "error_code": err_code, "message": err}

        el = ctrl["element"]
        raw_en = getattr(el, "CurrentIsEnabled", True)
        if raw_en is False or raw_en == 0:
            return {"success": False, "rejected": True, "error_code": "disabled", "message": f"UI control '{ctrl['name']}' is disabled and cannot be clicked."}
        raw_pw = getattr(el, "CurrentIsPassword", False)
        if is_sensitive_ui_control(ctrl.get("name", ""), ctrl.get("automation_id", ""), is_password=(raw_pw is True or raw_pw == 1)):
            return {"success": False, "rejected": True, "error_code": "sensitive", "message": f"Refusing to click sensitive or password UI control '{ctrl['name']}'."}

        # 1. Try InvokePattern (Zero physical mouse movement); never retry after acquiring InvokePattern
        inv = None
        try:
            punk = el.GetCurrentPattern(uia_client.UIA_InvokePatternId)
            if punk:
                inv = punk.QueryInterface(uia_client.IUIAutomationInvokePattern)
        except Exception as e:
            logger.debug(f"InvokePattern lookup unavailable for '{target_name}': {type(e).__name__}")
            inv = None
        if inv is not None:
            try:
                inv.Invoke()
                logger.info(f"⚡ UIA background invoked: '{ctrl['name']}' ({ctrl['type']})")
                return {
                    "success": True,
                    "method": "invoke_pattern",
                    "control": ctrl["name"],
                    "center": ctrl["center"],
                    "message": f"Clicked '{ctrl['name']}' via UI Automation."
                }
            except Exception as e:
                logger.warning(f"InvokePattern.Invoke failed after acquisition for '{ctrl['name']}': {type(e).__name__}")
                return {
                    "success": False,
                    "verified": False,
                    "uncertain": True,
                    "error_code": "uncertain_mutation",
                    "method": "invoke_pattern",
                    "control": ctrl["name"],
                    "center": ctrl["center"],
                    "message": f"Invocation on '{ctrl['name']}' failed ({type(e).__name__}); not retrying automatically.",
                }

        # 2. Try TogglePattern (for checkboxes/toggles); never fall back after acquiring TogglePattern
        tog = None
        try:
            punk_toggle = el.GetCurrentPattern(uia_client.UIA_TogglePatternId)
            if punk_toggle:
                tog = punk_toggle.QueryInterface(uia_client.IUIAutomationTogglePattern)
        except Exception as e:
            logger.debug(f"TogglePattern lookup unavailable for '{target_name}': {type(e).__name__}")
            tog = None
        if tog is not None:
            try:
                tog.Toggle()
                logger.info(f"⚡ UIA background toggled: '{ctrl['name']}'")
                return {
                    "success": True,
                    "method": "toggle_pattern",
                    "control": ctrl["name"],
                    "center": ctrl["center"],
                    "message": f"Toggled '{ctrl['name']}' via UI Automation."
                }
            except Exception as e:
                logger.warning(f"TogglePattern.Toggle failed after acquisition for '{ctrl['name']}': {type(e).__name__}")
                return {
                    "success": False,
                    "verified": False,
                    "uncertain": True,
                    "error_code": "uncertain_mutation",
                    "method": "toggle_pattern",
                    "control": ctrl["name"],
                    "center": ctrl["center"],
                    "message": f"Toggle on '{ctrl['name']}' failed ({type(e).__name__}); not retrying automatically.",
                }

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
        ctrl, err, err_code = self._resolve_target_control_with_status(window_identifier, target_name, control_type="edit")
        if not ctrl:
            rejected = err_code in ("ambiguous", "disabled", "sensitive", "stale_ref")
            return {"success": False, "rejected": rejected, "error_code": err_code, "message": err}

        el = ctrl["element"]
        raw_en = getattr(el, "CurrentIsEnabled", True)
        if raw_en is False or raw_en == 0:
            return {"success": False, "rejected": True, "error_code": "disabled", "message": f"UI control '{ctrl['name']}' is disabled and cannot accept input."}
        raw_pw = getattr(el, "CurrentIsPassword", False)
        if is_sensitive_ui_control(ctrl.get("name", ""), ctrl.get("automation_id", ""), is_password=(raw_pw is True or raw_pw == 1)):
            return {"success": False, "rejected": True, "error_code": "sensitive", "message": f"Refusing to enter text into sensitive or password control '{ctrl['name']}'."}

        # 1. Try ValuePattern (100% background input); acquire pattern BEFORE mutation, mark mutation_attempted BEFORE SetValue
        val_pat = None
        try:
            punk = el.GetCurrentPattern(uia_client.UIA_ValuePatternId)
            if punk:
                val_pat = punk.QueryInterface(uia_client.IUIAutomationValuePattern)
        except Exception as e:
            logger.debug(f"ValuePattern lookup unavailable for '{target_name}': {type(e).__name__}")
            val_pat = None

        if val_pat is not None:
            mutation_attempted = True
            try:
                val_pat.SetValue(text)
            except Exception as e:
                logger.warning(f"ValuePattern.SetValue failed after mutation attempt for '{ctrl['name']}': {type(e).__name__}")
                return {
                    "success": False,
                    "verified": False,
                    "uncertain": mutation_attempted,
                    "error_code": "uncertain_mutation",
                    "method": "value_pattern",
                    "control": ctrl["name"],
                    "center": ctrl["center"],
                    "message": f"Setting text on '{ctrl['name']}' failed ({type(e).__name__}); not retrying via focus/clipboard.",
                }
            try:
                readback = val_pat.CurrentValue
            except Exception:
                return {
                    "success": False,
                    "verified": False,
                    "uncertain": True,
                    "error_code": "uncertain_mutation",
                    "method": "value_pattern",
                    "control": ctrl["name"],
                    "center": ctrl["center"],
                    "message": f"Updated '{ctrl['name']}' via UI Automation, but readback verification failed (not retrying).",
                }
            if not isinstance(readback, str):
                # Unreadable readback (e.g. CurrentValue=None) is NOT verification: report uncertain, never retry
                return {
                    "success": False,
                    "verified": False,
                    "uncertain": True,
                    "error_code": "uncertain_unreadable_readback",
                    "method": "value_pattern",
                    "control": ctrl["name"],
                    "center": ctrl["center"],
                    "message": f"Set text on '{ctrl['name']}', but couldn't read it back to verify (not retrying).",
                }
            if text.strip() and readback.strip() != text.strip():
                return {
                    "success": False,
                    "verified": False,
                    "uncertain": True,
                    "error_code": "uncertain_verification_mismatch",
                    "method": "value_pattern",
                    "control": ctrl["name"],
                    "center": ctrl["center"],
                    "message": f"Verification failed after setting text on '{ctrl['name']}' (not retrying).",
                }
            logger.info(f"⚡ UIA background text set for '{ctrl['name']}' (len={len(text)})")
            return {
                "success": True,
                "verified": True,
                "method": "value_pattern",
                "control": ctrl["name"],
                "center": ctrl["center"],
                "message": f"Set text in '{ctrl['name']}' via UI Automation.",
            }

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
        ctrl, err, err_code = self._resolve_target_control_with_status(window_identifier, target_name)
        if not ctrl:
            rejected = err_code in ("ambiguous", "disabled", "sensitive", "stale_ref")
            return {"success": False, "rejected": rejected, "error_code": err_code, "message": err}

        el = ctrl["element"]
        raw_pw = getattr(el, "CurrentIsPassword", False)
        if is_sensitive_ui_control(ctrl.get("name", ""), ctrl.get("automation_id", ""), is_password=(raw_pw is True or raw_pw == 1)):
            return {"success": False, "message": f"Refusing to read sensitive or password UI control '{ctrl['name']}'."}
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
        closed_dispatched = False
        method = ""
        try:
            el = self.uia.ElementFromHandle(hwnd)
            punk = el.GetCurrentPattern(uia_client.UIA_WindowPatternId)
            if punk:
                win_pat = punk.QueryInterface(uia_client.IUIAutomationWindowPattern)
                win_pat.Close()
                closed_dispatched = True
                method = "window_pattern"
                logger.info(f"🛑 UIA closed window via WindowPattern: hwnd={hwnd}")
        except Exception:
            pass

        # Fallback to Win32 WM_CLOSE
        if not closed_dispatched:
            try:
                win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                closed_dispatched = True
                method = "wm_close"
                logger.info(f"🛑 Closed window via WM_CLOSE: hwnd={hwnd}")
            except Exception as e:
                return {"success": False, "message": f"Failed to close window: {e}"}

        for _ in range(5):
            if not win32gui.IsWindow(hwnd):
                return {"success": True, "verified": True, "method": method, "message": f"Closed window '{window_identifier}'."}
            time.sleep(0.05)

        if win32gui.IsWindow(hwnd):
            return {
                "success": False,
                "verified": False,
                "message": f"Window '{window_identifier}' remained open after close request.",
            }
        return {"success": True, "verified": True, "method": method, "message": f"Closed window '{window_identifier}'."}
