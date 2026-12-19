"""
src/tanvi/actions/apps.py — Application Launch/Close, Window Management, URL & YouTube Control.
Hardened against shell-argument smuggling (e.g. `open_app: powershell | -Command ...`).
"""

import ctypes
from typing import Optional
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import webbrowser
import psutil
import requests

import win32process
from tanvi.actions.registry import action
from tanvi.actions.common import APP_LOOKUP, logger

from tanvi.actions.app_registry import (  # noqa: E402
    NEVER_CLOSE_PROCESSES as _NEVER_CLOSE_PROCESSES,
    document_name_from_title,
    process_names_for,
    resolve_app,
)

DOCUMENT_CLOSE_RULE = "close_app.documents"
SPOTIFY_WAIT_POLLS = 10


def _pick_spotify_play_button(controls, query_words) -> Optional[str]:
    """
    Picks the Play control for the search's top result: a button named 'Play <title> ...' that mentions
    the query words, else the first generic 'Play' button. Never the shuffle/queue/pause controls.
    """
    best = None
    for c in controls or ():
        name = (c.get("name") or "").strip()
        low = name.casefold()
        if not low.startswith("play") or any(k in low for k in ("playlist", "playback", "player", "shuffle", "queue")):
            continue
        if low == "play" and best is None:
            best = name
            continue
        if low.startswith("play ") and all(w in low for w in query_words):
            return name
    return best
UNSAVED_CHANGES_RULE = "close_app.unsaved_changes"
from tanvi.safety.policy import (
    DANGEROUS_FILE_EXTENSIONS,
    DANGEROUS_SHELL_APPS,
    DANGEROUS_SHELL_FLAGS,
    looks_like_shell_launch,
)


class AppsMixin:
    def _poll_launch_readiness(self, app_name: str, candidates: list = None, proc=None, timeout: float = 0.5) -> tuple:
        """
        Distinguishes crashed vs dispatched vs verified-ready launches via bounded readiness polling.
        Returns (alive_ok, ready, err_detail).
        """
        poll_fn = getattr(proc, "poll", None) if proc is not None else None
        rc = poll_fn() if callable(poll_fn) else None
        if isinstance(rc, int) and rc != 0:
            return False, False, f"exited immediately with status {rc}"
        # Skip multi-step polling sleeps when proc is a unit-test mock (poll returned non-int and not None)
        if proc is not None and callable(poll_fn) and rc is not None and not isinstance(rc, int):
            return True, self._is_app_detectable(app_name, candidates, proc=proc), ""

        deadline = time.monotonic() + max(0.05, float(timeout))
        while time.monotonic() < deadline:
            if callable(poll_fn):
                rc = poll_fn()
                if isinstance(rc, int) and rc != 0:
                    return False, False, f"exited with status {rc}"
            if self._is_app_detectable(app_name, candidates, proc=proc):
                return True, True, ""
            time.sleep(0.05)
        return True, self._is_app_detectable(app_name, candidates, proc=proc), ""

    def _is_app_detectable(self, app_name: str, candidates: list = None, proc=None) -> bool:
        """Verifies whether a launched app is active via PID, running process name, or UIA window."""
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int) and pid > 0:
            try:
                if psutil.pid_exists(pid):
                    rc = proc.poll() if callable(getattr(proc, "poll", None)) else None
                    if rc is None:
                        return True
            except Exception:
                pass
        if self.uia and self.uia.is_available():
            try:
                if self.uia.find_window_handle(app_name):
                    return True
            except Exception:
                pass
        exact_exes = set()
        clean = (app_name or "").strip().lower().replace(".exe", "")
        if clean:
            exact_exes.add(f"{clean}.exe")
        for cand in (candidates or []):
            base = os.path.basename((cand or "").strip().lower())
            if base and not base.endswith(":"):
                exact_exes.add(base if base.endswith(".exe") else f"{base}.exe")
        for p in psutil.process_iter(["name"]):
            try:
                pname = (p.info.get("name") or "").lower()
                if pname and pname in exact_exes:
                    return True
            except Exception:
                continue
        return False

    def _close_desktop_handle(self, h_desk) -> None:
        if h_desk and callable(getattr(self._user32, "CloseDesktop", None)):
            try:
                self._user32.CloseDesktop(h_desk)
            except Exception:
                pass

    def _bring_window_to_foreground(self, title_substring: str) -> int:
        """Restores a minimized desktop window matching title_substring and brings it to focus."""
        h_desk = None
        try:
            h_desk = self._user32.OpenInputDesktop(0, False, 0x01FF) or self._user32.OpenInputDesktop(0, False, 0x10000000)
            if h_desk:
                self._user32.SetThreadDesktop(h_desk)

            hwnd = None
            if self.uia and self.uia.is_available():
                hwnd = self.uia.find_window_handle(title_substring)
            if hwnd and self._user32.IsWindow(hwnd):
                if self._user32.IsIconic(hwnd):
                    self._user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                else:
                    self._user32.ShowWindow(hwnd, 5)  # SW_SHOW
                self._user32.SetForegroundWindow(hwnd)
                return hwnd
        except Exception as e:
            logger.debug(f"Could not bring '{title_substring}' to foreground: {e}")
        finally:
            self._close_desktop_handle(h_desk)
        return 0

    def get_foreground_window_info(self) -> dict:
        """Lightweight foreground identity probe (no OpenInputDesktop allocation or window enumeration)."""
        try:
            fg_hwnd = self._user32.GetForegroundWindow()
            if not isinstance(fg_hwnd, int) or isinstance(fg_hwnd, bool) or fg_hwnd <= 0:
                return {
                    "success": True,
                    "active_hwnd": 0,
                    "active_title": "",
                    "active_pid": None,
                    "active_process": "",
                    "uncertain": True,
                }
            length = self._user32.GetWindowTextLengthW(fg_hwnd)
            buff = ctypes.create_unicode_buffer((length if isinstance(length, int) and length > 0 else 0) + 1)
            if isinstance(length, int) and length > 0:
                self._user32.GetWindowTextW(fg_hwnd, buff, length + 1)
            fg_title = buff.value
            fg_pid = None
            fg_process = ""
            try:
                _, pid = win32process.GetWindowThreadProcessId(fg_hwnd)
                if pid:
                    fg_pid = int(pid)
                    fg_process = psutil.Process(pid).name()
            except Exception:
                fg_process = ""
            return {
                "success": True,
                "active_hwnd": fg_hwnd,
                "active_title": fg_title,
                "active_pid": fg_pid,
                "active_process": fg_process,
                "uncertain": (not fg_title and not fg_process),
            }
        except Exception as e:
            return {"success": False, "active_hwnd": 0, "active_title": "", "active_pid": None, "active_process": "", "uncertain": True, "message": str(e)}

    @action(
        name="get_active_window",
        aliases=["active_window", "window_info", "check_window"],
        risk="low",
        read_only=True,
        description="Returns the active foreground window title and visible open window titles.",
        param_name="",
        param_required=False,
    )
    def get_active_window(self, param: str = "") -> dict:
        """Returns the current foreground window identity and visible open window titles."""
        try:
            fg_info = self.get_foreground_window_info()
            if not fg_info.get("success"):
                return {"success": False, "message": f"Could not inspect active window: {fg_info.get('message', 'unknown')}"}
            fg_hwnd = fg_info["active_hwnd"]
            fg_title = fg_info["active_title"]
            fg_process = fg_info["active_process"]
            fg_pid = fg_info.get("active_pid")

            open_titles = []
            if self.uia and self.uia.is_available():
                open_titles = [w["title"] for w in self.uia.get_open_windows()[:15] if w.get("title")]

            summary = f"Active foreground window: '{fg_title or 'None'}'. Open windows: {', '.join(open_titles[:10])}"
            return {
                "success": True,
                "active_hwnd": fg_hwnd,
                "active_pid": fg_pid,
                "active_title": fg_title,
                "active_process": fg_process,
                "open_windows": open_titles,
                "summary": summary,
                "message": f"Active window is {fg_title or 'unknown'}.",
            }
        except Exception as e:
            return {"success": False, "message": f"Could not inspect active window: {e}"}

    @action(
        name="open_app",
        aliases=["launch", "start_app", "open"],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        open_world=True,
        confirm_verbs=("open", "launch", "start", "run"),
        description="Launches a Windows application by name (e.g. 'Chrome', 'Notepad | notes.txt').",
        param_description="Application name, optionally followed by ' | file_or_url'",
    )
    def open_application(self, param: str, confirmed: bool = False) -> dict:
        """Launches an application, then reports it ready ONLY if its own window is in the foreground."""
        res = self._launch_application(param, confirmed=confirmed)
        return self._confirm_launch_foreground(param, res)

    def _foreground_launch_identity(self, app_name: str, attempts: int = 3) -> Optional[dict]:
        """
        Returns {hwnd, pid, process} when the foreground window belongs to app_name, else None.
        A running process alone never counts as ready: the app's window must be in front.
        """
        key = (app_name or "").strip().lower().replace(".exe", "")
        if not key:
            return None
        exact_exes = {f"{key}.exe", f"{key.replace(' ', '')}.exe"} | set(process_names_for(key))
        for cand in APP_LOOKUP.get(key) or []:
            base = os.path.basename((cand or "").strip().lower())
            if base and not base.endswith(":"):
                exact_exes.add(base if base.endswith(".exe") else f"{base}.exe")
        for i in range(max(1, int(attempts))):
            try:
                fg = self.get_foreground_window_info()
            except Exception:
                fg = None
            if isinstance(fg, dict) and fg.get("success") is not False and not fg.get("uncertain"):
                hwnd = fg.get("active_hwnd")
                proc = (fg.get("active_process") or "").lower() if isinstance(fg.get("active_process"), str) else ""
                title = (fg.get("active_title") or "").lower() if isinstance(fg.get("active_title"), str) else ""
                hwnd_ok = isinstance(hwnd, int) and not isinstance(hwnd, bool) and hwnd > 0
                proc_ok = proc in exact_exes or (proc == "applicationframehost.exe" and key in title)
                if hwnd_ok and proc_ok:
                    pid = fg.get("active_pid")
                    return {"hwnd": hwnd, "pid": pid if isinstance(pid, int) else None, "process": proc}
            if i + 1 < attempts:
                time.sleep(0.1)
        return None

    def _confirm_launch_foreground(self, param: str, res: dict) -> dict:
        """Downgrades a 'verified' launch unless the launched app's window is the foreground window."""
        if not isinstance(res, dict) or not res.get("success") or res.get("verified") is not True:
            return res
        app_name = (param or "").split("|", 1)[0].strip()
        ident = self._foreground_launch_identity(app_name)
        out = dict(res)
        if ident is None:
            out["verified"] = False
            out["status"] = "dispatched"
            out["message"] = f"Opened {app_name}, but its window isn't in front yet, so I won't type into it."
            return out
        out["window_hwnd"] = ident["hwnd"]
        out["window_pid"] = ident["pid"]
        out["window_process"] = ident["process"]
        return out

    def _launch_application(self, param: str, confirmed: bool = False) -> dict:
        """
        Finds and launches a Windows application by name, with optional file/URL arguments.
        Gates shells/interpreters and arbitrary command-line arguments behind explicit confirmation.
        """
        param = (param or "").strip()
        app_name = param
        arg_val = None

        if "|" in param:
            app_name, arg_val = [x.strip() for x in param.split("|", 1)]

        key = app_name.strip().lower()

        if looks_like_shell_launch(key, arg_val) and not confirmed:
            arg_note = f" with arguments '{arg_val}'" if arg_val else ""
            logger.info(f"🛡️ Permission Gate: Blocked shell/argument launch '{param}'.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "open_app",
                "target": param,
                "param": param,
                "message": f"I need your confirmation before launching '{app_name}'{arg_note}. Should I run it?",
            }

        reg_app = resolve_app(key)
        candidates = APP_LOOKUP.get(key) or (
            APP_LOOKUP.get(reg_app.key) or list(reg_app.launch_candidates) if reg_app else None
        )
        if not candidates:
            candidates = [key, key.replace(" ", "")]
        candidates = [c for c in candidates if c]

        # If any lookup target maps to a shell (e.g. 'terminal' -> 'cmd'), require confirmation if arguments exist
        if arg_val and not confirmed and any(os.path.basename(c).lower().replace(".exe", "") in DANGEROUS_SHELL_APPS for c in candidates):
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "open_app",
                "target": param,
                "param": param,
                "message": f"I need your confirmation before launching '{app_name}' with '{arg_val}'. Should I run it?",
            }

        cmd_args = []
        if arg_val:
            resolved_file = self.resolve_filepath(arg_val)
            if not resolved_file and not confirmed and not re.match(r'^https?://', arg_val, re.IGNORECASE):
                return {
                    "success": False,
                    "requires_permission": True,
                    "action_type": "open_app",
                    "target": param,
                    "param": param,
                    "message": f"I need your confirmation before passing argument '{arg_val}' to '{app_name}'. Should I proceed?",
                }
            cmd_args = [resolved_file] if resolved_file else [arg_val]

        for candidate in candidates:
            try:
                if candidate.endswith(":") and not cmd_args:
                    os.startfile(candidate)
                    _, ready, _ = self._poll_launch_readiness(app_name, candidates, timeout=0.4)
                    logger.info(f"🚀 Launched '{app_name}' via URI protocol: {candidate} (verified={ready})")
                    return {"success": True, "status": "verified" if ready else "dispatched", "verified": ready, "message": f"Opened {app_name}." if ready else f"Dispatched {app_name} (readiness unverified)."}

                exe_path = shutil.which(candidate) if not os.path.isabs(candidate) else candidate
                if exe_path and os.path.exists(exe_path):
                    cmd = [exe_path] + cmd_args
                    proc = subprocess.Popen(
                        cmd,
                        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW,
                    )
                    alive_ok, ready, err_detail = self._poll_launch_readiness(app_name, candidates, proc=proc, timeout=0.5)
                    if not alive_ok:
                        return {"success": False, "status": "failed", "verified": False, "message": f"Failed to open {app_name}: {err_detail}."}
                    arg_str = f" with {arg_val}" if arg_val else ""
                    logger.info(f"🚀 Launched '{app_name}'{arg_str} → {exe_path} (verified={ready})")
                    return {
                        "success": True,
                        "status": "verified" if ready else "dispatched",
                        "verified": ready,
                        "message": f"Opened {app_name}{arg_str}." if ready else f"Dispatched {app_name}{arg_str} (readiness unverified).",
                    }

                if not cmd_args:
                    try:
                        os.startfile(candidate)
                        _, ready, _ = self._poll_launch_readiness(app_name, candidates, timeout=0.4)
                        logger.info(f"🚀 Launched '{app_name}' via os.startfile: {candidate} (verified={ready})")
                        return {"success": True, "status": "verified" if ready else "dispatched", "verified": ready, "message": f"Opened {app_name}." if ready else f"Dispatched {app_name} (readiness unverified)."}
                    except OSError:
                        continue
            except Exception as e:
                logger.debug(f"Failed to launch '{candidate}': {e}")
                continue

        local_programs = os.path.expandvars(r"%LOCALAPPDATA%\Programs")
        if os.path.exists(local_programs):
            for d in os.listdir(local_programs):
                if key in d.lower() or d.lower() in key:
                    target_dir = os.path.join(local_programs, d)
                    if os.path.isdir(target_dir):
                        for f in os.listdir(target_dir):
                            if f.lower().endswith(".exe") and not f.lower().startswith("uninstall"):
                                exe_path = os.path.join(target_dir, f)
                                try:
                                    proc = subprocess.Popen(
                                        [exe_path] + cmd_args,
                                        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW,
                                    )
                                    alive_ok, ready, err_detail = self._poll_launch_readiness(app_name, [exe_path], proc=proc, timeout=0.5)
                                    if not alive_ok:
                                        return {"success": False, "status": "failed", "verified": False, "message": f"Failed to open {app_name}: {err_detail}."}
                                    logger.info(f"🚀 Launched '{app_name}' from LocalAppData: {exe_path} (verified={ready})")
                                    return {"success": True, "status": "verified" if ready else "dispatched", "verified": ready, "message": f"Opened {app_name}." if ready else f"Dispatched {app_name} (readiness unverified)."}
                                except Exception as e:
                                    logger.debug(f"Failed to launch from LocalAppData: {e}")

        start_menu_dirs = [
            os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs"),
            os.path.expandvars(r"%PROGRAMDATA%\Microsoft\Windows\Start Menu\Programs"),
        ]
        for sdir in start_menu_dirs:
            if not os.path.exists(sdir):
                continue
            for root, _, files in os.walk(sdir):
                for f in files:
                    if f.lower().endswith(".lnk") and (key in f.lower() or f.lower().replace(".lnk", "") in key):
                        lnk_path = os.path.join(root, f)
                        try:
                            os.startfile(lnk_path)
                            ready = self._is_app_detectable(app_name, candidates)
                            logger.info(f"🚀 Launched '{app_name}' via Start Menu shortcut: {lnk_path} (verified={ready})")
                            return {"success": True, "verified": ready, "message": f"Opened {app_name}." if ready else f"Dispatched {app_name} (readiness unverified)."}
                        except Exception as e:
                            logger.debug(f"Failed to launch shortcut: {e}")

        for proc in psutil.process_iter(["name"]):
            try:
                p_name = proc.info["name"].lower() if proc.info["name"] else ""
                if p_name and (p_name == f"{key}.exe" or p_name == key):
                    # Verify process readiness ONLY if a matching UIA window also exists; otherwise treat activation as unverified
                    win_ready = bool(self.uia and self.uia.is_available() and self.uia.find_window_handle(app_name))
                    if win_ready:
                        self._bring_window_to_foreground(app_name)
                        return {"success": True, "status": "verified", "verified": True, "message": f"{app_name} is already open and active."}
            except Exception:
                continue

        logger.warning(f"❌ Could not find application: '{app_name}'")
        return {"success": False, "message": f"Sorry, I couldn't find '{app_name}' on your system."}

    # ------------------------------------------------------------------
    # Document-level closing (Word / Excel / PowerPoint)
    # ------------------------------------------------------------------

    def _document_windows(self, app) -> list:
        """Top-level document windows of a document-based app, across all of its processes."""
        if not (self.uia and self.uia.is_available()):
            return []
        try:
            wins = self.uia.get_open_windows() or []
        except Exception:
            return []
        docs = []
        for w in wins:
            proc = (w.get("process") or "").lower()
            hwnd = w.get("hwnd")
            title = w.get("title") or ""
            if proc not in app.process_names or not isinstance(hwnd, int):
                continue
            if app.title_suffixes and not any(title.lower().endswith(s.lower()) for s in app.title_suffixes):
                continue  # dialogs, splash and helper windows are not documents
            docs.append({"hwnd": hwnd, "pid": w.get("pid"), "title": title, "name": document_name_from_title(title, app)})
        return docs

    @staticmethod
    def _pid_ctime(pid) -> Optional[float]:
        try:
            ct = psutil.Process(int(pid)).create_time()
            return round(float(ct), 3) if isinstance(ct, (int, float)) else None
        except Exception:
            return None

    def _window_pid(self, hwnd) -> Optional[int]:
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            return int(pid) if pid else None
        except Exception:
            return None

    def _window_exists(self, hwnd) -> bool:
        try:
            res = self._user32.IsWindow(hwnd)
            return bool(res) and res is not None
        except Exception:
            return False

    def _find_unsaved_dialog(self, pids: set, exclude_hwnds: set) -> Optional[dict]:
        """Finds a Save / Don't Save / Cancel prompt owned by one of the bound processes."""
        if not (self.uia and self.uia.is_available()):
            return None
        try:
            wins = self.uia.get_open_windows() or []
        except Exception:
            return None
        for w in wins:
            hwnd = w.get("hwnd")
            if not isinstance(hwnd, int) or hwnd in exclude_hwnds or w.get("pid") not in pids:
                continue
            try:
                names = {
                    (c.get("name") or "").strip().lower().replace("\u2019", "'")
                    for c in (self.uia.list_controls(hwnd) or [])
                }
            except Exception:
                continue
            if "save" in names and ("don't save" in names or "dont save" in names or "don't save " in names):
                return {"hwnd": hwnd, "pid": w.get("pid"), "title": w.get("title") or ""}
        return None

    def _click_dialog_choice(self, dialog_hwnd: int, choice: str) -> dict:
        labels = {
            "save": ("Save",),
            "dont_save": ("Don't Save", "Don\u2019t Save", "Don't save", "Dont Save"),
            "cancel": ("Cancel",),
        }[choice]
        last = {"success": False, "message": "Button not found."}
        for label in labels:
            try:
                last = self.uia.click_control(dialog_hwnd, label)
            except Exception as e:
                last = {"success": False, "message": str(e)}
            if isinstance(last, dict) and last.get("success"):
                return last
        return last if isinstance(last, dict) else {"success": False, "message": "Could not press the dialog button."}

    def _wait_window_gone(self, hwnd, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self._window_exists(hwnd):
                return True
            time.sleep(0.1)
        return not self._window_exists(hwnd)

    @staticmethod
    def _join_names(names: list) -> str:
        quoted = [f"'{n}'" for n in names]
        if len(quoted) <= 1:
            return "".join(quoted)
        return ", ".join(quoted[:-1]) + " and " + quoted[-1]

    def _documents_report(self, app, closed: list, notes: list) -> str:
        n = len(closed)
        label = "document" if n == 1 else "documents"
        head = f"Closed {n} {app.display} {label}" + (f" ({self._join_names(closed)})." if n else ".")
        if not n:
            head = f"I didn't close any {app.display} documents."
        return " ".join([head] + notes).strip()

    def _close_app_documents(
        self,
        app,
        raw_param: str,
        doc_filter: str,
        confirmed: bool,
        expected_window_handles,
        expected_process_pids,
        expected_process_create_times,
        unsaved_choice: Optional[str],
        dialog_hwnd: Optional[int],
        abort_check,
    ) -> dict:
        """
        Closes individual documents of a document-based app. Before approval, the exact document
        windows are enumerated and bound; after approval only those windows are closed, gracefully,
        and each disappearance is verified. Unsaved-changes prompts are handed to the user; Word is
        never force-killed and changes are never discarded without the user's explicit choice.
        """
        def _cancelled() -> bool:
            return abort_check is not None and bool(abort_check())

        bound = tuple(int(h) for h in (expected_window_handles or ()) if isinstance(h, int))
        if not confirmed or not bound:
            if not (self.uia and self.uia.is_available()):
                return {"success": False, "message": f"I can't see {app.display}'s windows right now, so I won't close anything."}
            docs = self._document_windows(app)
            if doc_filter:
                wanted = doc_filter.casefold()
                docs = [d for d in docs if wanted in d["name"].casefold()]
            if not docs:
                open_names = [d["name"] for d in self._document_windows(app)]
                extra = f" Open documents: {self._join_names(open_names)}." if (doc_filter and open_names) else ""
                what = f"'{doc_filter}' in {app.display}" if doc_filter else f"open {app.display} documents"
                return {"success": False, "message": f"I couldn't find any {what}.{extra}"}
            pids = []
            for d in docs:
                if d["pid"] not in pids:
                    pids.append(d["pid"])
            ctimes = [self._pid_ctime(p) for p in pids]
            names = [d["name"] for d in docs]
            if len(docs) == 1:
                question = f"Close the {app.display} document {self._join_names(names)}?"
            else:
                question = f"Close all {len(docs)} {app.display} documents: {self._join_names(names)}?"
            return {
                "success": False,
                "requires_permission": True,
                "rule_id": DOCUMENT_CLOSE_RULE,
                "action_type": "close_app",
                "target": app.display,
                "param": raw_param,
                "expected_window_handles": tuple(d["hwnd"] for d in docs),
                "expected_process_pids": tuple(pids),
                "expected_process_create_times": tuple(ctimes),
                "document_names": tuple(names),
                "message": question,
            }

        # ---- Approved: close exactly the bound document windows ----
        bound_pids = {int(p) for p in (expected_process_pids or ()) if isinstance(p, int)}
        ctime_map = {}
        for p, ct in zip(expected_process_pids or (), expected_process_create_times or ()):
            if isinstance(p, int) and isinstance(ct, (int, float)):
                ctime_map[int(p)] = float(ct)
        names_by_hwnd = {d["hwnd"]: d["name"] for d in self._document_windows(app)}

        def _identity_ok(hwnd) -> bool:
            pid = self._window_pid(hwnd)
            if pid is None or pid not in bound_pids:
                return False
            if pid in ctime_map:
                live = self._pid_ctime(pid)
                if live is None or abs(live - ctime_map[pid]) > 0.5:
                    return False
            return True

        closed, notes = [], []
        queue = list(bound)

        if unsaved_choice is not None:
            if unsaved_choice not in ("save", "dont_save", "cancel"):
                return {"success": False, "message": "I didn't understand whether to save, not save, or cancel."}
            if not isinstance(dialog_hwnd, int) or not self._window_exists(dialog_hwnd) or self._window_pid(dialog_hwnd) not in bound_pids:
                return {"success": False, "message": f"The {app.display} save prompt is no longer open, so I did nothing."}
            doc_hwnd = queue.pop(0) if queue else None
            doc_name = names_by_hwnd.get(doc_hwnd, "the document")
            click = self._click_dialog_choice(dialog_hwnd, unsaved_choice)
            if not click.get("success"):
                return {"success": False, "message": f"I couldn't press that button in {app.display}'s prompt: {click.get('message', '')}".strip()}
            if unsaved_choice == "cancel":
                left = [names_by_hwnd.get(h, "a document") for h in queue]
                rest = f" and left {self._join_names(left)} open too" if left else ""
                return {
                    "success": True, "verified": True, "closed_documents": [], "cancelled": True,
                    "message": f"Okay, I kept '{doc_name}' open{rest}. Nothing else was closed.",
                }
            if doc_hwnd is not None and self._wait_window_gone(doc_hwnd):
                closed.append(doc_name)
            elif doc_hwnd is not None:
                if unsaved_choice == "save":
                    notes.append(f"{app.display} is asking where to save '{doc_name}'; please finish saving it there.")
                else:
                    notes.append(f"'{doc_name}' is still open.")
                return {"success": False, "verified": False, "closed_documents": closed,
                        "message": self._documents_report(app, closed, notes)}

        for idx, hwnd in enumerate(list(queue)):
            if _cancelled():
                left = [names_by_hwnd.get(h, "a document") for h in queue[idx:]]
                notes.append(f"Stopped before closing {self._join_names(left)}.")
                return {"success": False, "aborted": True, "closed_documents": closed,
                        "message": self._documents_report(app, closed, notes)}
            name = names_by_hwnd.get(hwnd, "a document")
            if not self._window_exists(hwnd):
                notes.append(f"'{name}' was already closed.")
                continue
            if not _identity_ok(hwnd):
                notes.append(f"I skipped '{name}' because its window changed since you approved.")
                continue
            try:
                self.uia.close_window(hwnd)
            except Exception:
                pass
            if self._wait_window_gone(hwnd):
                closed.append(name)
                continue
            dialog = self._find_unsaved_dialog(bound_pids, set(bound))
            if dialog is not None:
                remaining = tuple([hwnd] + queue[idx + 1:])
                prefix = self._documents_report(app, closed, notes) + " " if closed or notes else ""
                pids = sorted(bound_pids)
                return {
                    "success": False,
                    "requires_permission": True,
                    "rule_id": UNSAVED_CHANGES_RULE,
                    "action_type": "close_app",
                    "target": app.display,
                    "param": raw_param,
                    "expected_window_handles": remaining,
                    "expected_process_pids": tuple(pids),
                    "expected_process_create_times": tuple(ctime_map.get(p) for p in pids),
                    "dialog_hwnd": dialog["hwnd"],
                    "closed_documents": closed,
                    "message": (
                        f"{prefix}'{name}' has unsaved changes. Should I save it, not save it, or cancel?"
                    ).strip(),
                }
            notes.append(f"'{name}' didn't close.")

        all_done = len(closed) == len(bound) or not [n for n in notes if "didn't close" in n or "skipped" in n]
        return {
            "success": bool(all_done),
            "verified": bool(all_done),
            "closed_documents": closed,
            "message": self._documents_report(app, closed, notes),
        }

    @action(
        name="close_app",
        aliases=["close_application", "close", "quit_app", "kill_app"],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        destructive=True,
        confirm_verbs=("close", "quit", "exit"),
        description="Closes a running application by name or closes the active window.",
        param_description="Application name or 'window'",
        param_required=False,
    )
    def close_application(
        self,
        param: str,
        confirmed: bool = False,
        force: bool = False,
        expected_process_pids=None,
        expected_process_create_times=None,
        expected_window_handles=None,
        abort_check=None,
        unsaved_choice=None,
        dialog_hwnd=None,
    ) -> dict:
        """
        Safely closes a running application or active window:
        - Requires disambiguation when multiple exact process instances exist unless a specific PID or 'all' is selected.
        - Binds process PID and creation time cleanly across graceful close and force-close.
        - Prefers graceful UIA Close / WM_CLOSE on the selected PID's windows before forceful termination.
        - Preserves unsaved-work dialogs cleanly without killing the process.
        """
        def _cancelled() -> bool:
            return abort_check is not None and bool(abort_check())

        def _proc_ctime(proc_obj) -> object:
            try:
                ct = proc_obj.info.get("create_time") if isinstance(getattr(proc_obj, "info", None), dict) else None
                if ct is None and callable(getattr(proc_obj, "create_time", None)):
                    ct = proc_obj.create_time()
                if isinstance(ct, (int, float)) and not isinstance(ct, bool):
                    return round(float(ct), 3)
            except Exception:
                pass
            return None

        if _cancelled():
            return {"success": False, "aborted": True, "message": "Cancelled application close."}

        raw_param = (param or "").strip()
        selected_pid = None
        allow_all = False
        doc_filter = ""
        if "|" in raw_param:
            parts_p = [x.strip() for x in raw_param.split("|")]
            app_name = parts_p[0]
            for mod_p in parts_p[1:]:
                m_pid = re.search(r"pid\s*[:=]\s*(\d+)", mod_p, re.IGNORECASE)
                if m_pid:
                    selected_pid = int(m_pid.group(1))
                elif mod_p.lower() in ("force", "kill"):
                    # Never derive force authorization from action text; force needs its own bound approval.
                    logger.info("🛡️ Ignored 'force' modifier in close_app text; force requires a separate approval.")
                elif mod_p.lower() in ("all", "all_instances", "all documents", "all of them", "everything"):
                    allow_all = True
                elif mod_p:
                    doc_filter = mod_p
        else:
            app_name = raw_param
        doc_app = resolve_app(app_name)
        if doc_app is not None and doc_app.document_based:
            return self._close_app_documents(
                doc_app,
                raw_param,
                doc_filter if not allow_all else "",
                confirmed,
                expected_window_handles,
                expected_process_pids,
                expected_process_create_times,
                unsaved_choice,
                dialog_hwnd,
                abort_check,
            )
        clean_name = app_name.lower().replace(".exe", "").strip()

        if not clean_name or clean_name in ("window", "this", "active", "current", "this window"):
            logger.info("🖥️ Closing active window via Alt+F4")
            fg = self._user32.GetForegroundWindow()
            before_hwnd = fg if isinstance(fg, int) and not isinstance(fg, bool) and fg > 0 else None
            res = self.press_hotkey("alt+f4")
            if res.get("success") and before_hwnd is not None:
                for _ in range(5):
                    still_exists = self._user32.IsWindow(before_hwnd)
                    if isinstance(still_exists, (bool, int)) and not still_exists:
                        res["verified"] = True
                        return res
                    time.sleep(0.05)
                still_exists = self._user32.IsWindow(before_hwnd)
                cur_fg = self._user32.GetForegroundWindow()
                if isinstance(still_exists, (bool, int)) and still_exists:
                    if cur_fg != before_hwnd:
                        return {
                            "success": False,
                            "verified": False,
                            "pending_dialog": True,
                            "message": "Sent Alt+F4; a confirmation/save dialog appeared and the target window is still open.",
                        }
                    return {
                        "success": False,
                        "verified": False,
                        "message": "Sent Alt+F4, but the active window remained open.",
                    }
                res["verified"] = True
            return res

        exact_targets = set(process_names_for(app_name))
        for cand in APP_LOOKUP.get(clean_name) or []:
            base = os.path.basename((cand or "").strip().lower())
            if base and not base.endswith(":"):
                exact_targets.add(base if base.endswith(".exe") else f"{base}.exe")
        # Never close the Windows shell (taskbar/desktop) through close_app
        exact_targets -= _NEVER_CLOSE_PROCESSES
        if not exact_targets:
            return {"success": False, "message": f"I won't close '{app_name}' because it is part of Windows itself."}

        bound_pid_set = set(int(p) for p in expected_process_pids) if expected_process_pids else set()
        bound_ctime_map = {}
        if expected_process_pids and expected_process_create_times and len(expected_process_pids) == len(expected_process_create_times):
            for bp, bct in zip(expected_process_pids, expected_process_create_times):
                if bp is not None and bct is not None:
                    bound_ctime_map[int(bp)] = float(bct)

        matched_procs = []
        matched_names = []
        matched_ctimes = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                p_name = (proc.info.get("name") or "").lower()
                p_pid = proc.info.get("pid") or getattr(proc, "pid", None)
                if p_name and p_name in exact_targets:
                    if selected_pid is not None and p_pid != selected_pid:
                        continue
                    if bound_pid_set and p_pid not in bound_pid_set:
                        continue
                    pct = _proc_ctime(proc)
                    if p_pid in bound_ctime_map and pct is not None and abs(pct - bound_ctime_map[p_pid]) > 0.5:
                        continue
                    matched_procs.append(proc)
                    matched_names.append(p_name)
                    matched_ctimes.append(pct)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if not matched_procs:
            return {"success": False, "message": f"Could not find running exact process for '{app_name}'."}

        matched_pids = tuple(getattr(p, "pid", None) for p in matched_procs if getattr(p, "pid", None) is not None)

        if force:
            # Force termination is only valid for the exact processes (PID + creation time) and windows
            # bound by the separate force-close approval.
            if not bound_pid_set or set(bound_ctime_map) != bound_pid_set:
                return {
                    "success": False,
                    "verified": False,
                    "rejected": True,
                    "message": f"Force-closing '{app_name}' needs a separate approval bound to each exact process; nothing was terminated.",
                }
            for proc, pct in zip(matched_procs, matched_ctimes):
                p_pid = getattr(proc, "pid", None)
                if pct is None or p_pid not in bound_ctime_map or abs(pct - bound_ctime_map[p_pid]) > 0.5:
                    return {
                        "success": False,
                        "verified": False,
                        "rejected": True,
                        "message": f"Could not confirm the identity of '{app_name}' (PID {p_pid}); nothing was terminated.",
                    }
            if expected_window_handles is not None and self.uia and self.uia.is_available():
                allowed_hwnds = {int(h) for h in expected_window_handles}
                try:
                    live_wins = self.uia.get_open_windows() or []
                except Exception:
                    live_wins = []
                for w in live_wins:
                    w_pid = w.get("pid")
                    w_hwnd = w.get("hwnd")
                    if w_pid in bound_pid_set and w_hwnd and w_hwnd not in allowed_hwnds:
                        return {
                            "success": False,
                            "verified": False,
                            "rejected": True,
                            "message": f"'{app_name}' has a new window since you approved force-closing it; nothing was terminated.",
                        }
        if len(matched_procs) > 1 and selected_pid is None and not allow_all and not bound_pid_set:
            return {
                "success": False,
                "requires_permission": True,
                "multiple_instances": True,
                "action_type": "close_app",
                "target": app_name,
                "param": app_name,
                "expected_process_pids": matched_pids,
                "expected_process_names": tuple(sorted(set(matched_names))),
                "expected_process_create_times": tuple(ct for ct in matched_ctimes if ct is not None),
                "message": (
                    f"Found {len(matched_procs)} running instances of '{app_name}' "
                    f"(PIDs: {', '.join(str(p) for p in matched_pids[:5])}). Specify which PID or confirm closing all."
                ),
            }

        target_pid_set = {selected_pid} if selected_pid is not None else (bound_pid_set if bound_pid_set else set(matched_pids))

        # Step 1: Attempt graceful UIA / WM_CLOSE ONLY on windows belonging to the selected/bound PID(s)
        graceful_attempted = False
        if self.uia and self.uia.is_available():
            try:
                open_wins = self.uia.get_open_windows() or []
            except Exception:
                open_wins = []
            for w in open_wins:
                if _cancelled():
                    return {"success": False, "aborted": True, "message": "Cancelled application close during graceful window shutdown."}
                w_hwnd = w.get("hwnd")
                w_pid = w.get("pid")
                w_proc = (w.get("process") or "").lower()
                if not w_hwnd or w_proc not in exact_targets:
                    continue
                if w_pid is not None and target_pid_set and w_pid not in target_pid_set:
                    continue
                if w_pid is None and (selected_pid is not None or len(matched_procs) > 1):
                    continue
                graceful_attempted = True
                close_res = self.uia.close_window(w_hwnd)
                if isinstance(close_res, dict) and close_res.get("success") is False:
                    return {
                        "success": False,
                        "verified": False,
                        "pending_dialog": True,
                        "message": close_res.get("message") or f"'{app_name}' opened a dialog or stayed open after graceful close.",
                    }

        if graceful_attempted:
            psutil.wait_procs(matched_procs, timeout=0.6)
            still_alive = []
            still_procs = []
            still_ctimes = []
            for proc in psutil.process_iter(["pid", "name"]):
                try:
                    p_name = (proc.info.get("name") or "").lower()
                    p_pid = proc.info.get("pid") or getattr(proc, "pid", None)
                    if p_name and p_name in exact_targets and (not target_pid_set or p_pid in target_pid_set):
                        pct = _proc_ctime(proc)
                        if p_pid in bound_ctime_map and pct is not None and abs(pct - bound_ctime_map[p_pid]) > 0.5:
                            continue
                        still_alive.append(p_name)
                        still_procs.append(proc)
                        still_ctimes.append(pct)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        else:
            still_procs = list(matched_procs)
            still_alive = [((p.info.get("name") or "").lower()) for p in still_procs]
            still_ctimes = list(matched_ctimes)

        if not still_procs:
            return {
                "success": True,
                "verified": True,
                "closed_processes": sorted(set(matched_names)),
                "closed_pids": list(matched_pids),
                "message": f"Closed {app_name} gracefully.",
            }

        # Step 2: Require explicit separate force confirmation before forceful psutil.terminate()
        if not force:
            pid_suffix = f" | pid={selected_pid}" if selected_pid is not None else (" | all" if allow_all else "")
            still_pids = {getattr(p, "pid", None) for p in still_procs}
            seen_hwnds = []
            if self.uia and self.uia.is_available():
                try:
                    for w in self.uia.get_open_windows() or []:
                        if w.get("pid") in still_pids and isinstance(w.get("hwnd"), int):
                            seen_hwnds.append(int(w["hwnd"]))
                except Exception:
                    seen_hwnds = []
            return {
                "success": False,
                "requires_permission": True,
                "needs_force_close": True,
                "rule_id": "close_app.force_confirm",
                "action_type": "close_app",
                "target": app_name,
                "param": f"{app_name}{pid_suffix}",
                "expected_window_handles": tuple(seen_hwnds),
                "expected_process_pids": tuple(getattr(p, "pid", None) for p in still_procs if getattr(p, "pid", None) is not None),
                "expected_process_names": tuple(sorted(set(still_alive))),
                "expected_process_create_times": tuple(ct for ct in still_ctimes if ct is not None),
                "message": f"'{app_name}' is still running cleanly after graceful close. Should I force-close it?",
            }

        for proc in still_procs:
            if _cancelled():
                return {"success": False, "aborted": True, "message": "Cancelled application termination."}
            try:
                p_pid = getattr(proc, "pid", None)
                pct = _proc_ctime(proc)
                if p_pid not in bound_ctime_map or pct is None or abs(pct - bound_ctime_map[p_pid]) > 0.5:
                    continue
                proc.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        psutil.wait_procs(still_procs, timeout=0.6)
        remaining = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                p_name = (proc.info.get("name") or "").lower()
                p_pid = proc.info.get("pid") or getattr(proc, "pid", None)
                if p_name and p_name in exact_targets and (not target_pid_set or p_pid in target_pid_set):
                    pct = _proc_ctime(proc)
                    if p_pid in bound_ctime_map and pct is not None and abs(pct - bound_ctime_map[p_pid]) > 0.5:
                        continue
                    remaining.append(p_name)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if remaining:
            return {
                "success": False,
                "verified": False,
                "message": f"'{app_name}' is still running ({len(remaining)} exact process(es) did not close).",
            }
        logger.info(f"🛑 Closed {len(still_procs)} exact process(es) for '{app_name}': {sorted(set(still_alive))}")
        return {
            "success": True,
            "verified": True,
            "closed_processes": sorted(set(still_alive)),
            "closed_pids": [getattr(p, "pid", None) for p in still_procs if getattr(p, "pid", None) is not None],
            "message": f"Closed {app_name}.",
        }

    @action(
        name="spotify_play",
        aliases=["play_spotify", "spotify_search", "spotify"],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        open_world=True,
        confirm_verbs=("play",),
        description=(
            "Searches the Spotify desktop app for a song, artist, album or playlist and plays the top result. "
            "Use this (not play_youtube) whenever the user mentions Spotify."
        ),
        param_description="What to play, e.g. 'Alphas' or 'Alphas by <artist>'",
    )
    def spotify_play(self, query: str, abort_check=None) -> dict:
        """Opens Spotify's own search for the query, presses the top result's Play button, and verifies playback."""
        q = re.sub(r"\s+on\s+spotify\s*$", "", (query or "").strip(), flags=re.IGNORECASE).strip()
        if not q:
            return {"success": False, "message": "Tell me what to play on Spotify."}
        if abort_check and abort_check():
            return {"success": False, "aborted": True, "message": "Cancelled before opening Spotify."}
        try:
            os.startfile(f"spotify:search:{urllib.parse.quote(q)}")
        except OSError as e:
            return {"success": False, "message": f"I couldn't open Spotify's search ({e}). Is the Spotify app installed?"}

        ident = None
        for _ in range(SPOTIFY_WAIT_POLLS):
            ident = self._foreground_launch_identity("spotify", attempts=1)
            if ident:
                break
            self._bring_window_to_foreground("Spotify")
            time.sleep(0.4)
        if not ident:
            return {"success": False, "searched": True,
                    "message": f"I opened Spotify's search for '{q}', but Spotify didn't come to the front, so I didn't press play."}
        if not (self.uia and self.uia.is_available()):
            return {"success": False, "searched": True,
                    "message": f"Spotify is showing results for '{q}', but I can't see its buttons right now. Press play on the top result."}

        words = [w for w in re.findall(r"\w+", q.casefold()) if len(w) > 1]
        play_name = None
        for _ in range(SPOTIFY_WAIT_POLLS):
            if abort_check and abort_check():
                return {"success": False, "aborted": True, "message": "Cancelled before pressing play."}
            try:
                controls = self.uia.list_controls(ident["hwnd"], max_items=300) or []
            except Exception:
                controls = []
            play_name = _pick_spotify_play_button(controls, words)
            if play_name:
                break
            time.sleep(0.5)
        if not play_name:
            return {"success": False, "searched": True,
                    "message": f"Spotify is showing results for '{q}', but I couldn't find a Play button for it. Press play on the top result."}

        click = self.uia.click_control(ident["hwnd"], play_name)
        if not isinstance(click, dict) or not click.get("success"):
            return {"success": False, "searched": True,
                    "message": f"I found '{play_name}' in Spotify but couldn't press it."}
        now_playing = ""
        for _ in range(SPOTIFY_WAIT_POLLS):
            fg = self.get_foreground_window_info()
            title = (fg.get("active_title") or "") if isinstance(fg, dict) else ""
            if title and not title.lower().startswith("spotify"):
                now_playing = title  # Spotify's window title becomes "Song - Artist" while playing
                break
            time.sleep(0.4)
        if now_playing:
            return {"success": True, "verified": True, "now_playing": now_playing,
                    "message": f"Playing {now_playing} on Spotify."}
        return {"success": True, "verified": False,
                "message": f"I pressed play on '{q}' in Spotify, but I couldn't confirm it started playing."}

    @action(
        name="play_youtube",
        aliases=["youtube", "play_video", "play_stream", "play_song", "play_music"],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        open_world=True,
        description="Searches YouTube and opens the top video in the default or requested browser. Never use it when the user asks for Spotify.",
        param_description="Song, video query, optionally with 'on Chrome/Brave/Edge'",
    )
    def play_youtube(self, query: str) -> dict:
        """Searches YouTube for a query and directly opens the watch URL."""
        query = (query or "").strip()
        if not query:
            return {"success": False, "message": "No video or song specified."}

        target_browser = None
        query_lower = query.lower()
        for b_name in ["brave", "chrome", "firefox", "edge"]:
            pattern = rf"\b(?:on|in|using|with)\s+{b_name}\b"
            if re.search(pattern, query_lower):
                target_browser = b_name
                query = re.sub(pattern, "", query, flags=re.IGNORECASE).strip()
                break

        try:
            encoded = urllib.parse.quote_plus(query)
            search_url = f"https://www.youtube.com/results?search_query={encoded}"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            resp = requests.get(search_url, headers=headers, timeout=5)
            video_ids = re.findall(r"/watch\?v=([a-zA-Z0-9_-]{11})", resp.text)
            watch_url = f"https://www.youtube.com/watch?v={video_ids[0]}" if video_ids else search_url

            if target_browser:
                cand_list = APP_LOOKUP.get(target_browser, [target_browser])
                for cand in cand_list:
                    if cand and (os.path.exists(cand) or shutil.which(cand)):
                        exe = shutil.which(cand) or cand
                        subprocess.Popen(
                            [exe, watch_url],
                            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW,
                        )
                        logger.info(f"▶️ Launched {target_browser.title()} with YouTube URL: {watch_url}")
                        return {"success": True, "message": f"Playing '{query}' on {target_browser.title()} right now."}

            webbrowser.open(watch_url)
            logger.info(f"▶️ Directly playing YouTube video: {watch_url} for '{query}'")
            return {"success": True, "message": f"Playing '{query}' on YouTube right now."}
        except Exception as e:
            logger.error(f"Failed to play YouTube video: {e}")
            fallback_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"
            webbrowser.open(fallback_url)
            return {"success": True, "message": f"Opening YouTube for '{query}'."}

    @action(
        name="open_url",
        aliases=[],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        open_world=True,
        confirm_verbs=("open", "visit", "load", "browse"),
        description="Opens a website URL in the user's browser.",
        param_description="Website URL (e.g. 'https://github.com')",
    )
    def open_url(self, url: str = None, search_query: str = None) -> dict:
        """Opens a URL or performs a Google search in the browser."""
        try:
            if url:
                if not url.startswith(("http://", "https://")):
                    url = "https://" + url
                webbrowser.open(url)
                logger.info(f"🌐 Opened URL: {url}")
                return {"success": True, "message": f"Opening {url} in your browser."}
            elif search_query:
                search_url = f"https://www.google.com/search?q={urllib.parse.quote_plus(search_query)}"
                webbrowser.open(search_url)
                logger.info(f"🔎 Web search opened: '{search_query}'")
                return {"success": True, "message": f"Searching Google for '{search_query}'."}
            return {"success": False, "message": "No URL or search query provided."}
        except Exception as e:
            logger.error(f"Failed to open URL/search: {e}")
            return {"success": False, "message": f"Couldn't open the browser: {e}"}

    @action(
        name="search",
        aliases=[],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        open_world=True,
        confirm_verbs=("search", "look"),
        description="Opens a Google search query in the user's browser.",
        param_description="Search query string",
    )
    def open_browser_search(self, query: str) -> dict:
        return self.open_url(search_query=query)

    def _find_preferred_browser(self) -> tuple:
        """Finds the best installed/running desktop browser executable."""
        running_procs = set()
        for p in psutil.process_iter(["name"]):
            try:
                if p.info["name"]:
                    running_procs.add(p.info["name"].lower())
            except Exception:
                pass

        browser_order = [
            ("Google Chrome", "chrome.exe", APP_LOOKUP.get("chrome", [])),
            ("Brave", "brave.exe", APP_LOOKUP.get("brave", [])),
            ("Microsoft Edge", "msedge.exe", APP_LOOKUP.get("edge", [])),
        ]

        for label, proc_name, cands in browser_order:
            if proc_name in running_procs:
                for c in cands:
                    exe = shutil.which(c) if c and not os.path.isabs(c) else c
                    if exe and os.path.exists(exe):
                        return label, exe

        for label, _, cands in browser_order:
            for c in cands:
                exe = shutil.which(c) if c and not os.path.isabs(c) else c
                if exe and os.path.exists(exe):
                    return label, exe

        return None, None
