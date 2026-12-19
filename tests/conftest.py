"""
tests/conftest.py — Keeps the offline test suite off the real desktop and out of the real log.

- Logs go to a temporary folder (TANVI_LOG_FILE), never data/logs/tanvi.log. This is set before
  any tanvi module creates its log file handler. Task engine data (TANVI_TASK_DATA_DIR) goes there too.
- Outside tests marked `live`, every way TANVI opens apps, files or web pages is replaced with a
  recorder: os.startfile, webbrowser.open, and detached subprocess.Popen launches (the form TANVI
  uses for apps). Ordinary subprocess.run/Popen calls still work normally.
"""

import os
import re
import shutil
import subprocess
import tempfile
import webbrowser
from unittest.mock import MagicMock

import pytest

_TEST_LOG_DIR = tempfile.mkdtemp(prefix="tanvi_test_logs_")
os.environ["TANVI_LOG_FILE"] = os.path.join(_TEST_LOG_DIR, "tanvi.log")
# Task engine state, journal and document cache go to a temp folder, never data/tasks
os.environ["TANVI_TASK_DATA_DIR"] = os.path.join(_TEST_LOG_DIR, "tasks")

_REAL_POPEN = subprocess.Popen
_LAUNCH_FLAGS = getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


class _BlockedLaunches(list):
    """Records app/file/URL launches that tests attempted (blocked instead of opening real windows)."""


@pytest.fixture(autouse=True)
def blocked_launches(request, monkeypatch):
    launches = _BlockedLaunches()
    if request.node.get_closest_marker("live"):
        yield launches
        return

    def fake_startfile(path, *args, **kwargs):
        # Behave like the real call for targets that can't exist, so "app not found" paths still work
        target = str(path)
        is_uri = re.match(r"^[a-z][a-z0-9+.-]*:(?![\\/])", target, re.IGNORECASE) is not None
        if not (is_uri or os.path.exists(target) or shutil.which(target)):
            raise FileNotFoundError(2, "The system cannot find the file specified", target)
        launches.append(("startfile", path))

    def fake_browser_open(url, *args, **kwargs):
        launches.append(("browser", url))
        return True

    def guarded_popen(args, *a, **kwargs):
        flags = kwargs.get("creationflags", 0) or 0
        if flags & _LAUNCH_FLAGS:
            launches.append(("popen", args))
            proc = MagicMock()
            proc.pid = -1
            proc.poll.return_value = None
            return proc
        return _REAL_POPEN(args, *a, **kwargs)

    monkeypatch.setattr(os, "startfile", fake_startfile, raising=False)
    monkeypatch.setattr(webbrowser, "open", fake_browser_open)
    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    yield launches
