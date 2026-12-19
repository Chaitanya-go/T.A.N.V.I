"""
src/tanvi/tasks/storage.py — Where task data lives: data/tasks/ (git-ignored), or TANVI_TASK_DATA_DIR.

Holds the local extraction cache, task state files and the file-operation journal.
Nothing here leaves the computer.
"""

import os
from pathlib import Path

from tanvi.paths import PROJECT_ROOT


def task_data_dir() -> Path:
    env = os.environ.get("TANVI_TASK_DATA_DIR")
    base = Path(env) if env else PROJECT_ROOT / "data" / "tasks"
    base.mkdir(parents=True, exist_ok=True)
    return base


def journal_dir() -> Path:
    d = task_data_dir() / "journal"
    d.mkdir(parents=True, exist_ok=True)
    return d


def states_dir() -> Path:
    d = task_data_dir() / "states"
    d.mkdir(parents=True, exist_ok=True)
    return d
