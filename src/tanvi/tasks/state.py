"""
src/tanvi/tasks/state.py — Persistent state of one task.

Keeps the user's goal in their own words, the plan, every step taken, granted scopes, named
result sets (so 150 files are referred to as "scan_1" instead of being pasted into the prompt),
journaled operations, progress, and the final report. Saved to data/tasks/states/<id>.json.
"""

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional

from tanvi.tasks.storage import states_dir

ACTIVE_STATUSES = ("running", "awaiting_user", "paused")


@dataclass
class ResultSet:
    set_id: str
    kind: str  # files | scan | classification | extraction
    description: str
    items: List[Dict[str, Any]] = field(default_factory=list)  # each has at least "path"
    meta: Dict[str, Any] = field(default_factory=dict)

    def paths(self, where: Optional[Dict[str, Any]] = None) -> List[str]:
        out = []
        for it in self.items:
            if where and any(it.get(k) != v for k, v in where.items()):
                continue
            out.append(it["path"])
        return out


@dataclass
class TaskState:
    goal: str
    task_id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4])
    status: str = "running"  # running | awaiting_user | paused | done | failed | cancelled
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    plan: List[str] = field(default_factory=list)
    log: List[Dict[str, Any]] = field(default_factory=list)
    read_grants: List[str] = field(default_factory=list)  # folders the user allowed this task to read
    result_sets: Dict[str, ResultSet] = field(default_factory=dict)
    operations: List[str] = field(default_factory=list)  # journal op ids, newest last
    tainted: bool = False  # untrusted document/web text has entered the planner's context
    cloud_consent: bool = False  # user agreed (for this task) to send redacted excerpts of uncertain documents to Gemini
    cloud_declined: bool = False  # user said keep everything local: never ask again in this task
    progress: Dict[str, Any] = field(default_factory=dict)  # phase, done, total, started
    user_updates: List[str] = field(default_factory=list)
    pending_question: str = ""
    final_report: str = ""
    blocker: str = ""
    steps: int = 0

    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)
    _counter: int = field(default=0, repr=False, compare=False)

    @property
    def active(self) -> bool:
        return self.status in ACTIVE_STATUSES

    def new_set_id(self, prefix: str) -> str:
        with self._lock:
            self._counter += 1
            return f"{prefix}_{self._counter}"

    def add_set(self, rs: ResultSet) -> ResultSet:
        with self._lock:
            self.result_sets[rs.set_id] = rs
        return rs

    def record(self, tool: str, summary: str, ok: bool = True):
        with self._lock:
            self.log.append({"t": round(time.time(), 1), "tool": tool, "ok": ok, "summary": summary[:300]})
            self.updated_at = time.time()

    def set_progress(self, phase: str, done: int, total: int):
        with self._lock:
            if self.progress.get("phase") != phase:
                self.progress = {"phase": phase, "done": done, "total": total, "started": time.monotonic()}
            else:
                self.progress.update(done=done, total=total)

    def progress_text(self) -> str:
        p = dict(self.progress)
        if not p or not p.get("total"):
            return ""
        done, total = int(p.get("done", 0)), int(p["total"])
        text = f"{p.get('phase', 'working')}: {done} of {total}"
        elapsed = time.monotonic() - float(p.get("started", time.monotonic()))
        if 0 < done < total and elapsed > 1:
            remaining = elapsed / done * (total - done)
            text += f", about {int(remaining) + 1} seconds left" if remaining < 90 else f", about {int(remaining / 60) + 1} minutes left"
        return text

    def is_read_granted(self, path: str) -> bool:
        p = os.path.normcase(os.path.abspath(path))
        return any(p == os.path.normcase(g) or p.startswith(os.path.normcase(g) + os.sep) for g in self.read_grants)

    def to_json(self) -> Dict[str, Any]:
        with self._lock:
            d: Dict[str, Any] = {}
            for f in fields(self):
                if f.name.startswith("_"):
                    continue
                val = getattr(self, f.name)
                if f.name == "result_sets":
                    val = {k: asdict(v) for k, v in val.items()}
                elif isinstance(val, (list, dict)):
                    val = json.loads(json.dumps(val, default=str))
                d[f.name] = val
        return d

    def save(self):
        try:
            path = states_dir() / f"{self.task_id}.json"
            tmp = str(path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.to_json(), fh, indent=1, default=str)
            os.replace(tmp, path)
        except Exception:
            pass  # persistence is best-effort; never break the task
