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
    brief: Dict[str, Any] = field(default_factory=dict)  # TaskBrief.to_dict(): the understood goal
    verify_rounds: int = 0  # how many times the goal check sent the planner back to work
    log: List[Dict[str, Any]] = field(default_factory=list)
    # Read grants, for this task only (never persisted into a new task, never resumed after restart):
    #   folder grant: {"path", "recursive"}  — documents under that folder
    #   file grant:   {"path", "identity"}   — exactly that file version, nothing else in its folder
    read_grants: List[str] = field(default_factory=list)  # folder paths (kept as the "working folders")
    folder_grants: List[Dict[str, Any]] = field(default_factory=list)
    file_grants: List[Dict[str, Any]] = field(default_factory=list)
    work_roots: List[str] = field(default_factory=list)  # folders the task works in (no permission implied)
    # Documents whose text the user let reach the cloud planner: {"path", "identity"} — exactly that version,
    # and void as soon as the user declines sending anything in this task
    cloud_doc_consent: List[Dict[str, Any]] = field(default_factory=list)
    result_sets: Dict[str, ResultSet] = field(default_factory=dict)
    operations: List[str] = field(default_factory=list)  # journal op ids, newest last
    tainted: bool = False  # untrusted document/web text has entered the planner's context
    cloud_consent: bool = False  # user agreed (for this task) to send redacted excerpts of uncertain documents to Gemini
    cloud_declined: bool = False  # user said keep everything local: never ask again in this task
    progress: Dict[str, Any] = field(default_factory=dict)  # phase, done, total, started
    user_updates: List[str] = field(default_factory=list)
    user_said: List[str] = field(default_factory=list)  # everything the user said during the task (corrections are checked against it)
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

    def set_progress(self, phase: str, done: int, total: int, eta: Optional[float] = None):
        with self._lock:
            if self.progress.get("phase") != phase:
                self.progress = {"phase": phase, "done": done, "total": total, "started": time.monotonic(), "eta": eta}
            else:
                self.progress.update(done=done, total=total)
                if eta is not None:
                    self.progress["eta"] = eta
                    self.progress["eta_at"] = time.monotonic()

    def eta_seconds(self) -> Optional[float]:
        """Remaining seconds from the workload-aware estimator (None until it is trustworthy)."""
        p = dict(self.progress)
        eta = p.get("eta")
        if eta is None:
            return None
        return max(0.0, float(eta) - (time.monotonic() - float(p.get("eta_at", time.monotonic()))))

    def progress_text(self) -> str:
        from tanvi.tasks.estimate import format_duration

        p = dict(self.progress)
        if not p or not p.get("total"):
            return ""
        done, total = int(p.get("done", 0)), int(p["total"])
        text = f"{p.get('phase', 'working')}: {done} of {total}"
        if done < total:
            eta = self.eta_seconds()
            text += f", {format_duration(eta)} left" if eta is not None else ", still measuring how long the rest will take"
        return text

    @staticmethod
    def _canon(path: str) -> str:
        try:
            return os.path.normcase(os.path.realpath(os.path.abspath(path)))
        except OSError:
            return os.path.normcase(os.path.abspath(path))

    def grant_folder(self, path: str, recursive: bool = True):
        with self._lock:
            canon = self._canon(path)
            for g in self.folder_grants:
                if g["path"] == canon:
                    g["recursive"] = g["recursive"] or bool(recursive)
                    break
            else:
                self.folder_grants.append({"path": canon, "recursive": bool(recursive)})
            if path not in self.read_grants:
                self.read_grants.append(path)

    def grant_file(self, path: str, identity):
        with self._lock:
            self.file_grants.append({"path": self._canon(path), "identity": tuple(identity) if identity else None})

    def grant_cloud_doc(self, path: str, identity):
        with self._lock:
            self.cloud_doc_consent.append({"path": self._canon(path), "identity": list(identity) if identity else None})

    def cloud_doc_allowed(self, path: str, identity) -> bool:
        """Consent covers this exact document version only; any refusal in this task revokes every grant."""
        if self.cloud_declined or identity is None:
            return False
        p = self._canon(path)
        return any(isinstance(g, dict) and g.get("path") == p and g.get("identity") is not None
                   and tuple(g["identity"]) == tuple(identity) for g in self.cloud_doc_consent)

    def is_read_granted(self, path: str, identity=None) -> bool:
        """A folder grant covers files under it (directly, or recursively if granted so); a file grant covers
        exactly that file version. Nothing is ever widened implicitly."""
        p = self._canon(path)
        for g in self.folder_grants:
            root = g["path"]
            if p == root:
                return True
            if p.startswith(root + os.sep):
                if g["recursive"] or os.path.dirname(p) == root:
                    return True
        for g in self.file_grants:
            if g["path"] == p and (identity is None or g["identity"] is None or tuple(identity) == g["identity"]):
                return True
        return False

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

    def save(self) -> bool:
        """Checkpoint to disk. Returns False (and logs) on failure instead of hiding it."""
        try:
            path = states_dir() / f"{self.task_id}.json"
            tmp = str(path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.to_json(), fh, indent=1, default=str)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
            return True
        except Exception as e:
            from tanvi.utils.logger import get_logger

            get_logger("TaskState").warning(f"Task checkpoint could not be saved ({type(e).__name__}).")
            return False


def mark_interrupted_tasks() -> int:
    """At startup: tasks left active by a crash/restart are marked 'interrupted'. They are never resumed
    automatically and their grants are not reused; a new request needs fresh approval."""
    count = 0
    for path in states_dir().glob("*.json"):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("status") in ACTIVE_STATUSES:
                data["status"] = "interrupted"
                data["final_report"] = data.get("final_report") or "Interrupted by a restart before finishing."
                tmp = str(path) + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, indent=1)
                os.replace(tmp, path)
                count += 1
        except Exception:
            continue
    return count
