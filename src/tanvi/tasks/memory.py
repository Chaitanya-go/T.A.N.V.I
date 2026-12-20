"""
src/tanvi/tasks/memory.py — What TANVI learns between tasks (Phase 5: persistent local intelligence).

Stored only on this computer in data/tasks/memory.sqlite (git-ignored). Two kinds of knowledge:

  files  — an incremental view of the folders TANVI has looked at: path, size and modification time
           when last seen. Lets a repeated task say what is new or changed instead of starting over.
  facts  — decisions about a file's CONTENT for a concept ("certificate", "resume"), keyed by the file's
           SHA-256 fingerprint, so they follow the file through moves and renames and stop applying the
           moment its content changes. Sources, strongest first:
             user     — the user said so in their own words (a correction). Kept until the user forgets it.
             approved — a confirmed match the user approved filing as this concept. Expires after a year.

Nothing here is sent anywhere. Facts hold a fingerprint, the concept, the last known path and the user's
words; never document text.
"""

import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from tanvi.tasks.storage import task_data_dir

SOURCES = ("user", "approved")
APPROVED_MAX_AGE_DAYS = 365
FILES_MAX_AGE_DAYS = 180
PRUNE_INTERVAL_SECONDS = 24 * 3600


def concept_key(label: str) -> str:
    """'Certificates' / 'certificate ' / 'CERTIFICATE' -> 'certificate'. Qualifiers stay: a narrower concept
    ('coursera certificate') is a different concept with its own memory."""
    words = re.findall(r"[a-z0-9]+", (label or "").lower())
    if not words:
        return ""
    last = words[-1]
    if last.endswith("ies") and len(last) > 4:
        last = last[:-3] + "y"
    elif last.endswith("s") and not last.endswith("ss") and len(last) > 3:
        last = last[:-1]
    words[-1] = last
    return " ".join(words)


def _norm_words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower().replace("’", "'").replace("'", "")))


def quote_is_from_user(quote: str, said: Sequence[str]) -> bool:
    """True if `quote` (at least two words) appears in something the user actually said in this task."""
    q = _norm_words(quote)
    if len(q.split()) < 2:
        return False
    return any(q in _norm_words(s) for s in said if s)


_CORRECTION_POS = re.compile(
    r"\b(?:is|are|was|were|be|counts?|belong(?:s)?|include(?:d)?|classif(?:y|ied)|treat|mark|actually|"
    r"correction|confirm(?:ed)?|yes|too|also|one\s+is)\b",
    re.IGNORECASE,
)
_CORRECTION_NEG = re.compile(
    r"\b(?:not|isn'?t|aren'?t|wasn'?t|weren'?t|doesn'?t|don'?t|didn'?t|won'?t|can'?t|cannot|"
    r"no|never|wrong|incorrect|exclude|skip|leave\s+out|neither|instead)\b",
    re.IGNORECASE,
)
_FORGET_VERB = re.compile(r"\b(?:forget|erase|clear|wipe|reset|remove|delete|drop)\b", re.IGNORECASE)
_FORGET_GLOBAL = re.compile(
    r"\b(?:everything|all\s+(?:memory|memories|facts|decisions|learned|what\s+you\s+(?:learned|know|remember(?:ed)?)|"
    r"you\s+(?:learned|know|remember(?:ed)?)|of\s+(?:it|them|that))|forget\s+all(?:\s*$|[,.!?]))",
    re.IGNORECASE,
)
_FORGET_TARGET = re.compile(
    r"\b(?:memory|memories|learned|remember(?:ed)?|decisions?|facts?|corrections?|everything|"
    r"what\s+you\s+(?:learned|know|remember(?:ed)?))\b",
    re.IGNORECASE,
)


def has_correction_intent(quote: str, belongs: bool) -> bool:
    """User words must explicitly express inclusion/classification or exclusion, not a plain task command."""
    t = (quote or "").strip()
    if len(_norm_words(t).split()) < 2:
        return False
    if belongs:
        return bool(_CORRECTION_POS.search(t))
    return bool(_CORRECTION_NEG.search(t))


def has_forget_intent(quote: str, label: str = "") -> bool:
    """User words must explicitly ask to forget/erase memory, and clearing everything requires global scope."""
    t = (quote or "").strip()
    if not _FORGET_VERB.search(t):
        return False
    if not (label or "").strip():
        return bool(_FORGET_GLOBAL.search(t))
    if _FORGET_TARGET.search(t):
        return True
    ck = concept_key(label)
    return bool(ck and set(ck.split()) <= set(concept_key(t).split()))


@dataclass
class Fact:
    fingerprint: str
    concept: str
    label: str
    belongs: bool
    source: str  # user | approved
    note: str
    path_hint: str
    created: float

    @property
    def date(self) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(self.created))

    def reason(self) -> str:
        if self.source == "user":
            what = "is" if self.belongs else "is not"
            return f"remembered: you told me on {self.date} that this {what} {self.label}"
        return f"remembered: you approved filing this as {self.label} on {self.date}"


@dataclass
class Delta:
    """How a set of files compares with the last time TANVI looked at them."""
    new: List[str]
    changed: List[str]
    unchanged: List[str]
    last_seen: Optional[float]  # most recent earlier sighting of any of these files

    @property
    def first_look(self) -> bool:
        return self.last_seen is None


class TaskMemory:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else task_data_dir() / "memory.sqlite"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.executescript(
            "CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER,"
            " first_seen REAL, last_seen REAL);"
            "CREATE TABLE IF NOT EXISTS facts (fingerprint TEXT, concept TEXT, label TEXT, belongs INTEGER,"
            " source TEXT, note TEXT, path_hint TEXT, task_id TEXT, created REAL, PRIMARY KEY (fingerprint, concept));"
            "CREATE INDEX IF NOT EXISTS facts_path ON facts (path_hint);"
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);"
        )
        self._conn.commit()

    # ── incremental file view ──
    @staticmethod
    def _key(path: str) -> str:
        return os.path.normcase(os.path.abspath(path))

    def observe(self, entries: Iterable[Tuple[str, int, int]], now: Optional[float] = None) -> Delta:
        """Record (path, size, mtime_ns) sightings and report what is new or changed since the last sighting."""
        now = time.time() if now is None else now
        new, changed, unchanged, last = [], [], [], None
        with self._lock:
            for path, size, mtime_ns in entries:
                key = self._key(path)
                row = self._conn.execute("SELECT size, mtime_ns, last_seen FROM files WHERE path=?", (key,)).fetchone()
                if row is None:
                    new.append(path)
                    self._conn.execute("INSERT INTO files VALUES (?,?,?,?,?)", (key, size, mtime_ns, now, now))
                    continue
                last = row[2] if last is None else max(last, row[2])
                (unchanged if (row[0], row[1]) == (size, mtime_ns) else changed).append(path)
                self._conn.execute("UPDATE files SET size=?, mtime_ns=?, last_seen=? WHERE path=?",
                                   (size, mtime_ns, now, key))
            self._conn.commit()
        return Delta(new, changed, unchanged, last)

    # ── facts ──
    def learn(self, fingerprint: str, label: str, belongs: bool, source: str, *, note: str = "",
              path_hint: str = "", task_id: str = "", now: Optional[float] = None) -> bool:
        """Store a fact. An 'approved' fact never overrides what the user said themselves."""
        concept = concept_key(label)
        if not fingerprint or not concept or source not in SOURCES:
            return False
        now = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute("SELECT source FROM facts WHERE fingerprint=? AND concept=?",
                                     (fingerprint, concept)).fetchone()
            if row and row[0] == "user" and source != "user":
                return False
            self._conn.execute("INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?,?,?,?,?)",
                               (fingerprint, concept, (label or "").strip(), int(bool(belongs)), source, note,
                                self._key(path_hint) if path_hint else "", task_id, now))
            self._conn.commit()
        return True

    def _fact(self, row) -> Fact:
        return Fact(row[0], row[1], row[2], bool(row[3]), row[4], row[5] or "", row[6] or "", float(row[7]))

    _COLS = "fingerprint, concept, label, belongs, source, note, path_hint, created"

    def facts_for(self, fingerprints: Iterable[str], label: str) -> Dict[str, Fact]:
        concept = concept_key(label)
        fps = [f for f in set(fingerprints) if f]
        if not concept or not fps:
            return {}
        out: Dict[str, Fact] = {}
        with self._lock:
            for i in range(0, len(fps), 500):
                chunk = fps[i:i + 500]
                rows = self._conn.execute(
                    f"SELECT {self._COLS} FROM facts WHERE concept=? AND fingerprint IN ({','.join('?' * len(chunk))})",
                    [concept, *chunk]).fetchall()
                for r in rows:
                    out[r[0]] = self._fact(r)
        return out

    def outdated_facts(self, current: Dict[str, str], label: str) -> Dict[str, Fact]:
        """Facts recorded for these paths whose content has changed since ({path: current fingerprint})."""
        concept = concept_key(label)
        out: Dict[str, Fact] = {}
        if not concept:
            return out
        with self._lock:
            for path, fp in current.items():
                row = self._conn.execute(
                    f"SELECT {self._COLS} FROM facts WHERE concept=? AND path_hint=? AND fingerprint<>? "
                    "ORDER BY created DESC LIMIT 1", (concept, self._key(path), fp or "")).fetchone()
                if row:
                    out[path] = self._fact(row)
        return out

    def concepts(self) -> List[Tuple[str, int, int]]:
        """[(label, facts from the user, facts from approvals)] for every remembered concept."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT concept, MAX(label), SUM(source='user'), SUM(source='approved') FROM facts GROUP BY concept"
                " ORDER BY COUNT(*) DESC").fetchall()
        return [(r[1] or r[0], int(r[2] or 0), int(r[3] or 0)) for r in rows]

    def forget(self, label: str = "") -> int:
        """Forget learned facts: one concept, or everything when label is empty. Returns how many."""
        with self._lock:
            if label.strip():
                cur = self._conn.execute("DELETE FROM facts WHERE concept=?", (concept_key(label),))
            else:
                cur = self._conn.execute("DELETE FROM facts")
            self._conn.commit()
            return cur.rowcount or 0

    # ── upkeep ──
    def get_meta(self, key: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str):
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))
            self._conn.commit()

    def prune(self, now: Optional[float] = None) -> Dict[str, int]:
        """Drop outdated knowledge: approvals older than a year, files not seen for six months.
        The user's own corrections stay until they ask TANVI to forget them."""
        now = time.time() if now is None else now
        with self._lock:
            a = self._conn.execute("DELETE FROM facts WHERE source='approved' AND created < ?",
                                   (now - APPROVED_MAX_AGE_DAYS * 86400,)).rowcount
            f = self._conn.execute("DELETE FROM files WHERE last_seen < ?", (now - FILES_MAX_AGE_DAYS * 86400,)).rowcount
            self._conn.commit()
        return {"approved_facts": a or 0, "files": f or 0}

    def close(self):
        with self._lock:
            self._conn.close()


def run_maintenance(memory: Optional[TaskMemory] = None, index=None, classifications=None,
                    now: Optional[float] = None, force: bool = False) -> Dict[str, int]:
    """Prune every local store at most once a day. Failures never affect TANVI's startup."""
    now = time.time() if now is None else now
    out: Dict[str, int] = {}
    try:
        if memory is not None and not force:
            last = memory.get_meta("last_prune")
            if last and now - float(last) < PRUNE_INTERVAL_SECONDS:
                return out
        if memory is not None:
            out.update(memory.prune(now))
        if index is not None:
            out.update(index.prune(now=now))
        if classifications is not None:
            out.update(classifications.prune(now=now))
        if memory is not None:
            memory.set_meta("last_prune", str(now))
    except Exception:  # upkeep is best-effort
        pass
    return out
