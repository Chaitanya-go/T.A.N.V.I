"""
src/tanvi/tasks/doc_index.py — Local SQLite cache of extracted document text.

Keyed by path + size + modification time, so an unchanged file is never read twice and a
changed file is always re-read. Each entry also carries the file's SHA-256 fingerprint, so a file that was
moved, renamed or copied is recognised by its content and not read again. Stored in
data/tasks/doc_index.sqlite on this computer only.
"""

import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from tanvi.tasks.extract import EXTRACTOR_VERSION, Extraction
from tanvi.tasks.fileops import file_digest
from tanvi.tasks.storage import task_data_dir


class DocumentIndex:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else task_data_dir() / "doc_index.sqlite"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS docs ("
            " path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, version INTEGER,"
            " status TEXT, reason TEXT, pages INTEGER, method TEXT, text TEXT, extracted_at REAL)"
        )
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(docs)")}
        if "fingerprint" not in cols:  # databases from before fingerprints: filled in as files are seen again
            self._conn.execute("ALTER TABLE docs ADD COLUMN fingerprint TEXT DEFAULT ''")
        self._conn.execute("CREATE INDEX IF NOT EXISTS docs_fp ON docs (fingerprint)")
        self._conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value REAL)")
        self._conn.commit()

    def get_meta(self, key: str) -> Optional[float]:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return float(row[0]) if row else None

    def set_meta(self, key: str, value: float):
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, float(value)))
            self._conn.commit()

    def is_cached(self, path: str) -> bool:
        """True if an unchanged copy of this file's text is already stored (it won't need reading again)."""
        import os

        try:
            st = os.stat(path)
        except OSError:
            return False
        return self.get(path, int(st.st_size), int(st.st_mtime_ns)) is not None

    def lookup(self, path: str, size: int, mtime_ns: int) -> Optional[Tuple[Extraction, str]]:
        """(extraction, fingerprint or '') for this exact file version, or None if stale/changed on disk."""
        import os

        with self._lock:
            row = self._conn.execute(
                "SELECT size, mtime_ns, version, status, reason, pages, method, text, fingerprint FROM docs WHERE path = ?",
                (path,),
            ).fetchone()
        if not row:
            return None
        r_size, r_mtime, version, status, reason, pages, method, text, fp = row
        if r_size != size or r_mtime != mtime_ns or version != EXTRACTOR_VERSION:
            return None
        if fp and os.path.isfile(path):
            actual = file_digest(path)
            if not actual or actual != fp:
                return None  # content replaced even though size and timestamp match
        return Extraction(status=status, text=text or "", pages=pages or 0, method=method or "", reason=reason or ""), fp or ""

    def get(self, path: str, size: int, mtime_ns: int) -> Optional[Extraction]:
        hit = self.lookup(path, size, mtime_ns)
        return hit[0] if hit else None

    def get_by_fingerprint(self, fingerprint: str) -> Optional[Extraction]:
        """The text of identical content read under another path (moved, renamed or copied file)."""
        if not fingerprint:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT status, reason, pages, method, text FROM docs WHERE fingerprint = ? AND version = ?"
                " ORDER BY extracted_at DESC LIMIT 1", (fingerprint, EXTRACTOR_VERSION),
            ).fetchone()
        if not row:
            return None
        status, reason, pages, method, text = row
        return Extraction(status=status, text=text or "", pages=pages or 0, method=method or "", reason=reason or "")

    def set_fingerprint(self, path: str, fingerprint: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE docs SET fingerprint = ? WHERE path = ?", (fingerprint, path))
            self._conn.commit()

    def put(self, path: str, size: int, mtime_ns: int, ex: Extraction, fingerprint: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO docs (path, size, mtime_ns, version, status, reason, pages, method, text,"
                " extracted_at, fingerprint) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (path, size, mtime_ns, EXTRACTOR_VERSION, ex.status, ex.reason, ex.pages, ex.method, ex.text,
                 time.time(), fingerprint or ""),
            )
            self._conn.commit()

    def prune(self, max_age_days: float = 30, now: Optional[float] = None) -> Dict[str, int]:
        """Drop text no current extractor would use, and text of files that have been gone for a while."""
        import os

        now = time.time() if now is None else now
        with self._lock:
            old = self._conn.execute("DELETE FROM docs WHERE version <> ?", (EXTRACTOR_VERSION,)).rowcount or 0
            rows = self._conn.execute("SELECT path FROM docs WHERE extracted_at < ?",
                                      (now - max_age_days * 86400,)).fetchall()
            gone = [r[0] for r in rows if not os.path.exists(r[0])]
            for i in range(0, len(gone), 500):
                chunk = gone[i:i + 500]
                self._conn.execute(f"DELETE FROM docs WHERE path IN ({','.join('?' * len(chunk))})", chunk)
            self._conn.commit()
        return {"outdated_text": old, "missing_files_text": len(gone)}

    def close(self):
        with self._lock:
            self._conn.close()
