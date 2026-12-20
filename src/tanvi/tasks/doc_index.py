"""
src/tanvi/tasks/doc_index.py — Local SQLite cache of extracted document text.

Keyed by path + size + modification time, so an unchanged file is never read twice and a
changed file is always re-read. Stored in data/tasks/doc_index.sqlite on this computer only.
"""

import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

from tanvi.tasks.extract import EXTRACTOR_VERSION, Extraction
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

    def get(self, path: str, size: int, mtime_ns: int) -> Optional[Extraction]:
        with self._lock:
            row = self._conn.execute(
                "SELECT size, mtime_ns, version, status, reason, pages, method, text FROM docs WHERE path = ?",
                (path,),
            ).fetchone()
        if not row:
            return None
        r_size, r_mtime, version, status, reason, pages, method, text = row
        if r_size != size or r_mtime != mtime_ns or version != EXTRACTOR_VERSION:
            return None
        return Extraction(status=status, text=text or "", pages=pages or 0, method=method or "", reason=reason or "")

    def put(self, path: str, size: int, mtime_ns: int, ex: Extraction) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?,?,?,?,?)",
                (path, size, mtime_ns, EXTRACTOR_VERSION, ex.status, ex.reason, ex.pages, ex.method, ex.text, time.time()),
            )
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()
