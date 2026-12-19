"""
src/tanvi/tasks/scanner.py — Reads EVERY eligible document in scope and accounts for each one.

Coverage invariant (checked by ScanReport.accounted()):
    readable + empty + unreadable + skipped == eligible
Every file ends in exactly one state with a reason; files never vanish from the count.
Extraction runs on a bounded worker pool, uses the local cache, reports progress and stops
cleanly on cancel (remaining files are recorded as skipped: "cancelled").
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from tanvi.tasks.doc_index import DocumentIndex
from tanvi.tasks.extract import Extraction, extract_document
from tanvi.tasks.scope import DOCUMENT_EXTENSIONS, IMAGE_EXTENSIONS, walk_files
from tanvi.utils.logger import get_logger

logger = get_logger("Scanner")


@dataclass
class DocRecord:
    path: str
    size: int = 0
    mtime_ns: int = 0
    status: str = "pending"  # ok | empty | unreadable | skipped
    reason: str = ""
    pages: int = 0
    method: str = ""
    text: str = ""

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"name": self.name, "path": self.path, "status": self.status}
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass
class ScanReport:
    roots: List[str]
    records: List[DocRecord] = field(default_factory=list)
    truncated: bool = False
    cancelled: bool = False
    elapsed: float = 0.0
    from_cache: int = 0
    denied_roots: List[tuple] = field(default_factory=list)  # (folder, reason): never silently ignored

    def by_status(self, status: str) -> List[DocRecord]:
        return [r for r in self.records if r.status == status]

    def counts(self) -> Dict[str, int]:
        c = {"eligible": len(self.records), "readable": 0, "empty": 0, "unreadable": 0, "skipped": 0}
        for r in self.records:
            key = "readable" if r.status == "ok" else r.status
            if key in c:
                c[key] += 1
        return c

    def accounted(self) -> bool:
        c = self.counts()
        return c["readable"] + c["empty"] + c["unreadable"] + c["skipped"] == c["eligible"]

    def complete(self) -> bool:
        """True only when every eligible file was actually examined (nothing cut by limits or cancel)."""
        return self.accounted() and not self.truncated and not self.cancelled and not self.denied_roots and not any(
            r.reason in ("cancelled", "file limit reached") for r in self.by_status("skipped")
        )


ProgressFn = Callable[[int, int], None]


class DocumentScanner:
    def __init__(self, index: Optional[DocumentIndex] = None, workers: int = 4, extractor=extract_document):
        self.index = index
        self.workers = max(1, int(workers))
        self.extractor = extractor

    def _extract_one(self, rec: DocRecord) -> bool:
        """Fills rec in place. Returns True if the result came from the cache."""
        try:
            st = os.stat(rec.path)
            rec.size, rec.mtime_ns = int(st.st_size), int(st.st_mtime_ns)
        except OSError as e:
            rec.status, rec.reason = "unreadable", f"the file is missing or locked ({type(e).__name__})"
            return False
        cached = self.index.get(rec.path, rec.size, rec.mtime_ns) if self.index else None
        ex: Extraction = cached or self.extractor(rec.path)
        rec.status = ex.status if ex.status in ("ok", "empty", "unreadable") else "unreadable"
        rec.reason, rec.pages, rec.method, rec.text = ex.reason, ex.pages, ex.method, ex.text
        if cached is None and self.index is not None:
            try:
                self.index.put(rec.path, rec.size, rec.mtime_ns, ex)
            except Exception as e:  # cache problems must never fail a scan
                logger.debug(f"Index write skipped: {type(e).__name__}")
        return cached is not None

    def scan(
        self,
        roots: Sequence[str],
        *,
        extensions: Optional[Iterable[str]] = None,
        include_images: bool = False,
        recursive: bool = True,
        max_files: int = 5000,
        paths: Optional[Sequence[str]] = None,
        progress: Optional[ProgressFn] = None,
        cancel: Optional[threading.Event] = None,
    ) -> ScanReport:
        started = time.monotonic()
        report = ScanReport(roots=list(roots))
        if paths is not None:
            candidates = [os.path.abspath(p) for p in paths]
            skipped = []
        else:
            exts = tuple(extensions) if extensions else DOCUMENT_EXTENSIONS + (IMAGE_EXTENSIONS if include_images else ())
            walk = walk_files(roots, extensions=exts, recursive=recursive, max_files=max_files)
            candidates, skipped, report.truncated = walk.files, walk.skipped, walk.truncated
            report.denied_roots = list(walk.denied_roots)

        for path, reason in skipped:
            report.records.append(DocRecord(path=path, status="skipped", reason=reason))
        todo = [DocRecord(path=p) for p in candidates]
        report.records.extend(todo)
        total, done = len(todo), 0
        lock = threading.Lock()

        def _work(rec: DocRecord) -> bool:
            if cancel is not None and cancel.is_set():
                rec.status, rec.reason = "skipped", "cancelled"
                return False
            return self._extract_one(rec)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(_work, rec): rec for rec in todo}
            for fut in as_completed(futures):
                rec = futures[fut]
                try:
                    if fut.result():
                        report.from_cache += 1
                except Exception as e:
                    rec.status, rec.reason = "unreadable", f"reading failed ({type(e).__name__})"
                with lock:
                    done += 1
                    if progress:
                        try:
                            progress(done, total)
                        except Exception:
                            pass
        for rec in todo:
            if rec.status == "pending":
                rec.status, rec.reason = "skipped", "cancelled"
        report.cancelled = bool(cancel is not None and cancel.is_set())
        report.elapsed = time.monotonic() - started
        c = report.counts()
        logger.info(
            f"📚 Scan finished: eligible={c['eligible']} readable={c['readable']} empty={c['empty']} "
            f"unreadable={c['unreadable']} skipped={c['skipped']} cached={report.from_cache} "
            f"truncated={report.truncated} in {report.elapsed:.1f}s"
        )
        return report
