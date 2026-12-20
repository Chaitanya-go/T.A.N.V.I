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

from tanvi.actions.write_paths import get_file_identity
from tanvi.tasks.doc_index import DocumentIndex
from tanvi.tasks.extract import Extraction, extract_document
from tanvi.tasks.estimate import ThroughputEstimator, file_cost
from tanvi.tasks.fileops import file_digest
from tanvi.tasks.scope import DOCUMENT_EXTENSIONS, IMAGE_EXTENSIONS, is_sensitive_file, walk_files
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
    fingerprint: str = ""  # SHA-256 of the content ('' when there is no index or the file is very large)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"name": self.name, "path": self.path, "status": self.status}
        if self.reason:
            out["reason"] = self.reason
        if self.status == "ok":
            out["version"] = [self.size, self.mtime_ns]  # the exact version whose text was read
            if "+partial" in (self.method or ""):
                out["partial"] = True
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
    excluded: List[tuple] = field(default_factory=list)  # (path, reason): not eligible for this task, never read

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

    def partly_read(self) -> List["DocRecord"]:
        return [r for r in self.records if r.status == "ok" and "+partial" in (r.method or "")]

    def changed(self) -> List["DocRecord"]:
        return [r for r in self.by_status("skipped") if r.reason.startswith("changed")]

    def complete(self) -> bool:
        """True only when every eligible file was examined in full (nothing cut by limits, cancel or a file
        changing after approval, and no document only partly read or partly OCR'd)."""
        return self.accounted() and not self.truncated and not self.cancelled and not self.denied_roots and not any(
            r.reason in ("cancelled", "file limit reached") for r in self.by_status("skipped")
        ) and not self.changed() and not self.partly_read()


ProgressFn = Callable[[int, int], None]


class DocumentScanner:
    def __init__(self, index: Optional[DocumentIndex] = None, workers: int = 4, extractor=extract_document):
        self.index = index
        self.workers = max(1, int(workers))
        self.extractor = extractor

    def _extract_one(self, rec: DocRecord, expected=None) -> bool:
        """Fills rec in place. Returns True if the result came from the cache (this path, or the same content
        read earlier under another path). With `expected` (the file identity the user approved), a file that
        differs from it, before or during reading, is not read."""
        if expected is not None and get_file_identity(rec.path) != tuple(expected):
            rec.status, rec.reason = "skipped", "changed after you approved reading it"
            return False
        try:
            st = os.stat(rec.path)
            rec.size, rec.mtime_ns = int(st.st_size), int(st.st_mtime_ns)
        except OSError as e:
            rec.status, rec.reason = "unreadable", f"the file is missing or locked ({type(e).__name__})"
            return False
        ex: Optional[Extraction] = None
        fp, store = "", False
        if self.index is not None:
            try:
                hit = self.index.lookup(rec.path, rec.size, rec.mtime_ns)
                if hit is not None:
                    ex, fp = hit
                    if not fp:  # entry from before fingerprints
                        fp = file_digest(rec.path)
                        if fp:
                            self.index.set_fingerprint(rec.path, fp)
                else:
                    fp = file_digest(rec.path)
                    ex = self.index.get_by_fingerprint(fp)
                    store = True
            except Exception as e:  # cache problems must never fail a scan
                logger.debug(f"Index read skipped: {type(e).__name__}")
                ex, store = None, True
        else:
            fp = file_digest(rec.path)
        cached = ex is not None
        if ex is None:
            ex = self.extractor(rec.path)
        now = get_file_identity(rec.path)
        fp_now = file_digest(rec.path) if fp else ""
        if (now is None or (now[2], now[3]) != (rec.size, rec.mtime_ns)
                or (expected is not None and now != tuple(expected))
                or (fp and fp_now != fp)):
            rec.status, rec.reason = "skipped", "changed while it was being read"
            return False
        rec.status = ex.status if ex.status in ("ok", "empty", "unreadable") else "unreadable"
        rec.reason, rec.pages, rec.method, rec.text = ex.reason, ex.pages, ex.method, ex.text
        rec.fingerprint = fp
        if store and self.index is not None:
            try:
                self.index.put(rec.path, rec.size, rec.mtime_ns, ex, fp)
            except Exception as e:  # cache problems must never fail a scan
                logger.debug(f"Index write skipped: {type(e).__name__}")
        return cached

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
        expected: Optional[Dict[str, tuple]] = None,
    ) -> ScanReport:
        started = time.monotonic()
        report = ScanReport(roots=list(roots))
        exts = tuple(e.lower() for e in extensions) if extensions else DOCUMENT_EXTENSIONS + (IMAGE_EXTENSIONS if include_images else ())
        if paths is not None:
            # An explicit list is filtered exactly like a folder walk: only readable document types are read;
            # everything else (programs, models, datasets, videos...) is excluded with a reason, never queued.
            candidates, skipped = [], []
            for p in paths:
                full = os.path.abspath(p)
                ext = os.path.splitext(full)[1].lower()
                if ext not in exts:
                    report.excluded.append((full, f"not a document type for this task ({ext or 'no extension'})"))
                elif is_sensitive_file(full):
                    skipped.append((full, "may contain secrets"))
                else:
                    candidates.append(full)
        else:
            walk = walk_files(roots, extensions=exts, recursive=recursive, max_files=max_files)
            candidates, skipped, report.truncated = walk.files, walk.skipped, walk.truncated
            report.denied_roots = list(walk.denied_roots)

        for path, reason in skipped:
            report.records.append(DocRecord(path=path, status="skipped", reason=reason))
        todo = [DocRecord(path=p) for p in candidates]
        report.records.extend(todo)
        total, done = len(todo), 0
        lock = threading.Lock()
        costs = {}
        for rec in todo:
            cached = False
            if self.index is not None:
                try:
                    st = os.stat(rec.path)
                    cached = self.index.get(rec.path, int(st.st_size), int(st.st_mtime_ns)) is not None
                except OSError:
                    pass
            costs[rec.path] = (file_cost(rec.path), cached)
        calibrated = None
        if self.index is not None:
            try:
                calibrated = self.index.get_meta("units_per_second")
            except Exception:
                calibrated = None
        estimator = ThroughputEstimator(sum(0.0 if c else u for u, c in costs.values()), calibrated)
        self.last_estimator = estimator

        approved = {os.path.abspath(p): v for p, v in (expected or {}).items() if v is not None}

        def _work(rec: DocRecord) -> bool:
            if cancel is not None and cancel.is_set():
                rec.status, rec.reason = "skipped", "cancelled"
                return False
            return self._extract_one(rec, approved.get(rec.path))

        pool = ThreadPoolExecutor(max_workers=self.workers)
        try:
            futures = {pool.submit(_work, rec): rec for rec in todo}
            for fut in as_completed(futures):
                rec = futures[fut]
                was_cached = False
                try:
                    was_cached = bool(fut.result())
                    if was_cached:
                        report.from_cache += 1
                except Exception as e:
                    rec.status, rec.reason = "unreadable", f"reading failed ({type(e).__name__})"
                units, _ = costs.get(rec.path, (1.0, False))
                estimator.done(0.0 if was_cached else units, was_cached)
                with lock:
                    done += 1
                    if progress:
                        try:
                            progress(done, total, estimator.eta_seconds() if estimator.stable else None)
                        except TypeError:
                            progress(done, total)
                        except Exception:
                            pass
                if cancel is not None and cancel.is_set():
                    for f in futures:
                        f.cancel()  # queued files are dropped at once; only files mid-read finish
                    break
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        for rec in todo:
            if rec.status == "pending":
                rec.status, rec.reason = "skipped", "cancelled"
        rate = estimator.measured_rate()
        if rate and self.index is not None:  # calibrate future estimates with this computer's measured speed
            try:
                prev = self.index.get_meta("units_per_second")
                self.index.set_meta("units_per_second", rate if prev is None else 0.7 * prev + 0.3 * rate)
            except Exception:
                pass
        report.cancelled = bool(cancel is not None and cancel.is_set())
        report.elapsed = time.monotonic() - started
        c = report.counts()
        logger.info(
            f"📚 Scan finished: eligible={c['eligible']} readable={c['readable']} empty={c['empty']} "
            f"unreadable={c['unreadable']} skipped={c['skipped']} cached={report.from_cache} "
            f"truncated={report.truncated} in {report.elapsed:.1f}s"
        )
        return report
