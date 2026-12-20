"""
src/tanvi/tasks/estimate.py — Workload-aware time estimates.

Every file gets a cost in "work units" from what it is, not from how many files came before it:
  cached (already read, unchanged)  0
  plain text / Word / Excel         1
  PDF                               1 + size-based pages
  image (needs OCR, runs one at a time)   12
Throughput (units per second) is measured on files that really had to be read, and only trusted
once enough work has been observed; until then a conservative default is used. This avoids the
"27 seconds ... 85 minutes" swings caused by counting instant cache hits as real speed.
"""

import os
import threading
import time
from typing import Iterable, Optional

from tanvi.tasks.scope import IMAGE_EXTENSIONS

DEFAULT_UNITS_PER_SECOND = 6.0  # conservative: ~6 short documents/s with 4 workers, OCR ~0.5 image/s
MIN_OBSERVED_SECONDS = 4.0
MIN_OBSERVED_UNITS = 15.0


def file_cost(path: str, size: Optional[int] = None, cached: bool = False) -> float:
    if cached:
        return 0.0
    ext = os.path.splitext(path)[1].lower()
    if size is None:
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
    if ext in IMAGE_EXTENSIONS:
        return 12.0
    if ext == ".pdf":
        return 1.0 + min(30.0, size / 400_000)  # ~1 unit per 400 KB, bounded (scanned PDFs are big)
    if ext in (".docx", ".pptx", ".xlsx", ".odt"):
        return 1.0 + min(5.0, size / 2_000_000)
    return 0.5


def format_duration(seconds: float) -> str:
    if seconds < 15:
        return "a few seconds"
    if seconds < 90:
        return f"about {int(round(seconds / 10.0)) * 10 or 10} seconds"
    minutes = seconds / 60.0
    if minutes < 60:
        return f"about {int(round(minutes))} minute{'s' if round(minutes) != 1 else ''}"
    return f"about {minutes / 60:.1f} hours"


def pre_estimate(paths: Iterable[str], cached: Iterable[str] = (), units_per_second: Optional[float] = None) -> float:
    """Seconds, before anything runs (used in the approval question). Cached files cost nothing; the rate is
    the speed measured on this computer when known, else a conservative default."""
    cached = set(cached)
    units = sum(file_cost(p, cached=p in cached) for p in paths)
    return units / max(0.05, units_per_second or DEFAULT_UNITS_PER_SECOND)


class ThroughputEstimator:
    """Tracks remaining work units and measured speed on uncached files."""

    def __init__(self, total_units: float, default_rate: Optional[float] = None):
        self.default_rate = default_rate or DEFAULT_UNITS_PER_SECOND
        self._lock = threading.Lock()
        self.remaining = float(total_units)
        self.observed_units = 0.0
        self.started = time.monotonic()
        self._first_real = None

    def done(self, units: float, was_cached: bool):
        with self._lock:
            self.remaining = max(0.0, self.remaining - units)
            if not was_cached and units > 0:
                if self._first_real is None:
                    self._first_real = time.monotonic()
                self.observed_units += units

    @property
    def stable(self) -> bool:
        with self._lock:
            elapsed = time.monotonic() - self.started
            return elapsed >= MIN_OBSERVED_SECONDS and self.observed_units >= MIN_OBSERVED_UNITS

    def eta_seconds(self) -> float:
        with self._lock:
            elapsed = time.monotonic() - self.started
            if elapsed >= MIN_OBSERVED_SECONDS and self.observed_units >= MIN_OBSERVED_UNITS:
                rate = self.observed_units / elapsed
            else:
                rate = self.default_rate
            return self.remaining / max(rate, 0.05)

    def measured_rate(self) -> Optional[float]:
        """Units per second actually achieved on uncached files (None if too little was measured)."""
        with self._lock:
            if self._first_real is None or self.observed_units < MIN_OBSERVED_UNITS:
                return None
            elapsed = time.monotonic() - self.started
            return self.observed_units / elapsed if elapsed >= MIN_OBSERVED_SECONDS / 2 else None
