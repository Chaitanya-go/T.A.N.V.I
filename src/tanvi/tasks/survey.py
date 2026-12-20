"""
src/tanvi/tasks/survey.py — Environment assessment for file tasks, from metadata only (nothing is opened).

Given folders and the task brief, it:
  1. counts what is there by kind (documents, images, video, archives, programs, models, data, code),
  2. recognises collections that are not personal documents, with a reason:
       code project   (.git, package.json, requirements.txt, venv, node_modules ...)
       model folder   (.pth, .ckpt, .onnx, .safetensors ... checkpoints)
       dataset        (hundreds of same-type data/image files, numbered frames, .dat/.npy shards)
     and tells them apart from a personal photo library (camera names like IMG_2025...), which is kept
     but examined later,
  3. selects candidates: files in the forms the brief allows, sensible sizes, outside excluded collections,
  4. ranks them (name matches the target, top-level, documents before images, photo library last),
  5. estimates the reading time from the workload (see estimate.py).
Every file that is not a candidate is counted under an explicit exclusion reason.
"""

import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from tanvi.tasks.estimate import pre_estimate
from tanvi.tasks.scope import IMAGE_EXTENSIONS, display_path, is_sensitive_file

KINDS: Dict[str, Tuple[str, ...]] = {
    "document": (".pdf", ".docx", ".doc", ".odt", ".rtf", ".txt", ".md", ".pptx", ".xlsx", ".csv"),
    "image": (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic", ".svg"),
    "video": (".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".flv", ".m4v"),
    "audio": (".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".opus"),
    "archive": (".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz", ".iso"),
    "program": (".exe", ".msi", ".bat", ".cmd", ".ps1", ".dll", ".apk", ".appx", ".msix", ".jar", ".sys"),
    "model": (".pth", ".pt", ".ckpt", ".onnx", ".safetensors", ".h5", ".hdf5", ".pb", ".tflite", ".gguf",
              ".pkl", ".joblib", ".keras", ".mlmodel", ".engine"),
    "data": (".dat", ".npy", ".npz", ".tfrecord", ".parquet", ".arrow", ".bin", ".idx", ".lmdb", ".mat",
             ".feather", ".pickle", ".db", ".sqlite"),
    "code": (".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs",
             ".ipynb", ".html", ".css", ".json", ".yaml", ".yml", ".xml", ".sh", ".kt", ".swift"),
}
_EXT_KIND = {e: k for k, es in KINDS.items() for e in es}
PROJECT_MARKERS = {
    ".git", "package.json", "requirements.txt", "pyproject.toml", "setup.py", "cmakelists.txt", "cargo.toml",
    "go.mod", "pom.xml", "build.gradle", "node_modules", "venv", ".venv", "gemfile", "composer.json",
}
_SKIP_WALK = {"$recycle.bin", "system volume information", "appdata"}
_CAMERA_RE = re.compile(r"^(?:img|pxl|dsc|dscn|photo|vid|screenshot|whatsapp image|scan)[\s_-]?\d", re.IGNORECASE)
_NUMBERED_RE = re.compile(r"^\D{0,12}\d{3,}\D{0,6}$")

DATASET_MIN_FILES = 150
SIZE_LIMITS = {"document": (1, 150 * 1024 * 1024), "image": (12 * 1024, 40 * 1024 * 1024)}


def kind_of(path: str) -> str:
    return _EXT_KIND.get(os.path.splitext(path)[1].lower(), "other")


@dataclass
class Collection:
    path: str
    kind: str  # code project | model folder | dataset | photo library
    files: int
    reason: str
    excluded: bool = True


@dataclass
class SurveyResult:
    roots: List[str]
    total_files: int = 0
    by_kind: Counter = field(default_factory=Counter)
    collections: List[Collection] = field(default_factory=list)
    candidates: List[Dict] = field(default_factory=list)  # {path, kind, rank, why, depth, size, mtime_ns}
    excluded: Dict[str, int] = field(default_factory=dict)  # reason -> count
    estimate_seconds: float = 0.0

    @property
    def candidate_counts(self) -> Counter:
        return Counter(c["kind"] for c in self.candidates)


def _is_dataset(files: List[str]) -> Optional[str]:
    """
    Reason a folder's own NON-document files form a dataset, or None. Documents (PDF, Word, ...) are never
    treated as dataset material: 150 numbered exam-form PDFs are still personal documents.
    """
    media = [f for f in files if kind_of(f) != "document"]
    n = len(media)
    if n < DATASET_MIN_FILES:
        return None
    exts = Counter(os.path.splitext(f)[1].lower() for f in media)
    ext, cnt = exts.most_common(1)[0]
    share = cnt / n
    kinds = Counter(kind_of(f) for f in media)
    data_share = (kinds["data"] + kinds["model"]) / n
    names = [os.path.splitext(os.path.basename(f))[0] for f in media]
    numbered = sum(1 for s in names if _NUMBERED_RE.match(s)) / n
    camera = sum(1 for s in names if _CAMERA_RE.match(s)) / n
    if camera >= 0.5:
        return None  # a phone/camera roll is personal, not a dataset
    if data_share >= 0.5:
        return f"{n} data files ({ext} mostly) — looks like a training/data set"
    if share >= 0.8 and kind_of("x" + ext) in ("image", "data") and (numbered >= 0.6 or ext in (".bmp", ".tif", ".tiff")):
        return f"{cnt} numbered {ext} files — looks like a dataset, not personal documents"
    return None


def _is_pattern_member(path: str) -> bool:
    """A file that follows a dataset's naming pattern (numbered frames/shards)."""
    return bool(_NUMBERED_RE.match(os.path.splitext(os.path.basename(path))[0]))


def survey(roots: Sequence[str], extensions: Sequence[str], target_words: Sequence[str] = (),
           recursive: bool = True, cached: Sequence[str] = (), units_per_second: Optional[float] = None) -> SurveyResult:
    """
    Exclusions are decided file by file. A folder that looks like a dataset, model store or code project
    excludes the files that fit that pattern, but keeps plausible outliers in the forms the task needs:
    documents in data/model folders, images that don't follow the folder's numbering, and files in code
    projects whose names match the target. Size only affects ranking (tiny or huge files rank low).
    """
    exts = tuple(e.lower() for e in extensions)
    tw = [w.lower() for w in target_words if w]
    res = SurveyResult(roots=list(roots))
    dir_files: Dict[str, List[str]] = defaultdict(list)
    dir_context: Dict[str, Tuple[str, str]] = {}  # dir -> (collection kind, reason)
    photo_dirs = set()

    def _name_hit(path: str) -> bool:
        name = os.path.basename(path).lower()
        return bool(tw) and any(w in name for w in tw)

    for root in roots:
        project_root = None
        for dirpath, dirnames, filenames in os.walk(root):
            if project_root and not (os.path.normcase(dirpath) + os.sep).startswith(os.path.normcase(project_root) + os.sep):
                project_root = None
            low = {d.lower() for d in dirnames} | {f.lower() for f in filenames}
            marker = sorted(low & PROJECT_MARKERS)
            if marker and project_root is None and os.path.normcase(dirpath) != os.path.normcase(root):
                project_root = dirpath
                n = sum(len(fs) for _, _, fs in os.walk(dirpath))
                res.collections.append(Collection(dirpath, "code project", n, f"contains {marker[0]}"))
            if project_root:
                dir_context[dirpath] = ("code project", "inside a code project")
            dirnames[:] = [d for d in dirnames if d.lower() not in _SKIP_WALK and not d.startswith(".")
                           and d.lower() not in ("node_modules", "venv", ".venv", "__pycache__")]
            for f in filenames:
                dir_files[dirpath].append(os.path.join(dirpath, f))
            if not recursive:
                dirnames[:] = []

    for d, files in dir_files.items():
        if d in dir_context:
            continue
        kinds = Counter(kind_of(f) for f in files)
        non_docs = len(files) - kinds["document"]
        if kinds["model"] >= 1 and non_docs and (kinds["model"] + kinds["data"]) >= 0.5 * non_docs:
            dir_context[d] = ("model folder", f"{kinds['model']} model/checkpoint files")
            res.collections.append(Collection(d, "model folder", len(files), f"{kinds['model']} model files"))
            continue
        reason = _is_dataset(files)
        if reason:
            dir_context[d] = ("dataset", reason)
            res.collections.append(Collection(d, "dataset", len(files), reason))
            continue
        names = [os.path.basename(f) for f in files if kind_of(f) == "image"]
        if len(names) >= 30 and sum(1 for s in names if _CAMERA_RE.match(s)) / len(names) >= 0.5:
            photo_dirs.add(d)
            res.collections.append(Collection(d, "photo library", len(names), "camera/phone photos", excluded=False))

    def _count(reason: str):
        res.excluded[reason] = res.excluded.get(reason, 0) + 1

    root_norm = [os.path.normcase(os.path.abspath(r)) for r in roots]
    for d, files in dir_files.items():
        ctx = dir_context.get(d)
        depth = min((os.path.normcase(os.path.abspath(d))[len(r):].count(os.sep) for r in root_norm
                     if os.path.normcase(os.path.abspath(d)).startswith(r)), default=0)
        for f in files:
            res.total_files += 1
            k = kind_of(f)
            res.by_kind[k] += 1
            ext = os.path.splitext(f)[1].lower()
            if ext not in exts:
                _count(f"in a {ctx[0]}" if ctx else f"not a form this task needs ({k})")
                continue
            rank, why = 0.0, []
            if ctx:
                kind = ctx[0]
                outlier = (
                    (kind == "code project" and _name_hit(f))
                    or (kind in ("dataset", "model folder") and (k == "document" or not _is_pattern_member(f)))
                )
                if not outlier:
                    _count(f"in a {kind}")
                    continue
                rank -= 3
                why.append(f"inside a {kind} (kept: doesn't fit its pattern)")
            if is_sensitive_file(f):
                _count("may contain secrets")
                continue
            try:
                st = os.stat(f)
                size, mtime_ns = int(st.st_size), int(st.st_mtime_ns)
            except OSError:
                _count("could not be opened")
                continue
            if size == 0:
                _count("empty file (0 bytes)")
                continue
            lo, hi = SIZE_LIMITS.get("image" if ext in IMAGE_EXTENSIONS else "document")
            if size < lo:
                rank -= 2
                why.append("very small (maybe an icon)")
            elif size > hi:
                rank -= 1
                why.append("very large")
            if _name_hit(f):
                rank += 5
                why.insert(0, "name matches")
            if depth == 0:
                rank += 2
            rank -= 0.5 * depth
            if ext not in IMAGE_EXTENSIONS:
                rank += 1.5
            if d in photo_dirs:
                rank -= 2
                why.append("photo library")
            res.candidates.append({"path": f, "kind": "image" if ext in IMAGE_EXTENSIONS else "document",
                                   "rank": round(rank, 2), "why": ", ".join(why), "depth": depth, "size": size,
                                   "mtime_ns": mtime_ns})
    res.candidates.sort(key=lambda c: (-c["rank"], c["depth"], c["path"].lower()))
    res.estimate_seconds = pre_estimate([c["path"] for c in res.candidates], cached, units_per_second)
    return res


def select_paths(paths: Sequence[str], roots: Sequence[str], extensions: Sequence[str],
                 target_words: Sequence[str] = ()) -> Tuple[List[str], Dict[str, int]]:
    """
    The same task-aware selection policy for ANY route (direct folder scans, find_files sets):
    returns (allowed paths in the given order, exclusion reasons with counts).
    """
    res = survey(roots, extensions, target_words, recursive=True)
    allowed = {os.path.normcase(c["path"]) for c in res.candidates}
    keep = [p for p in paths if os.path.normcase(os.path.abspath(p)) in allowed]
    dropped: Dict[str, int] = {}
    for p in paths:
        if os.path.normcase(os.path.abspath(p)) not in allowed:
            k = kind_of(p)
            reason = "not a form this task needs" if os.path.splitext(p)[1].lower() not in extensions else "excluded by the survey policy"
            dropped[f"{reason} ({k})"] = dropped.get(f"{reason} ({k})", 0) + 1
    return keep, dropped


def describe(res: SurveyResult) -> List[str]:
    """Planner-facing summary lines (names of folders only, no contents)."""
    cc = res.candidate_counts
    top = sum(1 for c in res.candidates if c["depth"] == 0)
    lines = [f"{res.total_files} files surveyed (metadata only). Candidates for this task: {cc['document']} documents"
             f" and {cc['image']} images ({top} directly in the folder, {len(res.candidates) - top} in subfolders)."]
    for col in res.collections[:12]:
        verb = "EXCLUDED" if col.excluded else "kept, examined last"
        lines.append(f"- {col.kind} at {display_path(col.path)}: {col.reason} ({verb})")
    for reason, n in sorted(res.excluded.items(), key=lambda kv: -kv[1]):
        lines.append(f"- excluded {n}: {reason}")
    return lines
