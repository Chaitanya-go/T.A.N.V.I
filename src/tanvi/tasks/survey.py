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
    candidates: List[Dict] = field(default_factory=list)  # {path, kind, rank, why, depth, size}
    excluded: Dict[str, int] = field(default_factory=dict)  # reason -> count
    estimate_seconds: float = 0.0

    @property
    def candidate_counts(self) -> Counter:
        return Counter(c["kind"] for c in self.candidates)


def _is_dataset(files: List[str]) -> Optional[str]:
    """Reason a folder's own files form a dataset, or None."""
    n = len(files)
    if n < DATASET_MIN_FILES:
        return None
    exts = Counter(os.path.splitext(f)[1].lower() for f in files)
    ext, cnt = exts.most_common(1)[0]
    share = cnt / n
    kinds = Counter(kind_of(f) for f in files)
    data_share = (kinds["data"] + kinds["model"]) / n
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    numbered = sum(1 for s in names if _NUMBERED_RE.match(s)) / n
    camera = sum(1 for s in names if _CAMERA_RE.match(s)) / n
    if camera >= 0.5:
        return None  # a phone/camera roll is personal, not a dataset
    if data_share >= 0.5:
        return f"{n} data files ({ext} mostly) — looks like a training/data set"
    if share >= 0.8 and (kind_of("x" + ext) in ("image", "data") and (numbered >= 0.6 or ext in (".bmp", ".tif", ".tiff"))):
        return f"{cnt} numbered {ext} files — looks like a dataset, not personal documents"
    if share >= 0.9 and numbered >= 0.8:
        return f"{cnt} numbered {ext} files — looks like generated data"
    return None


def survey(roots: Sequence[str], extensions: Sequence[str], target_words: Sequence[str] = (),
           recursive: bool = True, cached: Sequence[str] = ()) -> SurveyResult:
    exts = tuple(e.lower() for e in extensions)
    res = SurveyResult(roots=list(roots))
    dir_files: Dict[str, List[str]] = defaultdict(list)
    excluded_dirs: Dict[str, Tuple[str, str]] = {}  # dir -> (kind, reason)
    photo_dirs = set()

    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            low = {d.lower() for d in dirnames} | {f.lower() for f in filenames}
            marker = sorted(low & PROJECT_MARKERS)
            if marker and os.path.normcase(dirpath) != os.path.normcase(root):
                n = sum(len(fs) for _, _, fs in os.walk(dirpath))
                excluded_dirs[dirpath] = ("code project", f"code project ({marker[0]}), {n} files")
                res.collections.append(Collection(dirpath, "code project", n, f"contains {marker[0]}"))
                res.total_files += n
                res.excluded[f"inside code projects"] = res.excluded.get("inside code projects", 0) + n
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if d.lower() not in _SKIP_WALK and not d.startswith(".")
                           and d.lower() not in ("node_modules", "venv", ".venv", "__pycache__")]
            for f in filenames:
                dir_files[dirpath].append(os.path.join(dirpath, f))
            if not recursive:
                dirnames[:] = []

    # Classify folders by their own files
    for d, files in dir_files.items():
        kinds = Counter(kind_of(f) for f in files)
        if kinds["model"] >= 1 and (kinds["model"] + kinds["data"]) >= 0.5 * len(files):
            excluded_dirs[d] = ("model folder", f"{kinds['model']} model/checkpoint files")
            res.collections.append(Collection(d, "model folder", len(files), f"{kinds['model']} model files"))
            continue
        reason = _is_dataset(files)
        if reason:
            excluded_dirs[d] = ("dataset", reason)
            res.collections.append(Collection(d, "dataset", len(files), reason))
            continue
        names = [os.path.basename(f) for f in files if kind_of(f) == "image"]
        if len(names) >= 30 and sum(1 for s in names if _CAMERA_RE.match(s)) / len(names) >= 0.5:
            photo_dirs.add(d)
            res.collections.append(Collection(d, "photo library", len(names), "camera/phone photos", excluded=False))

    tw = [w.lower() for w in target_words if w]
    root_norm = [os.path.normcase(os.path.abspath(r)) for r in roots]
    for d, files in dir_files.items():
        excl = excluded_dirs.get(d)
        depth = min((os.path.normcase(os.path.abspath(d))[len(r):].count(os.sep) for r in root_norm
                     if os.path.normcase(os.path.abspath(d)).startswith(r)), default=0)
        for f in files:
            res.total_files += 1
            k = kind_of(f)
            res.by_kind[k] += 1
            ext = os.path.splitext(f)[1].lower()
            if excl:
                key = f"in a {excl[0]}"
                res.excluded[key] = res.excluded.get(key, 0) + 1
                continue
            if ext not in exts:
                key = f"not a form this task needs ({k})"
                res.excluded[key] = res.excluded.get(key, 0) + 1
                continue
            if is_sensitive_file(f):
                res.excluded["may contain secrets"] = res.excluded.get("may contain secrets", 0) + 1
                continue
            try:
                size = os.path.getsize(f)
            except OSError:
                res.excluded["could not be opened"] = res.excluded.get("could not be opened", 0) + 1
                continue
            lo, hi = SIZE_LIMITS.get("image" if ext in IMAGE_EXTENSIONS else "document")
            if size < lo or size > hi:
                why = "too small to be a document (icon/thumbnail)" if size < lo else "too large for this kind of document"
                res.excluded[why] = res.excluded.get(why, 0) + 1
                continue
            name = os.path.basename(f).lower()
            rank, why = 0.0, []
            if tw and any(w in name for w in tw):
                rank += 5
                why.append("name matches")
            if depth == 0:
                rank += 2
            rank -= 0.5 * depth
            if ext not in IMAGE_EXTENSIONS:
                rank += 1.5
            if d in photo_dirs:
                rank -= 2
                why.append("photo library")
            res.candidates.append({"path": f, "kind": "image" if ext in IMAGE_EXTENSIONS else "document",
                                   "rank": round(rank, 2), "why": ", ".join(why), "depth": depth, "size": size})
    res.candidates.sort(key=lambda c: (-c["rank"], c["depth"], c["path"].lower()))
    res.estimate_seconds = pre_estimate([c["path"] for c in res.candidates], cached)
    return res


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
