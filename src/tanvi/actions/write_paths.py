"""
src/tanvi/actions/write_paths.py — Shared authoritative write-path resolution and write-plan parser.

Used identically by file/document execution handlers, ActionRunner overwrite checks,
ActionGate destination inspection, and PendingApproval validation/rerouting.
"""

import ctypes
import difflib
import os
import re
import tempfile
from typing import Optional, Tuple, Union

from tanvi.paths import PROJECT_ROOT


def get_file_identity(path: str) -> Optional[Tuple[int, int, int, int]]:
    """Returns a stable OS file identity tuple (st_dev, st_ino, st_size, st_mtime_ns) or None."""
    if not path:
        return None
    try:
        st = os.stat(os.path.abspath(path), follow_symlinks=False)
        return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return None

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_WORKSPACE_PREFIX_RE = re.compile(r"^(?:tanvi|t\.a\.n\.v\.i)(?:[/\\]+|$)", re.IGNORECASE)


def _strip_workspace_prefix(path_text: str) -> str:
    """Strips leading 'tanvi'/'t.a.n.v.i' ONLY when it is a complete path component."""
    return _WORKSPACE_PREFIX_RE.sub("", path_text)


def resolve_folder_path(folder_path: str, *, fuzzy: bool = True) -> str:
    """Resolves named folders and relative subfolders; preserves every requested segment."""
    if not folder_path:
        return str(PROJECT_ROOT)

    clean = folder_path.strip().strip('"').strip("'").replace("\\", "/")
    clean = re.sub(r"\bunderscore\b", "_", clean, flags=re.IGNORECASE).strip()
    clean = _strip_workspace_prefix(clean)

    if not clean or clean in (".", "workspace", "project", "tanvi"):
        return str(PROJECT_ROOT)

    if _WIN_DRIVE_RE.match(clean) and not os.path.isabs(clean):
        return os.path.abspath(clean)

    expanded = os.path.expanduser(clean)
    if os.path.isdir(expanded):
        return os.path.abspath(expanded)

    alias_roots = {
        "downloads": os.path.expanduser("~/Downloads"),
        "download": os.path.expanduser("~/Downloads"),
        "desktop": os.path.expanduser("~/Desktop"),
        "documents": os.path.expanduser("~/Documents"),
        "document": os.path.expanduser("~/Documents"),
    }

    parts = [p for p in clean.split("/") if p]
    first_lower = parts[0].lower()
    if first_lower in alias_roots:
        cur_dir = alias_roots[first_lower]
        sub_parts = parts[1:]
    elif os.path.isabs(expanded):
        parent_dir, trailing_seg = os.path.split(os.path.abspath(expanded))
        if fuzzy and trailing_seg and os.path.isdir(parent_dir):
            cur_dir = parent_dir
            sub_parts = [trailing_seg]
        else:
            return os.path.abspath(expanded)
    else:
        cur_dir = str(PROJECT_ROOT)
        sub_parts = parts
        if fuzzy and not os.path.exists(os.path.join(cur_dir, parts[0])):
            for cand_root in [
                os.path.expanduser("~/Downloads"),
                os.path.expanduser("~/Desktop"),
                os.path.expanduser("~/Documents"),
            ]:
                if os.path.isdir(os.path.join(cand_root, parts[0])):
                    cur_dir = cand_root
                    break

    for seg in sub_parts:
        exact = os.path.join(cur_dir, seg)
        if os.path.isdir(exact):
            cur_dir = os.path.abspath(exact)
            continue
        if not fuzzy:
            cur_dir = os.path.abspath(exact)
            continue
        try:
            dirs = [d for d in os.listdir(cur_dir) if os.path.isdir(os.path.join(cur_dir, d))]
        except OSError:
            cur_dir = os.path.abspath(exact)
            continue

        ci_match = next((d for d in dirs if d.lower() == seg.lower()), None)
        if ci_match:
            cur_dir = os.path.abspath(os.path.join(cur_dir, ci_match))
            continue

        prefix_match = next((d for d in dirs if seg.lower() in d.lower() or d.lower().startswith(seg.lower())), None)
        if prefix_match:
            cur_dir = os.path.abspath(os.path.join(cur_dir, prefix_match))
            continue

        close = difflib.get_close_matches(seg, dirs, n=1, cutoff=0.55)
        if close:
            cur_dir = os.path.abspath(os.path.join(cur_dir, close[0]))
            continue

        cur_dir = os.path.abspath(exact)

    return cur_dir


def resolve_target_write_path(raw_path: str) -> str:
    """Strictly resolves write destination paths without fuzzy/prefix folder matching."""
    clean_path = _strip_workspace_prefix((raw_path or "").strip().strip('"').strip("'"))
    clean_path = clean_path.replace("\\", "/")

    if _WIN_DRIVE_RE.match(clean_path) and not os.path.isabs(clean_path):
        return os.path.abspath(clean_path)

    if "/" in clean_path and not os.path.isabs(clean_path):
        dir_part, fname = clean_path.rsplit("/", 1)
        resolved_dir = resolve_folder_path(dir_part, fuzzy=False)
        return os.path.abspath(os.path.join(resolved_dir, fname))

    if not os.path.isabs(clean_path) and not clean_path.startswith((".", "/")):
        return os.path.abspath(os.path.join(str(PROJECT_ROOT), clean_path))
    return os.path.abspath(os.path.expanduser(clean_path))


def plan_word_report(param: str) -> Tuple[str, str, str]:
    """Single authoritative parser for create_word_report -> (doc_path, title, content)."""
    raw = param or ""
    head, sep1, rest = raw.partition("|")
    if sep1:
        first = head.strip().strip('"').strip("'")
        if first.lower().endswith(".docx") and "|" in rest:
            title_part, _, body = rest.partition("|")
            doc_path = resolve_target_write_path(first)
            title = title_part.strip()
            content = body.strip()
        else:
            content = rest.strip()
            if first.lower().endswith(".docx") or "/" in first or "\\" in first:
                doc_path = resolve_target_write_path(first if first.lower().endswith(".docx") else first + ".docx")
                title = os.path.splitext(os.path.basename(doc_path))[0].replace("_", " ")
            else:
                title = first or "Report"
                safe_filename = re.sub(r"[^a-zA-Z0-9_\- ]", "", title).replace(" ", "_")[:40] or "Report"
                doc_path = os.path.abspath(os.path.join(os.path.expanduser("~/Documents"), f"{safe_filename}.docx"))
    else:
        title = head.strip() or "Report"
        content = ""
        safe_filename = re.sub(r"[^a-zA-Z0-9_\- ]", "", title).replace(" ", "_")[:40] or "Report"
        doc_path = os.path.abspath(os.path.join(os.path.expanduser("~/Documents"), f"{safe_filename}.docx"))
    return os.path.abspath(doc_path), title, content


def plan_write_action(action_name: str, param: str) -> Tuple[str, str, str]:
    """Resolves (abs_path, title_or_empty, content) for write_file and create_word_report."""
    if action_name == "create_word_report":
        return plan_word_report(param)
    if action_name == "write_file":
        head, sep, tail = (param or "").partition("|")
        raw_path = head.strip().strip('"').strip("'")
        if not raw_path:
            raise ValueError("Missing destination filename for write_file.")
        resolved = resolve_target_write_path(raw_path)
        content = tail.strip() if sep else ""
        return os.path.abspath(resolved), "", content
    raise ValueError(f"Unsupported write action: {action_name!r}")


def allowed_write_destinations(action_name: str, orig_param: str) -> Tuple[str, str, str]:
    """Returns (orig_resolved_path, downloads_reroute_path, desktop_reroute_path)."""
    orig_path, _, _ = plan_write_action(action_name, orig_param)
    b_name = os.path.basename(orig_path)
    if not b_name or b_name in (".", ".."):
        raise ValueError("Invalid destination basename.")
    return (
        os.path.abspath(orig_path),
        os.path.abspath(os.path.join(os.path.expanduser("~/Downloads"), b_name)),
        os.path.abspath(os.path.join(os.path.expanduser("~/Desktop"), b_name)),
    )


def _atomic_move_noreplace(tmp_path: str, abs_path: str) -> bool:
    """
    Platform-specific atomic rename with no-overwrite semantics.
    Returns True if moved atomically, False if unsupported on this platform;
    raises FileExistsError if abs_path already exists.
    """
    if os.name == "nt":
        ok = ctypes.windll.kernel32.MoveFileExW(tmp_path, abs_path, 0)
        if ok:
            return True
        err = ctypes.GetLastError()
        if err in (80, 183):  # ERROR_FILE_EXISTS / ERROR_ALREADY_EXISTS
            raise FileExistsError(f"Destination already exists: {abs_path}")
        raise OSError(err, f"MoveFileExW failed with error {err}")
    return False


def atomic_write_new_file(filepath: str, data: Union[bytes, str]) -> None:
    """
    Writes to an exclusively owned temp file first, then publishes atomically at filepath
    without overwriting any existing file or leaving partial files on failure.
    """
    abs_path = os.path.abspath(filepath)
    parent_dir = os.path.dirname(abs_path)
    os.makedirs(parent_dir, exist_ok=True)
    is_bytes = isinstance(data, (bytes, bytearray))
    fd, tmp_path = tempfile.mkstemp(prefix=".tanvi_tmp_", dir=parent_dir)
    try:
        if is_bytes:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
        try:
            os.link(tmp_path, abs_path)
        except OSError as link_err:
            if isinstance(link_err, FileExistsError):
                raise
            if _atomic_move_noreplace(tmp_path, abs_path):
                return
            dest_fd = os.open(abs_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            dest_wrote = False
            try:
                if is_bytes:
                    with os.fdopen(dest_fd, "wb") as df:
                        df.write(data)
                        df.flush()
                else:
                    with os.fdopen(dest_fd, "w", encoding="utf-8") as df:
                        df.write(data)
                        df.flush()
                dest_wrote = True
            finally:
                if not dest_wrote:
                    try:
                        os.unlink(abs_path)
                    except OSError:
                        pass
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def atomic_overwrite_if_unchanged(
    filepath: str,
    data: Union[bytes, str],
    expected_file_identity: Optional[Tuple[int, int, int, int]],
) -> Tuple[bool, str]:
    """
    Replaces an existing file only if it still matches the approved identity, without ever
    truncating it in place: the complete new content is staged in a temp file in the same folder,
    flushed and fsync'ed, the destination identity is re-checked, and only then is the staged file
    atomically swapped in (os.replace). On any failure the original file is left untouched.
    """
    if expected_file_identity is None:
        return False, "Missing approved file identity for overwrite."
    abs_path = os.path.abspath(filepath)
    base = os.path.basename(abs_path)
    expected = tuple(expected_file_identity)

    live_id = get_file_identity(abs_path)
    if live_id is None:
        return False, f"Approved overwrite target '{base}' no longer exists."
    if live_id != expected:
        return False, f"File '{base}' was modified or replaced after approval; overwrite cancelled."

    payload = bytes(data) if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=".tanvi_tmp_", dir=os.path.dirname(abs_path))
        with os.fdopen(fd, "wb") as f:
            view = memoryview(payload)
            written = 0
            while written < len(payload):
                n = f.write(view[written:])
                if not n or n <= 0:
                    raise OSError("Short write while staging replacement file.")
                written += n
            f.flush()
            os.fsync(f.fileno())
        if os.path.getsize(tmp_path) != len(payload):
            raise OSError("Staged replacement file size does not match the new content.")
        # Revalidate identity immediately before the atomic replacement
        if get_file_identity(abs_path) != expected:
            return False, f"File '{base}' changed while preparing the overwrite; cancelled and left it unchanged."
        os.replace(tmp_path, abs_path)
        tmp_path = None
        return True, ""
    except OSError as e:
        return False, f"Could not overwrite '{base}' ({e}); the original file was left unchanged."
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
