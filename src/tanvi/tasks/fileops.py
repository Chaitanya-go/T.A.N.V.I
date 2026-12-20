"""
src/tanvi/tasks/fileops.py — Native file operations: plan -> approve -> execute -> verify -> undo.

No shell commands. Every operation:
  1. is PLANNED first (exact sources with their file identity, exact destinations, conflicts),
  2. is executed only for the approved plan; a file that changed since approval is not touched,
  3. never overwrites anything (an existing destination is a conflict, not a replacement),
  4. is VERIFIED on disk afterwards (destination present with the same size; source gone for moves),
  5. is written to a journal so it can be undone (undo also verifies before touching anything).
"""

import json
import os
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from tanvi.actions.write_paths import get_file_identity
from tanvi.tasks.scope import check_destination, display_path, is_sensitive_file
from tanvi.tasks.storage import journal_dir
from tanvi.utils.logger import get_logger

logger = get_logger("FileOps")


@dataclass
class PlannedItem:
    src: str
    dest: str
    identity: Optional[Tuple[int, int, int, int]]
    status: str = "planned"  # planned | done | failed | skipped | undone
    reason: str = ""
    # What we left on disk, recorded right after the operation: undo only touches a file that still matches
    post_identity: Optional[Tuple[int, int, int, int]] = None
    post_digest: str = ""
    pre_digest: str = ""  # fingerprint of the source, journaled BEFORE the file is touched (crash recovery evidence)
    expected_digest: str = ""  # content digest bound at planning/approval time


_DIGEST_LIMIT = 512 * 1024 * 1024


def file_digest(path: str) -> str:
    """SHA-256 of the file ('' for very large files, which then rely on identity + mtime)."""
    import hashlib

    try:
        if os.path.getsize(path) > _DIGEST_LIMIT:
            return ""
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


@dataclass
class TransferPlan:
    kind: str  # move | copy | rename
    destination: str
    items: List[PlannedItem] = field(default_factory=list)
    conflicts: List[Tuple[str, str]] = field(default_factory=list)  # (src, reason) — not part of the plan
    create_destination: bool = False
    source_set: str = ""  # classification set id this plan was built from, if any

    def digest(self) -> str:
        """What the user approves: kind, destination and each file's exact identity."""
        body = json.dumps(
            [self.kind, os.path.normcase(self.destination),
             [(os.path.normcase(i.src), os.path.normcase(i.dest), i.identity, i.expected_digest) for i in self.items]],
            sort_keys=True,
        )
        import hashlib

        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def describe(self, max_names: int = 4) -> str:
        n = len(self.items)
        verb = {"move": "Move", "copy": "Copy", "rename": "Rename"}[self.kind]
        names = ", ".join(os.path.basename(i.src) for i in self.items[:max_names])
        more = f" and {n - max_names} more" if n > max_names else ""
        if self.kind == "rename":
            pairs = ", ".join(f"{os.path.basename(i.src)} to {os.path.basename(i.dest)}" for i in self.items[:max_names])
            return f"{verb} {n} file{'s' if n != 1 else ''}: {pairs}{more}"
        where = display_path(self.destination)
        create = " (I'll create that folder)" if self.create_destination else ""
        return f"{verb} {n} file{'s' if n != 1 else ''} into {where}{create}: {names}{more}"


@dataclass
class OperationRecord:
    op_id: str
    kind: str
    destination: str
    created_folder: bool
    items: List[PlannedItem]
    created_at: float
    undone: bool = False
    state: str = "complete"  # in_progress (intent written, not finished) | complete | recovered
    journal_error: str = ""

    def counts(self) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for i in self.items:
            c[i.status] = c.get(i.status, 0) + 1
        return c


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def plan_transfer(kind: str, sources: Sequence[str], destination: str) -> TransferPlan:
    if kind not in ("move", "copy"):
        raise ValueError("kind must be 'move' or 'copy'")
    dest = os.path.abspath(destination)
    plan = TransferPlan(kind=kind, destination=dest, create_destination=not os.path.isdir(dest))
    bad_dest = check_destination(dest)
    seen_dest = set()
    for raw in sources:
        src = os.path.abspath(raw)
        if bad_dest:
            plan.conflicts.append((src, bad_dest))
            continue
        if not os.path.isfile(src):
            plan.conflicts.append((src, "the file no longer exists"))
            continue
        if is_sensitive_file(src) or check_destination(os.path.dirname(src)):
            plan.conflicts.append((src, "protected file"))
            continue
        if _same_dir(os.path.dirname(src), dest):
            plan.conflicts.append((src, "already in that folder"))
            continue
        target = os.path.join(dest, os.path.basename(src))
        key = os.path.normcase(target)
        if os.path.exists(target) or key in seen_dest:
            plan.conflicts.append((src, f"a file named '{os.path.basename(src)}' is already there"))
            continue
        seen_dest.add(key)
        plan.items.append(PlannedItem(src=src, dest=target, identity=get_file_identity(src), expected_digest=file_digest(src)))
    return plan


def plan_rename(pairs: Sequence[Tuple[str, str]]) -> TransferPlan:
    plan = TransferPlan(kind="rename", destination="")
    seen = set()
    for raw_src, new_name in pairs:
        src = os.path.abspath(raw_src)
        new_name = os.path.basename((new_name or "").strip())
        if not new_name or new_name in (".", ".."):
            plan.conflicts.append((src, "invalid new name"))
            continue
        if not os.path.isfile(src):
            plan.conflicts.append((src, "the file no longer exists"))
            continue
        if is_sensitive_file(src) or check_destination(os.path.dirname(src)):
            plan.conflicts.append((src, "protected file"))
            continue
        if os.path.splitext(new_name)[1] == "" and os.path.splitext(src)[1]:
            new_name += os.path.splitext(src)[1]  # keep the extension unless a new one is given
        target = os.path.join(os.path.dirname(src), new_name)
        key = os.path.normcase(target)
        if os.path.exists(target) or key in seen:
            plan.conflicts.append((src, f"'{new_name}' already exists"))
            continue
        seen.add(key)
        plan.items.append(PlannedItem(src=src, dest=target, identity=get_file_identity(src), expected_digest=file_digest(src)))
    return plan


def _journal_path(op_id: str) -> str:
    return str(journal_dir() / f"{op_id}.json")


def _save(record: OperationRecord):
    """Durable journal write (fsync + atomic replace). Raises OSError on failure: callers must not hide it."""
    data = asdict(record)
    tmp = _journal_path(record.op_id) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, _journal_path(record.op_id))


def _tuple(v):
    return tuple(v) if v else None


def load_operation(op_id: str) -> Optional[OperationRecord]:
    try:
        with open(_journal_path(op_id), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    items = [PlannedItem(**{**i, "identity": _tuple(i.get("identity")), "post_identity": _tuple(i.get("post_identity"))})
             for i in data.pop("items", [])]
    return OperationRecord(items=items, **data)


def recover_interrupted_operations() -> List[str]:
    """
    At startup: an operation whose intent was journaled but never completed (crash, power loss, journal
    write failure) is reconciled with what is actually on disk, so it can be reported and undone.
    """
    notes = []
    for path in journal_dir().glob("*.json"):
        rec = load_operation(path.stem)
        if rec is None or rec.state != "in_progress":
            continue
        done = 0
        uncertain = 0
        for item in rec.items:
            if item.status not in ("planned", "in_progress"):
                done += item.status == "done"
                continue
            if item.status == "planned":  # never started
                item.status, item.reason = "skipped", "not started before the interruption"
                continue
            landed = os.path.isfile(item.dest)
            src_gone = not os.path.exists(item.src)
            size_ok = landed and item.identity is not None and os.path.getsize(item.dest) == item.identity[2]
            digest_ok = landed and bool(item.pre_digest) and file_digest(item.dest) == item.pre_digest
            if digest_ok and size_ok and (rec.kind == "copy" or src_gone):
                item.status, item.reason = "done", "recovered after an interruption (fingerprint matches)"
                item.post_identity, item.post_digest = get_file_identity(item.dest), file_digest(item.dest)
                done += 1
            elif landed:
                # Something is there, but nothing proves it is the file we were moving: never touch it
                item.status = "uncertain"
                item.reason = "a file is at the destination but it can't be confirmed as the one being moved"
                uncertain += 1
            else:
                item.status, item.reason = "skipped", "not completed before the interruption"
        rec.state = "recovered"
        try:
            _save(rec)
        except OSError:
            continue
        verb = {"move": "moved", "copy": "copied", "rename": "renamed"}.get(rec.kind, rec.kind)
        note = (f"An interrupted {rec.kind} was found: {done} of {len(rec.items)} files had been {verb} "
                f"(verified by fingerprint; those can be undone, operation {rec.op_id}).")
        if uncertain:
            note += (f" {uncertain} file(s) at the destination couldn't be confirmed, so I won't undo them "
                     "automatically; please check them.")
        notes.append(note)
    return notes


class IntegrityError(OSError):
    """The copy on disk is not byte-for-byte the original."""


def _verified_temp_copy(src: str, dest: str, expected_digest: str) -> str:
    """Copies src next to dest under a temporary name and checks it against the source's fingerprint.
    Fails safely if no fingerprint is available or the copy doesn't match; the source is never touched."""
    if not expected_digest:
        raise IntegrityError(f"cannot verify copy of {os.path.basename(src)}: fingerprint unavailable")
    tmp = dest + f".tanvi-{uuid.uuid4().hex[:6]}.part"
    shutil.copy2(src, tmp)
    actual = file_digest(tmp)
    if not actual or actual != expected_digest:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise IntegrityError(f"copy of {os.path.basename(src)} does not match the original")
    return tmp


def _move_noreplace(src: str, dest: str, expected_digest: str = ""):
    if os.path.exists(dest):
        raise FileExistsError(dest)
    try:
        os.rename(src, dest)  # atomic and never replaces on Windows; fails across drives
    except OSError as e:
        if os.path.exists(dest) or getattr(e, "winerror", None) != 17:  # 17 = different drive
            raise
        # Across drives: verify fingerprint is available, copy and verify BEFORE removing the source
        expected_digest = expected_digest or file_digest(src)
        tmp = _verified_temp_copy(src, dest, expected_digest)
        try:
            os.rename(tmp, dest)
        except OSError:
            os.remove(tmp)
            raise
        actual = file_digest(dest)
        if not actual or actual != expected_digest:
            os.remove(dest)
            raise IntegrityError(f"copy of {os.path.basename(src)} does not match the original")
        os.remove(src)


def _copy_noreplace(src: str, dest: str, expected_digest: str = ""):
    if os.path.exists(dest):
        raise FileExistsError(dest)
    expected_digest = expected_digest or file_digest(src)
    tmp = _verified_temp_copy(src, dest, expected_digest)
    try:
        os.rename(tmp, dest)
    except OSError:
        os.remove(tmp)
        raise


def _save_quietly(record: "OperationRecord"):
    try:
        _save(record)
    except OSError:
        pass


def execute_plan(plan: TransferPlan, abort_check=None) -> OperationRecord:
    """
    Executes exactly the planned items, verifying each one. Never overwrites.
    The intent is journaled BEFORE anything changes and each result right after it happens; if the journal
    can't be written, nothing (more) is changed and the record says why.
    """
    op_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    record = OperationRecord(op_id, plan.kind, plan.destination, False, plan.items, time.time(), state="in_progress")
    try:
        _save(record)
    except OSError as e:
        for item in plan.items:
            item.status, item.reason = "skipped", "the operation journal could not be written, so nothing was changed"
        record.state, record.journal_error = "complete", f"journal write failed ({type(e).__name__})"
        logger.error(f"🗂️ Journal write failed before {plan.kind}; nothing changed.")
        return record
    if plan.kind in ("move", "copy") and not os.path.isdir(plan.destination):
        bad = check_destination(plan.destination)
        if bad:
            for item in plan.items:
                item.status, item.reason = "failed", bad
            record.state = "complete"
            _save(record)
            return record
        os.makedirs(plan.destination, exist_ok=True)
        record.created_folder = True
    for idx, item in enumerate(plan.items):
        if record.journal_error:
            item.status, item.reason = "skipped", "stopped: the operation journal could not be written"
            continue
        if abort_check and abort_check():
            item.status, item.reason = "skipped", "stopped before this file"
            continue
        cur_digest = file_digest(item.src)
        if get_file_identity(item.src) != item.identity or (item.expected_digest and cur_digest != item.expected_digest):
            item.status, item.reason = "skipped", "the file changed or moved after you approved"
            continue
        if not cur_digest:
            item.status, item.reason = "failed", "fingerprint verification is unavailable, so the original was not touched"
            continue
        # Journal the exact file about to be touched, with its fingerprint, before touching it
        item.status, item.pre_digest = "in_progress", cur_digest
        try:
            _save(record)
        except OSError as e:
            item.status, item.reason = "skipped", "the operation journal could not be written, so it was not touched"
            record.journal_error = f"journal write failed before file {idx + 1} ({type(e).__name__})"
            continue
        try:
            if plan.kind == "copy":
                _copy_noreplace(item.src, item.dest, item.pre_digest)
            else:
                _move_noreplace(item.src, item.dest, item.pre_digest)
        except FileExistsError:
            item.status, item.reason = "failed", "a file with that name appeared in the destination"
            continue
        except IntegrityError:
            item.status, item.reason = "failed", "the copy didn't match the original, so it was discarded; the original is untouched"
            _save_quietly(record)
            continue
        except OSError as e:
            item.status, item.reason = "failed", f"Windows refused ({type(e).__name__}); the file may be open"
            continue
        # Verify on disk: size, and content against the fingerprint taken before anything was touched
        size_ok = os.path.isfile(item.dest) and (item.identity is None or os.path.getsize(item.dest) == item.identity[2])
        src_ok = plan.kind == "copy" or not os.path.exists(item.src)
        post_digest = file_digest(item.dest) if size_ok else ""
        digest_ok = bool(item.pre_digest) and bool(post_digest) and post_digest == item.pre_digest
        if size_ok and src_ok and digest_ok:
            item.status = "done"
            item.post_identity, item.post_digest = get_file_identity(item.dest), post_digest
        elif size_ok and not digest_ok and plan.kind == "copy":
            try:  # our copy is wrong and the original is intact: remove the bad copy
                os.remove(item.dest)
                item.status, item.reason = "failed", "the copy didn't match the original, so it was removed; the original is untouched"
            except OSError:
                item.status, item.reason = "failed", "the copy doesn't match the original (could not remove it)"
        elif size_ok and not digest_ok:
            item.status, item.reason = "failed", ("the moved file doesn't match the original's fingerprint; it was left "
                                                  "at the destination for you to check")
        else:
            item.status, item.reason = "failed", "verification failed after the operation"
        try:
            _save(record)
        except OSError as e:
            record.journal_error = f"journal write failed after {idx + 1} file(s) ({type(e).__name__})"
            logger.error(f"🗂️ {record.journal_error}; stopping {plan.kind}.")
    if not record.journal_error:
        record.state = "complete"
        try:
            _save(record)
        except OSError as e:
            record.journal_error = f"final journal write failed ({type(e).__name__})"
    c = record.counts()
    logger.info(f"🗂️ {plan.kind} op={op_id}: {c}{' (journal problem)' if record.journal_error else ''}")
    return record


def _unchanged_since_operation(item: PlannedItem) -> bool:
    """True only if the file we left is byte-for-byte what is there now (identity, mtime, size and digest)."""
    if item.post_identity is None:
        # Older journal entries: fall back to the original size check
        return item.identity is None or os.path.getsize(item.dest) == item.identity[2]
    cur = get_file_identity(item.dest)
    if cur is None or tuple(cur) != tuple(item.post_identity):
        return False
    return bool(item.post_digest) and file_digest(item.dest) == item.post_digest


def create_folder(path: str) -> Tuple[bool, str, Optional[str]]:
    """(ok, message, op_id). Creating an existing folder is fine and is not journaled."""
    target = os.path.abspath(path)
    bad = check_destination(target)
    if bad:
        return False, bad, None
    if os.path.isdir(target):
        return True, f"The folder {display_path(target)} already exists.", None
    if os.path.exists(target):
        return False, f"{display_path(target)} exists but is a file, not a folder.", None
    try:
        os.makedirs(target)
    except OSError as e:
        return False, f"Couldn't create the folder ({type(e).__name__}).", None
    op_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    _save(OperationRecord(op_id, "create_folder", target, True, [], time.time()))
    return True, f"Created the folder {display_path(target)}.", op_id


def undo_operation(op_id: str) -> Tuple[bool, str]:
    """Reverses a journaled operation where it is still safe to do so; reports anything it couldn't."""
    record = load_operation(op_id)
    if record is None:
        return False, "I couldn't find that operation in the journal."
    if record.undone:
        return False, "That operation was already undone."
    restored, problems = 0, []
    for item in record.items:
        if item.status == "uncertain":
            problems.append(f"{os.path.basename(item.dest)} couldn't be confirmed after an interruption, so I left it")
            continue
        if item.status != "done":
            continue
        if not os.path.isfile(item.dest):
            problems.append(f"{os.path.basename(item.dest)} is no longer where I put it")
            continue
        if not _unchanged_since_operation(item):
            problems.append(f"{os.path.basename(item.dest)} was changed since, so I left it")
            continue
        try:
            if record.kind == "copy":
                os.remove(item.dest)
            else:
                if os.path.exists(item.src):
                    problems.append(f"something new is at the original place of {os.path.basename(item.src)}")
                    continue
                expected_digest = item.post_digest or file_digest(item.dest)
                if not expected_digest:
                    problems.append(f"{os.path.basename(item.dest)} couldn't be verified before moving back, so I left it")
                    continue
                os.makedirs(os.path.dirname(item.src), exist_ok=True)
                _move_noreplace(item.dest, item.src, expected_digest)
                if not os.path.isfile(item.src) or file_digest(item.src) != expected_digest:
                    problems.append(f"{os.path.basename(item.dest)} verification failed after moving back")
                    continue
            item.status = "undone"
            restored += 1
        except IntegrityError:
            problems.append(f"the restored copy of {os.path.basename(item.dest)} didn't match, so the intact file was kept")
        except OSError as e:
            problems.append(f"{os.path.basename(item.dest)}: {type(e).__name__}")
    if record.created_folder and os.path.isdir(record.destination):
        try:
            if not os.listdir(record.destination):
                os.rmdir(record.destination)
        except OSError:
            pass
    if not problems:
        record.undone = True
    _save(record)
    verb = {"move": "moved back", "copy": "removed copies of", "rename": "restored names of", "create_folder": "removed"}.get(record.kind, "reverted")
    msg = f"Undone: {verb} {restored} file{'s' if restored != 1 else ''}." if record.items else "Undone."
    if problems:
        msg += " Not undone: " + "; ".join(problems[:5]) + ("." if len(problems) <= 5 else f"; and {len(problems) - 5} more.")
    return not problems, msg
