"""
src/tanvi/actions/files.py — Hardened File Operations, PDF/OCR Reading, Fuzzy Resolution & Protected Paths.
All project roots are anchored to PROJECT_ROOT (never os.getcwd()).
`write_file` enforces protected paths and warns when overwriting existing files.
`open_file` gates executables/scripts/shortcuts and fuzzy-matched files behind explicit confirmation.
"""

import difflib
import os
import re
import shutil
import subprocess

from tanvi.actions.registry import action
from tanvi.actions.common import (
    APP_LOOKUP,
    COMMON_DIRS,
    COMMON_EXTS,
    PROJECT_ROOT,
    logger,
    send_to_recycle_bin,
)
from tanvi.actions.write_paths import (
    atomic_overwrite_if_unchanged,
    atomic_write_new_file,
    get_file_identity,
    resolve_folder_path,
    resolve_target_write_path,
)
from tanvi.safety.policy import (
    DANGEROUS_FILE_EXTENSIONS,
    DANGEROUS_SHELL_APPS,
    SAFE_DOCUMENT_EXTENSIONS,
    is_protected_path,
)


class FilesMixin:
    def _resolve_folder_path(self, folder_path: str) -> str:
        """Resolves named folders and relative subfolders including fuzzy subfolder matching."""
        return resolve_folder_path(folder_path)

    def _is_generic_pdf_query(self, clean_name: str) -> bool:
        """True only when user asks generically for 'random/any/latest pdf' without a filename."""
        lower_clean = clean_name.lower()
        if "pdf" not in lower_clean:
            return False
        generic_markers = ("random", "any ", "any_", "latest", "recent", "newest", "last ")
        return any(m in lower_clean for m in generic_markers)

    def resolve_filepath_with_meta(self, filepath: str, *, allow_fuzzy: bool = True, allow_generic: bool = True):
        """Returns (resolved_path, match_kind) where match_kind is 'exact' | 'fuzzy' | 'generic' | None."""
        if not filepath:
            return None, None

        filepath = filepath.strip().strip('"').strip("'")
        clean_name = re.sub(r"\bunderscore\b", "_", filepath, flags=re.IGNORECASE).strip()
        clean_name = re.sub(r"^(?:tanvi|t\.a\.n\.v\.i)[\\/]", "", clean_name, flags=re.IGNORECASE)
        norm_slash = clean_name.replace("\\", "/")

        if allow_generic and self._is_generic_pdf_query(clean_name):
            target_dir = os.path.expanduser("~/Downloads")
            if "/" in norm_slash:
                dir_hint = norm_slash.rsplit("/", 1)[0]
                cand_dir = self._resolve_folder_path(dir_hint)
                if os.path.isdir(cand_dir):
                    target_dir = cand_dir
            if os.path.exists(target_dir):
                pdf_files = [
                    os.path.join(target_dir, f) for f in os.listdir(target_dir)
                    if f.lower().endswith(".pdf")
                ]
                if pdf_files:
                    pdf_files.sort(key=os.path.getmtime, reverse=True)
                    logger.info(f"📂 Resolved generic PDF request to latest: {pdf_files[0]}")
                    return pdf_files[0], "generic"

        expanded = os.path.expanduser(clean_name)
        if os.path.exists(expanded):
            if os.path.isabs(expanded):
                return os.path.abspath(expanded), "exact"
            # Relative path anchored cleanly against PROJECT_ROOT if it exists there, else abspath
            proj_rel = os.path.join(str(PROJECT_ROOT), clean_name)
            if os.path.exists(proj_rel):
                return os.path.abspath(proj_rel), "exact"
            return os.path.abspath(expanded), "exact"

        if "/" in norm_slash or norm_slash.lower() in ("downloads", "desktop", "documents"):
            dir_part, file_part = (norm_slash.rsplit("/", 1) if "/" in norm_slash else (norm_slash, ""))
            resolved_dir = self._resolve_folder_path(dir_part)
            if not file_part and os.path.isdir(resolved_dir):
                return resolved_dir, "exact"
            if os.path.isdir(resolved_dir) and file_part:
                for ext in COMMON_EXTS:
                    cand = os.path.join(resolved_dir, file_part + ext)
                    if os.path.exists(cand):
                        return os.path.abspath(cand), "exact"
                try:
                    entries = os.listdir(resolved_dir)
                    ci = next((e for e in entries if e.lower() == file_part.lower()), None)
                    if ci:
                        return os.path.abspath(os.path.join(resolved_dir, ci)), "exact"
                    if allow_fuzzy:
                        matches = difflib.get_close_matches(file_part, entries, n=1, cutoff=0.55)
                        if matches:
                            matched_cand = os.path.abspath(os.path.join(resolved_dir, matches[0]))
                            logger.info(f"🔍 Fuzzy matched '{filepath}' inside '{resolved_dir}' -> '{matched_cand}'")
                            return matched_cand, "fuzzy"
                except Exception:
                    pass
                return None, None

        for base in [str(PROJECT_ROOT), os.path.expanduser("~")]:
            cand = os.path.join(base, clean_name)
            if os.path.exists(cand):
                return os.path.abspath(cand), "exact"

        base_name = os.path.basename(clean_name)
        for folder in COMMON_DIRS:
            if not os.path.exists(folder):
                continue
            for ext in COMMON_EXTS:
                cand = os.path.join(folder, base_name + ext)
                if os.path.exists(cand):
                    return os.path.abspath(cand), "exact"

        if allow_fuzzy:
            for folder in COMMON_DIRS:
                if not os.path.exists(folder):
                    continue
                try:
                    entries = os.listdir(folder)
                    matches = difflib.get_close_matches(base_name, entries, n=1, cutoff=0.55)
                    if matches:
                        matched_cand = os.path.abspath(os.path.join(folder, matches[0]))
                        logger.info(f"🔍 Fuzzy matched '{filepath}' -> '{matched_cand}'")
                        return matched_cand, "fuzzy"
                    matches = difflib.get_close_matches(base_name + ".txt", entries, n=1, cutoff=0.55)
                    if matches:
                        matched_cand = os.path.abspath(os.path.join(folder, matches[0]))
                        logger.info(f"🔍 Fuzzy matched '{filepath}' -> '{matched_cand}'")
                        return matched_cand, "fuzzy"
                except Exception:
                    continue

        return None, None

    def resolve_filepath(self, filepath: str) -> str:
        """Resolves a filename, subfolder path, or directory across standard folders."""
        path, _ = self.resolve_filepath_with_meta(filepath)
        return path

    @action(
        name="list_files",
        aliases=["dir", "ls", "scan_folder", "list_dir"],
        risk="low",
        read_only=True,
        description="Lists files and subfolders in Downloads, Desktop, Documents, or workspace.",
        param_description="Folder name or path (default: 'Downloads')",
        param_required=False,
    )
    def list_files(self, folder_path: str = "Downloads") -> dict:
        """Safely lists files and subfolders inside Downloads, Desktop, Documents, or workspace."""
        resolved_dir = self._resolve_folder_path(folder_path or "Downloads")
        if not os.path.isdir(resolved_dir):
            return {"success": False, "message": f"Directory '{folder_path}' could not be found."}

        norm_dir = os.path.abspath(resolved_dir).lower()
        blocked_sys = (r"c:\windows", r"c:\program files", r"c:\program files (x86)")
        if any(norm_dir == b or norm_dir.startswith(b + "\\") for b in blocked_sys):
            return {"success": False, "message": "Safety Shield: Listing protected Windows system directories is restricted."}

        try:
            entries = sorted(os.listdir(resolved_dir))
            hidden_secrets = {".env", "settings.yaml"}
            items, lines = [], []
            for name in entries:
                if name.startswith(".") or name.lower() in hidden_secrets or name.endswith(".key") or name.startswith("project-") and name.endswith(".json"):
                    continue
                full = os.path.join(resolved_dir, name)
                is_dir = os.path.isdir(full)
                size_bytes = 0 if is_dir else os.path.getsize(full)
                size_str = "[DIR]" if is_dir else (
                    f"{size_bytes / (1024*1024):.1f} MB" if size_bytes >= 1024 * 1024 else f"{max(1, size_bytes // 1024)} KB"
                )
                items.append({"name": name, "path": full, "is_dir": is_dir, "size_bytes": size_bytes})
                lines.append(f"- {name} ({size_str})")

            shown_lines = "\n".join(lines[:50])
            if len(lines) > 50:
                shown_lines += f"\n... and {len(lines) - 50} more items."

            summary = f"Directory '{resolved_dir}' contains {len(items)} items:\n{shown_lines}" if items else f"Directory '{resolved_dir}' is empty."
            logger.info(f"📁 Listed {len(items)} items in '{resolved_dir}'")
            return {
                "success": True,
                "directory": resolved_dir,
                "count": len(items),
                "files": items,
                "summary": summary,
                "message": f"Found {len(items)} items in {os.path.basename(resolved_dir) or resolved_dir}.",
            }
        except Exception as e:
            logger.error(f"Error listing directory '{resolved_dir}': {e}")
            return {"success": False, "message": f"Could not list directory: {e}"}

    @action(
        name="open_file",
        aliases=[],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        open_world=True,
        confirm_verbs=("open", "launch"),
        description="Opens a document or file in its default program or a specified app. Executables, scripts, shortcuts, and fuzzy matches require confirmation.",
        param_description="Filename or path, optionally 'file | app_name'",
    )
    def open_file(self, param: str, confirmed: bool = False) -> dict:
        """Opens a file safely, gating executables, scripts, shortcuts, and fuzzy matches behind confirmation."""
        param = (param or "").strip()
        target_file = param
        app_name = None

        if "|" in param:
            p1, p2 = [x.strip() for x in param.split("|", 1)]
            if p1.lower() in APP_LOOKUP or shutil.which(p1):
                app_name, target_file = p1, p2
            else:
                target_file, app_name = p1, p2

        resolved_path, match_kind = self.resolve_filepath_with_meta(
            target_file,
            allow_fuzzy=not confirmed,
            allow_generic=not confirmed,
        )
        if not resolved_path:
            logger.warning(f"❌ Could not resolve file: '{target_file}'")
            return {"success": False, "message": f"I couldn't find '{target_file}' in your Downloads, Desktop, or workspace."}

        file_basename = os.path.basename(resolved_path)
        ext = os.path.splitext(resolved_path)[1].lower()
        is_dangerous_ext = (ext in DANGEROUS_FILE_EXTENSIONS) or (not os.path.isdir(resolved_path) and ext not in SAFE_DOCUMENT_EXTENSIONS)
        is_shell_app = bool(app_name and app_name.lower().strip().replace(".exe", "") in DANGEROUS_SHELL_APPS)

        if (is_dangerous_ext or is_shell_app or match_kind == "fuzzy") and not confirmed:
            reason = (
                f"it is an executable, script, or non-standard file type ('{ext or 'no extension'}')" if is_dangerous_ext
                else f"it fuzzy-matched '{target_file}' to '{file_basename}'" if match_kind == "fuzzy"
                else f"it uses '{app_name}'"
            )
            logger.info(f"🛡️ Permission Gate: Blocked open_file for '{resolved_path}' ({reason}).")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "open_file",
                "target": resolved_path,
                "param": resolved_path if not app_name else f"{resolved_path} | {app_name}",
                "expected_file_identity": get_file_identity(resolved_path) if not os.path.isdir(resolved_path) else None,
                "message": f"I need your confirmation before opening '{file_basename}' because {reason}. Full path: {resolved_path}. Shall I open it?",
            }

        # Block opening protected OS/secret paths (allow workspace source inspection only when explicitly confirmed above)
        norm_p = os.path.abspath(resolved_path).replace("\\", "/").lower()
        if ("/.git/" in norm_p or norm_p.endswith("/.env") or "/windows/" in norm_p or "/system32/" in norm_p) and is_protected_path(resolved_path):
            return {"success": False, "message": f"Safety Shield: Protected path '{file_basename}' cannot be opened this way."}

        if app_name:
            app_key = app_name.lower().strip()
            candidates = APP_LOOKUP.get(app_key, [app_name])
            for cand in candidates:
                if not cand:
                    continue
                exe = shutil.which(cand) or (cand if os.path.exists(cand) else None)
                if exe:
                    try:
                        subprocess.Popen(
                            [exe, resolved_path],
                            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW,
                        )
                        logger.info(f"📂 Opened '{resolved_path}' with {app_name} ({exe})")
                        return {"success": True, "message": f"Opened {file_basename} in {app_name}."}
                    except Exception as e:
                        logger.debug(f"Failed to open with {cand}: {e}")

        try:
            os.startfile(resolved_path)
            logger.info(f"📂 Opened file via default association: {resolved_path}")
            return {"success": True, "message": f"Opened {file_basename} for you."}
        except Exception as e:
            logger.error(f"Error opening file '{resolved_path}': {e}")
            return {"success": False, "message": f"Could not open file: {e}"}

    @staticmethod
    def _clean_extracted_text(text: str) -> str:
        """Cleans null characters and spacing artifacts from PDF/document text extraction."""
        if not text:
            return ""
        cleaned = text.replace("\x00", "")
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _get_ocr_engine(self):
        """Lazy-loads RapidOCR (ONNX CPU) only when a scanned/image PDF page is encountered."""
        if not hasattr(self, "_ocr_engine") or self._ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._ocr_engine = RapidOCR()
                logger.info("🔍 RapidOCR (ONNX CPU) engine initialized for scanned document pages.")
            except Exception as e:
                logger.warning(f"RapidOCR unavailable: {e}")
                self._ocr_engine = False
        return self._ocr_engine if self._ocr_engine is not False else None

    def _extract_pdf_smart(self, path: str, max_chars: int = 20000) -> str:
        """Extracts PDF text with PyMuPDF and RapidOCR fallback on scanned pages."""
        try:
            import pymupdf
            doc = pymupdf.open(path)
            total_pages = len(doc)
            if total_pages == 0:
                return ""

            if total_pages <= 30:
                page_indices = list(range(total_pages))
            else:
                step = total_pages / 30.0
                page_indices = sorted({min(total_pages - 1, int(i * step)) for i in range(30)})

            pdf_texts = []
            total_len = 0
            per_page_cap = max(600, max_chars // max(1, len(page_indices)))
            ocr_pages_done = 0

            for idx in page_indices:
                page = doc[idx]
                txt = self._clean_extracted_text(page.get_text("text") or "")
                if len(txt) < 40 and ocr_pages_done < 6:
                    ocr = self._get_ocr_engine()
                    if ocr is not None:
                        try:
                            pix = page.get_pixmap(dpi=150)
                            ocr_res, _ = ocr(pix.tobytes("png"))
                            if ocr_res:
                                txt = self._clean_extracted_text("\n".join(line[1] for line in ocr_res if len(line) > 1))
                                ocr_pages_done += 1
                        except Exception as oe:
                            logger.debug(f"RapidOCR page {idx + 1} failed: {oe}")

                if txt:
                    snippet = txt[:per_page_cap] if total_pages > 30 else txt
                    pdf_texts.append(f"[Page {idx + 1}/{total_pages}]\n{snippet}")
                    total_len += len(snippet)
                    if total_len >= max_chars:
                        break

            doc.close()
            if pdf_texts:
                return "\n\n".join(pdf_texts)[:max_chars]
        except Exception as e:
            logger.debug(f"PyMuPDF extraction fallback to pypdf for '{path}': {e}")

        try:
            import pypdf
            reader = pypdf.PdfReader(path)
            pdf_texts = []
            total_len = 0
            for idx, page in enumerate(reader.pages[:25], start=1):
                t = self._clean_extracted_text(page.extract_text() or "")
                if t:
                    pdf_texts.append(f"[Page {idx}]\n{t}")
                    total_len += len(t)
                    if total_len >= max_chars:
                        break
            return "\n\n".join(pdf_texts)[:max_chars]
        except Exception as pe:
            logger.warning(f"pypdf extraction failed for '{path}': {pe}")
            return ""

    def _extract_single_file_text(self, path: str, max_chars: int = 20000) -> str:
        """Extracts readable text from .pdf (with OCR fallback), .docx/.doc, or plain-text files."""
        ext = os.path.splitext(path)[1].lower()
        content = ""
        if ext == ".pdf":
            content = self._extract_pdf_smart(path, max_chars=max_chars)
        elif ext in (".docx", ".doc"):
            try:
                import docx
                doc = docx.Document(path)
                content = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])[:max_chars]
            except Exception as de:
                logger.warning(f"docx extraction failed for '{path}': {de}")

        if not content:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(max_chars)
        return self._clean_extracted_text(content)

    @action(
        name="read_file",
        aliases=[],
        risk="high",
        read_only=True,
        requires_confirmation=True,
        self_gated=True,
        confirm_verbs=("read", "open", "summarize"),
        description="Reads text/PDF/Word documents or summarizes all supported files in a folder under confirmation.",
        param_description="Filename, path, or folder path",
    )
    def read_file(self, filepath: str, confirmed: bool = False) -> dict:
        """Reads content from a file (txt, code, PDF, DOCX) or batch-reads a folder under confirmation."""
        resolved_path, match_kind = self.resolve_filepath_with_meta(
            filepath,
            allow_fuzzy=not confirmed,
            allow_generic=not confirmed,
        )
        if not resolved_path:
            cand_dir = self._resolve_folder_path(filepath, fuzzy=not confirmed) if "fuzzy" in self._resolve_folder_path.__code__.co_varnames else self._resolve_folder_path(filepath)
            if os.path.isdir(cand_dir):
                resolved_path = cand_dir
            else:
                return {"success": False, "message": f"File or folder '{filepath}' could not be found."}

        file_basename = os.path.basename(resolved_path) or resolved_path
        is_dir = os.path.isdir(resolved_path)
        if not confirmed:
            kind_label = "all documents in folder" if is_dir else "file"
            logger.info(f"🛡️ Permission Gate: Blocked read_file for {kind_label} '{resolved_path}'. Awaiting confirmation.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "read_file",
                "target": resolved_path,
                "param": resolved_path,
                "expected_file_identity": get_file_identity(resolved_path) if not is_dir else None,
                "message": f"I need your permission before reading {kind_label} '{file_basename}'. Should I proceed?",
            }

        try:
            if is_dir:
                supported_exts = (".pdf", ".docx", ".txt", ".md")
                doc_files = sorted([
                    os.path.join(resolved_path, f) for f in os.listdir(resolved_path)
                    if os.path.isfile(os.path.join(resolved_path, f)) and f.lower().endswith(supported_exts)
                ])
                if not doc_files:
                    return {"success": False, "message": f"No readable PDF, Word, or text files found inside '{file_basename}'."}

                per_file_budget = max(900, min(2500, 14000 // len(doc_files)))
                sections = []
                for fpath in doc_files[:15]:
                    fname = os.path.basename(fpath)
                    extracted = self._extract_single_file_text(fpath, max_chars=per_file_budget)
                    sections.append(f"=== FILE: {fname} ===\n{extracted[:per_file_budget]}")
                content = "\n\n".join(sections)[:15000]
                logger.info(f"📚 Batch-read {len(sections)} files ({len(content)} chars) from folder: {resolved_path}")
                return {
                    "success": True,
                    "target": resolved_path,
                    "content": content,
                    "untrusted_content": True,
                    "files_read": [os.path.basename(p) for p in doc_files[:15]],
                    "message": f"Successfully read {len(sections)} files from '{file_basename}'.",
                }

            content = self._extract_single_file_text(resolved_path, max_chars=12000)
            logger.info(f"📖 Read {len(content)} chars from: {resolved_path}")
            return {
                "success": True,
                "target": resolved_path,
                "content": content,
                "untrusted_content": True,
                "message": f"Successfully read '{file_basename}'.",
            }
        except Exception as e:
            logger.error(f"Error reading '{resolved_path}': {e}")
            return {"success": False, "message": f"Could not read file: {e}"}

    def _resolve_target_write_path(self, raw_path: str) -> str:
        """Resolves destination paths for writing files, anchoring relative paths to PROJECT_ROOT."""
        return resolve_target_write_path(raw_path)

    @action(
        name="write_file",
        aliases=[],
        risk="high",
        read_only=False,
        requires_confirmation=True,
        taint_sensitive=True,
        self_gated=True,
        destructive=True,
        confirm_verbs=("write", "save", "create"),
        description="Writes text or Word (.docx) content to a file under protected-path shield and confirmation.",
        param_description="'filepath | content'",
    )
    def write_file(
        self,
        param: str,
        confirmed: bool = False,
        allow_overwrite: bool = False,
        expected_file_identity=None,
    ) -> dict:
        """Writes content to a file with Safety Shield protection and atomic race-safe overwrite checks."""
        parts = param.partition("|")
        raw_path = parts[0].strip().strip('"').strip("'")
        content = parts[2].strip() if parts[1] else ""

        filepath = self._resolve_target_write_path(raw_path)
        file_basename = os.path.basename(filepath)

        if is_protected_path(filepath):
            logger.error(f"🛡️ SAFETY SHIELD BLOCKED: Attempted write to protected path: {filepath}")
            return {
                "success": False,
                "message": f"Safety Shield: I cannot overwrite protected project or system file '{file_basename}'.",
            }

        exists_now = os.path.exists(filepath)
        exists_warning = " Note: this file already exists and will be overwritten." if exists_now else ""
        if not confirmed or (exists_now and not allow_overwrite):
            if not confirmed:
                logger.info(f"🛡️ Permission Gate: Blocked write_file (exists={exists_now}). Awaiting confirmation.")
            else:
                logger.info(f"🛡️ Overwrite Gate: Target appeared before write (basename={file_basename}); requesting overwrite approval.")
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "write_file",
                "target": filepath,
                "param": f"{filepath} | {content}",
                "content": content,
                "allow_overwrite": exists_now,
                "allow_overwrite_path": os.path.abspath(filepath) if exists_now else None,
                "expected_file_identity": get_file_identity(filepath) if exists_now else None,
                "message": (
                    f"'{file_basename}' already exists and will be overwritten. Do you approve?"
                    if (confirmed and exists_now)
                    else f"I need your permission before writing to '{file_basename}'.{exists_warning} Do you approve?"
                ),
            }

        try:
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            try:
                if filepath.lower().endswith(".docx"):
                    title = os.path.splitext(file_basename)[0].replace("_", " ")
                    try:
                        self._save_docx(
                            filepath,
                            title,
                            content,
                            allow_overwrite=allow_overwrite,
                            expected_file_identity=expected_file_identity,
                        )
                    except ValueError as ov_err:
                        return {"success": False, "verified": False, "message": str(ov_err)}
                elif not allow_overwrite:
                    atomic_write_new_file(filepath, content)
                elif expected_file_identity is not None:
                    ok, ov_err = atomic_overwrite_if_unchanged(filepath, content, expected_file_identity)
                    if not ok:
                        return {"success": False, "verified": False, "message": ov_err}
                elif not os.path.exists(filepath):
                    atomic_write_new_file(filepath, content)
                else:
                    return {
                        "success": False,
                        "verified": False,
                        "message": f"Overwriting '{file_basename}' needs an approval bound to the existing file; nothing was changed.",
                    }
            except FileExistsError:
                return {
                    "success": False,
                    "requires_permission": True,
                    "action_type": "write_file",
                    "target": filepath,
                    "param": f"{filepath} | {content}",
                    "content": content,
                    "allow_overwrite": True,
                    "allow_overwrite_path": os.path.abspath(filepath),
                    "expected_file_identity": get_file_identity(filepath),
                    "message": f"'{file_basename}' now exists and will be overwritten. Do you approve?",
                }
            if not os.path.isfile(filepath):
                return {"success": False, "verified": False, "message": f"Write verification failed for '{file_basename}'."}
            if not filepath.lower().endswith(".docx"):
                with open(filepath, "r", encoding="utf-8", errors="strict") as vf:
                    written = vf.read()
                if written != content:
                    return {"success": False, "verified": False, "message": f"Partial or mismatched write detected for '{file_basename}'."}
            logger.info(f"✍️ Wrote {len(content)} chars.")
            return {"success": True, "verified": True, "target": filepath, "message": f"Successfully created and wrote to '{file_basename}'."}
        except Exception as e:
            logger.error(f"Error writing file: {e}")
            return {"success": False, "message": f"Could not write file: {e}"}

    @action(
        name="delete_file",
        aliases=["recycle_file", "trash_file"],
        risk="high",
        read_only=False,
        requires_confirmation=True,
        taint_sensitive=True,
        self_gated=True,
        destructive=True,
        confirm_verbs=("delete", "trash", "recycle", "remove"),
        description="Moves a non-protected file safely to the Windows Recycle Bin under confirmation.",
        param_description="Filename or path",
    )
    def delete_file(self, filepath: str, confirmed: bool = False) -> dict:
        """Moves a file safely to the Windows Recycle Bin under permission blockage and Safety Shield."""
        filepath = filepath.strip().strip('"').strip("'")
        norm_input = os.path.basename(filepath.replace("\\", "/")).lower()
        if norm_input in {"main.py", "requirements.txt", "readme.md", "project.md", "license", ".gitignore", "settings.yaml", "settings.example.yaml", "benchmark_suite.py"}:
            logger.error(f"🛡️ SAFETY SHIELD BLOCKED: Attempted deletion of protected file: {filepath}")
            return {"success": False, "message": f"Safety Shield: I cannot delete core system file '{norm_input}'."}

        resolved_path, match_kind = self.resolve_filepath_with_meta(
            filepath,
            allow_fuzzy=not confirmed,
            allow_generic=not confirmed,
        )
        if not resolved_path or not os.path.exists(resolved_path):
            return {"success": False, "message": f"File '{filepath}' does not exist."}

        if os.path.isdir(resolved_path):
            logger.error(f"🛡️ SAFETY SHIELD BLOCKED: Attempted directory deletion via delete_file: {resolved_path}")
            return {"success": False, "message": f"Safety Shield: '{os.path.basename(resolved_path)}' is a directory; delete_file only supports individual files."}

        file_basename = os.path.basename(resolved_path)
        if is_protected_path(resolved_path):
            logger.error(f"🛡️ SAFETY SHIELD BLOCKED: Attempted deletion of protected path: {resolved_path}")
            return {"success": False, "message": f"Safety Shield: I cannot delete core system file or protected directory '{file_basename}'."}

        if not confirmed:
            logger.info(f"🛡️ Permission Gate: Blocked delete_file for '{resolved_path}'. Awaiting confirmation.")
            folder_hint = (
                "from your TANVI folder"
                if os.path.dirname(resolved_path).lower() == str(PROJECT_ROOT).lower()
                else f"from {os.path.basename(os.path.dirname(resolved_path))}"
            )
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "delete_file",
                "target": resolved_path,
                "param": resolved_path,
                "expected_file_identity": get_file_identity(resolved_path),
                "message": f"I'm about to move '{file_basename}' {folder_hint} to your Recycle Bin. Shall I go ahead?",
            }

        if send_to_recycle_bin(resolved_path):
            if os.path.exists(resolved_path):
                return {"success": False, "verified": False, "message": f"'{file_basename}' is still present on disk; delete could not be verified."}
            logger.info(f"🗑️ Moved to Windows Recycle Bin: {resolved_path}")
            return {"success": True, "verified": True, "message": f"Moved '{file_basename}' to the Recycle Bin."}
        return {"success": False, "message": f"Failed to move '{file_basename}' to the Recycle Bin."}
