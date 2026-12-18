"""
src/tanvi/actions/documents.py — Valid OpenXML Word (.docx) Creation & Formatting.
Protected against overwriting core project/system files.
"""

import os
import re
from tanvi.actions.registry import action
from tanvi.actions.common import logger
from tanvi.safety.policy import is_protected_path


class DocumentsMixin:
    def _save_docx(self, filepath: str, title: str, content: str) -> str:
        """Writes valid, formatted Word (.docx) documents using python-docx."""
        import docx
        doc = docx.Document()
        if title:
            doc.add_heading(title, level=0)

        text_body = (content or "").replace("\\n", "\n").strip()
        if text_body:
            for line in text_body.split("\n"):
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("### "):
                    doc.add_heading(stripped[4:].replace("**", "").strip(), level=3)
                elif stripped.startswith("## "):
                    doc.add_heading(stripped[3:].replace("**", "").strip(), level=2)
                elif stripped.startswith("#"):
                    doc.add_heading(stripped.lstrip("#").replace("**", "").strip(), level=1)
                elif stripped.startswith(("- ", "* ", "• ")):
                    item_txt = stripped[2:].replace("**", "").strip()
                    try:
                        doc.add_paragraph(item_txt, style="List Bullet")
                    except Exception:
                        doc.add_paragraph(f"• {item_txt}")
                else:
                    doc.add_paragraph(stripped.replace("**", ""))
        else:
            doc.add_paragraph(f"Document: {title or 'Untitled'} (prepared by T.A.N.V.I.).")

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        doc.save(filepath)
        return filepath

    def _plan_word_report(self, param: str):
        """Parses create_word_report params into (doc_path, title, content), preserving embedded pipes."""
        raw = param or ""
        head, sep1, rest = raw.partition("|")
        if sep1:
            first = head.strip()
            if first.lower().endswith(".docx") and "|" in rest:
                title_part, _, body = rest.partition("|")
                doc_path = self._resolve_target_write_path(first)
                title = title_part.strip()
                content = body.strip()
            else:
                content = rest.strip()
                if first.lower().endswith(".docx") or "/" in first or "\\" in first:
                    doc_path = self._resolve_target_write_path(first if first.lower().endswith(".docx") else first + ".docx")
                    title = os.path.splitext(os.path.basename(doc_path))[0].replace("_", " ")
                else:
                    title = first or "Report"
                    safe_filename = re.sub(r"[^a-zA-Z0-9_\- ]", "", title).replace(" ", "_")[:40] or "Report"
                    doc_path = os.path.join(os.path.expanduser("~/Documents"), f"{safe_filename}.docx")
        else:
            title = head.strip() or "Report"
            content = ""
            safe_filename = re.sub(r"[^a-zA-Z0-9_\- ]", "", title).replace(" ", "_")[:40] or "Report"
            doc_path = os.path.join(os.path.expanduser("~/Documents"), f"{safe_filename}.docx")
        return doc_path, title, content

    @action(
        name="create_word_report",
        aliases=["word_report", "create_doc", "word_document"],
        risk="medium",
        read_only=False,
        description="Creates a formatted Microsoft Word (.docx) report and opens it.",
        param_description="'topic_or_path | title | content' or 'title | content'",
    )
    def create_word_report(self, param: str, confirmed: bool = False, allow_overwrite: bool = False) -> dict:
        """Creates a formatted Microsoft Word document (.docx) and opens it in Word."""
        doc_path, title, content = self._plan_word_report(param)

        if is_protected_path(doc_path):
            return {
                "success": False,
                "message": f"Safety Shield: Cannot overwrite protected path '{os.path.basename(doc_path)}'.",
            }

        exists_now = os.path.exists(doc_path)
        if exists_now and (not confirmed or not allow_overwrite):
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "create_word_report",
                "target": doc_path,
                "param": f"{doc_path} | {title} | {content}",
                "allow_overwrite": True,
                "allow_overwrite_path": os.path.abspath(doc_path),
                "message": f"'{os.path.basename(doc_path)}' already exists and will be overwritten. Do you approve?",
            }

        created_exclusive = False
        try:
            if not allow_overwrite:
                os.makedirs(os.path.dirname(os.path.abspath(doc_path)), exist_ok=True)
                try:
                    fd = os.open(doc_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                    created_exclusive = True
                except FileExistsError:
                    return {
                        "success": False,
                        "requires_permission": True,
                        "action_type": "create_word_report",
                        "target": doc_path,
                        "param": f"{doc_path} | {title} | {content}",
                        "allow_overwrite": True,
                        "allow_overwrite_path": os.path.abspath(doc_path),
                        "message": f"'{os.path.basename(doc_path)}' now exists and will be overwritten. Do you approve?",
                    }
            self._save_docx(doc_path, title, content)
            if not os.path.exists(doc_path) or os.path.getsize(doc_path) < 1000:
                if created_exclusive and os.path.exists(doc_path):
                    try:
                        os.unlink(doc_path)
                    except OSError:
                        pass
                return {"success": False, "message": "Generated Word document failed size verification."}

            logger.info(f"📄 Created Word document: {doc_path} ({os.path.getsize(doc_path)} bytes)")
            open_res = self.open_file(doc_path)
            if isinstance(open_res, dict) and open_res.get("success") is False:
                open_err = open_res.get("message", "Could not launch Word.")
                return {
                    "success": True,
                    "target": doc_path,
                    "opened": False,
                    "message": f"Created '{os.path.basename(doc_path)}', but couldn't open it automatically: {open_err}",
                }
            return {
                "success": True,
                "target": doc_path,
                "opened": True,
                "message": f"Created '{os.path.basename(doc_path)}' and opened it in Word.",
            }
        except Exception as e:
            if created_exclusive and os.path.exists(doc_path):
                try:
                    os.unlink(doc_path)
                except OSError:
                    pass
            logger.error(f"Failed to create Word report: {e}")
            return {"success": False, "message": f"Could not create Word document: {e}"}
