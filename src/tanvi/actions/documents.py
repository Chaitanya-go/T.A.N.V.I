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
        """Parses create_word_report params into (doc_path, title, content)."""
        parts = [p.strip() for p in (param or "").split("|")]
        if len(parts) >= 3 and parts[0].lower().endswith(".docx"):
            raw_path, title, content = parts[0], parts[1], parts[2]
            doc_path = self._resolve_target_write_path(raw_path)
        elif len(parts) >= 2:
            first, content = parts[0], parts[1]
            if first.lower().endswith(".docx") or "/" in first or "\\" in first:
                doc_path = self._resolve_target_write_path(first if first.lower().endswith(".docx") else first + ".docx")
                title = os.path.splitext(os.path.basename(doc_path))[0].replace("_", " ")
            else:
                title = first or "Report"
                safe_filename = re.sub(r"[^a-zA-Z0-9_\- ]", "", title).replace(" ", "_")[:40] or "Report"
                doc_path = os.path.join(os.path.expanduser("~/Documents"), f"{safe_filename}.docx")
        else:
            title = parts[0] if parts and parts[0] else "Report"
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
    def create_word_report(self, param: str, confirmed: bool = False) -> dict:
        """Creates a formatted Microsoft Word document (.docx) and opens it in Word."""
        doc_path, title, content = self._plan_word_report(param)

        if is_protected_path(doc_path):
            return {
                "success": False,
                "message": f"Safety Shield: Cannot overwrite protected path '{os.path.basename(doc_path)}'.",
            }

        if os.path.exists(doc_path) and not confirmed:
            return {
                "success": False,
                "requires_permission": True,
                "action_type": "create_word_report",
                "target": doc_path,
                "param": f"{doc_path} | {title} | {content}",
                "message": f"'{os.path.basename(doc_path)}' already exists and will be overwritten. Do you approve?",
            }

        try:
            self._save_docx(doc_path, title, content)
            if not os.path.exists(doc_path) or os.path.getsize(doc_path) < 1000:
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
            logger.error(f"Failed to create Word report: {e}")
            return {"success": False, "message": f"Could not create Word document: {e}"}
