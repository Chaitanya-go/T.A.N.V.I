"""
src/tanvi/actions/documents.py — Valid OpenXML Word (.docx) Creation & Formatting.
Protected against overwriting core project/system files.
"""

import io
import os
import zipfile
from tanvi.actions.registry import action
from tanvi.actions.common import logger
from tanvi.actions.write_paths import (
    atomic_overwrite_if_unchanged,
    atomic_write_new_file,
    get_file_identity,
    plan_word_report,
)
from tanvi.safety.policy import is_protected_path


class DocumentsMixin:
    def _save_docx(
        self,
        filepath: str,
        title: str,
        content: str,
        *,
        allow_overwrite: bool = True,
        expected_file_identity=None,
    ) -> str:
        """Writes valid, formatted Word (.docx) documents atomically without close-then-reopen TOCTOU races."""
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

        buf = io.BytesIO()
        doc.save(buf)
        data = buf.getvalue()
        if len(data) < 1000:
            raise ValueError("Generated Word document failed size verification.")

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        if not allow_overwrite:
            atomic_write_new_file(filepath, data)
        elif expected_file_identity is not None:
            ok, ov_err = atomic_overwrite_if_unchanged(filepath, data, expected_file_identity)
            if not ok:
                raise ValueError(ov_err)
        elif not os.path.exists(filepath):
            # Nothing to overwrite: publish as a brand-new file (never replaces a file that appears meanwhile)
            atomic_write_new_file(filepath, data)
        else:
            raise ValueError(
                f"Overwriting '{os.path.basename(filepath)}' needs an approval bound to the existing file; nothing was changed."
            )
        if not os.path.isfile(filepath) or os.path.getsize(filepath) != len(data):
            raise ValueError(f"Written Word document size mismatch for '{os.path.basename(filepath)}'.")
        try:
            with zipfile.ZipFile(filepath, "r") as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ValueError("Generated Word document is missing word/document.xml.")
        except zipfile.BadZipFile as bz:
            raise ValueError(f"Generated Word document failed archive validation: {bz}")
        return filepath

    def _plan_word_report(self, param: str):
        """Delegates to the shared write-plan parser."""
        return plan_word_report(param)

    @action(
        name="create_word_report",
        aliases=["word_report", "create_doc", "word_document"],
        risk="medium",
        read_only=False,
        taint_sensitive=True,
        destructive=True,
        confirm_verbs=("create", "write", "save", "open"),
        description="Creates a formatted Microsoft Word (.docx) report and opens it.",
        param_description="'topic_or_path | title | content' or 'title | content'",
    )
    def create_word_report(
        self,
        param: str,
        confirmed: bool = False,
        allow_overwrite: bool = False,
        expected_file_identity=None,
    ) -> dict:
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
                "expected_file_identity": get_file_identity(doc_path),
                "message": f"'{os.path.basename(doc_path)}' already exists and will be overwritten. Do you approve?",
            }

        try:
            try:
                self._save_docx(
                    doc_path,
                    title,
                    content,
                    allow_overwrite=allow_overwrite,
                    expected_file_identity=expected_file_identity,
                )
            except FileExistsError:
                return {
                    "success": False,
                    "requires_permission": True,
                    "action_type": "create_word_report",
                    "target": doc_path,
                    "param": f"{doc_path} | {title} | {content}",
                    "allow_overwrite": True,
                    "allow_overwrite_path": os.path.abspath(doc_path),
                    "expected_file_identity": get_file_identity(doc_path),
                    "message": f"'{os.path.basename(doc_path)}' now exists and will be overwritten. Do you approve?",
                }
            except ValueError as ve:
                return {"success": False, "message": str(ve)}

            if not os.path.isfile(doc_path) or os.path.getsize(doc_path) < 1000:
                return {"success": False, "verified": False, "message": f"Verification failed for generated Word document '{os.path.basename(doc_path)}'."}

            logger.info(f"📄 Created Word document: {doc_path} ({os.path.getsize(doc_path)} bytes)")
            open_res = self.open_file(doc_path)
            if isinstance(open_res, dict) and open_res.get("success") is False:
                open_err = open_res.get("message", "Could not launch Word.")
                return {
                    "success": True,
                    "verified": True,
                    "target": doc_path,
                    "opened": False,
                    "message": f"Created '{os.path.basename(doc_path)}', but couldn't open it automatically: {open_err}",
                }
            return {
                "success": True,
                "verified": True,
                "target": doc_path,
                "opened": True,
                "message": f"Created '{os.path.basename(doc_path)}' and opened it in Word.",
            }
        except Exception as e:
            logger.error(f"Failed to create Word report: {e}")
            return {"success": False, "message": f"Could not create Word document: {e}"}
