"""
src/tanvi/tasks/extract.py — Text extraction for one document, entirely on this computer.

Every call returns an Extraction whose status is one of:
  ok          text was extracted
  empty       the file opened but holds no text (even after OCR)
  unreadable  it could not be opened (corrupt, password-protected, unsupported old format...)
with a human-readable reason, so a scan can account for every file.
"""

import os
import re
import threading
import zipfile
from dataclasses import dataclass
from typing import Optional

from tanvi.utils.logger import get_logger

logger = get_logger("Extract")

EXTRACTOR_VERSION = 5  # bump to invalidate cached extractions when extraction changes
MAX_FILE_BYTES = 80 * 1024 * 1024
DEFAULT_MAX_CHARS = 60000  # whole documents for normal files; long PDFs are sampled across all pages
PDF_FULL_PAGES = 60  # read every page up to this; beyond it, the first 20 pages + an even sample of the rest
_TEXT_EXTS = {".txt", ".md", ".csv", ".rtf", ".json", ".log"}

_ocr_lock = threading.Lock()
_ocr_engine = None


@dataclass
class Extraction:
    status: str  # ok | empty | unreadable
    text: str = ""
    pages: int = 0
    method: str = ""  # ends with "+partial" when only part of the document could be read
    reason: str = ""

    @property
    def complete(self) -> bool:
        """False when the document was longer than what was read (coverage must not be overstated)."""
        return "+partial" not in self.method


def _mark(ex: Extraction, partial: bool) -> Extraction:
    if partial and ex.status == "ok" and "+partial" not in ex.method:
        ex.method += "+partial"
    return ex


def _clean(text: str) -> str:
    text = (text or "").replace("\x00", "")
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _ocr_image_bytes(png_bytes: bytes) -> Optional[str]:
    """RapidOCR is loaded once and is not thread-safe, so calls are serialized.
    Returns the text ("" = OCR ran and found none) or None when OCR failed or is unavailable."""
    global _ocr_engine
    with _ocr_lock:
        if _ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR

                _ocr_engine = RapidOCR()
                logger.info("🔍 RapidOCR engine loaded for scanned pages and images.")
            except Exception as e:  # pragma: no cover - depends on install
                logger.warning(f"RapidOCR unavailable: {type(e).__name__}")
                _ocr_engine = False
        if not _ocr_engine:
            return None
        try:
            res, _ = _ocr_engine(png_bytes)
        except Exception as e:
            logger.debug(f"OCR failed: {type(e).__name__}")
            return None
    return "\n".join(line[1] for line in (res or []) if len(line) > 1)


_GLUE_RES = (
    (re.compile(r"(?<=[a-z])(?=[A-Z][a-z])"), " "),   # "formName" -> "form Name"
    (re.compile(r"(?<=[A-Za-z])(?=\d)"), " "),         # "January2027" -> "January 2027"
    (re.compile(r"(?<=\d)(?=[A-Za-z]{3,})"), " "),     # "2January" -> "2 January" (keeps "2nd", "5th")
    (re.compile(r"(?<=[:])(?=\S)"), " "),               # "form:2" -> "form: 2"
)


def unglue_ocr(text: str) -> str:
    """OCR often drops spaces ('Lastdate:2January2027'); restore the ones that matter for dates and amounts."""
    for rx, rep in _GLUE_RES:
        text = rx.sub(rep, text)
    return text


def ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _extract_pdf(path: str, max_chars: int, max_ocr_pages: int) -> Extraction:
    try:
        import pymupdf
    except ImportError:  # pragma: no cover
        return Extraction("unreadable", reason="PDF support (PyMuPDF) is not installed")
    try:
        doc = pymupdf.open(path)
    except Exception as e:
        return Extraction("unreadable", reason=f"the PDF is damaged or not a real PDF ({type(e).__name__})")
    try:
        if doc.needs_pass:
            return Extraction("unreadable", pages=len(doc), reason="the PDF is password-protected")
        pages = len(doc)
        if pages == 0:
            return Extraction("empty", reason="the PDF has no pages")
        if pages <= PDF_FULL_PAGES:
            order = list(range(pages))
        else:
            rest = range(20, pages)
            step = len(rest) / 40.0
            order = list(range(20)) + sorted({rest[int(i * step)] for i in range(40)})
        per_page = max(600, max_chars // max(1, len(order)))
        parts, total, ocr_done, used_ocr, cut = [], 0, 0, False, len(order) < pages
        ocr_failed = ocr_skipped = 0
        for idx in order:
            page = doc[idx]
            txt = _clean(page.get_text("text") or "")
            if len(txt) < 40:
                if ocr_done >= max_ocr_pages:
                    ocr_skipped += 1  # a scanned page left un-OCR'd: the document is only partly read
                else:
                    ocr_done += 1
                    try:
                        raw = _ocr_image_bytes(page.get_pixmap(dpi=150).tobytes("png"))
                    except Exception as e:
                        logger.debug(f"PDF page render failed: {type(e).__name__}")
                        raw = None
                    if raw is None:
                        ocr_failed += 1
                    else:
                        ocr_txt = _clean(unglue_ocr(raw))
                        if len(ocr_txt) > len(txt):
                            txt, used_ocr = ocr_txt, True
            if txt:
                if len(order) > PDF_FULL_PAGES // 2 and len(txt) > per_page:
                    txt, cut = txt[:per_page], True  # keep room for every sampled page
                parts.append(f"[page {idx + 1}] {txt}" if len(order) > 1 else txt)
                total += len(txt)
                if total >= max_chars:
                    cut = cut or idx != order[-1]
                    break
        joined = "\n\n".join(parts)
        cut = cut or len(joined) > max_chars or ocr_skipped > 0 or ocr_failed > 0
        text = joined[:max_chars]
        method = "pdf+ocr" if used_ocr else "pdf"
        if not text.strip():
            if ocr_failed and not used_ocr:
                return Extraction("unreadable", pages=pages, method=method,
                                  reason=f"OCR failed on {ocr_failed} scanned page(s), so its text couldn't be read")
            if ocr_skipped:
                return Extraction("unreadable", pages=pages, method=method,
                                  reason=f"{ocr_skipped} scanned page(s) were beyond the OCR page limit")
            return Extraction("empty", pages=pages, method=method, reason="no text found, even with OCR")
        return _mark(Extraction("ok", text=text, pages=pages, method=method), cut)
    except Exception as e:
        return Extraction("unreadable", reason=f"the PDF could not be read ({type(e).__name__})")
    finally:
        try:
            doc.close()
        except Exception:
            pass


def _extract_docx(path: str, max_chars: int) -> Extraction:
    try:
        import docx
    except ImportError:  # pragma: no cover
        return Extraction("unreadable", reason="Word support (python-docx) is not installed")
    try:
        d = docx.Document(path)
    except Exception as e:
        return Extraction("unreadable", reason=f"the Word file is damaged ({type(e).__name__})")
    lines = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    text = _clean("\n".join(lines))[:max_chars]
    return Extraction("ok", text=text, pages=1, method="docx") if text else Extraction("empty", method="docx", reason="the Word file has no text")


def _extract_pptx(path: str, max_chars: int) -> Extraction:
    try:
        from pptx import Presentation
    except ImportError:  # pragma: no cover
        return Extraction("unreadable", reason="PowerPoint support (python-pptx) is not installed")
    try:
        prs = Presentation(path)
    except Exception as e:
        return Extraction("unreadable", reason=f"the presentation is damaged ({type(e).__name__})")
    lines = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                lines.append(shape.text_frame.text)
    text = _clean("\n".join(lines))[:max_chars]
    return Extraction("ok", text=text, pages=len(prs.slides), method="pptx") if text else Extraction("empty", method="pptx", reason="no text on the slides")


def _extract_xlsx(path: str, max_chars: int) -> Extraction:
    try:
        import openpyxl
    except ImportError:  # pragma: no cover
        return Extraction("unreadable", reason="Excel support (openpyxl) is not installed")
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as e:
        return Extraction("unreadable", reason=f"the workbook is damaged ({type(e).__name__})")
    lines, total = [], 0
    try:
        for ws in wb.worksheets[:5]:
            for row in ws.iter_rows(max_row=200, values_only=True):
                cells = [str(c) for c in row if c is not None and str(c).strip()]
                if cells:
                    line = " | ".join(cells)
                    lines.append(line)
                    total += len(line)
                    if total >= max_chars:
                        break
    finally:
        wb.close()
    text = _clean("\n".join(lines))[:max_chars]
    return Extraction("ok", text=text, pages=1, method="xlsx") if text else Extraction("empty", method="xlsx", reason="the workbook is empty")


def _extract_odt(path: str, max_chars: int) -> Extraction:
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("content.xml").decode("utf-8", errors="replace")
    except Exception as e:
        return Extraction("unreadable", reason=f"the document is damaged ({type(e).__name__})")
    text = _clean(re.sub(r"<[^>]+>", " ", xml))[:max_chars]
    return Extraction("ok", text=text, method="odt") if text else Extraction("empty", method="odt", reason="no text")


def _extract_plain(path: str, max_chars: int) -> Extraction:
    try:
        with open(path, "rb") as f:
            raw = f.read(max_chars * 2)
    except OSError as e:
        return Extraction("unreadable", reason=f"the file could not be opened ({type(e).__name__})")
    if b"\x00" in raw[:2048]:
        return Extraction("unreadable", reason="the file is binary, not text")
    text = raw.decode("utf-8", errors="replace")
    if path.lower().endswith(".rtf"):
        text = re.sub(r"\\[a-z]+-?\d* ?|[{}]", " ", text)
    text = _clean(text)[:max_chars]
    return Extraction("ok", text=text, pages=1, method="text") if text else Extraction("empty", method="text", reason="the file is empty")


def _extract_image(path: str, max_chars: int) -> Extraction:
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        return Extraction("unreadable", reason=f"the image could not be opened ({type(e).__name__})")
    if not ocr_available():
        return Extraction("unreadable", reason="OCR is not installed, so images can't be read")
    raw = _ocr_image_bytes(data)
    if raw is None:
        return Extraction("unreadable", method="ocr", reason="OCR failed on this image")
    text = _clean(unglue_ocr(raw))[:max_chars]
    return Extraction("ok", text=text, pages=1, method="ocr") if text else Extraction("empty", method="ocr", reason="no text found in the image")


def extract_document(path: str, *, max_chars: int = DEFAULT_MAX_CHARS, max_ocr_pages: int = 3) -> Extraction:
    """
    Extracts up to max_chars of text from one file, never raising. If the document is longer than what
    was read, the result is marked partial (Extraction.complete is False).
    """
    ex = _extract_any(path, max_chars + 1, max_ocr_pages)
    if ex.status == "ok" and len(ex.text) > max_chars:
        ex.text = ex.text[:max_chars]
        _mark(ex, True)
    return ex


def _extract_any(path: str, max_chars: int, max_ocr_pages: int) -> Extraction:
    try:
        size = os.path.getsize(path)
    except OSError as e:
        return Extraction("unreadable", reason=f"the file is missing or locked ({type(e).__name__})")
    if size == 0:
        return Extraction("empty", reason="the file is empty (0 bytes)")
    if size > MAX_FILE_BYTES:
        return Extraction("unreadable", reason=f"the file is too large to read ({size // (1024 * 1024)} MB)")
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pdf":
            return _extract_pdf(path, max_chars, max_ocr_pages)
        if ext == ".docx":
            return _extract_docx(path, max_chars)
        if ext == ".doc":
            return Extraction("unreadable", reason="old .doc Word format isn't supported; save it as .docx")
        if ext == ".pptx":
            return _extract_pptx(path, max_chars)
        if ext == ".xlsx":
            return _extract_xlsx(path, max_chars)
        if ext == ".odt":
            return _extract_odt(path, max_chars)
        if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"):
            return _extract_image(path, max_chars)
        if ext in _TEXT_EXTS:
            return _extract_plain(path, max_chars)
        return Extraction("unreadable", reason=f"'{ext or 'no extension'}' files aren't a supported document type")
    except Exception as e:  # last line of defence: a scan must never crash on one file
        logger.debug(f"Extraction crashed for one file: {type(e).__name__}")
        return Extraction("unreadable", reason=f"reading failed ({type(e).__name__})")


def read_document_text(path: str, max_chars: int = 6000) -> Optional[str]:
    ex = extract_document(path, max_chars=max_chars)
    return ex.text if ex.status == "ok" else None
