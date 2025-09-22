# app/services/resume_parser.py
from __future__ import annotations
import re
from io import BytesIO
from typing import Dict, List, Optional, Any

WS = re.compile(r"\s+")

def _clean(s: str) -> str:
    return WS.sub(" ", (s or "").strip())

def extract_text_from_upload(upload: Any, raw: bytes) -> str:
    """
    Best-effort text extraction for PDF / DOCX / TXT.
    - `upload` may be an UploadFile OR None (we only use its `.filename` if present)
    - `raw` is the file bytes (always)
    """
    name = (getattr(upload, "filename", "") or "").lower()

    # PDF -> PyMuPDF
    if name.endswith(".pdf"):
        import fitz  # PyMuPDF
        doc = fitz.open(stream=raw, filetype="pdf")
        return "\n".join(page.get_text() for page in doc)

    # DOCX -> python-docx
    if name.endswith(".docx"):
        from docx import Document  # pip install python-docx
        doc = Document(BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs)

    # Plain text (or unknown) – try to decode
    try:
        return raw.decode("utf-8", errors="ignore")
    except Exception:
        return ""

CONTACT_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CONTACT_PHONE = re.compile(r"(?:\+?\d[\d\-\s]{7,}\d)")

def extract_contacts(text: str) -> Dict[str, List[str]]:
    emails = CONTACT_EMAIL.findall(text or "")
    phones = CONTACT_PHONE.findall(text or "")
    return {
        "emails": sorted(set(map(_clean, emails))),
        "phones": sorted(set(map(_clean, phones))),
    }
