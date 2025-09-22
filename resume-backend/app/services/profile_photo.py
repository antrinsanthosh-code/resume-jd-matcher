# app/services/profile_photo.py
from __future__ import annotations
import base64
from typing import Optional

def extract_first_image_from_pdf(raw_pdf: bytes) -> Optional[str]:
    """
    Return the first embedded image in a PDF as base64 data URI, or None.
    """
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=raw_pdf, filetype="pdf")
        for page in doc:
            for img in page.get_images(full=True):
                xref = img[0]
                pix = fitz.Pixmap(doc, xref)
                if pix.n > 4:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                data = pix.tobytes("png")
                b64 = base64.b64encode(data).decode("ascii")
                return f"data:image/png;base64,{b64}"
        return None
    except Exception:
        return None
