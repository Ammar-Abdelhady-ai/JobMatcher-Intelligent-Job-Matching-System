"""PDF text extraction."""

import pymupdf as fitz


class InvalidPDFError(ValueError):
    """The uploaded bytes are not a readable PDF."""


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Return the text of every page, in order. Raises InvalidPDFError for non-PDF input."""
    if not pdf_bytes or not pdf_bytes.lstrip()[:5].startswith(b"%PDF"):
        raise InvalidPDFError("File is not a PDF")
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            text = "\n".join(page.get_text() for page in doc)
    except Exception as exc:  # PyMuPDF raises several error types for corrupt files
        raise InvalidPDFError(f"Could not read PDF: {exc}") from exc
    return text.replace("\xa0", " ").strip()
