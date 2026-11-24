"""Helpers shared by tests (plain functions; fixtures live in conftest.py)."""

from pathlib import Path

import pymupdf

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parent.parent


def fixture(name: str) -> str:
    """Contents of a saved HTML page in tests/fixtures/."""
    return (FIXTURES / name).read_text(encoding="utf-8")


def make_pdf(*pages: str) -> bytes:
    """A real PDF with one page per string."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data
